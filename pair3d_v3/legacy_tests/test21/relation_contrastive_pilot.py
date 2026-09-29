"""
PAIR-3D Test21-0
Relation Contrastive Learning Pilot
===============================================================================

Purpose
-------------------------------------------------------------------------------

Test17 showed that cross-chain Direction reconstruction contains a useful
held-out signal, whereas Orientation reconstruction remained weak.

Test21-0 does NOT yet combine reconstruction and contrastive learning.

Instead it asks a simpler feasibility question:

    Can the canonical cross-chain relation representation remain identifiable
    when Direction information of the same physical pair is corrupted?

Positive:

    same physical pair
    clean relation <-> direction-masked relation

Negatives:

    all other selected physical pairs in the multi-PPI minibatch

This deliberately includes both:

    - same-PPI negatives
    - cross-PPI negatives

Using only cross-PPI negatives could allow a PPI-identity shortcut.

Architecture
-------------------------------------------------------------------------------

SharedGeometricEncoder
        |
        v
CanonicalRelationEncoder
        |
        r_ij [128]
        |
        v
Projection head
128 -> 128 -> 64
        |
        v
L2 normalization
        |
        v
symmetric InfoNCE

Pilot configuration
-------------------------------------------------------------------------------

Train PPIs             : same 20 as Test12-20
Validation PPIs        : same 5 held-out PPIs
PPIs per train step    : 4
Direction corruption   : 15% of physical cross pairs
Maximum pairs / PPI    : 16
Training steps         : 500
Temperature            : 0.10

This is a feasibility / representation diagnostic.

It is NOT yet the final PAIR-3D objective.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pair3d_v3.model.encoder import (
    SharedGeometricEncoder,
)

from pair3d_v3.model.canonical_relation import (
    CanonicalRelationEncoder,
)

from pair3d_v3.objective.masked_cross_geometry import (
    extract_cross_pair_edges,
)

from pair3d_v3.objective.relation_gather import (
    gather_masked_relation_inputs,
)

from pair3d_v3.test12.train_small_multi_ppi import (
    select_small_dataset,
)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

NUM_STEPS = 500

PPIS_PER_STEP = 4

MASK_RATIO = 0.15

MAX_PAIRS_PER_PPI = 16

TEMPERATURE = 0.10

INITIAL_LR = 5e-4
MIN_LR = 1e-4

WEIGHT_DECAY = 0.0

PRINT_EVERY = 25
EVAL_EVERY = 50

TRAIN_WINDOW = 50

TRAIN_MASK_BASE_SEED = 910000
VAL_MASK_BASE_SEED = 920000

DIRECTION_SLICE = slice(
    16,
    19,
)

PROJECTION_DIM = 64


# =============================================================================
# Data structure
# =============================================================================

@dataclass
class ContrastiveMask:
    """
    One direction-corrupted Interface batch.

    Only the Direction component of selected physical cross pairs is zeroed.

    Both directed edges are corrupted.
    """

    corrupted_batch: object

    masked_pair_ids: torch.Tensor

    edge_ab_indices: torch.Tensor

    edge_ba_indices: torch.Tensor


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(
    seed: int,
):

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# =============================================================================
# Backbone-only encoder
# =============================================================================

def encode(
    encoder,
    batch,
):
    """
    Backbone-only PAIR-3D path.

    Side-chain arguments are intentionally omitted.
    """

    return encoder(
        amino_acid_index=(
            batch.amino_acid_index
        ),

        edge_index=(
            batch.edge_index
        ),

        edge_geometry=(
            batch.edge_geometry
        ),

        edge_type=(
            batch.edge_type
        ),
    )


# =============================================================================
# Direction corruption
# =============================================================================

def make_direction_mask(
    bundle,
    mask_ratio: float,
    max_pairs: int,
    seed: int,
):
    """
    Select physical cross-chain pairs.

    Number selected:

        round(num_pairs * mask_ratio)

    with:

        minimum = 1
        maximum = max_pairs

    For each selected physical pair:

        A -> B Direction = 0
        B -> A Direction = 0

    RBF and Orientation remain visible.
    """

    records = (
        extract_cross_pair_edges(
            graph=(
                bundle.views.interface
            ),

            len_a=(
                bundle.len_a
            ),
        )
    )

    num_pairs = len(
        records
    )

    if num_pairs == 0:

        raise ValueError(
            f"No cross-chain physical pairs: "
            f"{bundle.ppi_id}"
        )

    num_selected = max(
        1,
        int(
            round(
                num_pairs
                *
                mask_ratio
            )
        ),
    )

    num_selected = min(
        num_selected,
        max_pairs,
        num_pairs,
    )

    rng = np.random.default_rng(
        seed
    )

    selected_indices = (
        rng.choice(
            num_pairs,
            size=num_selected,
            replace=False,
        )
    )

    selected_records = [
        records[
            int(
                index
            )
        ]
        for index
        in selected_indices
    ]

    device = (
        bundle
        .batch_i
        .edge_geometry
        .device
    )

    pair_ids = torch.tensor(
        [
            int(
                record[
                    "pair_id"
                ]
            )
            for record
            in selected_records
        ],
        dtype=torch.long,
        device=device,
    )

    edge_ab_indices = torch.tensor(
        [
            int(
                record[
                    "edge_ab"
                ]
            )
            for record
            in selected_records
        ],
        dtype=torch.long,
        device=device,
    )

    edge_ba_indices = torch.tensor(
        [
            int(
                record[
                    "edge_ba"
                ]
            )
            for record
            in selected_records
        ],
        dtype=torch.long,
        device=device,
    )

    corrupted_batch = copy.copy(
        bundle.batch_i
    )

    corrupted_geometry = (
        bundle
        .batch_i
        .edge_geometry
        .clone()
    )

    # Mask the same component in both directed edges.
    corrupted_geometry[
        edge_ab_indices,
        DIRECTION_SLICE,
    ] = 0.0

    corrupted_geometry[
        edge_ba_indices,
        DIRECTION_SLICE,
    ] = 0.0

    corrupted_batch.edge_geometry = (
        corrupted_geometry
    )

    return ContrastiveMask(
        corrupted_batch=(
            corrupted_batch
        ),

        masked_pair_ids=(
            pair_ids
        ),

        edge_ab_indices=(
            edge_ab_indices
        ),

        edge_ba_indices=(
            edge_ba_indices
        ),
    )


# =============================================================================
# Projection head
# =============================================================================

class RelationProjectionHead(
    nn.Module
):
    """
    Projection head used only for contrastive learning.

        128 -> 128 -> 64

    Canonical relation representations remain 128D.
    """

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 128,
        output_dim: int = PROJECTION_DIM,
    ):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                input_dim,
                hidden_dim,
            ),

            nn.SiLU(),

            nn.Linear(
                hidden_dim,
                output_dim,
            ),
        )

    def forward(
        self,
        relation_tokens,
    ):

        projected = (
            self.network(
                relation_tokens
            )
        )

        return F.normalize(
            projected,
            p=2,
            dim=-1,
            eps=1e-8,
        )


# =============================================================================
# Relation extraction
# =============================================================================

def relation_tokens_for_view(
    relation_encoder,
    bundle,
    selected,
    output_a,
    output_b,
    output_i,
):
    """
    Build canonical relation tokens for exactly the selected physical pairs.

    Chain A/B states are shared between clean and masked views.

    output_i determines whether this is:

        clean Interface
        or
        direction-masked Interface
    """

    (
        edge_ab,
        edge_ba,
        h_a_interface,
        h_b_interface,
        h_a_chain,
        h_b_chain,
    ) = gather_masked_relation_inputs(
        graph=(
            bundle.views.interface
        ),

        masked_pair_ids=(
            selected.masked_pair_ids
        ),

        edge_ab_indices=(
            selected.edge_ab_indices
        ),

        edge_ba_indices=(
            selected.edge_ba_indices
        ),

        len_a=(
            bundle.len_a
        ),

        output_a=(
            output_a
        ),

        output_b=(
            output_b
        ),

        output_i=(
            output_i
        ),
    )

    relation_output = (
        relation_encoder(
            edge_ab=(
                edge_ab
            ),

            edge_ba=(
                edge_ba
            ),

            node_a_interface=(
                h_a_interface
            ),

            node_b_interface=(
                h_b_interface
            ),

            node_a_chain=(
                h_a_chain
            ),

            node_b_chain=(
                h_b_chain
            ),
        )
    )

    return (
        relation_output
        .relation_tokens
    )


def clean_and_masked_relations(
    encoder,
    relation_encoder,
    projection_head,
    bundle,
    selected,
):
    """
    Produce normalized clean / masked embeddings for the same physical pairs.

    Chain states are computed once.

    Interface states:

        clean  : original geometry
        masked : selected Direction components zeroed
    """

    # -------------------------------------------------------------------------
    # Partner-hidden views
    # -------------------------------------------------------------------------

    output_a = (
        encode(
            encoder,
            bundle.batch_a,
        )
    )

    output_b = (
        encode(
            encoder,
            bundle.batch_b,
        )
    )

    # -------------------------------------------------------------------------
    # Clean partner-visible Interface
    # -------------------------------------------------------------------------

    output_i_clean = (
        encode(
            encoder,
            bundle.batch_i,
        )
    )

    # -------------------------------------------------------------------------
    # Direction-corrupted Interface
    # -------------------------------------------------------------------------

    output_i_masked = (
        encode(
            encoder,
            selected.corrupted_batch,
        )
    )

    # -------------------------------------------------------------------------
    # Relation representations
    # -------------------------------------------------------------------------

    relation_clean = (
        relation_tokens_for_view(
            relation_encoder=(
                relation_encoder
            ),

            bundle=(
                bundle
            ),

            selected=(
                selected
            ),

            output_a=(
                output_a
            ),

            output_b=(
                output_b
            ),

            output_i=(
                output_i_clean
            ),
        )
    )

    relation_masked = (
        relation_tokens_for_view(
            relation_encoder=(
                relation_encoder
            ),

            bundle=(
                bundle
            ),

            selected=(
                selected
            ),

            output_a=(
                output_a
            ),

            output_b=(
                output_b
            ),

            output_i=(
                output_i_masked
            ),
        )
    )

    z_clean = (
        projection_head(
            relation_clean
        )
    )

    z_masked = (
        projection_head(
            relation_masked
        )
    )

    return {
        "relation_clean":
            relation_clean,

        "relation_masked":
            relation_masked,

        "z_clean":
            z_clean,

        "z_masked":
            z_masked,
    }


# =============================================================================
# Contrastive objective
# =============================================================================

def symmetric_info_nce(
    z_clean,
    z_masked,
    temperature: float,
):
    """
    Positive:

        z_clean[i] <-> z_masked[i]

    Every j != i is a negative.

    Both clean -> masked and masked -> clean directions are optimized.
    """

    if (
        z_clean.shape
        !=
        z_masked.shape
    ):

        raise ValueError(
            "Clean/masked embedding shape mismatch."
        )

    num_tokens = (
        z_clean.shape[
            0
        ]
    )

    if num_tokens < 2:

        raise ValueError(
            "InfoNCE requires at least two relation tokens."
        )

    logits_cm = (
        z_clean
        @
        z_masked.transpose(
            0,
            1,
        )
    ) / temperature

    logits_mc = (
        z_masked
        @
        z_clean.transpose(
            0,
            1,
        )
    ) / temperature

    targets = torch.arange(
        num_tokens,
        dtype=torch.long,
        device=z_clean.device,
    )

    loss_cm = F.cross_entropy(
        logits_cm,
        targets,
    )

    loss_mc = F.cross_entropy(
        logits_mc,
        targets,
    )

    loss = (
        0.5
        *
        (
            loss_cm
            +
            loss_mc
        )
    )

    return {
        "total":
            loss,

        "clean_to_masked":
            loss_cm,

        "masked_to_clean":
            loss_mc,
    }


# =============================================================================
# Diagnostics
# =============================================================================

@torch.no_grad()
def contrastive_diagnostics(
    z_clean,
    z_masked,
    ppi_labels,
):
    """
    Diagnostics designed to detect:

        - successful positive alignment
        - same-PPI-only shortcut
        - representation collapse

    ppi_labels:
        LongTensor [N]
        identifying which PPI each relation token came from.
    """

    similarities = (
        z_masked
        @
        z_clean.transpose(
            0,
            1,
        )
    )

    num_tokens = int(
        similarities.shape[
            0
        ]
    )

    identity = torch.eye(
        num_tokens,
        dtype=torch.bool,
        device=similarities.device,
    )

    same_ppi = (
        ppi_labels.unsqueeze(
            1
        )
        ==
        ppi_labels.unsqueeze(
            0
        )
    )

    positive_mask = (
        identity
    )

    same_ppi_negative_mask = (
        same_ppi
        &
        ~identity
    )

    cross_ppi_negative_mask = (
        ~same_ppi
    )

    all_negative_mask = (
        ~identity
    )

    positive_similarity = (
        similarities[
            positive_mask
        ]
        .mean()
        .item()
    )

    if torch.any(
        same_ppi_negative_mask
    ):

        same_ppi_negative_similarity = (
            similarities[
                same_ppi_negative_mask
            ]
            .mean()
            .item()
        )

    else:

        same_ppi_negative_similarity = float(
            "nan"
        )

    if torch.any(
        cross_ppi_negative_mask
    ):

        cross_ppi_negative_similarity = (
            similarities[
                cross_ppi_negative_mask
            ]
            .mean()
            .item()
        )

    else:

        cross_ppi_negative_similarity = float(
            "nan"
        )

    negative_similarity = (
        similarities[
            all_negative_mask
        ]
        .mean()
        .item()
    )

    # -------------------------------------------------------------------------
    # Retrieval:
    #
    # For each masked embedding, retrieve the most similar clean embedding.
    # Correct answer must be the same physical pair / same index.
    # -------------------------------------------------------------------------

    retrieved = torch.argmax(
        similarities,
        dim=1,
    )

    targets = torch.arange(
        num_tokens,
        dtype=torch.long,
        device=similarities.device,
    )

    retrieval_accuracy = (
        (
            retrieved
            ==
            targets
        )
        .float()
        .mean()
        .item()
    )

    # -------------------------------------------------------------------------
    # Embedding collapse diagnostic.
    #
    # Compute mean per-dimension std before reducing to a scalar.
    # Very small values imply that embeddings occupy little variation.
    # -------------------------------------------------------------------------

    joined = torch.cat(
        [
            z_clean,
            z_masked,
        ],
        dim=0,
    )

    embedding_std = (
        joined
        .std(
            dim=0,
            unbiased=False,
        )
        .mean()
        .item()
    )

    positive_negative_gap = (
        positive_similarity
        -
        negative_similarity
    )

    same_ppi_gap = (
        positive_similarity
        -
        same_ppi_negative_similarity
    )

    cross_ppi_gap = (
        positive_similarity
        -
        cross_ppi_negative_similarity
    )

    chance_accuracy = (
        1.0
        /
        num_tokens
    )

    return {
        "num_tokens":
            num_tokens,

        "positive_cos":
            float(
                positive_similarity
            ),

        "negative_cos":
            float(
                negative_similarity
            ),

        "same_ppi_negative_cos":
            float(
                same_ppi_negative_similarity
            ),

        "cross_ppi_negative_cos":
            float(
                cross_ppi_negative_similarity
            ),

        "positive_negative_gap":
            float(
                positive_negative_gap
            ),

        "same_ppi_gap":
            float(
                same_ppi_gap
            ),

        "cross_ppi_gap":
            float(
                cross_ppi_gap
            ),

        "retrieval_accuracy":
            float(
                retrieval_accuracy
            ),

        "chance_accuracy":
            float(
                chance_accuracy
            ),

        "embedding_std":
            float(
                embedding_std
            ),
    }


# =============================================================================
# Build one multi-PPI batch
# =============================================================================

def build_contrastive_embeddings(
    encoder,
    relation_encoder,
    projection_head,
    bundles,
    masks,
):
    """
    Run a list of PPIs and concatenate relation embeddings.

    ppi_labels:

        0,0,0,...   PPI 0
        1,1,1,...   PPI 1
        ...
    """

    clean_embeddings = []

    masked_embeddings = []

    ppi_labels = []

    relation_clean_all = []

    relation_masked_all = []

    for local_ppi_index, bundle in enumerate(
        bundles
    ):

        selected = (
            masks[
                bundle.ppi_id
            ]
        )

        output = (
            clean_and_masked_relations(
                encoder=(
                    encoder
                ),

                relation_encoder=(
                    relation_encoder
                ),

                projection_head=(
                    projection_head
                ),

                bundle=(
                    bundle
                ),

                selected=(
                    selected
                ),
            )
        )

        z_clean = (
            output[
                "z_clean"
            ]
        )

        z_masked = (
            output[
                "z_masked"
            ]
        )

        clean_embeddings.append(
            z_clean
        )

        masked_embeddings.append(
            z_masked
        )

        relation_clean_all.append(
            output[
                "relation_clean"
            ]
        )

        relation_masked_all.append(
            output[
                "relation_masked"
            ]
        )

        ppi_labels.append(
            torch.full(
                (
                    z_clean.shape[
                        0
                    ],
                ),
                fill_value=(
                    local_ppi_index
                ),
                dtype=torch.long,
                device=z_clean.device,
            )
        )

    return {
        "z_clean":
            torch.cat(
                clean_embeddings,
                dim=0,
            ),

        "z_masked":
            torch.cat(
                masked_embeddings,
                dim=0,
            ),

        "ppi_labels":
            torch.cat(
                ppi_labels,
                dim=0,
            ),

        "relation_clean":
            torch.cat(
                relation_clean_all,
                dim=0,
            ),

        "relation_masked":
            torch.cat(
                relation_masked_all,
                dim=0,
            ),
    }


# =============================================================================
# Fixed validation set
# =============================================================================

def build_fixed_validation_masks(
    val_bundles,
):

    masks = {}

    for index, bundle in enumerate(
        val_bundles
    ):

        masks[
            bundle.ppi_id
        ] = (
            make_direction_mask(
                bundle=(
                    bundle
                ),

                mask_ratio=(
                    MASK_RATIO
                ),

                max_pairs=(
                    MAX_PAIRS_PER_PPI
                ),

                seed=(
                    VAL_MASK_BASE_SEED
                    +
                    index
                ),
            )
        )

    return masks


# =============================================================================
# Validation
# =============================================================================

@torch.no_grad()
def evaluate(
    encoder,
    relation_encoder,
    projection_head,
    val_bundles,
    val_masks,
):

    encoder.eval()
    relation_encoder.eval()
    projection_head.eval()

    output = (
        build_contrastive_embeddings(
            encoder=(
                encoder
            ),

            relation_encoder=(
                relation_encoder
            ),

            projection_head=(
                projection_head
            ),

            bundles=(
                val_bundles
            ),

            masks=(
                val_masks
            ),
        )
    )

    losses = (
        symmetric_info_nce(
            z_clean=(
                output[
                    "z_clean"
                ]
            ),

            z_masked=(
                output[
                    "z_masked"
                ]
            ),

            temperature=(
                TEMPERATURE
            ),
        )
    )

    diagnostics = (
        contrastive_diagnostics(
            z_clean=(
                output[
                    "z_clean"
                ]
            ),

            z_masked=(
                output[
                    "z_masked"
                ]
            ),

            ppi_labels=(
                output[
                    "ppi_labels"
                ]
            ),
        )
    )

    return {
        "loss":
            float(
                losses[
                    "total"
                ].item()
            ),

        **diagnostics,
    }


# =============================================================================
# Gradient sanity
# =============================================================================

def gradients_are_finite(
    modules,
):

    for module_name, module in modules:

        for parameter_name, parameter in (
            module.named_parameters()
        ):

            if parameter.grad is None:
                continue

            if not torch.isfinite(
                parameter.grad
            ).all():

                return (
                    False,
                    f"{module_name}.{parameter_name}",
                )

    return (
        True,
        None,
    )


# =============================================================================
# Main
# =============================================================================

def main():

    set_seed(
        SEED
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else
        "cpu"
    )

    print(
        "=" * 100,
        flush=True,
    )

    print(
        "PAIR-3D Test21-0: "
        "Relation Contrastive Learning Pilot",
        flush=True,
    )

    print(
        "=" * 100,
        flush=True,
    )

    print(
        f"\nDevice : {device}",
        flush=True,
    )

    # =========================================================================
    # Dataset
    # =========================================================================

    print(
        "\nLoading dataset...",
        flush=True,
    )

    (
        train_bundles,
        val_bundles,
        skipped,
    ) = (
        select_small_dataset(
            device=device
        )
    )

    train_ids = {
        bundle.ppi_id
        for bundle
        in train_bundles
    }

    val_ids = {
        bundle.ppi_id
        for bundle
        in val_bundles
    }

    if not train_ids.isdisjoint(
        val_ids
    ):

        raise RuntimeError(
            "Train / validation overlap."
        )

    if len(
        train_bundles
    ) < PPIS_PER_STEP:

        raise RuntimeError(
            "Not enough train PPIs for "
            "multi-PPI contrastive batch."
        )

    print(
        f"Train PPIs              : "
        f"{len(train_bundles)}",
        flush=True,
    )

    print(
        f"Validation PPIs         : "
        f"{len(val_bundles)}",
        flush=True,
    )

    print(
        f"Skipped                 : "
        f"{len(skipped)}",
        flush=True,
    )

    print(
        f"PPIs / training step    : "
        f"{PPIS_PER_STEP}",
        flush=True,
    )

    print(
        f"Direction mask ratio    : "
        f"{MASK_RATIO:.2f}",
        flush=True,
    )

    print(
        f"Max pairs / PPI         : "
        f"{MAX_PAIRS_PER_PPI}",
        flush=True,
    )

    print(
        f"Contrastive temperature : "
        f"{TEMPERATURE:.2f}",
        flush=True,
    )

    print(
        f"Pilot steps             : "
        f"{NUM_STEPS}",
        flush=True,
    )

    # =========================================================================
    # Fixed validation corruption
    # =========================================================================

    val_masks = (
        build_fixed_validation_masks(
            val_bundles
        )
    )

    print(
        "\nValidation relation counts",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    for bundle in val_bundles:

        num_pairs = int(
            val_masks[
                bundle.ppi_id
            ]
            .masked_pair_ids
            .numel()
        )

        print(
            f"{bundle.ppi_id:20s} : "
            f"{num_pairs:3d}",
            flush=True,
        )

    # =========================================================================
    # Model
    # =========================================================================

    encoder = (
        SharedGeometricEncoder()
        .to(
            device
        )
    )

    relation_encoder = (
        CanonicalRelationEncoder()
        .to(
            device
        )
    )

    projection_head = (
        RelationProjectionHead()
        .to(
            device
        )
    )

    parameters = (
        list(
            encoder.parameters()
        )
        +
        list(
            relation_encoder.parameters()
        )
        +
        list(
            projection_head.parameters()
        )
    )

    optimizer = (
        torch.optim.AdamW(
            parameters,
            lr=(
                INITIAL_LR
            ),
            weight_decay=(
                WEIGHT_DECAY
            ),
        )
    )

    scheduler = (
        torch.optim
        .lr_scheduler
        .CosineAnnealingLR(
            optimizer,
            T_max=(
                NUM_STEPS
            ),
            eta_min=(
                MIN_LR
            ),
        )
    )

    # =========================================================================
    # Initial held-out diagnostics
    # =========================================================================

    print(
        "\nRunning initial validation...",
        flush=True,
    )

    initial_val = (
        evaluate(
            encoder=(
                encoder
            ),

            relation_encoder=(
                relation_encoder
            ),

            projection_head=(
                projection_head
            ),

            val_bundles=(
                val_bundles
            ),

            val_masks=(
                val_masks
            ),
        )
    )

    print(
        "Initial validation complete.",
        flush=True,
    )

    best_retrieval = (
        initial_val[
            "retrieval_accuracy"
        ]
    )

    best_gap = (
        initial_val[
            "positive_negative_gap"
        ]
    )

    best_step = 0

    best_state = {
        "encoder":
            copy.deepcopy(
                encoder.state_dict()
            ),

        "relation_encoder":
            copy.deepcopy(
                relation_encoder.state_dict()
            ),

        "projection_head":
            copy.deepcopy(
                projection_head.state_dict()
            ),
    }

    # =========================================================================
    # Header
    # =========================================================================

    print(
        "\n"
        +
        "=" * 100,
        flush=True,
    )

    print(
        "Initial held-out contrastive diagnostics",
        flush=True,
    )

    print(
        "=" * 100,
        flush=True,
    )

    print(
        f"Tokens                 : "
        f"{initial_val['num_tokens']}",
        flush=True,
    )

    print(
        f"InfoNCE loss           : "
        f"{initial_val['loss']:.6f}",
        flush=True,
    )

    print(
        f"Positive cosine        : "
        f"{initial_val['positive_cos']:.6f}",
        flush=True,
    )

    print(
        f"All negative cosine    : "
        f"{initial_val['negative_cos']:.6f}",
        flush=True,
    )

    print(
        f"Same-PPI negative cos  : "
        f"{initial_val['same_ppi_negative_cos']:.6f}",
        flush=True,
    )

    print(
        f"Cross-PPI negative cos : "
        f"{initial_val['cross_ppi_negative_cos']:.6f}",
        flush=True,
    )

    print(
        f"Positive-negative gap  : "
        f"{initial_val['positive_negative_gap']:.6f}",
        flush=True,
    )

    print(
        f"Retrieval accuracy     : "
        f"{100.0 * initial_val['retrieval_accuracy']:.2f}%",
        flush=True,
    )

    print(
        f"Chance accuracy        : "
        f"{100.0 * initial_val['chance_accuracy']:.2f}%",
        flush=True,
    )

    print(
        f"Embedding std          : "
        f"{initial_val['embedding_std']:.6f}",
        flush=True,
    )

    print(
        "\nTraining",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    # =========================================================================
    # Training state
    # =========================================================================

    rng = np.random.default_rng(
        SEED
        +
        777
    )

    train_history = []

    ppi_counts = {
        bundle.ppi_id: 0
        for bundle
        in train_bundles
    }

    numerical_stability = True

    # =========================================================================
    # Training
    # =========================================================================

    for step in range(
        1,
        NUM_STEPS
        +
        1,
    ):

        encoder.train()
        relation_encoder.train()
        projection_head.train()

        # ---------------------------------------------------------------------
        # Four DISTINCT PPIs per step.
        # ---------------------------------------------------------------------

        selected_indices = (
            rng.choice(
                len(
                    train_bundles
                ),
                size=(
                    PPIS_PER_STEP
                ),
                replace=False,
            )
        )

        step_bundles = [
            train_bundles[
                int(
                    index
                )
            ]
            for index
            in selected_indices
        ]

        step_masks = {}

        for local_index, bundle in enumerate(
            step_bundles
        ):

            ppi_counts[
                bundle.ppi_id
            ] += 1

            step_masks[
                bundle.ppi_id
            ] = (
                make_direction_mask(
                    bundle=(
                        bundle
                    ),

                    mask_ratio=(
                        MASK_RATIO
                    ),

                    max_pairs=(
                        MAX_PAIRS_PER_PPI
                    ),

                    seed=(
                        TRAIN_MASK_BASE_SEED
                        +
                        step
                        *
                        100
                        +
                        local_index
                    ),
                )
            )

        optimizer.zero_grad(
            set_to_none=True
        )

        output = (
            build_contrastive_embeddings(
                encoder=(
                    encoder
                ),

                relation_encoder=(
                    relation_encoder
                ),

                projection_head=(
                    projection_head
                ),

                bundles=(
                    step_bundles
                ),

                masks=(
                    step_masks
                ),
            )
        )

        losses = (
            symmetric_info_nce(
                z_clean=(
                    output[
                        "z_clean"
                    ]
                ),

                z_masked=(
                    output[
                        "z_masked"
                    ]
                ),

                temperature=(
                    TEMPERATURE
                ),
            )
        )

        loss = (
            losses[
                "total"
            ]
        )

        if not torch.isfinite(
            loss
        ):

            numerical_stability = False

            raise RuntimeError(
                f"Non-finite loss "
                f"at step {step}"
            )

        loss.backward()

        (
            gradient_ok,
            bad_name,
        ) = gradients_are_finite(
            [
                (
                    "encoder",
                    encoder,
                ),

                (
                    "relation_encoder",
                    relation_encoder,
                ),

                (
                    "projection_head",
                    projection_head,
                ),
            ]
        )

        if not gradient_ok:

            numerical_stability = False

            raise RuntimeError(
                "Non-finite gradient "
                f"at step {step}: "
                f"{bad_name}"
            )

        optimizer.step()
        scheduler.step()

        train_history.append(
            float(
                loss.item()
            )
        )

        # ---------------------------------------------------------------------
        # Current train diagnostics
        # ---------------------------------------------------------------------

        with torch.no_grad():

            train_diag = (
                contrastive_diagnostics(
                    z_clean=(
                        output[
                            "z_clean"
                        ]
                    ),

                    z_masked=(
                        output[
                            "z_masked"
                        ]
                    ),

                    ppi_labels=(
                        output[
                            "ppi_labels"
                        ]
                    ),
                )
            )

        if (
            step == 1
            or
            step % PRINT_EVERY == 0
        ):

            window = min(
                TRAIN_WINDOW,
                len(
                    train_history
                ),
            )

            train_ma = float(
                np.mean(
                    train_history[
                        -window:
                    ]
                )
            )

            current_lr = float(
                optimizer
                .param_groups[
                    0
                ][
                    "lr"
                ]
            )

            print(
                f"Step "
                f"{step:4d} | "
                f"loss="
                f"{float(loss.item()):.4f} | "
                f"MA{TRAIN_WINDOW}="
                f"{train_ma:.4f} | "
                f"pos="
                f"{train_diag['positive_cos']:.3f} | "
                f"neg="
                f"{train_diag['negative_cos']:.3f} | "
                f"gap="
                f"{train_diag['positive_negative_gap']:.3f} | "
                f"ret="
                f"{100.0 * train_diag['retrieval_accuracy']:5.1f}% | "
                f"std="
                f"{train_diag['embedding_std']:.3f} | "
                f"N="
                f"{train_diag['num_tokens']:3d} | "
                f"lr="
                f"{current_lr:.2e}",
                flush=True,
            )

        # ---------------------------------------------------------------------
        # Held-out validation
        # ---------------------------------------------------------------------

        if (
            step % EVAL_EVERY == 0
            or
            step == NUM_STEPS
        ):

            metrics = (
                evaluate(
                    encoder=(
                        encoder
                    ),

                    relation_encoder=(
                        relation_encoder
                    ),

                    projection_head=(
                        projection_head
                    ),

                    val_bundles=(
                        val_bundles
                    ),

                    val_masks=(
                        val_masks
                    ),
                )
            )

            # Primary pilot criterion:
            # retrieval first, then separation gap.

            better = False

            if (
                metrics[
                    "retrieval_accuracy"
                ]
                >
                best_retrieval
            ):

                better = True

            elif (
                metrics[
                    "retrieval_accuracy"
                ]
                ==
                best_retrieval
                and
                metrics[
                    "positive_negative_gap"
                ]
                >
                best_gap
            ):

                better = True

            if better:

                best_retrieval = (
                    metrics[
                        "retrieval_accuracy"
                    ]
                )

                best_gap = (
                    metrics[
                        "positive_negative_gap"
                    ]
                )

                best_step = (
                    step
                )

                best_state = {
                    "encoder":
                        copy.deepcopy(
                            encoder.state_dict()
                        ),

                    "relation_encoder":
                        copy.deepcopy(
                            relation_encoder.state_dict()
                        ),

                    "projection_head":
                        copy.deepcopy(
                            projection_head.state_dict()
                        ),
                }

            print(
                "          "
                "VAL | "
                f"loss="
                f"{metrics['loss']:.4f} | "
                f"pos="
                f"{metrics['positive_cos']:.3f} | "
                f"neg="
                f"{metrics['negative_cos']:.3f} | "
                f"sameNeg="
                f"{metrics['same_ppi_negative_cos']:.3f} | "
                f"crossNeg="
                f"{metrics['cross_ppi_negative_cos']:.3f} | "
                f"gap="
                f"{metrics['positive_negative_gap']:.3f} | "
                f"ret="
                f"{100.0 * metrics['retrieval_accuracy']:5.1f}% | "
                f"chance="
                f"{100.0 * metrics['chance_accuracy']:.1f}% | "
                f"std="
                f"{metrics['embedding_std']:.3f}",
                flush=True,
            )

    # =========================================================================
    # Final checkpoint
    # =========================================================================

    final_val = (
        evaluate(
            encoder=(
                encoder
            ),

            relation_encoder=(
                relation_encoder
            ),

            projection_head=(
                projection_head
            ),

            val_bundles=(
                val_bundles
            ),

            val_masks=(
                val_masks
            ),
        )
    )

    # =========================================================================
    # Restore best
    # =========================================================================

    encoder.load_state_dict(
        best_state[
            "encoder"
        ]
    )

    relation_encoder.load_state_dict(
        best_state[
            "relation_encoder"
        ]
    )

    projection_head.load_state_dict(
        best_state[
            "projection_head"
        ]
    )

    best_val = (
        evaluate(
            encoder=(
                encoder
            ),

            relation_encoder=(
                relation_encoder
            ),

            projection_head=(
                projection_head
            ),

            val_bundles=(
                val_bundles
            ),

            val_masks=(
                val_masks
            ),
        )
    )

    # =========================================================================
    # Pilot decision criteria
    # =========================================================================

    retrieval_gain = (
        best_val[
            "retrieval_accuracy"
        ]
        -
        initial_val[
            "retrieval_accuracy"
        ]
    )

    gap_gain = (
        best_val[
            "positive_negative_gap"
        ]
        -
        initial_val[
            "positive_negative_gap"
        ]
    )

    # Must beat chance by a useful margin.
    retrieval_signal_pass = (
        best_val[
            "retrieval_accuracy"
        ]
        >=
        max(
            0.10,
            3.0
            *
            best_val[
                "chance_accuracy"
            ],
        )
    )

    separation_pass = (
        best_val[
            "positive_negative_gap"
        ]
        >=
        0.10
    )

    same_ppi_separation_pass = (
        best_val[
            "same_ppi_gap"
        ]
        >
        0.0
    )

    cross_ppi_separation_pass = (
        best_val[
            "cross_ppi_gap"
        ]
        >
        0.0
    )

    collapse_pass = (
        best_val[
            "embedding_std"
        ]
        >=
        0.02
    )

    coverage_pass = all(
        value > 0
        for value
        in ppi_counts.values()
    )

    learning_pass = (
        retrieval_gain
        >
        0.0
        and
        gap_gain
        >
        0.0
    )

    go_decision = (
        numerical_stability
        and
        coverage_pass
        and
        retrieval_signal_pass
        and
        separation_pass
        and
        same_ppi_separation_pass
        and
        cross_ppi_separation_pass
        and
        collapse_pass
        and
        learning_pass
    )

    # =========================================================================
    # Final report
    # =========================================================================

    print(
        "\n"
        +
        "=" * 100,
        flush=True,
    )

    print(
        "Test21-0 Final Pilot Results",
        flush=True,
    )

    print(
        "=" * 100,
        flush=True,
    )

    print(
        "\nInitial validation",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    print(
        f"Positive cosine        : "
        f"{initial_val['positive_cos']:.6f}",
        flush=True,
    )

    print(
        f"Negative cosine        : "
        f"{initial_val['negative_cos']:.6f}",
        flush=True,
    )

    print(
        f"Positive-negative gap  : "
        f"{initial_val['positive_negative_gap']:.6f}",
        flush=True,
    )

    print(
        f"Retrieval accuracy     : "
        f"{100.0 * initial_val['retrieval_accuracy']:.2f}%",
        flush=True,
    )

    print(
        f"Chance accuracy        : "
        f"{100.0 * initial_val['chance_accuracy']:.2f}%",
        flush=True,
    )

    print(
        f"Embedding std          : "
        f"{initial_val['embedding_std']:.6f}",
        flush=True,
    )

    print(
        "\nBest held-out validation",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    print(
        f"Best step              : "
        f"{best_step}",
        flush=True,
    )

    print(
        f"InfoNCE loss           : "
        f"{best_val['loss']:.6f}",
        flush=True,
    )

    print(
        f"Positive cosine        : "
        f"{best_val['positive_cos']:.6f}",
        flush=True,
    )

    print(
        f"Negative cosine        : "
        f"{best_val['negative_cos']:.6f}",
        flush=True,
    )

    print(
        f"Same-PPI negative cos  : "
        f"{best_val['same_ppi_negative_cos']:.6f}",
        flush=True,
    )

    print(
        f"Cross-PPI negative cos : "
        f"{best_val['cross_ppi_negative_cos']:.6f}",
        flush=True,
    )

    print(
        f"Positive-negative gap  : "
        f"{best_val['positive_negative_gap']:.6f}",
        flush=True,
    )

    print(
        f"Same-PPI gap           : "
        f"{best_val['same_ppi_gap']:.6f}",
        flush=True,
    )

    print(
        f"Cross-PPI gap          : "
        f"{best_val['cross_ppi_gap']:.6f}",
        flush=True,
    )

    print(
        f"Retrieval accuracy     : "
        f"{100.0 * best_val['retrieval_accuracy']:.2f}%",
        flush=True,
    )

    print(
        f"Chance accuracy        : "
        f"{100.0 * best_val['chance_accuracy']:.2f}%",
        flush=True,
    )

    print(
        f"Embedding std          : "
        f"{best_val['embedding_std']:.6f}",
        flush=True,
    )

    print(
        f"Retrieval gain         : "
        f"{100.0 * retrieval_gain:+.2f} %-points",
        flush=True,
    )

    print(
        f"Gap gain               : "
        f"{gap_gain:+.6f}",
        flush=True,
    )

    print(
        "\nFinal checkpoint",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    print(
        f"Retrieval accuracy     : "
        f"{100.0 * final_val['retrieval_accuracy']:.2f}%",
        flush=True,
    )

    print(
        f"Positive-negative gap  : "
        f"{final_val['positive_negative_gap']:.6f}",
        flush=True,
    )

    print(
        f"Embedding std          : "
        f"{final_val['embedding_std']:.6f}",
        flush=True,
    )

    print(
        "\nPilot checks",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    checks = [
        (
            "21-0A Numerical stability",
            numerical_stability,
        ),

        (
            "21-0B Train PPI coverage",
            coverage_pass,
        ),

        (
            "21-0C Retrieval above chance",
            retrieval_signal_pass,
        ),

        (
            "21-0D Positive-negative gap >= 0.10",
            separation_pass,
        ),

        (
            "21-0E Same-PPI negatives separated",
            same_ppi_separation_pass,
        ),

        (
            "21-0F Cross-PPI negatives separated",
            cross_ppi_separation_pass,
        ),

        (
            "21-0G No embedding collapse",
            collapse_pass,
        ),

        (
            "21-0H Held-out contrastive learning",
            learning_pass,
        ),
    ]

    for label, passed in checks:

        print(
            f"[{label}] "
            +
            (
                "PASS"
                if passed
                else
                "FAIL"
            ),
            flush=True,
        )

    print(
        "\n"
        +
        "=" * 100,
        flush=True,
    )

    if go_decision:

        print(
            "Test21-0 GO: "
            "contrastive relation learning shows a usable held-out signal.",
            flush=True,
        )

        print(
            "Next experiment: combine Direction reconstruction "
            "with relation contrastive loss.",
            flush=True,
        )

    else:

        print(
            "Test21-0 NO-GO: "
            "do not launch a long hybrid contrastive experiment yet.",
            flush=True,
        )

    print(
        "=" * 100,
        flush=True,
    )


if __name__ == "__main__":

    main()