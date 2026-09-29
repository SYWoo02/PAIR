"""
PAIR-3D Test21-1
Full-Geometry-Masked Relation Contrastive Pilot
===============================================================================

Question
-------------------------------------------------------------------------------

Can PAIR-3D recover / preserve the identity of a physical cross-chain
relation when the target pair's direct 28D edge geometry is completely hidden?

Teacher:

    clean Interface graph

Student:

    same Interface graph
    BUT for selected physical cross-chain pair:

        edge A -> B : geometry[0:28] = 0
        edge B -> A : geometry[0:28] = 0

Important
-------------------------------------------------------------------------------

The edge itself is NOT removed in Test21-1.

Therefore the student still knows that a cross-chain edge exists.

This means Test21-1 tests:

    "Can surrounding interface context + edge existence + node context
     preserve pair relation identity without direct pair geometry?"

If initial retrieval is already >= 95%, the task is considered too easy
and training is automatically skipped.

Next step in that case:

    Test21-2 = remove the target cross-edge itself.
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

TRAIN_MASK_BASE_SEED = 930000
VAL_MASK_BASE_SEED = 940000

PROJECTION_DIM = 64

# -------------------------------------------------------------------------
# Go / no-go safeguard
#
# If clean-vs-full-mask retrieval is already nearly perfect BEFORE training,
# the contrastive task is still too easy.
# -------------------------------------------------------------------------

INITIAL_RETRIEVAL_ABORT_THRESHOLD = 0.95


# =============================================================================
# Data structure
# =============================================================================

@dataclass
class FullGeometryMask:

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

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# =============================================================================
# Encoder
# =============================================================================

def encode(
    encoder,
    batch,
):
    """
    Backbone-only path.

    Test18 side-chain features are intentionally not passed.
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
# Full target-pair geometry masking
# =============================================================================

def make_full_geometry_mask(
    bundle,
    mask_ratio: float,
    max_pairs: int,
    seed: int,
):
    """
    Select physical cross-chain pairs and mask ALL 28 geometry dimensions.

    For every selected pair:

        A -> B : geometry[:] = 0
        B -> A : geometry[:] = 0

    Edge topology remains present.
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
            int(index)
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

    # -------------------------------------------------------------------------
    # FULL 28D corruption
    # -------------------------------------------------------------------------

    corrupted_geometry[
        edge_ab_indices,
        :
    ] = 0.0

    corrupted_geometry[
        edge_ba_indices,
        :
    ] = 0.0

    corrupted_batch.edge_geometry = (
        corrupted_geometry
    )

    return FullGeometryMask(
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

    # =========================================================================
    # Partner-hidden chain views
    # =========================================================================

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

    # =========================================================================
    # Teacher: clean Interface
    # =========================================================================

    output_i_clean = (
        encode(
            encoder,
            bundle.batch_i,
        )
    )

    # =========================================================================
    # Student: full-28D-masked Interface
    # =========================================================================

    output_i_masked = (
        encode(
            encoder,
            selected.corrupted_batch,
        )
    )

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
# Symmetric InfoNCE
# =============================================================================

def symmetric_info_nce(
    z_clean,
    z_masked,
    temperature: float,
):

    if (
        z_clean.shape
        !=
        z_masked.shape
    ):

        raise ValueError(
            "Clean/masked shape mismatch."
        )

    num_tokens = int(
        z_clean.shape[
            0
        ]
    )

    if num_tokens < 2:

        raise ValueError(
            "InfoNCE requires >= 2 tokens."
        )

    logits_clean_masked = (
        z_clean
        @
        z_masked.transpose(
            0,
            1,
        )
    ) / temperature

    logits_masked_clean = (
        z_masked
        @
        z_clean.transpose(
            0,
            1,
        )
    ) / temperature

    target = torch.arange(
        num_tokens,
        dtype=torch.long,
        device=z_clean.device,
    )

    loss_cm = F.cross_entropy(
        logits_clean_masked,
        target,
    )

    loss_mc = F.cross_entropy(
        logits_masked_clean,
        target,
    )

    return {
        "total":
            0.5
            *
            (
                loss_cm
                +
                loss_mc
            ),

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

    similarity = (
        z_masked
        @
        z_clean.transpose(
            0,
            1,
        )
    )

    num_tokens = int(
        similarity.shape[
            0
        ]
    )

    identity = torch.eye(
        num_tokens,
        dtype=torch.bool,
        device=similarity.device,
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

    positive_cos = float(
        similarity[
            positive_mask
        ]
        .mean()
        .item()
    )

    negative_cos = float(
        similarity[
            all_negative_mask
        ]
        .mean()
        .item()
    )

    if torch.any(
        same_ppi_negative_mask
    ):

        same_ppi_negative_cos = float(
            similarity[
                same_ppi_negative_mask
            ]
            .mean()
            .item()
        )

    else:

        same_ppi_negative_cos = float(
            "nan"
        )

    if torch.any(
        cross_ppi_negative_mask
    ):

        cross_ppi_negative_cos = float(
            similarity[
                cross_ppi_negative_mask
            ]
            .mean()
            .item()
        )

    else:

        cross_ppi_negative_cos = float(
            "nan"
        )

    retrieved = torch.argmax(
        similarity,
        dim=1,
    )

    target = torch.arange(
        num_tokens,
        dtype=torch.long,
        device=similarity.device,
    )

    retrieval_accuracy = float(
        (
            retrieved
            ==
            target
        )
        .float()
        .mean()
        .item()
    )

    joined = torch.cat(
        [
            z_clean,
            z_masked,
        ],
        dim=0,
    )

    embedding_std = float(
        joined
        .std(
            dim=0,
            unbiased=False,
        )
        .mean()
        .item()
    )

    return {
        "num_tokens":
            num_tokens,

        "positive_cos":
            positive_cos,

        "negative_cos":
            negative_cos,

        "same_ppi_negative_cos":
            same_ppi_negative_cos,

        "cross_ppi_negative_cos":
            cross_ppi_negative_cos,

        "positive_negative_gap":
            positive_cos
            -
            negative_cos,

        "same_ppi_gap":
            positive_cos
            -
            same_ppi_negative_cos,

        "cross_ppi_gap":
            positive_cos
            -
            cross_ppi_negative_cos,

        "retrieval_accuracy":
            retrieval_accuracy,

        "chance_accuracy":
            1.0
            /
            num_tokens,

        "embedding_std":
            embedding_std,
    }


# =============================================================================
# Multi-PPI embeddings
# =============================================================================

def build_contrastive_embeddings(
    encoder,
    relation_encoder,
    projection_head,
    bundles,
    masks,
):

    clean_embeddings = []

    masked_embeddings = []

    ppi_labels = []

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
    }


# =============================================================================
# Validation masks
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
            make_full_geometry_mask(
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
# Evaluation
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
# Gradients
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
# Diagnostic printing
# =============================================================================

def print_diagnostics(
    title,
    metrics,
):

    print(
        "\n"
        +
        title,
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    print(
        f"Tokens                 : "
        f"{metrics['num_tokens']}",
        flush=True,
    )

    print(
        f"InfoNCE loss           : "
        f"{metrics['loss']:.6f}",
        flush=True,
    )

    print(
        f"Positive cosine        : "
        f"{metrics['positive_cos']:.6f}",
        flush=True,
    )

    print(
        f"All negative cosine    : "
        f"{metrics['negative_cos']:.6f}",
        flush=True,
    )

    print(
        f"Same-PPI negative cos  : "
        f"{metrics['same_ppi_negative_cos']:.6f}",
        flush=True,
    )

    print(
        f"Cross-PPI negative cos : "
        f"{metrics['cross_ppi_negative_cos']:.6f}",
        flush=True,
    )

    print(
        f"Positive-negative gap  : "
        f"{metrics['positive_negative_gap']:.6f}",
        flush=True,
    )

    print(
        f"Same-PPI gap           : "
        f"{metrics['same_ppi_gap']:.6f}",
        flush=True,
    )

    print(
        f"Cross-PPI gap          : "
        f"{metrics['cross_ppi_gap']:.6f}",
        flush=True,
    )

    print(
        f"Retrieval accuracy     : "
        f"{100.0 * metrics['retrieval_accuracy']:.2f}%",
        flush=True,
    )

    print(
        f"Chance accuracy        : "
        f"{100.0 * metrics['chance_accuracy']:.2f}%",
        flush=True,
    )

    print(
        f"Embedding std          : "
        f"{metrics['embedding_std']:.6f}",
        flush=True,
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
        "PAIR-3D Test21-1: "
        "Full-Geometry-Masked Relation Contrastive Pilot",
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
        f"Physical-pair mask ratio: "
        f"{MASK_RATIO:.2f}",
        flush=True,
    )

    print(
        f"Masked geometry dims    : "
        f"28 / 28",
        flush=True,
    )

    print(
        f"Max pairs / PPI         : "
        f"{MAX_PAIRS_PER_PPI}",
        flush=True,
    )

    print(
        f"Pilot steps             : "
        f"{NUM_STEPS}",
        flush=True,
    )

    # =========================================================================
    # Fixed validation masks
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

        print(
            f"{bundle.ppi_id:20s} : "
            f"{int(val_masks[bundle.ppi_id].masked_pair_ids.numel()):3d}",
            flush=True,
        )

    # =========================================================================
    # Models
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
    # Initial validation
    # =========================================================================

    print(
        "\nRunning initial full-mask validation...",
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

    print_diagnostics(
        "Initial held-out diagnostics",
        initial_val,
    )

    # =========================================================================
    # IMPORTANT EARLY-EXIT TEST
    # =========================================================================

    if (
        initial_val[
            "retrieval_accuracy"
        ]
        >=
        INITIAL_RETRIEVAL_ABORT_THRESHOLD
    ):

        print(
            "\n"
            +
            "=" * 100,
            flush=True,
        )

        print(
            "Test21-1 EARLY NO-GO",
            flush=True,
        )

        print(
            "=" * 100,
            flush=True,
        )

        print(
            "\nInitial retrieval is already "
            f"{100.0 * initial_val['retrieval_accuracy']:.2f}%.",
            flush=True,
        )

        print(
            "Even after masking the complete 28D target-pair geometry, "
            "the untrained model can already identify clean/masked pairs.",
            flush=True,
        )

        print(
            "\nDo NOT run 500-step training.",
            flush=True,
        )

        print(
            "Next diagnostic: Test21-2 target cross-edge removal.",
            flush=True,
        )

        return

    # =========================================================================
    # Initial best
    # =========================================================================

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

    print(
        "\nTraining",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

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
        # Distinct PPIs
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
                int(index)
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
                make_full_geometry_mask(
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
        ) = (
            gradients_are_finite(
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

        # =====================================================================
        # Logging
        # =====================================================================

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

        # =====================================================================
        # Validation
        # =====================================================================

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
    # Final validation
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
    # Decision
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

    coverage_pass = all(
        count > 0
        for count
        in ppi_counts.values()
    )

    no_collapse = (
        best_val[
            "embedding_std"
        ]
        >=
        0.02
    )

    retrieval_learning = (
        retrieval_gain
        >=
        0.10
    )

    gap_learning = (
        gap_gain
        >=
        0.10
    )

    heldout_signal = (
        best_val[
            "retrieval_accuracy"
        ]
        >=
        max(
            0.20,
            5.0
            *
            best_val[
                "chance_accuracy"
            ],
        )
    )

    same_ppi_signal = (
        best_val[
            "same_ppi_gap"
        ]
        >
        0.10
    )

    go_decision = (
        numerical_stability
        and
        coverage_pass
        and
        no_collapse
        and
        heldout_signal
        and
        same_ppi_signal
        and
        (
            retrieval_learning
            or
            gap_learning
        )
    )

    # =========================================================================
    # Report
    # =========================================================================

    print(
        "\n"
        +
        "=" * 100,
        flush=True,
    )

    print(
        "Test21-1 Final Pilot Results",
        flush=True,
    )

    print(
        "=" * 100,
        flush=True,
    )

    print_diagnostics(
        "Initial held-out",
        initial_val,
    )

    print_diagnostics(
        "Best held-out",
        best_val,
    )

    print_diagnostics(
        "Final checkpoint",
        final_val,
    )

    print(
        "\nLearning changes",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    print(
        f"Best step          : "
        f"{best_step}",
        flush=True,
    )

    print(
        f"Retrieval gain     : "
        f"{100.0 * retrieval_gain:+.2f} %-points",
        flush=True,
    )

    print(
        f"Gap gain           : "
        f"{gap_gain:+.6f}",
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
            "21-1A Numerical stability",
            numerical_stability,
        ),

        (
            "21-1B Train PPI coverage",
            coverage_pass,
        ),

        (
            "21-1C No embedding collapse",
            no_collapse,
        ),

        (
            "21-1D Held-out retrieval signal",
            heldout_signal,
        ),

        (
            "21-1E Same-PPI relation separation",
            same_ppi_signal,
        ),

        (
            "21-1F Retrieval improves >=10 %-points",
            retrieval_learning,
        ),

        (
            "21-1G Gap improves >=0.10",
            gap_learning,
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
            "Test21-1 GO",
            flush=True,
        )

        print(
            "Full target-pair geometry masking creates a non-trivial "
            "held-out contrastive learning signal.",
            flush=True,
        )

        print(
            "Next candidate: hybrid Direction reconstruction "
            "+ relation contrastive objective.",
            flush=True,
        )

    else:

        print(
            "Test21-1 NO-GO",
            flush=True,
        )

        print(
            "Do not start the long hybrid objective yet.",
            flush=True,
        )

        print(
            "Next diagnostic candidate: Test21-2 target cross-edge removal.",
            flush=True,
        )

    print(
        "=" * 100,
        flush=True,
    )


if __name__ == "__main__":

    main()