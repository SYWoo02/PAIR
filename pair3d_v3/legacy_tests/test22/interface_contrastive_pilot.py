"""
PAIR-3D Test22-0
Interface-level Contrastive Feasibility Pilot
===============================================================================

Question
-------------------------------------------------------------------------------
Can two DISJOINT subsets of cross-chain relations from the same interface
produce a consistent interface-level representation?

This experiment intentionally avoids the Test21 shortcut:

    same physical pair <-> same physical pair

For each PPI:

    physical cross pairs
        |
        +---- S1
        |
        +---- S2

with:

    S1 ∩ S2 = empty

View 1:
    fully mask 28D geometry of pairs in S1
    encode interface
    construct relation tokens only for S1
    mean pool -> interface embedding z1

View 2:
    fully mask 28D geometry of pairs in S2
    encode interface
    construct relation tokens only for S2
    mean pool -> interface embedding z2

Positive:
    z1(PPI p) <-> z2(PPI p)

Negative:
    z1(PPI p) <-> z2(PPI q), p != q

Purpose
-------------------------------------------------------------------------------
This is NOT an aggregation comparison.

Mean pooling is deliberately used as the simplest readout.

The experiment only asks whether interface-level invariant information
exists in the current relation representation.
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

NUM_STEPS = 100

PPIS_PER_STEP = 8

MAX_PAIRS_PER_VIEW = 16

TEMPERATURE = 0.10

INITIAL_LR = 5e-4
MIN_LR = 1e-4
WEIGHT_DECAY = 0.0

PRINT_EVERY = 10
EVAL_EVERY = 20

PROJECTION_DIM = 64

TRAIN_BASE_SEED = 1010000
VAL_BASE_SEED = 1020000

# With only 5 held-out PPIs:
#
# chance retrieval = 20%
#
# If the random model is already >=80%,
# this task is likely still too easy.
INITIAL_ABORT_RETRIEVAL = 0.80


# =============================================================================
# Structures
# =============================================================================

@dataclass
class RelationSubsetView:

    corrupted_batch: object

    masked_pair_ids: torch.Tensor

    edge_ab_indices: torch.Tensor

    edge_ba_indices: torch.Tensor


# =============================================================================
# Seed
# =============================================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# =============================================================================
# Encoder
# =============================================================================

def encode(
    encoder,
    batch,
):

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
# Disjoint subset generation
# =============================================================================

def make_disjoint_views(
    bundle,
    max_pairs_per_view,
    seed,
):
    """
    Randomly construct two disjoint physical-pair subsets.

    Each subset contains at most max_pairs_per_view pairs.

    The geometry of the subset used for readout is completely masked
    in that same view.
    """

    records = extract_cross_pair_edges(
        graph=(
            bundle.views.interface
        ),

        len_a=(
            bundle.len_a
        ),
    )

    num_pairs = len(records)

    if num_pairs < 2:

        raise ValueError(
            f"{bundle.ppi_id}: fewer than 2 cross pairs."
        )

    rng = np.random.default_rng(seed)

    permutation = rng.permutation(
        num_pairs
    )

    # We want approximately equal, disjoint subsets.
    # Maximum total relations = 2 * max_pairs_per_view.
    total_use = min(
        num_pairs,
        2 * max_pairs_per_view,
    )

    permutation = permutation[
        :total_use
    ]

    midpoint = (
        total_use // 2
    )

    indices_1 = permutation[
        :midpoint
    ]

    indices_2 = permutation[
        midpoint:
    ]

    # Keep equal number of relations in both views
    # so that one view does not systematically contain more information.
    k = min(
        len(indices_1),
        len(indices_2),
        max_pairs_per_view,
    )

    if k < 1:

        raise ValueError(
            f"{bundle.ppi_id}: cannot construct disjoint views."
        )

    indices_1 = indices_1[:k]
    indices_2 = indices_2[:k]

    records_1 = [
        records[int(i)]
        for i in indices_1
    ]

    records_2 = [
        records[int(i)]
        for i in indices_2
    ]

    pair_ids_1 = {
        int(record["pair_id"])
        for record in records_1
    }

    pair_ids_2 = {
        int(record["pair_id"])
        for record in records_2
    }

    if not pair_ids_1.isdisjoint(
        pair_ids_2
    ):

        raise AssertionError(
            "View relation subsets are not disjoint."
        )

    view_1 = build_masked_subset_view(
        bundle=bundle,
        records=records_1,
    )

    view_2 = build_masked_subset_view(
        bundle=bundle,
        records=records_2,
    )

    return (
        view_1,
        view_2,
    )


def build_masked_subset_view(
    bundle,
    records,
):

    device = (
        bundle
        .batch_i
        .edge_geometry
        .device
    )

    pair_ids = torch.tensor(
        [
            int(record["pair_id"])
            for record in records
        ],
        dtype=torch.long,
        device=device,
    )

    edge_ab = torch.tensor(
        [
            int(record["edge_ab"])
            for record in records
        ],
        dtype=torch.long,
        device=device,
    )

    edge_ba = torch.tensor(
        [
            int(record["edge_ba"])
            for record in records
        ],
        dtype=torch.long,
        device=device,
    )

    corrupted_batch = copy.copy(
        bundle.batch_i
    )

    geometry = (
        bundle
        .batch_i
        .edge_geometry
        .clone()
    )

    # Full 28D masking in BOTH directions.
    geometry[
        edge_ab,
        :
    ] = 0.0

    geometry[
        edge_ba,
        :
    ] = 0.0

    corrupted_batch.edge_geometry = (
        geometry
    )

    return RelationSubsetView(
        corrupted_batch=(
            corrupted_batch
        ),

        masked_pair_ids=(
            pair_ids
        ),

        edge_ab_indices=(
            edge_ab
        ),

        edge_ba_indices=(
            edge_ba
        ),
    )


# =============================================================================
# Projection head
# =============================================================================

class InterfaceProjectionHead(
    nn.Module
):

    def __init__(
        self,
        input_dim=128,
        hidden_dim=128,
        output_dim=64,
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
        x,
    ):

        x = self.network(x)

        return F.normalize(
            x,
            p=2,
            dim=-1,
            eps=1e-8,
        )


# =============================================================================
# Relation token extraction
# =============================================================================

def relation_tokens_for_subset(
    relation_encoder,
    bundle,
    subset,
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
            subset.masked_pair_ids
        ),

        edge_ab_indices=(
            subset.edge_ab_indices
        ),

        edge_ba_indices=(
            subset.edge_ba_indices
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

    relation_output = relation_encoder(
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

    return (
        relation_output
        .relation_tokens
    )


# =============================================================================
# Interface representations
# =============================================================================

def interface_pair_embeddings(
    encoder,
    relation_encoder,
    projection_head,
    bundle,
    view_1,
    view_2,
):
    """
    Produce one embedding per view.

    Importantly:
        relation tokens pooled in view 1 and view 2 come from DISJOINT
        physical-pair sets.
    """

    # Shared partner-hidden chain states.
    output_a = encode(
        encoder,
        bundle.batch_a,
    )

    output_b = encode(
        encoder,
        bundle.batch_b,
    )

    # Independently corrupted interface views.
    output_i_1 = encode(
        encoder,
        view_1.corrupted_batch,
    )

    output_i_2 = encode(
        encoder,
        view_2.corrupted_batch,
    )

    relations_1 = relation_tokens_for_subset(
        relation_encoder=(
            relation_encoder
        ),

        bundle=(
            bundle
        ),

        subset=(
            view_1
        ),

        output_a=(
            output_a
        ),

        output_b=(
            output_b
        ),

        output_i=(
            output_i_1
        ),
    )

    relations_2 = relation_tokens_for_subset(
        relation_encoder=(
            relation_encoder
        ),

        bundle=(
            bundle
        ),

        subset=(
            view_2
        ),

        output_a=(
            output_a
        ),

        output_b=(
            output_b
        ),

        output_i=(
            output_i_2
        ),
    )

    # -------------------------------------------------------------------------
    # IMPORTANT:
    # Mean pooling is just the simplest readout.
    # This experiment is NOT comparing aggregation methods.
    # -------------------------------------------------------------------------

    interface_1 = relations_1.mean(
        dim=0
    )

    interface_2 = relations_2.mean(
        dim=0
    )

    z_1 = projection_head(
        interface_1
        .unsqueeze(0)
    ).squeeze(0)

    z_2 = projection_head(
        interface_2
        .unsqueeze(0)
    ).squeeze(0)

    return (
        z_1,
        z_2,
        int(
            relations_1.shape[0]
        ),
        int(
            relations_2.shape[0]
        ),
    )


# =============================================================================
# Multi-PPI batch
# =============================================================================

def build_interface_batch(
    encoder,
    relation_encoder,
    projection_head,
    bundles,
    views,
):

    z_1_all = []
    z_2_all = []

    pair_counts = []

    for bundle in bundles:

        view_1, view_2 = (
            views[
                bundle.ppi_id
            ]
        )

        (
            z_1,
            z_2,
            n_1,
            n_2,
        ) = interface_pair_embeddings(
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

            view_1=(
                view_1
            ),

            view_2=(
                view_2
            ),
        )

        z_1_all.append(z_1)
        z_2_all.append(z_2)

        pair_counts.append(
            (
                n_1,
                n_2,
            )
        )

    return {
        "z1":
            torch.stack(
                z_1_all,
                dim=0,
            ),

        "z2":
            torch.stack(
                z_2_all,
                dim=0,
            ),

        "pair_counts":
            pair_counts,
    }


# =============================================================================
# InfoNCE
# =============================================================================

def symmetric_info_nce(
    z1,
    z2,
):

    logits_12 = (
        z1
        @
        z2.transpose(
            0,
            1,
        )
    ) / TEMPERATURE

    logits_21 = (
        z2
        @
        z1.transpose(
            0,
            1,
        )
    ) / TEMPERATURE

    target = torch.arange(
        z1.shape[0],
        dtype=torch.long,
        device=z1.device,
    )

    loss_12 = F.cross_entropy(
        logits_12,
        target,
    )

    loss_21 = F.cross_entropy(
        logits_21,
        target,
    )

    return (
        0.5
        *
        (
            loss_12
            +
            loss_21
        )
    )


# =============================================================================
# Diagnostics
# =============================================================================

@torch.no_grad()
def diagnostics(
    z1,
    z2,
):

    similarity = (
        z1
        @
        z2.transpose(
            0,
            1,
        )
    )

    n = int(
        z1.shape[0]
    )

    identity = torch.eye(
        n,
        dtype=torch.bool,
        device=z1.device,
    )

    positive = float(
        similarity[
            identity
        ]
        .mean()
        .item()
    )

    if n > 1:

        negative = float(
            similarity[
                ~identity
            ]
            .mean()
            .item()
        )

    else:

        negative = float(
            "nan"
        )

    retrieved_12 = torch.argmax(
        similarity,
        dim=1,
    )

    retrieved_21 = torch.argmax(
        similarity,
        dim=0,
    )

    target = torch.arange(
        n,
        dtype=torch.long,
        device=z1.device,
    )

    accuracy_12 = (
        retrieved_12
        ==
        target
    ).float().mean()

    accuracy_21 = (
        retrieved_21
        ==
        target
    ).float().mean()

    retrieval = float(
        (
            0.5
            *
            (
                accuracy_12
                +
                accuracy_21
            )
        )
        .item()
    )

    joined = torch.cat(
        [
            z1,
            z2,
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
        "positive_cos":
            positive,

        "negative_cos":
            negative,

        "gap":
            positive
            -
            negative,

        "retrieval":
            retrieval,

        "chance":
            1.0
            /
            n,

        "embedding_std":
            embedding_std,
    }


# =============================================================================
# Fixed validation views
# =============================================================================

def build_validation_views(
    val_bundles,
):

    result = {}

    for index, bundle in enumerate(
        val_bundles
    ):

        result[
            bundle.ppi_id
        ] = make_disjoint_views(
            bundle=(
                bundle
            ),

            max_pairs_per_view=(
                MAX_PAIRS_PER_VIEW
            ),

            seed=(
                VAL_BASE_SEED
                +
                index
            ),
        )

    return result


# =============================================================================
# Validation
# =============================================================================

@torch.no_grad()
def evaluate(
    encoder,
    relation_encoder,
    projection_head,
    val_bundles,
    val_views,
):

    encoder.eval()
    relation_encoder.eval()
    projection_head.eval()

    output = build_interface_batch(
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

        views=(
            val_views
        ),
    )

    loss = symmetric_info_nce(
        output[
            "z1"
        ],

        output[
            "z2"
        ],
    )

    metrics = diagnostics(
        output[
            "z1"
        ],

        output[
            "z2"
        ],
    )

    return {
        "loss":
            float(
                loss.item()
            ),

        **metrics,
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
        "PAIR-3D Test22-0: "
        "Interface-level Contrastive Feasibility Pilot",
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

    (
        train_bundles,
        val_bundles,
        skipped,
    ) = select_small_dataset(
        device=device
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
        f"\nTrain PPIs       : {len(train_bundles)}",
        flush=True,
    )

    print(
        f"Validation PPIs  : {len(val_bundles)}",
        flush=True,
    )

    print(
        f"Skipped          : {len(skipped)}",
        flush=True,
    )

    print(
        f"PPIs / step      : {PPIS_PER_STEP}",
        flush=True,
    )

    print(
        f"Pilot steps      : {NUM_STEPS}",
        flush=True,
    )

    print(
        f"Pairs / view max : {MAX_PAIRS_PER_VIEW}",
        flush=True,
    )

    # =========================================================================
    # Validation views
    # =========================================================================

    val_views = build_validation_views(
        val_bundles
    )

    print(
        "\nValidation disjoint relation counts",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    for bundle in val_bundles:

        view_1, view_2 = (
            val_views[
                bundle.ppi_id
            ]
        )

        ids_1 = set(
            view_1
            .masked_pair_ids
            .detach()
            .cpu()
            .tolist()
        )

        ids_2 = set(
            view_2
            .masked_pair_ids
            .detach()
            .cpu()
            .tolist()
        )

        overlap = len(
            ids_1
            &
            ids_2
        )

        print(
            f"{bundle.ppi_id:20s} | "
            f"view1={len(ids_1):2d} | "
            f"view2={len(ids_2):2d} | "
            f"overlap={overlap}",
            flush=True,
        )

        if overlap != 0:

            raise AssertionError(
                "Validation subsets are not disjoint."
            )

    # =========================================================================
    # Model
    # =========================================================================

    encoder = (
        SharedGeometricEncoder()
        .to(device)
    )

    relation_encoder = (
        CanonicalRelationEncoder()
        .to(device)
    )

    projection_head = (
        InterfaceProjectionHead()
        .to(device)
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

    optimizer = torch.optim.AdamW(
        parameters,
        lr=(
            INITIAL_LR
        ),
        weight_decay=(
            WEIGHT_DECAY
        ),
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

    initial_val = evaluate(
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

        val_views=(
            val_views
        ),
    )

    print(
        "\nInitial held-out diagnostics",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    print(
        f"InfoNCE loss       : "
        f"{initial_val['loss']:.6f}",
        flush=True,
    )

    print(
        f"Positive cosine    : "
        f"{initial_val['positive_cos']:.6f}",
        flush=True,
    )

    print(
        f"Negative cosine    : "
        f"{initial_val['negative_cos']:.6f}",
        flush=True,
    )

    print(
        f"Gap                : "
        f"{initial_val['gap']:.6f}",
        flush=True,
    )

    print(
        f"Retrieval          : "
        f"{100.0 * initial_val['retrieval']:.2f}%",
        flush=True,
    )

    print(
        f"Chance             : "
        f"{100.0 * initial_val['chance']:.2f}%",
        flush=True,
    )

    print(
        f"Embedding std      : "
        f"{initial_val['embedding_std']:.6f}",
        flush=True,
    )

    # =========================================================================
    # Early shortcut detection
    # =========================================================================

    if (
        initial_val[
            "retrieval"
        ]
        >=
        INITIAL_ABORT_RETRIEVAL
    ):

        print(
            "\n"
            +
            "=" * 100,
            flush=True,
        )

        print(
            "Test22-0 EARLY NO-GO",
            flush=True,
        )

        print(
            "=" * 100,
            flush=True,
        )

        print(
            "Initial interface retrieval is already too high.",
            flush=True,
        )

        print(
            "Do NOT interpret interface contrastive learning "
            "as a learned invariant signal.",
            flush=True,
        )

        print(
            "A stronger control / augmentation is required.",
            flush=True,
        )

        return

    # =========================================================================
    # Training
    # =========================================================================

    rng = np.random.default_rng(
        SEED
        +
        777
    )

    best_retrieval = (
        initial_val[
            "retrieval"
        ]
    )

    best_gap = (
        initial_val[
            "gap"
        ]
    )

    best_step = 0

    ppi_counts = {
        bundle.ppi_id: 0
        for bundle
        in train_bundles
    }

    print(
        "\nTraining",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    for step in range(
        1,
        NUM_STEPS
        +
        1,
    ):

        encoder.train()
        relation_encoder.train()
        projection_head.train()

        selected_indices = rng.choice(
            len(
                train_bundles
            ),
            size=(
                PPIS_PER_STEP
            ),
            replace=False,
        )

        step_bundles = [
            train_bundles[
                int(index)
            ]
            for index
            in selected_indices
        ]

        step_views = {}

        for local_index, bundle in enumerate(
            step_bundles
        ):

            ppi_counts[
                bundle.ppi_id
            ] += 1

            step_views[
                bundle.ppi_id
            ] = make_disjoint_views(
                bundle=(
                    bundle
                ),

                max_pairs_per_view=(
                    MAX_PAIRS_PER_VIEW
                ),

                seed=(
                    TRAIN_BASE_SEED
                    +
                    100
                    *
                    step
                    +
                    local_index
                ),
            )

        optimizer.zero_grad(
            set_to_none=True
        )

        output = build_interface_batch(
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

            views=(
                step_views
            ),
        )

        loss = symmetric_info_nce(
            output[
                "z1"
            ],

            output[
                "z2"
            ],
        )

        if not torch.isfinite(
            loss
        ):

            raise RuntimeError(
                f"Non-finite loss at step {step}"
            )

        loss.backward()

        gradient_ok, bad_name = (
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

            raise RuntimeError(
                f"Non-finite gradient: "
                f"{bad_name}"
            )

        optimizer.step()
        scheduler.step()

        with torch.no_grad():

            train_metrics = diagnostics(
                output[
                    "z1"
                ],

                output[
                    "z2"
                ],
            )

        if (
            step == 1
            or
            step % PRINT_EVERY == 0
        ):

            print(
                f"Step {step:3d} | "
                f"loss={float(loss.item()):.4f} | "
                f"pos={train_metrics['positive_cos']:.3f} | "
                f"neg={train_metrics['negative_cos']:.3f} | "
                f"gap={train_metrics['gap']:.3f} | "
                f"ret={100.0 * train_metrics['retrieval']:5.1f}% | "
                f"std={train_metrics['embedding_std']:.3f}",
                flush=True,
            )

        if (
            step % EVAL_EVERY == 0
            or
            step == NUM_STEPS
        ):

            val_metrics = evaluate(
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

                val_views=(
                    val_views
                ),
            )

            if (
                val_metrics[
                    "retrieval"
                ]
                >
                best_retrieval
            ):

                best_retrieval = (
                    val_metrics[
                        "retrieval"
                    ]
                )

                best_gap = (
                    val_metrics[
                        "gap"
                    ]
                )

                best_step = step

            elif (
                val_metrics[
                    "retrieval"
                ]
                ==
                best_retrieval
                and
                val_metrics[
                    "gap"
                ]
                >
                best_gap
            ):

                best_gap = (
                    val_metrics[
                        "gap"
                    ]
                )

                best_step = step

            print(
                "          VAL | "
                f"loss={val_metrics['loss']:.4f} | "
                f"pos={val_metrics['positive_cos']:.3f} | "
                f"neg={val_metrics['negative_cos']:.3f} | "
                f"gap={val_metrics['gap']:.3f} | "
                f"ret={100.0 * val_metrics['retrieval']:5.1f}% | "
                f"chance={100.0 * val_metrics['chance']:.1f}% | "
                f"std={val_metrics['embedding_std']:.3f}",
                flush=True,
            )

    # =========================================================================
    # Final
    # =========================================================================

    final_val = evaluate(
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

        val_views=(
            val_views
        ),
    )

    retrieval_gain = (
        best_retrieval
        -
        initial_val[
            "retrieval"
        ]
    )

    gap_gain = (
        best_gap
        -
        initial_val[
            "gap"
        ]
    )

    coverage = all(
        count > 0
        for count
        in ppi_counts.values()
    )

    no_collapse = (
        final_val[
            "embedding_std"
        ]
        >=
        0.02
    )

    useful_learning = (
        retrieval_gain
        >=
        0.20
        or
        gap_gain
        >=
        0.15
    )

    print(
        "\n"
        +
        "=" * 100,
        flush=True,
    )

    print(
        "Test22-0 Final",
        flush=True,
    )

    print(
        "=" * 100,
        flush=True,
    )

    print(
        f"Initial retrieval : "
        f"{100.0 * initial_val['retrieval']:.2f}%",
        flush=True,
    )

    print(
        f"Best retrieval    : "
        f"{100.0 * best_retrieval:.2f}% "
        f"(step {best_step})",
        flush=True,
    )

    print(
        f"Retrieval gain    : "
        f"{100.0 * retrieval_gain:+.2f} %-points",
        flush=True,
    )

    print(
        f"Initial gap       : "
        f"{initial_val['gap']:.6f}",
        flush=True,
    )

    print(
        f"Best gap          : "
        f"{best_gap:.6f}",
        flush=True,
    )

    print(
        f"Gap gain          : "
        f"{gap_gain:+.6f}",
        flush=True,
    )

    print(
        f"Final std         : "
        f"{final_val['embedding_std']:.6f}",
        flush=True,
    )

    print(
        "\nChecks",
        flush=True,
    )

    print(
        f"[22-0A Disjoint-view training] "
        f"{'PASS' if coverage else 'FAIL'}",
        flush=True,
    )

    print(
        f"[22-0B No representation collapse] "
        f"{'PASS' if no_collapse else 'FAIL'}",
        flush=True,
    )

    print(
        f"[22-0C Non-trivial held-out learning] "
        f"{'PASS' if useful_learning else 'FAIL'}",
        flush=True,
    )

    print(
        "\nInterpretation:",
        flush=True,
    )

    if useful_learning:

        print(
            "GO: disjoint relation subsets contain learnable "
            "interface-level invariant signal.",
            flush=True,
        )

    else:

        print(
            "NO-GO: current relation representation / augmentation "
            "does not yet provide convincing interface-level learning.",
            flush=True,
        )


if __name__ == "__main__":
    main()