"""
PAIR-3D v4.1
V4.1-Test5 / Repository Test08
Shortcut Audit:
    Degree-only vs Intra-only vs Full Cross-context

Negative construction:
    deleted-endpoint recombination
    +
    near-contact distance constraint

Objective:
    Edge existence ONLY

Scientific question
-------------------------------------------------------------------------------

Does the remaining cross-chain graph provide information for missing-contact
recovery beyond:

    1. intra-chain structural information
    2. node-degree / deletion fingerprints

Negative pairs are built ONLY from residue endpoints that participated in
deleted positive edges.

Therefore both positive and negative candidate endpoints originate from the
same "deleted endpoint" population.

Primary metric:
    Held-out AUPRC
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pair3d_v4.tests import (
    test06_multi_ppi_edge_recovery as t6,
)

from pair3d_v4.tests import (
    test07_distance_hard_negative as t7,
)

from pair3d_v4.objective.cross_edge_denoising import (
    delete_physical_cross_edges,
)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

NUM_STEPS = 800

MASK_RATIO = 0.15

INITIAL_LR = 1e-3
MIN_LR = 1e-4
WEIGHT_DECAY = 0.0

PRINT_EVERY = 50
EVAL_EVERY = 100

TRAIN_MASK_BASE_SEED = 6_000_000
TRAIN_NEG_BASE_SEED = 6_100_000

VAL_MASK_BASE_SEED = 7_000_000
VAL_NEG_BASE_SEED = 7_100_000

MIN_DISTANCE = 10.0

DISTANCE_SHELLS = (
    14.0,
    16.0,
    18.0,
)

# Require at least this many positive/negative pairs.
MIN_PAIRS = 2


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# Cached structural information
# =============================================================================

@dataclass
class StructuralCache:

    distances: np.ndarray

    true_pairs: set


def build_structural_cache(
    bundles,
):

    cache = {}

    for bundle in bundles:

        distances = (
            t7.cross_chain_distance_matrix(
                bundle
            )
        )

        true_pairs = (
            t6.build_physical_cross_pair_set(
                bundle
            )
        )

        cache[
            bundle.ppi_id
        ] = StructuralCache(
            distances=distances,
            true_pairs=true_pairs,
        )

    return cache


# =============================================================================
# Recovery example
# =============================================================================

@dataclass
class ShortcutAuditExample:

    deletion: object

    positive_nodes_a: list
    positive_nodes_b: list

    negative_pairs: list

    shell_max_used: float

    original_num_positive: int
    retained_num_positive: int

    endpoint_overlap_a: float
    endpoint_overlap_b: float


# =============================================================================
# Endpoint-matched near-contact sampler
# =============================================================================

def make_shortcut_audit_example(
    *,
    bundle,
    structure,
    mask_seed,
    negative_seed,
):

    deletion = (
        delete_physical_cross_edges(
            bundle=bundle,
            mask_ratio=MASK_RATIO,
            seed=mask_seed,
        )
    )

    (
        all_positive_a,
        all_positive_b,
    ) = (
        t6.extract_positive_endpoints(
            bundle,
            deletion,
        )
    )

    original_num_positive = len(
        all_positive_a
    )

    if original_num_positive < MIN_PAIRS:

        raise RuntimeError(
            f"{bundle.ppi_id}: too few deleted positive pairs."
        )

    # =========================================================================
    # Deleted endpoint pools
    # =========================================================================

    deleted_a = sorted(
        set(
            int(x)
            for x in all_positive_a
        )
    )

    deleted_b = sorted(
        set(
            int(x)
            for x in all_positive_b
        )
    )

    distances = (
        structure.distances
    )

    true_pairs = (
        structure.true_pairs
    )

    rng = np.random.default_rng(
        negative_seed
    )

    chosen_candidates = None
    shell_max_used = None

    # =========================================================================
    # Strong negative:
    #
    #     A endpoint ∈ deleted A endpoint pool
    #     B endpoint ∈ deleted B endpoint pool
    #
    # and candidate itself must be a non-edge.
    #
    # Therefore both negative endpoints also carry the "deletion endpoint"
    # status that positives carry.
    # =========================================================================

    for shell_max in DISTANCE_SHELLS:

        candidates = []

        for node_a in deleted_a:

            local_a = (
                node_a
            )

            for node_b in deleted_b:

                local_b = (
                    node_b
                    -
                    bundle.len_a
                )

                if (
                    local_b < 0
                    or
                    local_b
                    >=
                    distances.shape[1]
                ):

                    raise AssertionError(
                        f"{bundle.ppi_id}: invalid Chain-B index."
                    )

                pair = (
                    node_a,
                    node_b,
                )

                if pair in true_pairs:
                    continue

                distance = float(
                    distances[
                        local_a,
                        local_b,
                    ]
                )

                if not (
                    MIN_DISTANCE
                    <
                    distance
                    <=
                    shell_max
                ):
                    continue

                candidates.append(
                    (
                        distance,
                        node_a,
                        node_b,
                    )
                )

        # Unique candidate pairs.
        unique = {}

        for (
            distance,
            node_a,
            node_b,
        ) in candidates:

            key = (
                node_a,
                node_b,
            )

            if (
                key not in unique
                or
                distance
                <
                unique[key][0]
            ):

                unique[key] = (
                    distance,
                    node_a,
                    node_b,
                )

        candidates = list(
            unique.values()
        )

        if len(candidates) >= MIN_PAIRS:

            chosen_candidates = (
                candidates
            )

            shell_max_used = (
                shell_max
            )

            break

    if chosen_candidates is None:

        raise RuntimeError(
            f"{bundle.ppi_id}: fewer than {MIN_PAIRS} "
            f"endpoint-matched near-contact negatives "
            f"even within {DISTANCE_SHELLS[-1]:.1f} A."
        )

    # =========================================================================
    # Balanced evaluation.
    #
    # If there are fewer valid negatives than deleted positives, keep a
    # deterministic subset of positives so that:
    #
    #     N_positive == N_negative
    #
    # We never introduce an easier fallback negative.
    # =========================================================================

    num_pairs = min(
        original_num_positive,
        len(
            chosen_candidates
        ),
    )

    if num_pairs < MIN_PAIRS:

        raise RuntimeError(
            f"{bundle.ppi_id}: insufficient balanced pairs."
        )

    positive_indices = np.arange(
        original_num_positive
    )

    rng.shuffle(
        positive_indices
    )

    positive_indices = (
        positive_indices[
            :num_pairs
        ]
    )

    # Randomize equal-distance candidate ordering deterministically,
    # then prefer smaller spatial distances.
    tie_noise = rng.random(
        len(
            chosen_candidates
        )
    )

    candidate_order = sorted(
        range(
            len(
                chosen_candidates
            )
        ),
        key=lambda idx: (
            chosen_candidates[idx][0],
            tie_noise[idx],
        ),
    )

    chosen_candidates = [
        chosen_candidates[idx]
        for idx
        in candidate_order[
            :num_pairs
        ]
    ]

    positive_nodes_a = [
        int(
            all_positive_a[idx]
        )
        for idx
        in positive_indices
    ]

    positive_nodes_b = [
        int(
            all_positive_b[idx]
        )
        for idx
        in positive_indices
    ]

    negative_pairs = [
        (
            int(node_a),
            int(node_b),
        )
        for (
            distance,
            node_a,
            node_b,
        )
        in chosen_candidates
    ]

    # =========================================================================
    # Endpoint coverage diagnostic
    # =========================================================================

    positive_a_pool = set(
        positive_nodes_a
    )

    positive_b_pool = set(
        positive_nodes_b
    )

    negative_a_pool = {
        pair[0]
        for pair
        in negative_pairs
    }

    negative_b_pool = {
        pair[1]
        for pair
        in negative_pairs
    }

    # Note:
    # negatives were generated from ALL deleted endpoints, so these metrics
    # measure overlap with the retained positive subset specifically.
    endpoint_overlap_a = (
        len(
            positive_a_pool
            &
            negative_a_pool
        )
        /
        max(
            1,
            len(
                negative_a_pool
            ),
        )
    )

    endpoint_overlap_b = (
        len(
            positive_b_pool
            &
            negative_b_pool
        )
        /
        max(
            1,
            len(
                negative_b_pool
            ),
        )
    )

    # =========================================================================
    # Assertions
    # =========================================================================

    assert (
        len(
            positive_nodes_a
        )
        ==
        len(
            negative_pairs
        )
    )

    for pair in negative_pairs:

        if pair in true_pairs:

            raise AssertionError(
                f"{bundle.ppi_id}: negative is actually a true edge."
            )

        if pair[0] not in deleted_a:

            raise AssertionError(
                "Negative Chain-A endpoint was not deleted-endpoint matched."
            )

        if pair[1] not in deleted_b:

            raise AssertionError(
                "Negative Chain-B endpoint was not deleted-endpoint matched."
            )

        local_b = (
            pair[1]
            -
            bundle.len_a
        )

        distance = float(
            distances[
                pair[0],
                local_b,
            ]
        )

        if not (
            MIN_DISTANCE
            <
            distance
            <=
            shell_max_used
        ):

            raise AssertionError(
                "Negative outside distance shell."
            )

    return ShortcutAuditExample(
        deletion=deletion,

        positive_nodes_a=(
            positive_nodes_a
        ),

        positive_nodes_b=(
            positive_nodes_b
        ),

        negative_pairs=(
            negative_pairs
        ),

        shell_max_used=(
            shell_max_used
        ),

        original_num_positive=(
            original_num_positive
        ),

        retained_num_positive=(
            num_pairs
        ),

        endpoint_overlap_a=(
            endpoint_overlap_a
        ),

        endpoint_overlap_b=(
            endpoint_overlap_b
        ),
    )


# =============================================================================
# Degree-only baseline
# =============================================================================

class DegreeOnlyModel(nn.Module):

    def __init__(
        self,
        hidden_dim=32,
    ):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                4,
                hidden_dim,
            ),

            nn.SiLU(),

            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),

            nn.SiLU(),

            nn.Linear(
                hidden_dim,
                1,
            ),
        )

    def forward(
        self,
        pair_features,
    ):

        return (
            self.network(
                pair_features
            )
            .squeeze(-1)
        )


# =============================================================================
# Degree features from CORRUPTED graph
# =============================================================================

def compute_node_degrees(
    *,
    batch,
    len_a,
):

    edge_index = (
        batch.edge_index
    )

    num_nodes = int(
        batch
        .amino_acid_index
        .shape[0]
    )

    device = (
        edge_index.device
    )

    intra_degree = torch.zeros(
        num_nodes,
        dtype=torch.float32,
        device=device,
    )

    cross_degree = torch.zeros(
        num_nodes,
        dtype=torch.float32,
        device=device,
    )

    source = (
        edge_index[
            0
        ]
    )

    destination = (
        edge_index[
            1
        ]
    )

    source_a = (
        source
        <
        len_a
    )

    destination_a = (
        destination
        <
        len_a
    )

    cross_mask = (
        source_a
        !=
        destination_a
    )

    intra_mask = (
        ~cross_mask
    )

    ones_cross = torch.ones(
        int(
            cross_mask.sum().item()
        ),
        dtype=torch.float32,
        device=device,
    )

    ones_intra = torch.ones(
        int(
            intra_mask.sum().item()
        ),
        dtype=torch.float32,
        device=device,
    )

    if ones_cross.numel() > 0:

        cross_degree.scatter_add_(
            0,
            source[
                cross_mask
            ],
            ones_cross,
        )

    if ones_intra.numel() > 0:

        intra_degree.scatter_add_(
            0,
            source[
                intra_mask
            ],
            ones_intra,
        )

    return (
        intra_degree,
        cross_degree,
    )


def degree_pair_features(
    *,
    batch,
    len_a,
    nodes_a,
    nodes_b,
):

    (
        intra_degree,
        cross_degree,
    ) = compute_node_degrees(
        batch=batch,
        len_a=len_a,
    )

    cross_a = (
        cross_degree[
            nodes_a
        ]
    )

    cross_b = (
        cross_degree[
            nodes_b
        ]
    )

    intra_a = (
        intra_degree[
            nodes_a
        ]
    )

    intra_b = (
        intra_degree[
            nodes_b
        ]
    )

    # Symmetric pair statistics.
    feature = torch.stack(
        [
            cross_a
            +
            cross_b,

            torch.abs(
                cross_a
                -
                cross_b
            ),

            intra_a
            +
            intra_b,

            torch.abs(
                intra_a
                -
                intra_b
            ),
        ],
        dim=-1,
    )

    return feature


# =============================================================================
# Candidate tensors
# =============================================================================

def candidate_tensors(
    *,
    example,
    device,
):

    positive_a = torch.tensor(
        example.positive_nodes_a,
        dtype=torch.long,
        device=device,
    )

    positive_b = torch.tensor(
        example.positive_nodes_b,
        dtype=torch.long,
        device=device,
    )

    negative_a = torch.tensor(
        [
            pair[0]
            for pair
            in example.negative_pairs
        ],
        dtype=torch.long,
        device=device,
    )

    negative_b = torch.tensor(
        [
            pair[1]
            for pair
            in example.negative_pairs
        ],
        dtype=torch.long,
        device=device,
    )

    return (
        positive_a,
        positive_b,
        negative_a,
        negative_b,
    )


# =============================================================================
# Edge-only objective: GNN models
# =============================================================================

def forward_gnn_edge_only(
    *,
    model,
    bundle,
    example,
    mode,
):

    if mode == "intra":

        node_states = (
            t6.intra_only_states(
                model,
                bundle,
            )
        )

    elif mode == "full":

        node_states = (
            t6.full_context_states(
                model,
                example,
            )
        )

    else:

        raise ValueError(
            f"Unknown mode: {mode}"
        )

    device = (
        node_states.device
    )

    (
        positive_a,
        positive_b,
        negative_a,
        negative_b,
    ) = candidate_tensors(
        example=example,
        device=device,
    )

    positive_logits = (
        model.existence_head(
            node_states[
                positive_a
            ],
            node_states[
                positive_b
            ],
        )
    )

    negative_logits = (
        model.existence_head(
            node_states[
                negative_a
            ],
            node_states[
                negative_b
            ],
        )
    )

    logits = torch.cat(
        [
            positive_logits,
            negative_logits,
        ],
        dim=0,
    )

    labels = torch.cat(
        [
            torch.ones_like(
                positive_logits
            ),

            torch.zeros_like(
                negative_logits
            ),
        ],
        dim=0,
    )

    loss = (
        F.binary_cross_entropy_with_logits(
            logits,
            labels,
        )
    )

    probabilities = torch.sigmoid(
        logits
    )

    return {
        "loss":
            loss,

        "auroc":
            t6.binary_auroc(
                labels,
                probabilities,
            ),

        "auprc":
            t6.binary_average_precision(
                labels,
                probabilities,
            ),

        "num_positive":
            int(
                positive_logits.numel()
            ),
    }


# =============================================================================
# Edge-only objective: Degree baseline
# =============================================================================

def forward_degree_edge_only(
    *,
    model,
    bundle,
    example,
):

    batch = (
        example
        .deletion
        .corrupted_batch
    )

    device = (
        batch
        .edge_index
        .device
    )

    (
        positive_a,
        positive_b,
        negative_a,
        negative_b,
    ) = candidate_tensors(
        example=example,
        device=device,
    )

    positive_feature = (
        degree_pair_features(
            batch=batch,
            len_a=bundle.len_a,
            nodes_a=positive_a,
            nodes_b=positive_b,
        )
    )

    negative_feature = (
        degree_pair_features(
            batch=batch,
            len_a=bundle.len_a,
            nodes_a=negative_a,
            nodes_b=negative_b,
        )
    )

    positive_logits = (
        model(
            positive_feature
        )
    )

    negative_logits = (
        model(
            negative_feature
        )
    )

    logits = torch.cat(
        [
            positive_logits,
            negative_logits,
        ],
        dim=0,
    )

    labels = torch.cat(
        [
            torch.ones_like(
                positive_logits
            ),

            torch.zeros_like(
                negative_logits
            ),
        ],
        dim=0,
    )

    loss = (
        F.binary_cross_entropy_with_logits(
            logits,
            labels,
        )
    )

    probabilities = torch.sigmoid(
        logits
    )

    return {
        "loss":
            loss,

        "auroc":
            t6.binary_auroc(
                labels,
                probabilities,
            ),

        "auprc":
            t6.binary_average_precision(
                labels,
                probabilities,
            ),

        "num_positive":
            int(
                positive_logits.numel()
            ),
    }


# =============================================================================
# Fixed validation examples
# =============================================================================

def build_validation_examples(
    *,
    val_bundles,
    structural_cache,
):

    result = {}

    skipped = {}

    for index, bundle in enumerate(
        val_bundles
    ):

        try:

            result[
                bundle.ppi_id
            ] = (
                make_shortcut_audit_example(
                    bundle=bundle,

                    structure=(
                        structural_cache[
                            bundle.ppi_id
                        ]
                    ),

                    mask_seed=(
                        VAL_MASK_BASE_SEED
                        +
                        index
                    ),

                    negative_seed=(
                        VAL_NEG_BASE_SEED
                        +
                        index
                    ),
                )
            )

        except RuntimeError as error:

            skipped[
                bundle.ppi_id
            ] = str(
                error
            )

    return (
        result,
        skipped,
    )


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate_gnn(
    *,
    model,
    mode,
    val_bundles,
    validation_examples,
):

    model.eval()

    per_ppi = []

    for bundle in val_bundles:

        if (
            bundle.ppi_id
            not in
            validation_examples
        ):
            continue

        result = (
            forward_gnn_edge_only(
                model=model,
                bundle=bundle,

                example=(
                    validation_examples[
                        bundle.ppi_id
                    ]
                ),

                mode=mode,
            )
        )

        per_ppi.append(
            {
                "ppi_id":
                    bundle.ppi_id,

                "loss":
                    float(
                        result[
                            "loss"
                        ].item()
                    ),

                "auroc":
                    result[
                        "auroc"
                    ],

                "auprc":
                    result[
                        "auprc"
                    ],

                "n":
                    result[
                        "num_positive"
                    ],
            }
        )

    if len(per_ppi) == 0:

        raise RuntimeError(
            "No validation PPIs available."
        )

    return {
        "loss":
            float(
                np.mean(
                    [
                        item["loss"]
                        for item
                        in per_ppi
                    ]
                )
            ),

        "auroc":
            float(
                np.mean(
                    [
                        item["auroc"]
                        for item
                        in per_ppi
                    ]
                )
            ),

        "auprc":
            float(
                np.mean(
                    [
                        item["auprc"]
                        for item
                        in per_ppi
                    ]
                )
            ),

        "per_ppi":
            per_ppi,
    }


@torch.no_grad()
def evaluate_degree(
    *,
    model,
    val_bundles,
    validation_examples,
):

    model.eval()

    per_ppi = []

    for bundle in val_bundles:

        if (
            bundle.ppi_id
            not in
            validation_examples
        ):
            continue

        result = (
            forward_degree_edge_only(
                model=model,
                bundle=bundle,

                example=(
                    validation_examples[
                        bundle.ppi_id
                    ]
                ),
            )
        )

        per_ppi.append(
            {
                "ppi_id":
                    bundle.ppi_id,

                "loss":
                    float(
                        result[
                            "loss"
                        ].item()
                    ),

                "auroc":
                    result[
                        "auroc"
                    ],

                "auprc":
                    result[
                        "auprc"
                    ],

                "n":
                    result[
                        "num_positive"
                    ],
            }
        )

    if len(per_ppi) == 0:

        raise RuntimeError(
            "No validation PPIs available."
        )

    return {
        "loss":
            float(
                np.mean(
                    [
                        item["loss"]
                        for item
                        in per_ppi
                    ]
                )
            ),

        "auroc":
            float(
                np.mean(
                    [
                        item["auroc"]
                        for item
                        in per_ppi
                    ]
                )
            ),

        "auprc":
            float(
                np.mean(
                    [
                        item["auprc"]
                        for item
                        in per_ppi
                    ]
                )
            ),

        "per_ppi":
            per_ppi,
    }


# =============================================================================
# Best-state helper
# =============================================================================

def update_best(
    *,
    metric,
    step,
    model,
    best_metric,
    best_step,
    best_state,
):

    if metric > best_metric:

        return (
            metric,
            step,
            copy.deepcopy(
                model.state_dict()
            ),
        )

    return (
        best_metric,
        best_step,
        best_state,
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
        "=" * 126
    )

    print(
        "PAIR-3D v4.1 — V4.1-Test5: "
        "Shortcut Audit "
        "(Degree vs Intra vs Full)"
    )

    print(
        "=" * 126
    )

    print(
        f"\nDevice: {device}"
    )

    (
        train_bundles,
        val_bundles,
        skipped,
    ) = t6.load_small_dataset(
        device=device
    )

    print(
        f"Train PPIs : {len(train_bundles)}"
    )

    print(
        f"Val PPIs   : {len(val_bundles)}"
    )

    # =========================================================================
    # Precompute structural data ONCE.
    # =========================================================================

    print(
        "\nBuilding structural cache..."
    )

    all_bundles = (
        train_bundles
        +
        val_bundles
    )

    structural_cache = (
        build_structural_cache(
            all_bundles
        )
    )

    print(
        f"Cached {len(structural_cache)} PPIs."
    )

    # =========================================================================
    # Fixed validation examples
    # =========================================================================

    (
        validation_examples,
        validation_skipped,
    ) = build_validation_examples(
        val_bundles=val_bundles,
        structural_cache=(
            structural_cache
        ),
    )

    print(
        "\nValidation shortcut-control examples"
    )

    print(
        "-" * 126
    )

    for bundle in val_bundles:

        ppi_id = (
            bundle.ppi_id
        )

        if (
            ppi_id
            not in
            validation_examples
        ):

            print(
                f"{ppi_id:18s} | "
                f"SKIP | "
                f"{validation_skipped[ppi_id]}"
            )

            continue

        example = (
            validation_examples[
                ppi_id
            ]
        )

        retention = (
            example.retained_num_positive
            /
            example.original_num_positive
        )

        print(
            f"{ppi_id:18s} | "
            f"original={example.original_num_positive:3d} | "
            f"matched={example.retained_num_positive:3d} | "
            f"retain={100.0 * retention:5.1f}% | "
            f"shell<={example.shell_max_used:4.1f}A | "
            f"A-overlap={100.0 * example.endpoint_overlap_a:5.1f}% | "
            f"B-overlap={100.0 * example.endpoint_overlap_b:5.1f}%"
        )

    if len(
        validation_examples
    ) < 3:

        raise RuntimeError(
            "Fewer than 3 validation PPIs have valid "
            "endpoint-matched near-contact examples."
        )

    # =========================================================================
    # Models
    # =========================================================================

    (
        intra_model,
        full_model,
    ) = t6.make_matched_models(
        device
    )

    set_seed(
        SEED
        +
        123
    )

    degree_model = (
        DegreeOnlyModel()
        .to(
            device
        )
    )

    intra_optimizer = torch.optim.AdamW(
        intra_model.parameters(),
        lr=INITIAL_LR,
        weight_decay=WEIGHT_DECAY,
    )

    full_optimizer = torch.optim.AdamW(
        full_model.parameters(),
        lr=INITIAL_LR,
        weight_decay=WEIGHT_DECAY,
    )

    degree_optimizer = torch.optim.AdamW(
        degree_model.parameters(),
        lr=INITIAL_LR,
        weight_decay=WEIGHT_DECAY,
    )

    intra_scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            intra_optimizer,
            T_max=NUM_STEPS,
            eta_min=MIN_LR,
        )
    )

    full_scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            full_optimizer,
            T_max=NUM_STEPS,
            eta_min=MIN_LR,
        )
    )

    degree_scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            degree_optimizer,
            T_max=NUM_STEPS,
            eta_min=MIN_LR,
        )
    )

    # =========================================================================
    # Initial evaluation
    # =========================================================================

    initial_degree = evaluate_degree(
        model=degree_model,
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    initial_intra = evaluate_gnn(
        model=intra_model,
        mode="intra",
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    initial_full = evaluate_gnn(
        model=full_model,
        mode="full",
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    print(
        "\nInitial held-out"
    )

    print(
        "-" * 126
    )

    print(
        f"Degree | "
        f"AUPRC={initial_degree['auprc']:.4f} | "
        f"AUROC={initial_degree['auroc']:.4f}"
    )

    print(
        f"Intra  | "
        f"AUPRC={initial_intra['auprc']:.4f} | "
        f"AUROC={initial_intra['auroc']:.4f}"
    )

    print(
        f"Full   | "
        f"AUPRC={initial_full['auprc']:.4f} | "
        f"AUROC={initial_full['auroc']:.4f}"
    )

    # =========================================================================
    # Best states
    # =========================================================================

    best_degree_metric = (
        initial_degree[
            "auprc"
        ]
    )

    best_intra_metric = (
        initial_intra[
            "auprc"
        ]
    )

    best_full_metric = (
        initial_full[
            "auprc"
        ]
    )

    best_degree_step = 0
    best_intra_step = 0
    best_full_step = 0

    best_degree_state = copy.deepcopy(
        degree_model.state_dict()
    )

    best_intra_state = copy.deepcopy(
        intra_model.state_dict()
    )

    best_full_state = copy.deepcopy(
        full_model.state_dict()
    )

    rng = np.random.default_rng(
        SEED
        +
        999
    )

    skipped_train = 0

    # =========================================================================
    # Training
    # =========================================================================

    print(
        "\nTraining"
    )

    print(
        "-" * 126
    )

    for step in range(
        1,
        NUM_STEPS + 1,
    ):

        bundle = (
            train_bundles[
                int(
                    rng.integers(
                        0,
                        len(
                            train_bundles
                        ),
                    )
                )
            ]
        )

        try:

            example = (
                make_shortcut_audit_example(
                    bundle=bundle,

                    structure=(
                        structural_cache[
                            bundle.ppi_id
                        ]
                    ),

                    mask_seed=(
                        TRAIN_MASK_BASE_SEED
                        +
                        step
                    ),

                    negative_seed=(
                        TRAIN_NEG_BASE_SEED
                        +
                        step
                    ),
                )
            )

        except RuntimeError as error:

            skipped_train += 1

            if (
                step == 1
                or
                step % PRINT_EVERY == 0
            ):

                print(
                    f"Step {step:4d} | "
                    f"SKIP {bundle.ppi_id}: "
                    f"{error}"
                )

            continue

        # =====================================================================
        # Degree-only
        # =====================================================================

        degree_model.train()

        degree_optimizer.zero_grad(
            set_to_none=True
        )

        degree_result = (
            forward_degree_edge_only(
                model=degree_model,
                bundle=bundle,
                example=example,
            )
        )

        degree_result[
            "loss"
        ].backward()

        if not t6.gradients_finite(
            degree_model
        ):

            raise RuntimeError(
                "Non-finite Degree gradient."
            )

        degree_optimizer.step()
        degree_scheduler.step()

        # =====================================================================
        # Intra-only
        # =====================================================================

        intra_model.train()

        intra_optimizer.zero_grad(
            set_to_none=True
        )

        intra_result = (
            forward_gnn_edge_only(
                model=intra_model,
                bundle=bundle,
                example=example,
                mode="intra",
            )
        )

        intra_result[
            "loss"
        ].backward()

        if not t6.gradients_finite(
            intra_model
        ):

            raise RuntimeError(
                "Non-finite Intra gradient."
            )

        intra_optimizer.step()
        intra_scheduler.step()

        # =====================================================================
        # Full cross-context
        # =====================================================================

        full_model.train()

        full_optimizer.zero_grad(
            set_to_none=True
        )

        full_result = (
            forward_gnn_edge_only(
                model=full_model,
                bundle=bundle,
                example=example,
                mode="full",
            )
        )

        full_result[
            "loss"
        ].backward()

        if not t6.gradients_finite(
            full_model
        ):

            raise RuntimeError(
                "Non-finite Full gradient."
            )

        full_optimizer.step()
        full_scheduler.step()

        # =====================================================================
        # Train logging
        # =====================================================================

        if (
            step == 1
            or
            step % PRINT_EVERY == 0
        ):

            print(
                f"Step {step:4d} | "
                f"PPI={bundle.ppi_id:18s} | "
                f"N={example.retained_num_positive:2d} | "
                f"shell<={example.shell_max_used:.0f}A | "
                f"Degree={float(degree_result['loss'].item()):.4f} | "
                f"Intra={float(intra_result['loss'].item()):.4f} | "
                f"Full={float(full_result['loss'].item()):.4f}"
            )

        # =====================================================================
        # Held-out evaluation
        # =====================================================================

        if (
            step % EVAL_EVERY == 0
            or
            step == NUM_STEPS
        ):

            degree_val = evaluate_degree(
                model=degree_model,
                val_bundles=val_bundles,
                validation_examples=(
                    validation_examples
                ),
            )

            intra_val = evaluate_gnn(
                model=intra_model,
                mode="intra",
                val_bundles=val_bundles,
                validation_examples=(
                    validation_examples
                ),
            )

            full_val = evaluate_gnn(
                model=full_model,
                mode="full",
                val_bundles=val_bundles,
                validation_examples=(
                    validation_examples
                ),
            )

            (
                best_degree_metric,
                best_degree_step,
                best_degree_state,
            ) = update_best(
                metric=(
                    degree_val[
                        "auprc"
                    ]
                ),

                step=step,
                model=degree_model,

                best_metric=(
                    best_degree_metric
                ),

                best_step=(
                    best_degree_step
                ),

                best_state=(
                    best_degree_state
                ),
            )

            (
                best_intra_metric,
                best_intra_step,
                best_intra_state,
            ) = update_best(
                metric=(
                    intra_val[
                        "auprc"
                    ]
                ),

                step=step,
                model=intra_model,

                best_metric=(
                    best_intra_metric
                ),

                best_step=(
                    best_intra_step
                ),

                best_state=(
                    best_intra_state
                ),
            )

            (
                best_full_metric,
                best_full_step,
                best_full_state,
            ) = update_best(
                metric=(
                    full_val[
                        "auprc"
                    ]
                ),

                step=step,
                model=full_model,

                best_metric=(
                    best_full_metric
                ),

                best_step=(
                    best_full_step
                ),

                best_state=(
                    best_full_state
                ),
            )

            print(
                "          VAL | "
                f"Degree "
                f"PR={degree_val['auprc']:.4f} "
                f"ROC={degree_val['auroc']:.4f} | "
                f"Intra "
                f"PR={intra_val['auprc']:.4f} "
                f"ROC={intra_val['auroc']:.4f} | "
                f"Full "
                f"PR={full_val['auprc']:.4f} "
                f"ROC={full_val['auroc']:.4f}"
            )

    # =========================================================================
    # Restore best
    # =========================================================================

    degree_model.load_state_dict(
        best_degree_state
    )

    intra_model.load_state_dict(
        best_intra_state
    )

    full_model.load_state_dict(
        best_full_state
    )

    best_degree = evaluate_degree(
        model=degree_model,
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    best_intra = evaluate_gnn(
        model=intra_model,
        mode="intra",
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    best_full = evaluate_gnn(
        model=full_model,
        mode="full",
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    # =========================================================================
    # Final summary
    # =========================================================================

    print(
        "\n"
        +
        "=" * 126
    )

    print(
        "V4.1-Test5 Final Shortcut Audit"
    )

    print(
        "=" * 126
    )

    print(
        f"Degree best | "
        f"step={best_degree_step:4d} | "
        f"AUPRC={best_degree['auprc']:.4f} | "
        f"AUROC={best_degree['auroc']:.4f}"
    )

    print(
        f"Intra best  | "
        f"step={best_intra_step:4d} | "
        f"AUPRC={best_intra['auprc']:.4f} | "
        f"AUROC={best_intra['auroc']:.4f}"
    )

    print(
        f"Full best   | "
        f"step={best_full_step:4d} | "
        f"AUPRC={best_full['auprc']:.4f} | "
        f"AUROC={best_full['auroc']:.4f}"
    )

    print(
        "\nGaps"
    )

    print(
        "-" * 126
    )

    print(
        f"Full - Degree AUPRC : "
        f"{best_full['auprc'] - best_degree['auprc']:+.4f}"
    )

    print(
        f"Full - Intra  AUPRC : "
        f"{best_full['auprc'] - best_intra['auprc']:+.4f}"
    )

    print(
        f"Full - Degree AUROC : "
        f"{best_full['auroc'] - best_degree['auroc']:+.4f}"
    )

    print(
        f"Full - Intra  AUROC : "
        f"{best_full['auroc'] - best_intra['auroc']:+.4f}"
    )

    # =========================================================================
    # Per-PPI
    # =========================================================================

    degree_by_id = {
        item["ppi_id"]:
        item
        for item
        in best_degree[
            "per_ppi"
        ]
    }

    intra_by_id = {
        item["ppi_id"]:
        item
        for item
        in best_intra[
            "per_ppi"
        ]
    }

    full_by_id = {
        item["ppi_id"]:
        item
        for item
        in best_full[
            "per_ppi"
        ]
    }

    full_vs_degree_wins = 0
    full_vs_intra_wins = 0

    print(
        "\nPer-PPI"
    )

    print(
        "-" * 126
    )

    for bundle in val_bundles:

        ppi_id = (
            bundle.ppi_id
        )

        if ppi_id not in full_by_id:
            continue

        degree_item = (
            degree_by_id[
                ppi_id
            ]
        )

        intra_item = (
            intra_by_id[
                ppi_id
            ]
        )

        full_item = (
            full_by_id[
                ppi_id
            ]
        )

        if (
            full_item["auprc"]
            >
            degree_item["auprc"]
        ):

            full_vs_degree_wins += 1

        if (
            full_item["auprc"]
            >
            intra_item["auprc"]
        ):

            full_vs_intra_wins += 1

        print(
            f"{ppi_id:18s} | "
            f"N={full_item['n']:2d} | "
            f"Degree "
            f"PR={degree_item['auprc']:.4f} "
            f"ROC={degree_item['auroc']:.4f} | "
            f"Intra "
            f"PR={intra_item['auprc']:.4f} "
            f"ROC={intra_item['auroc']:.4f} | "
            f"Full "
            f"PR={full_item['auprc']:.4f} "
            f"ROC={full_item['auroc']:.4f}"
        )

    num_eval_ppis = len(
        best_full[
            "per_ppi"
        ]
    )

    print(
        "\nWin counts"
    )

    print(
        "-" * 126
    )

    print(
        f"Full > Degree AUPRC : "
        f"{full_vs_degree_wins}/{num_eval_ppis}"
    )

    print(
        f"Full > Intra AUPRC  : "
        f"{full_vs_intra_wins}/{num_eval_ppis}"
    )

    print(
        f"Training skips       : "
        f"{skipped_train}/{NUM_STEPS}"
    )

    # =========================================================================
    # Diagnostic interpretation
    # =========================================================================

    print(
        "\nDiagnostic conditions"
    )

    print(
        "-" * 126
    )

    full_beats_degree = (
        best_full[
            "auprc"
        ]
        >
        best_degree[
            "auprc"
        ]
    )

    full_beats_intra = (
        best_full[
            "auprc"
        ]
        >
        best_intra[
            "auprc"
        ]
    )

    majority_degree = (
        full_vs_degree_wins
        >
        num_eval_ppis
        /
        2
    )

    majority_intra = (
        full_vs_intra_wins
        >
        num_eval_ppis
        /
        2
    )

    print(
        "[5A Full > Degree macro AUPRC] "
        +
        (
            "PASS"
            if full_beats_degree
            else
            "FAIL"
        )
    )

    print(
        "[5B Full > Intra macro AUPRC] "
        +
        (
            "PASS"
            if full_beats_intra
            else
            "FAIL"
        )
    )

    print(
        "[5C Full beats Degree on majority of PPIs] "
        +
        (
            "PASS"
            if majority_degree
            else
            "FAIL"
        )
    )

    print(
        "[5D Full beats Intra on majority of PPIs] "
        +
        (
            "PASS"
            if majority_intra
            else
            "FAIL"
        )
    )

    print(
        "\nInterpretation:"
    )

    print(
        "A convincing result requires Full to outperform both Degree-only "
        "and Intra-only under deleted-endpoint-matched near-contact negatives."
    )

    print(
        "If Degree-only approaches Full performance, deletion-degree artifacts "
        "remain a plausible shortcut."
    )

    print(
        "If Full remains superior, the evidence for useful remaining "
        "cross-chain context becomes substantially stronger."
    )


if __name__ == "__main__":
    main()