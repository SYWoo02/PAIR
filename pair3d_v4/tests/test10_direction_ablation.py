"""
PAIR-3D v4.1
V4.1-Test6 / Repository Test10
Objective Ablation:
    Edge-only
    Edge + 0.1 Direction
    Edge + 1.0 Direction

All models use:
    - Real Full corrupted interface graph
    - endpoint-matched near-contact negatives
    - identical target deletions
    - identical negative samples
    - matched initialization

Scientific question
-------------------------------------------------------------------------------

Does Direction reconstruction improve the primary missing-cross-edge
recovery objective?

Primary metric:
    held-out AUPRC

Secondary:
    AUROC
    Direction angular error
"""

from __future__ import annotations

import copy
import math
import random

import numpy as np
import torch
import torch.nn.functional as F

from pair3d_v4.tests import (
    test06_multi_ppi_edge_recovery as t6,
)

from pair3d_v4.tests import (
    test08_shortcut_audit as t8,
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

TRAIN_MASK_BASE_SEED = 10_000_000
TRAIN_NEG_BASE_SEED = 10_100_000

VAL_MASK_BASE_SEED = 11_000_000
VAL_NEG_BASE_SEED = 11_100_000


CONDITIONS = {
    "EdgeOnly": 0.0,
    "Dir0.1": 0.1,
    "Dir1.0": 1.0,
}


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# =============================================================================
# Direction helpers
# =============================================================================

def direction_cosine_loss(
    prediction,
    target,
):

    prediction = F.normalize(
        prediction,
        p=2,
        dim=-1,
        eps=1e-8,
    )

    target = F.normalize(
        target,
        p=2,
        dim=-1,
        eps=1e-8,
    )

    cosine = torch.sum(
        prediction
        *
        target,
        dim=-1,
    )

    return (
        1.0
        -
        cosine
    ).mean()


def direction_angle_degrees(
    prediction,
    target,
):

    prediction = F.normalize(
        prediction,
        p=2,
        dim=-1,
        eps=1e-8,
    )

    target = F.normalize(
        target,
        p=2,
        dim=-1,
        eps=1e-8,
    )

    cosine = torch.sum(
        prediction
        *
        target,
        dim=-1,
    )

    cosine = torch.clamp(
        cosine,
        -1.0,
        1.0,
    )

    return (
        torch.acos(
            cosine
        )
        *
        180.0
        /
        math.pi
    )


# =============================================================================
# Retained-positive Direction targets
# =============================================================================

def get_retained_direction_targets(
    *,
    bundle,
    example,
):
    """
    Test08 may retain a subset of the originally deleted positives.

    deletion.target_direction_ab / ba are still stored in the ORIGINAL
    deleted-positive order.

    Therefore map:

        (node_A, node_B)
            ->
        original deletion index

    and gather the Direction target corresponding exactly to the retained
    positive pairs used by this example.
    """

    (
        all_positive_a,
        all_positive_b,
    ) = t6.extract_positive_endpoints(
        bundle,
        example.deletion,
    )

    pair_to_index = {}

    for index, (
        node_a,
        node_b,
    ) in enumerate(
        zip(
            all_positive_a,
            all_positive_b,
        )
    ):

        pair = (
            int(node_a),
            int(node_b),
        )

        if pair in pair_to_index:

            raise AssertionError(
                f"{bundle.ppi_id}: duplicate deleted physical pair "
                f"{pair}."
            )

        pair_to_index[
            pair
        ] = index

    retained_indices = []

    for (
        node_a,
        node_b,
    ) in zip(
        example.positive_nodes_a,
        example.positive_nodes_b,
    ):

        pair = (
            int(node_a),
            int(node_b),
        )

        if pair not in pair_to_index:

            raise AssertionError(
                f"{bundle.ppi_id}: retained positive {pair} "
                f"not found in original deletion set."
            )

        retained_indices.append(
            pair_to_index[
                pair
            ]
        )

    device = (
        example
        .deletion
        .target_direction_ab
        .device
    )

    retained_indices = torch.tensor(
        retained_indices,
        dtype=torch.long,
        device=device,
    )

    target_ab = (
        example
        .deletion
        .target_direction_ab[
            retained_indices
        ]
    )

    target_ba = (
        example
        .deletion
        .target_direction_ba[
            retained_indices
        ]
    )

    return (
        target_ab,
        target_ba,
    )


# =============================================================================
# Full objective
# =============================================================================

def forward_objective(
    *,
    model,
    bundle,
    example,
    lambda_direction,
):

    # =========================================================================
    # Real Full context
    # =========================================================================

    node_states = (
        t6.full_context_states(
            model,
            example,
        )
    )

    device = (
        node_states.device
    )

    (
        positive_a,
        positive_b,
        negative_a,
        negative_b,
    ) = t8.candidate_tensors(
        example=example,
        device=device,
    )

    # =========================================================================
    # Edge existence
    # =========================================================================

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

    edge_loss = (
        F.binary_cross_entropy_with_logits(
            logits,
            labels,
        )
    )

    # =========================================================================
    # Direction
    # =========================================================================

    (
        target_direction_ab,
        target_direction_ba,
    ) = get_retained_direction_targets(
        bundle=bundle,
        example=example,
    )

    h_a = (
        node_states[
            positive_a
        ]
    )

    h_b = (
        node_states[
            positive_b
        ]
    )

    prediction_ab = (
        model.direction_head(
            h_a,
            h_b,
        )
    )

    prediction_ba = (
        model.direction_head(
            h_b,
            h_a,
        )
    )

    direction_loss_ab = (
        direction_cosine_loss(
            prediction_ab,
            target_direction_ab,
        )
    )

    direction_loss_ba = (
        direction_cosine_loss(
            prediction_ba,
            target_direction_ba,
        )
    )

    direction_loss = (
        0.5
        *
        (
            direction_loss_ab
            +
            direction_loss_ba
        )
    )

    total_loss = (
        edge_loss
        +
        lambda_direction
        *
        direction_loss
    )

    # =========================================================================
    # Metrics
    # =========================================================================

    probabilities = torch.sigmoid(
        logits
    )

    auroc = (
        t6.binary_auroc(
            labels,
            probabilities,
        )
    )

    auprc = (
        t6.binary_average_precision(
            labels,
            probabilities,
        )
    )

    angles = torch.cat(
        [
            direction_angle_degrees(
                prediction_ab,
                target_direction_ab,
            ),

            direction_angle_degrees(
                prediction_ba,
                target_direction_ba,
            ),
        ],
        dim=0,
    )

    mean_angle = float(
        angles
        .mean()
        .item()
    )

    return {
        "loss":
            total_loss,

        "edge_loss":
            edge_loss,

        "direction_loss":
            direction_loss,

        "auroc":
            auroc,

        "auprc":
            auprc,

        "angle":
            mean_angle,

        "num_positive":
            int(
                positive_logits.numel()
            ),
    }


# =============================================================================
# Validation examples
# =============================================================================

def build_validation_examples(
    *,
    val_bundles,
    structural_cache,
):

    examples = {}

    skipped = {}

    for index, bundle in enumerate(
        val_bundles
    ):

        try:

            examples[
                bundle.ppi_id
            ] = (
                t8.make_shortcut_audit_example(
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
        examples,
        skipped,
    )


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate(
    *,
    model,
    lambda_direction,
    val_bundles,
    validation_examples,
):

    model.eval()

    per_ppi = []

    for bundle in val_bundles:

        ppi_id = (
            bundle.ppi_id
        )

        if (
            ppi_id
            not in
            validation_examples
        ):
            continue

        example = (
            validation_examples[
                ppi_id
            ]
        )

        result = (
            forward_objective(
                model=model,
                bundle=bundle,
                example=example,

                lambda_direction=(
                    lambda_direction
                ),
            )
        )

        per_ppi.append(
            {
                "ppi_id":
                    ppi_id,

                "loss":
                    float(
                        result[
                            "loss"
                        ].item()
                    ),

                "edge_loss":
                    float(
                        result[
                            "edge_loss"
                        ].item()
                    ),

                "direction_loss":
                    float(
                        result[
                            "direction_loss"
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

                "angle":
                    result[
                        "angle"
                    ],

                "n":
                    result[
                        "num_positive"
                    ],
            }
        )

    if len(
        per_ppi
    ) == 0:

        raise RuntimeError(
            "No validation examples."
        )

    return {
        "loss":
            float(
                np.mean(
                    [
                        item[
                            "loss"
                        ]
                        for item
                        in per_ppi
                    ]
                )
            ),

        "edge_loss":
            float(
                np.mean(
                    [
                        item[
                            "edge_loss"
                        ]
                        for item
                        in per_ppi
                    ]
                )
            ),

        "direction_loss":
            float(
                np.mean(
                    [
                        item[
                            "direction_loss"
                        ]
                        for item
                        in per_ppi
                    ]
                )
            ),

        "auroc":
            float(
                np.mean(
                    [
                        item[
                            "auroc"
                        ]
                        for item
                        in per_ppi
                    ]
                )
            ),

        "auprc":
            float(
                np.mean(
                    [
                        item[
                            "auprc"
                        ]
                        for item
                        in per_ppi
                    ]
                )
            ),

        "angle":
            float(
                np.mean(
                    [
                        item[
                            "angle"
                        ]
                        for item
                        in per_ppi
                    ]
                )
            ),

        "per_ppi":
            per_ppi,
    }


# =============================================================================
# Matched models
# =============================================================================

def make_matched_models(
    device,
):

    set_seed(
        SEED
    )

    reference_model = (
        t6.make_model(
            device
        )
    )

    initial_state = copy.deepcopy(
        reference_model.state_dict()
    )

    models = {}

    for condition in CONDITIONS:

        model = (
            t6.make_model(
                device
            )
        )

        model.load_state_dict(
            copy.deepcopy(
                initial_state
            )
        )

        models[
            condition
        ] = model

    return models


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
        "=" * 132
    )

    print(
        "PAIR-3D v4.1 — V4.1-Test6: "
        "Edge-only vs Direction Auxiliary Ablation"
    )

    print(
        "=" * 132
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
    # Structural cache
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
        t8.build_structural_cache(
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
        "\nValidation examples"
    )

    print(
        "-" * 132
    )

    for bundle in val_bundles:

        ppi_id = (
            bundle.ppi_id
        )

        if ppi_id not in validation_examples:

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

        print(
            f"{ppi_id:18s} | "
            f"N={example.retained_num_positive:3d} | "
            f"shell<={example.shell_max_used:4.1f}A | "
            f"A-overlap={100.0 * example.endpoint_overlap_a:5.1f}% | "
            f"B-overlap={100.0 * example.endpoint_overlap_b:5.1f}%"
        )

    if len(
        validation_examples
    ) < 3:

        raise RuntimeError(
            "Too few valid validation PPIs."
        )

    # =========================================================================
    # Models
    # =========================================================================

    models = (
        make_matched_models(
            device
        )
    )

    optimizers = {}

    schedulers = {}

    for condition, model in models.items():

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=INITIAL_LR,
            weight_decay=WEIGHT_DECAY,
        )

        scheduler = (
            torch.optim
            .lr_scheduler
            .CosineAnnealingLR(
                optimizer,
                T_max=NUM_STEPS,
                eta_min=MIN_LR,
            )
        )

        optimizers[
            condition
        ] = optimizer

        schedulers[
            condition
        ] = scheduler

    # =========================================================================
    # Initial validation
    # =========================================================================

    print(
        "\nInitial held-out"
    )

    print(
        "-" * 132
    )

    initial_results = {}

    for condition, lambda_direction in CONDITIONS.items():

        result = evaluate(
            model=models[
                condition
            ],

            lambda_direction=(
                lambda_direction
            ),

            val_bundles=(
                val_bundles
            ),

            validation_examples=(
                validation_examples
            ),
        )

        initial_results[
            condition
        ] = result

        print(
            f"{condition:10s} | "
            f"lambda={lambda_direction:3.1f} | "
            f"PR={result['auprc']:.4f} | "
            f"ROC={result['auroc']:.4f} | "
            f"angle={result['angle']:.2f}°"
        )

    # =========================================================================
    # Best checkpoints
    # =========================================================================

    best_metric = {}

    best_step = {}

    best_state = {}

    for condition in CONDITIONS:

        best_metric[
            condition
        ] = (
            initial_results[
                condition
            ][
                "auprc"
            ]
        )

        best_step[
            condition
        ] = 0

        best_state[
            condition
        ] = copy.deepcopy(
            models[
                condition
            ].state_dict()
        )

    # =========================================================================
    # Training
    # =========================================================================

    rng = np.random.default_rng(
        SEED
        +
        606
    )

    skipped_train = 0

    print(
        "\nTraining"
    )

    print(
        "-" * 132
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
                t8.make_shortcut_audit_example(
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

        train_results = {}

        # =====================================================================
        # All conditions receive EXACTLY same bundle/example
        # =====================================================================

        for condition, lambda_direction in CONDITIONS.items():

            model = (
                models[
                    condition
                ]
            )

            optimizer = (
                optimizers[
                    condition
                ]
            )

            scheduler = (
                schedulers[
                    condition
                ]
            )

            model.train()

            optimizer.zero_grad(
                set_to_none=True
            )

            result = (
                forward_objective(
                    model=model,
                    bundle=bundle,
                    example=example,

                    lambda_direction=(
                        lambda_direction
                    ),
                )
            )

            result[
                "loss"
            ].backward()

            if not t6.gradients_finite(
                model
            ):

                raise RuntimeError(
                    f"Non-finite gradient: {condition}"
                )

            optimizer.step()
            scheduler.step()

            train_results[
                condition
            ] = result

        # =====================================================================
        # Logging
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
                f"EdgeOnly="
                f"{float(train_results['EdgeOnly']['loss'].item()):.4f} | "
                f"Dir0.1="
                f"{float(train_results['Dir0.1']['loss'].item()):.4f} | "
                f"Dir1.0="
                f"{float(train_results['Dir1.0']['loss'].item()):.4f}"
            )

        # =====================================================================
        # Validation
        # =====================================================================

        if (
            step % EVAL_EVERY == 0
            or
            step == NUM_STEPS
        ):

            validation_results = {}

            for condition, lambda_direction in CONDITIONS.items():

                result = evaluate(
                    model=models[
                        condition
                    ],

                    lambda_direction=(
                        lambda_direction
                    ),

                    val_bundles=(
                        val_bundles
                    ),

                    validation_examples=(
                        validation_examples
                    ),
                )

                validation_results[
                    condition
                ] = result

                if (
                    result[
                        "auprc"
                    ]
                    >
                    best_metric[
                        condition
                    ]
                ):

                    best_metric[
                        condition
                    ] = (
                        result[
                            "auprc"
                        ]
                    )

                    best_step[
                        condition
                    ] = (
                        step
                    )

                    best_state[
                        condition
                    ] = copy.deepcopy(
                        models[
                            condition
                        ].state_dict()
                    )

            edge = (
                validation_results[
                    "EdgeOnly"
                ]
            )

            weak = (
                validation_results[
                    "Dir0.1"
                ]
            )

            strong = (
                validation_results[
                    "Dir1.0"
                ]
            )

            print(
                "          VAL | "
                f"Edge PR={edge['auprc']:.4f} "
                f"ROC={edge['auroc']:.4f} | "
                f"0.1Dir PR={weak['auprc']:.4f} "
                f"ROC={weak['auroc']:.4f} "
                f"ang={weak['angle']:.1f}° | "
                f"1.0Dir PR={strong['auprc']:.4f} "
                f"ROC={strong['auroc']:.4f} "
                f"ang={strong['angle']:.1f}°"
            )

    # =========================================================================
    # Restore best models
    # =========================================================================

    final_results = {}

    for condition, lambda_direction in CONDITIONS.items():

        models[
            condition
        ].load_state_dict(
            best_state[
                condition
            ]
        )

        final_results[
            condition
        ] = evaluate(
            model=models[
                condition
            ],

            lambda_direction=(
                lambda_direction
            ),

            val_bundles=(
                val_bundles
            ),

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
        "=" * 132
    )

    print(
        "V4.1-Test6 Final Objective Ablation"
    )

    print(
        "=" * 132
    )

    for condition in CONDITIONS:

        result = (
            final_results[
                condition
            ]
        )

        print(
            f"{condition:10s} | "
            f"lambda={CONDITIONS[condition]:3.1f} | "
            f"best step={best_step[condition]:4d} | "
            f"AUPRC={result['auprc']:.4f} | "
            f"AUROC={result['auroc']:.4f} | "
            f"angle={result['angle']:.2f}°"
        )

    # =========================================================================
    # Objective gaps
    # =========================================================================

    edge_result = (
        final_results[
            "EdgeOnly"
        ]
    )

    weak_result = (
        final_results[
            "Dir0.1"
        ]
    )

    strong_result = (
        final_results[
            "Dir1.0"
        ]
    )

    print(
        "\nAUPRC changes relative to Edge-only"
    )

    print(
        "-" * 132
    )

    print(
        f"Dir0.1 - EdgeOnly : "
        f"{weak_result['auprc'] - edge_result['auprc']:+.4f}"
    )

    print(
        f"Dir1.0 - EdgeOnly : "
        f"{strong_result['auprc'] - edge_result['auprc']:+.4f}"
    )

    # =========================================================================
    # Per-PPI
    # =========================================================================

    per_condition = {}

    for condition in CONDITIONS:

        per_condition[
            condition
        ] = {
            item["ppi_id"]:
                item

            for item
            in final_results[
                condition
            ][
                "per_ppi"
            ]
        }

    weak_wins = 0
    strong_wins = 0

    print(
        "\nPer-PPI"
    )

    print(
        "-" * 132
    )

    for bundle in val_bundles:

        ppi_id = (
            bundle.ppi_id
        )

        if (
            ppi_id
            not in
            per_condition[
                "EdgeOnly"
            ]
        ):
            continue

        edge_item = (
            per_condition[
                "EdgeOnly"
            ][
                ppi_id
            ]
        )

        weak_item = (
            per_condition[
                "Dir0.1"
            ][
                ppi_id
            ]
        )

        strong_item = (
            per_condition[
                "Dir1.0"
            ][
                ppi_id
            ]
        )

        if (
            weak_item[
                "auprc"
            ]
            >
            edge_item[
                "auprc"
            ]
        ):
            weak_wins += 1

        if (
            strong_item[
                "auprc"
            ]
            >
            edge_item[
                "auprc"
            ]
        ):
            strong_wins += 1

        print(
            f"{ppi_id:18s} | "
            f"Edge={edge_item['auprc']:.4f} | "
            f"0.1Dir={weak_item['auprc']:.4f} "
            f"(ang={weak_item['angle']:6.1f}°) | "
            f"1.0Dir={strong_item['auprc']:.4f} "
            f"(ang={strong_item['angle']:6.1f}°)"
        )

    num_ppis = len(
        per_condition[
            "EdgeOnly"
        ]
    )

    print(
        "\nWin counts vs Edge-only"
    )

    print(
        "-" * 132
    )

    print(
        f"Dir0.1 > Edge : "
        f"{weak_wins}/{num_ppis}"
    )

    print(
        f"Dir1.0 > Edge : "
        f"{strong_wins}/{num_ppis}"
    )

    print(
        f"Training skips : "
        f"{skipped_train}/{NUM_STEPS}"
    )

    # =========================================================================
    # Decision aid
    # =========================================================================

    print(
        "\nDecision"
    )

    print(
        "-" * 132
    )

    best_condition = max(
        CONDITIONS.keys(),
        key=lambda name: (
            final_results[
                name
            ][
                "auprc"
            ]
        ),
    )

    print(
        f"Highest validation AUPRC condition: "
        f"{best_condition}"
    )

    print(
        "\nInterpretation:"
    )

    print(
        "If Direction does not consistently improve edge-recovery AUPRC, "
        "prefer the simpler Edge-only objective."
    )

    print(
        "If lambda=0.1 improves AUPRC across multiple PPIs while also "
        "reducing Direction error, retain Direction as a weak auxiliary."
    )

    print(
        "A gain only at one checkpoint or one PPI is insufficient evidence "
        "to justify the additional objective."
    )


if __name__ == "__main__":
    main()