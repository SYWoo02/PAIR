"""
PAIR-3D v4.1
V4.1-Test5B / Repository Test09
Cross-relation Shuffle Control
===============================================================================

Conditions
-------------------------------------------------------------------------------

INTRA
    No cross-chain message passing.

SHUFFLED
    Same corrupted Full graph:
        - same edge_index
        - same degree
        - same number of cross edges
    but the geometric relations attached to remaining physical cross pairs
    are shuffled between pairs.

REAL FULL
    Correct remaining cross-chain relations.

All three use:

    - endpoint-matched near-contact negatives
    - identical deleted target edges
    - edge-existence objective only

Primary question:

    Real Full > Shuffled Full ?

If yes, correct cross-chain geometric relations provide predictive signal
beyond generic cross-chain connectivity / degree.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import torch

from pair3d_v4.tests import (
    test06_multi_ppi_edge_recovery as t6,
)

from pair3d_v4.tests import (
    test08_shortcut_audit as t8,
)

from pair3d_v4.objective.cross_relation_shuffle import (
    shuffle_cross_relation_geometry,
)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

NUM_STEPS = 800

INITIAL_LR = 1e-3
MIN_LR = 1e-4
WEIGHT_DECAY = 0.0

PRINT_EVERY = 50
EVAL_EVERY = 100

TRAIN_MASK_BASE_SEED = 8_000_000
TRAIN_NEG_BASE_SEED = 8_100_000
TRAIN_SHUFFLE_BASE_SEED = 8_200_000

VAL_MASK_BASE_SEED = 9_000_000
VAL_NEG_BASE_SEED = 9_100_000
VAL_SHUFFLE_BASE_SEED = 9_200_000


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
# Shuffled node-state encoder
# =============================================================================

def shuffled_context_states(
    *,
    model,
    bundle,
    example,
    shuffle_seed,
):

    (
        shuffled_batch,
        physical_pairs,
        permutation,
    ) = (
        shuffle_cross_relation_geometry(
            corrupted_batch=(
                example
                .deletion
                .corrupted_batch
            ),

            len_a=(
                bundle.len_a
            ),

            seed=(
                shuffle_seed
            ),
        )
    )

    output = (
        t6.encode(
            model.geometric_encoder,
            shuffled_batch,
        )
    )

    return (
        output.node_states,
        shuffled_batch,
        physical_pairs,
        permutation,
    )


# =============================================================================
# Edge-only forward for shuffled condition
# =============================================================================

def forward_shuffled_edge_only(
    *,
    model,
    bundle,
    example,
    shuffle_seed,
):

    (
        node_states,
        shuffled_batch,
        physical_pairs,
        permutation,
    ) = shuffled_context_states(
        model=model,
        bundle=bundle,
        example=example,
        shuffle_seed=shuffle_seed,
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
        torch.nn.functional
        .binary_cross_entropy_with_logits(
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

        "physical_pairs":
            len(
                physical_pairs
            ),

        "permutation":
            permutation,
    }


# =============================================================================
# Fixed validation examples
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
# Evaluation: real/intra
# =============================================================================

@torch.no_grad()
def evaluate_normal(
    *,
    model,
    mode,
    val_bundles,
    validation_examples,
):

    return t8.evaluate_gnn(
        model=model,
        mode=mode,
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )


# =============================================================================
# Evaluation: shuffled
# =============================================================================

@torch.no_grad()
def evaluate_shuffled(
    *,
    model,
    val_bundles,
    validation_examples,
):

    model.eval()

    per_ppi = []

    pooled_labels = []
    pooled_scores = []

    for index, bundle in enumerate(
        val_bundles
    ):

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
            forward_shuffled_edge_only(
                model=model,
                bundle=bundle,
                example=example,

                shuffle_seed=(
                    VAL_SHUFFLE_BASE_SEED
                    +
                    index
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

    if len(
        per_ppi
    ) == 0:

        raise RuntimeError(
            "No shuffled validation PPIs."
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
# Model creation
# =============================================================================

def make_three_matched_models(
    device,
):

    set_seed(
        SEED
    )

    intra_model = (
        t6.make_model(
            device
        )
    )

    shuffled_model = (
        t6.make_model(
            device
        )
    )

    real_model = (
        t6.make_model(
            device
        )
    )

    initial_state = copy.deepcopy(
        intra_model.state_dict()
    )

    shuffled_model.load_state_dict(
        copy.deepcopy(
            initial_state
        )
    )

    real_model.load_state_dict(
        copy.deepcopy(
            initial_state
        )
    )

    return (
        intra_model,
        shuffled_model,
        real_model,
    )


# =============================================================================
# Best helper
# =============================================================================

def update_best(
    *,
    model,
    metric,
    step,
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
        "=" * 128
    )

    print(
        "PAIR-3D v4.1 — V4.1-Test5B: "
        "Cross-relation Shuffle Control"
    )

    print(
        "=" * 128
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
    # Validation examples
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
        "-" * 128
    )

    for bundle in val_bundles:

        ppi_id = (
            bundle.ppi_id
        )

        if ppi_id not in validation_examples:

            print(
                f"{ppi_id:18s} | SKIP"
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
            "Too few validation PPIs."
        )

    # =========================================================================
    # Matched initialization
    # =========================================================================

    (
        intra_model,
        shuffled_model,
        real_model,
    ) = make_three_matched_models(
        device
    )

    intra_optimizer = torch.optim.AdamW(
        intra_model.parameters(),
        lr=INITIAL_LR,
        weight_decay=WEIGHT_DECAY,
    )

    shuffled_optimizer = torch.optim.AdamW(
        shuffled_model.parameters(),
        lr=INITIAL_LR,
        weight_decay=WEIGHT_DECAY,
    )

    real_optimizer = torch.optim.AdamW(
        real_model.parameters(),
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

    shuffled_scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            shuffled_optimizer,
            T_max=NUM_STEPS,
            eta_min=MIN_LR,
        )
    )

    real_scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            real_optimizer,
            T_max=NUM_STEPS,
            eta_min=MIN_LR,
        )
    )

    # =========================================================================
    # Initial evaluation
    # =========================================================================

    initial_intra = evaluate_normal(
        model=intra_model,
        mode="intra",
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    initial_shuffled = evaluate_shuffled(
        model=shuffled_model,
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    initial_real = evaluate_normal(
        model=real_model,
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
        "-" * 128
    )

    print(
        f"Intra    | "
        f"PR={initial_intra['auprc']:.4f} | "
        f"ROC={initial_intra['auroc']:.4f}"
    )

    print(
        f"Shuffled | "
        f"PR={initial_shuffled['auprc']:.4f} | "
        f"ROC={initial_shuffled['auroc']:.4f}"
    )

    print(
        f"Real     | "
        f"PR={initial_real['auprc']:.4f} | "
        f"ROC={initial_real['auroc']:.4f}"
    )

    # =========================================================================
    # Best checkpoints
    # =========================================================================

    best_intra_metric = (
        initial_intra[
            "auprc"
        ]
    )

    best_shuffled_metric = (
        initial_shuffled[
            "auprc"
        ]
    )

    best_real_metric = (
        initial_real[
            "auprc"
        ]
    )

    best_intra_step = 0
    best_shuffled_step = 0
    best_real_step = 0

    best_intra_state = copy.deepcopy(
        intra_model.state_dict()
    )

    best_shuffled_state = copy.deepcopy(
        shuffled_model.state_dict()
    )

    best_real_state = copy.deepcopy(
        real_model.state_dict()
    )

    rng = np.random.default_rng(
        SEED
        +
        2026
    )

    skipped_train = 0

    # =========================================================================
    # Training
    # =========================================================================

    print(
        "\nTraining"
    )

    print(
        "-" * 128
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
                    f"SKIP {bundle.ppi_id}: {error}"
                )

            continue

        # =====================================================================
        # INTRA
        # =====================================================================

        intra_model.train()

        intra_optimizer.zero_grad(
            set_to_none=True
        )

        intra_result = (
            t8.forward_gnn_edge_only(
                model=intra_model,
                bundle=bundle,
                example=example,
                mode="intra",
            )
        )

        intra_result[
            "loss"
        ].backward()

        intra_optimizer.step()
        intra_scheduler.step()

        # =====================================================================
        # SHUFFLED
        # =====================================================================

        shuffled_model.train()

        shuffled_optimizer.zero_grad(
            set_to_none=True
        )

        shuffled_result = (
            forward_shuffled_edge_only(
                model=shuffled_model,
                bundle=bundle,
                example=example,

                shuffle_seed=(
                    TRAIN_SHUFFLE_BASE_SEED
                    +
                    step
                ),
            )
        )

        shuffled_result[
            "loss"
        ].backward()

        shuffled_optimizer.step()
        shuffled_scheduler.step()

        # =====================================================================
        # REAL
        # =====================================================================

        real_model.train()

        real_optimizer.zero_grad(
            set_to_none=True
        )

        real_result = (
            t8.forward_gnn_edge_only(
                model=real_model,
                bundle=bundle,
                example=example,
                mode="full",
            )
        )

        real_result[
            "loss"
        ].backward()

        real_optimizer.step()
        real_scheduler.step()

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
                f"Intra={float(intra_result['loss'].item()):.4f} | "
                f"Shuffle={float(shuffled_result['loss'].item()):.4f} | "
                f"Real={float(real_result['loss'].item()):.4f}"
            )

        # =====================================================================
        # Validation
        # =====================================================================

        if (
            step % EVAL_EVERY == 0
            or
            step == NUM_STEPS
        ):

            intra_val = evaluate_normal(
                model=intra_model,
                mode="intra",
                val_bundles=val_bundles,
                validation_examples=(
                    validation_examples
                ),
            )

            shuffled_val = evaluate_shuffled(
                model=shuffled_model,
                val_bundles=val_bundles,
                validation_examples=(
                    validation_examples
                ),
            )

            real_val = evaluate_normal(
                model=real_model,
                mode="full",
                val_bundles=val_bundles,
                validation_examples=(
                    validation_examples
                ),
            )

            (
                best_intra_metric,
                best_intra_step,
                best_intra_state,
            ) = update_best(
                model=intra_model,
                metric=intra_val["auprc"],
                step=step,
                best_metric=best_intra_metric,
                best_step=best_intra_step,
                best_state=best_intra_state,
            )

            (
                best_shuffled_metric,
                best_shuffled_step,
                best_shuffled_state,
            ) = update_best(
                model=shuffled_model,
                metric=shuffled_val["auprc"],
                step=step,
                best_metric=best_shuffled_metric,
                best_step=best_shuffled_step,
                best_state=best_shuffled_state,
            )

            (
                best_real_metric,
                best_real_step,
                best_real_state,
            ) = update_best(
                model=real_model,
                metric=real_val["auprc"],
                step=step,
                best_metric=best_real_metric,
                best_step=best_real_step,
                best_state=best_real_state,
            )

            print(
                "          VAL | "
                f"Intra PR={intra_val['auprc']:.4f} "
                f"ROC={intra_val['auroc']:.4f} | "
                f"Shuffle PR={shuffled_val['auprc']:.4f} "
                f"ROC={shuffled_val['auroc']:.4f} | "
                f"Real PR={real_val['auprc']:.4f} "
                f"ROC={real_val['auroc']:.4f}"
            )

    # =========================================================================
    # Restore best
    # =========================================================================

    intra_model.load_state_dict(
        best_intra_state
    )

    shuffled_model.load_state_dict(
        best_shuffled_state
    )

    real_model.load_state_dict(
        best_real_state
    )

    best_intra = evaluate_normal(
        model=intra_model,
        mode="intra",
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    best_shuffled = evaluate_shuffled(
        model=shuffled_model,
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    best_real = evaluate_normal(
        model=real_model,
        mode="full",
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    # =========================================================================
    # Final
    # =========================================================================

    print(
        "\n"
        +
        "=" * 128
    )

    print(
        "V4.1-Test5B Final Comparison"
    )

    print(
        "=" * 128
    )

    print(
        f"Intra best    | "
        f"step={best_intra_step:4d} | "
        f"PR={best_intra['auprc']:.4f} | "
        f"ROC={best_intra['auroc']:.4f}"
    )

    print(
        f"Shuffled best | "
        f"step={best_shuffled_step:4d} | "
        f"PR={best_shuffled['auprc']:.4f} | "
        f"ROC={best_shuffled['auroc']:.4f}"
    )

    print(
        f"Real best     | "
        f"step={best_real_step:4d} | "
        f"PR={best_real['auprc']:.4f} | "
        f"ROC={best_real['auroc']:.4f}"
    )

    print(
        "\nGaps"
    )

    print(
        "-" * 128
    )

    print(
        f"Real - Shuffle AUPRC : "
        f"{best_real['auprc'] - best_shuffled['auprc']:+.4f}"
    )

    print(
        f"Real - Intra   AUPRC : "
        f"{best_real['auprc'] - best_intra['auprc']:+.4f}"
    )

    print(
        f"Real - Shuffle AUROC : "
        f"{best_real['auroc'] - best_shuffled['auroc']:+.4f}"
    )

    # =========================================================================
    # Per-PPI wins
    # =========================================================================

    intra_by_id = {
        item["ppi_id"]: item
        for item
        in best_intra[
            "per_ppi"
        ]
    }

    shuffled_by_id = {
        item["ppi_id"]: item
        for item
        in best_shuffled[
            "per_ppi"
        ]
    }

    real_by_id = {
        item["ppi_id"]: item
        for item
        in best_real[
            "per_ppi"
        ]
    }

    real_vs_shuffle_wins = 0
    real_vs_intra_wins = 0

    print(
        "\nPer-PPI"
    )

    print(
        "-" * 128
    )

    for bundle in val_bundles:

        ppi_id = (
            bundle.ppi_id
        )

        if ppi_id not in real_by_id:
            continue

        intra_item = (
            intra_by_id[
                ppi_id
            ]
        )

        shuffled_item = (
            shuffled_by_id[
                ppi_id
            ]
        )

        real_item = (
            real_by_id[
                ppi_id
            ]
        )

        if (
            real_item["auprc"]
            >
            shuffled_item["auprc"]
        ):
            real_vs_shuffle_wins += 1

        if (
            real_item["auprc"]
            >
            intra_item["auprc"]
        ):
            real_vs_intra_wins += 1

        print(
            f"{ppi_id:18s} | "
            f"Intra={intra_item['auprc']:.4f} | "
            f"Shuffle={shuffled_item['auprc']:.4f} | "
            f"Real={real_item['auprc']:.4f}"
        )

    num_ppis = len(
        real_by_id
    )

    print(
        "\nWin counts"
    )

    print(
        "-" * 128
    )

    print(
        f"Real > Shuffle : "
        f"{real_vs_shuffle_wins}/{num_ppis}"
    )

    print(
        f"Real > Intra   : "
        f"{real_vs_intra_wins}/{num_ppis}"
    )

    print(
        f"Training skips : "
        f"{skipped_train}/{NUM_STEPS}"
    )

    # =========================================================================
    # Diagnostic
    # =========================================================================

    print(
        "\nChecks"
    )

    print(
        "-" * 128
    )

    checks = [
        (
            "5B-A Real > Shuffled macro AUPRC",
            best_real["auprc"]
            >
            best_shuffled["auprc"],
        ),

        (
            "5B-B Real > Intra macro AUPRC",
            best_real["auprc"]
            >
            best_intra["auprc"],
        ),

        (
            "5B-C Real beats Shuffled on majority",
            real_vs_shuffle_wins
            >
            num_ppis / 2,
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
            )
        )

    print(
        "\nInterpretation:"
    )

    print(
        "Real > Shuffled indicates that correct cross-chain geometric "
        "relations contain predictive information beyond merely having "
        "cross-chain connectivity and node degree."
    )

    print(
        "Real approximately equal to Shuffled would suggest that generic "
        "cross-chain aggregation or connectivity statistics explain much "
        "of the apparent Full-model advantage."
    )


if __name__ == "__main__":
    main()