"""
PAIR-3D v4.2
V4.2-Test1B / Repository Test12

200-PPI Multi-PPI Gradient Accumulation
===============================================================================

Purpose
-------------------------------------------------------------------------------

V4.2-Test1 showed:

    - dataset construction: healthy
    - validation/test viability: healthy
    - skip rate: low
    - early validation signal: present
    - later training: collapsed toward BCE ~= 0.6931

Hypothesis:

    one-PPI / one-mask / one-optimizer-step training produces gradients that
    are too noisy after scaling from 20 to 160 training PPIs.

This experiment changes ONLY the optimization protocol.

Fixed:
    - same fresh 160 / 20 / 20 split
    - same encoder
    - same Edge-only Masked Cross-edge Recovery objective
    - same endpoint-matched near-contact negatives
    - same Real vs Shuffled validation diagnostic

Changed:
    - gradient accumulation over 8 PPIs
    - minimum 6 retained positive pairs per training contribution
    - lower learning rate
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

from pair3d_v4.tests import (
    test11_200ppi_scaling as t11,
)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

# -------------------------------------------------------------------------
# Effective batch
# -------------------------------------------------------------------------

ACCUMULATION_PPIS = 8

MIN_TRAIN_PAIRS = 6

# Maximum attempts to collect one effective batch.
MAX_SAMPLE_ATTEMPTS_PER_UPDATE = 80


# -------------------------------------------------------------------------
# Optimization
# -------------------------------------------------------------------------

NUM_UPDATES = 2000

INITIAL_LR = 3e-4
MIN_LR = 3e-5

WEIGHT_DECAY = 0.0

PRINT_EVERY = 25
EVAL_EVERY = 100

TRAIN_WINDOW = 100


# -------------------------------------------------------------------------
# Seed streams
#
# Different from Test11 so training corruptions are fresh.
# -------------------------------------------------------------------------

TRAIN_MASK_BASE_SEED = 20_000_000
TRAIN_NEG_BASE_SEED = 20_100_000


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
# Validation helper
# =============================================================================

@torch.no_grad()
def evaluate_validation(
    *,
    model,
    val_bundles,
    val_examples_cpu,
    val_mask_seeds,
    val_neg_seeds,
    device,
):

    # Test11 evaluation uses module-level references.
    t11.CURRENT_EVAL_MASK_SEEDS = (
        val_mask_seeds
    )

    t11.CURRENT_EVAL_NEG_SEEDS = (
        val_neg_seeds
    )

    return (
        t11.evaluate_dataset(
            model=model,

            cpu_bundles=(
                val_bundles
            ),

            fixed_examples=(
                val_examples_cpu
            ),

            device=device,

            shuffle_seed_base=(
                t11.VAL_SHUFFLE_BASE_SEED
            ),

            evaluate_shuffle=True,
        )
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
        "=" * 140
    )

    print(
        "PAIR-3D v4.2 — V4.2-Test1B: "
        "200-PPI Multi-PPI Gradient Accumulation"
    )

    print(
        "=" * 140
    )

    print(
        f"\nDevice              : {device}"
    )

    print(
        f"Accumulation PPIs   : {ACCUMULATION_PPIS}"
    )

    print(
        f"Min train pairs     : {MIN_TRAIN_PAIRS}"
    )

    print(
        f"Optimizer updates   : {NUM_UPDATES}"
    )

    print(
        f"Initial LR          : {INITIAL_LR:.2e}"
    )

    print(
        f"Minimum LR          : {MIN_LR:.2e}"
    )

    # =========================================================================
    # EXACT SAME deterministic fresh 200-PPI split as Test11
    # =========================================================================

    (
        train_bundles,
        val_bundles,
        test_bundles,
        loading_skipped,
    ) = (
        t11.select_fresh_200_ppis()
    )

    print(
        "\nFresh split"
    )

    print(
        "-" * 140
    )

    print(
        f"Train      : {len(train_bundles)}"
    )

    print(
        f"Validation : {len(val_bundles)}"
    )

    print(
        f"Test       : {len(test_bundles)}"
    )

    print(
        f"Load skips : {len(loading_skipped)}"
    )

    # =========================================================================
    # Structural cache
    # =========================================================================

    all_bundles = (
        train_bundles
        +
        val_bundles
        +
        test_bundles
    )

    structural_cache = (
        t11.build_structural_cache(
            all_bundles
        )
    )

    # IMPORTANT:
    # evaluate_dataset() inside Test11 accesses t11.STRUCTURAL_CACHE.
    t11.STRUCTURAL_CACHE = (
        structural_cache
    )

    # =========================================================================
    # Fixed validation/test seed maps
    # =========================================================================

    (
        val_mask_seeds,
        val_neg_seeds,
    ) = (
        t11.register_eval_seeds(
            bundles=val_bundles,

            mask_base=(
                t11.VAL_MASK_BASE_SEED
            ),

            neg_base=(
                t11.VAL_NEG_BASE_SEED
            ),
        )
    )

    (
        test_mask_seeds,
        test_neg_seeds,
    ) = (
        t11.register_eval_seeds(
            bundles=test_bundles,

            mask_base=(
                t11.TEST_MASK_BASE_SEED
            ),

            neg_base=(
                t11.TEST_NEG_BASE_SEED
            ),
        )
    )

    # =========================================================================
    # Fixed evaluation viability
    # =========================================================================

    (
        val_examples_cpu,
        val_skipped,
    ) = (
        t11.build_fixed_examples(
            bundles=val_bundles,

            structural_cache=(
                structural_cache
            ),

            mask_seed_base=(
                t11.VAL_MASK_BASE_SEED
            ),

            negative_seed_base=(
                t11.VAL_NEG_BASE_SEED
            ),
        )
    )

    (
        test_examples_cpu,
        test_skipped,
    ) = (
        t11.build_fixed_examples(
            bundles=test_bundles,

            structural_cache=(
                structural_cache
            ),

            mask_seed_base=(
                t11.TEST_MASK_BASE_SEED
            ),

            negative_seed_base=(
                t11.TEST_NEG_BASE_SEED
            ),
        )
    )

    print(
        "\nEvaluation viability"
    )

    print(
        "-" * 140
    )

    print(
        f"Validation usable : "
        f"{len(val_examples_cpu)}/"
        f"{len(val_bundles)}"
    )

    print(
        f"Test usable       : "
        f"{len(test_examples_cpu)}/"
        f"{len(test_bundles)}"
    )

    if (
        len(
            val_examples_cpu
        )
        <
        15
    ):

        raise RuntimeError(
            "Too few usable validation PPIs."
        )

    if (
        len(
            test_examples_cpu
        )
        <
        15
    ):

        raise RuntimeError(
            "Too few usable test PPIs."
        )

    # =========================================================================
    # Model
    # =========================================================================

    model = (
        t6.make_model(
            device
        )
    )

    optimizer = (
        torch.optim.AdamW(
            model.parameters(),
            lr=INITIAL_LR,
            weight_decay=WEIGHT_DECAY,
        )
    )

    scheduler = (
        torch.optim
        .lr_scheduler
        .CosineAnnealingLR(
            optimizer,
            T_max=NUM_UPDATES,
            eta_min=MIN_LR,
        )
    )

    # =========================================================================
    # Initial validation
    # =========================================================================

    initial_val = (
        evaluate_validation(
            model=model,

            val_bundles=(
                val_bundles
            ),

            val_examples_cpu=(
                val_examples_cpu
            ),

            val_mask_seeds=(
                val_mask_seeds
            ),

            val_neg_seeds=(
                val_neg_seeds
            ),

            device=device,
        )
    )

    print(
        "\nInitial validation"
    )

    print(
        "-" * 140
    )

    print(
        f"Real macro AUPRC    : "
        f"{initial_val['macro_real_auprc']:.4f}"
    )

    print(
        f"Real macro AUROC    : "
        f"{initial_val['macro_real_auroc']:.4f}"
    )

    print(
        f"Real pooled AUPRC   : "
        f"{initial_val['pooled_real_auprc']:.4f}"
    )

    print(
        f"Shuffle macro AUPRC : "
        f"{initial_val['macro_shuffle_auprc']:.4f}"
    )

    print(
        f"Initial macro gap   : "
        f"{initial_val['macro_real_auprc'] - initial_val['macro_shuffle_auprc']:+.4f}"
    )

    # =========================================================================
    # Best checkpoint
    # =========================================================================

    best_val_auprc = (
        initial_val[
            "macro_real_auprc"
        ]
    )

    best_step = 0

    best_state = copy.deepcopy(
        model.state_dict()
    )

    # =========================================================================
    # Training bookkeeping
    # =========================================================================

    rng = np.random.default_rng(
        SEED
        +
        1212
    )

    training_loss_history = []

    total_sample_attempts = 0

    sampler_failures = 0

    too_small_rejections = 0

    accepted_contributions = 0

    # =========================================================================
    # Training
    # =========================================================================

    print(
        "\nTraining"
    )

    print(
        "-" * 140
    )

    for update in range(
        1,
        NUM_UPDATES + 1,
    ):

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        contribution_losses = []

        contribution_sizes = []

        contribution_ppis = []

        accepted_this_update = 0

        attempts_this_update = 0

        # =====================================================================
        # Accumulate gradients from multiple independently sampled PPIs.
        # =====================================================================

        while (
            accepted_this_update
            <
            ACCUMULATION_PPIS
        ):

            attempts_this_update += 1
            total_sample_attempts += 1

            if (
                attempts_this_update
                >
                MAX_SAMPLE_ATTEMPTS_PER_UPDATE
            ):

                raise RuntimeError(
                    "Could not collect enough valid training contributions "
                    f"for update {update}. "
                    f"accepted={accepted_this_update}/"
                    f"{ACCUMULATION_PPIS}"
                )

            cpu_bundle = (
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

            bundle = (
                t11.move_bundle(
                    cpu_bundle,
                    device,
                )
            )

            # Seed depends on both optimizer update and attempt.
            seed_offset = (
                update
                *
                MAX_SAMPLE_ATTEMPTS_PER_UPDATE
                +
                attempts_this_update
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
                            seed_offset
                        ),

                        negative_seed=(
                            TRAIN_NEG_BASE_SEED
                            +
                            seed_offset
                        ),
                    )
                )

            except Exception:

                sampler_failures += 1

                del bundle

                continue

            # =================================================================
            # Reject masks with extremely little supervision.
            # =================================================================

            if (
                example.retained_num_positive
                <
                MIN_TRAIN_PAIRS
            ):

                too_small_rejections += 1

                del bundle
                del example

                continue

            # =================================================================
            # Edge-only objective
            # =================================================================

            output = (
                t11.forward_real_edge_only(
                    model=model,
                    bundle=bundle,
                    example=example,
                )
            )

            raw_loss = (
                output[
                    "loss"
                ]
            )

            # Gradient accumulation:
            #
            #   d/dtheta [ (L1 + ... + LB) / B ]
            #
            scaled_loss = (
                raw_loss
                /
                ACCUMULATION_PPIS
            )

            scaled_loss.backward()

            contribution_losses.append(
                float(
                    raw_loss
                    .detach()
                    .item()
                )
            )

            contribution_sizes.append(
                int(
                    example
                    .retained_num_positive
                )
            )

            contribution_ppis.append(
                bundle.ppi_id
            )

            accepted_this_update += 1
            accepted_contributions += 1

            del output
            del raw_loss
            del scaled_loss
            del bundle
            del example

        # =====================================================================
        # One optimizer step after 8 PPIs.
        # =====================================================================

        if not t6.gradients_finite(
            model
        ):

            raise RuntimeError(
                f"Non-finite gradient at update {update}."
            )

        # Optional but useful stabilization.
        grad_norm = (
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )
        )

        optimizer.step()

        scheduler.step()

        update_loss = float(
            np.mean(
                contribution_losses
            )
        )

        mean_pairs = float(
            np.mean(
                contribution_sizes
            )
        )

        training_loss_history.append(
            update_loss
        )

        # =====================================================================
        # Logging
        # =====================================================================

        if (
            update == 1
            or
            update % PRINT_EVERY == 0
        ):

            window = min(
                TRAIN_WINDOW,
                len(
                    training_loss_history
                ),
            )

            moving_average = float(
                np.mean(
                    training_loss_history[
                        -window:
                    ]
                )
            )

            reject_rate = (
                (
                    sampler_failures
                    +
                    too_small_rejections
                )
                /
                max(
                    1,
                    total_sample_attempts
                )
            )

            current_lr = (
                optimizer
                .param_groups[
                    0
                ][
                    "lr"
                ]
            )

            print(
                f"Update {update:4d} | "
                f"loss={update_loss:.4f} | "
                f"MA={moving_average:.4f} | "
                f"pairs/PPI={mean_pairs:5.1f} | "
                f"grad={float(grad_norm):7.4f} | "
                f"lr={current_lr:.2e} | "
                f"reject={100.0 * reject_rate:5.2f}%"
            )

        # =====================================================================
        # Validation
        # =====================================================================

        if (
            update
            %
            EVAL_EVERY
            ==
            0
        ):

            val_result = (
                evaluate_validation(
                    model=model,

                    val_bundles=(
                        val_bundles
                    ),

                    val_examples_cpu=(
                        val_examples_cpu
                    ),

                    val_mask_seeds=(
                        val_mask_seeds
                    ),

                    val_neg_seeds=(
                        val_neg_seeds
                    ),

                    device=device,
                )
            )

            macro_gap = (
                val_result[
                    "macro_real_auprc"
                ]
                -
                val_result[
                    "macro_shuffle_auprc"
                ]
            )

            pooled_gap = (
                val_result[
                    "pooled_real_auprc"
                ]
                -
                val_result[
                    "pooled_shuffle_auprc"
                ]
            )

            print(
                "            VAL | "
                f"Real macro PR="
                f"{val_result['macro_real_auprc']:.4f} "
                f"ROC="
                f"{val_result['macro_real_auroc']:.4f} | "
                f"Shuffle PR="
                f"{val_result['macro_shuffle_auprc']:.4f} | "
                f"Gap="
                f"{macro_gap:+.4f}"
            )

            print(
                "                | "
                f"Real pooled PR="
                f"{val_result['pooled_real_auprc']:.4f} "
                f"ROC="
                f"{val_result['pooled_real_auroc']:.4f} | "
                f"Shuffle pooled PR="
                f"{val_result['pooled_shuffle_auprc']:.4f} | "
                f"Gap="
                f"{pooled_gap:+.4f}"
            )

            if (
                val_result[
                    "macro_real_auprc"
                ]
                >
                best_val_auprc
            ):

                best_val_auprc = (
                    val_result[
                        "macro_real_auprc"
                    ]
                )

                best_step = (
                    update
                )

                best_state = copy.deepcopy(
                    model.state_dict()
                )

    # =========================================================================
    # Restore best validation checkpoint
    # =========================================================================

    model.load_state_dict(
        best_state
    )

    best_val = (
        evaluate_validation(
            model=model,

            val_bundles=(
                val_bundles
            ),

            val_examples_cpu=(
                val_examples_cpu
            ),

            val_mask_seeds=(
                val_mask_seeds
            ),

            val_neg_seeds=(
                val_neg_seeds
            ),

            device=device,
        )
    )

    # =========================================================================
    # Final validation report
    # =========================================================================

    print(
        "\n"
        +
        "=" * 140
    )

    print(
        "BEST VALIDATION CHECKPOINT"
    )

    print(
        "=" * 140
    )

    print(
        f"Best update             : "
        f"{best_step}"
    )

    print(
        f"Val Real macro AUPRC    : "
        f"{best_val['macro_real_auprc']:.4f}"
    )

    print(
        f"Val Real macro AUROC    : "
        f"{best_val['macro_real_auroc']:.4f}"
    )

    print(
        f"Val Shuffle macro AUPRC : "
        f"{best_val['macro_shuffle_auprc']:.4f}"
    )

    print(
        f"Val Real-Shuffle gap    : "
        f"{best_val['macro_real_auprc'] - best_val['macro_shuffle_auprc']:+.4f}"
    )

    print(
        f"Val Real pooled AUPRC   : "
        f"{best_val['pooled_real_auprc']:.4f}"
    )

    print(
        f"Val Shuffle pooled PR   : "
        f"{best_val['pooled_shuffle_auprc']:.4f}"
    )

    # =========================================================================
    # TEST SET — evaluated only here
    # =========================================================================

    print(
        "\nEvaluating TEST SET once..."
    )

    t11.CURRENT_EVAL_MASK_SEEDS = (
        test_mask_seeds
    )

    t11.CURRENT_EVAL_NEG_SEEDS = (
        test_neg_seeds
    )

    test_result = (
        t11.evaluate_dataset(
            model=model,

            cpu_bundles=(
                test_bundles
            ),

            fixed_examples=(
                test_examples_cpu
            ),

            device=device,

            shuffle_seed_base=(
                t11.TEST_SHUFFLE_BASE_SEED
            ),

            evaluate_shuffle=True,
        )
    )

    # =========================================================================
    # Final statistics
    # =========================================================================

    rejection_rate = (
        (
            sampler_failures
            +
            too_small_rejections
        )
        /
        max(
            1,
            total_sample_attempts
        )
    )

    real_wins = 0

    for item in (
        test_result[
            "per_ppi"
        ]
    ):

        if (
            item[
                "real_auprc"
            ]
            >
            item[
                "shuffle_auprc"
            ]
        ):

            real_wins += 1

    print(
        "\n"
        +
        "=" * 140
    )

    print(
        "V4.2-Test1B Final Test"
    )

    print(
        "=" * 140
    )

    print(
        f"Test PPIs evaluated       : "
        f"{test_result['num_ppis']}"
    )

    print(
        f"Real macro AUPRC          : "
        f"{test_result['macro_real_auprc']:.4f}"
    )

    print(
        f"Real macro AUROC          : "
        f"{test_result['macro_real_auroc']:.4f}"
    )

    print(
        f"Shuffle macro AUPRC       : "
        f"{test_result['macro_shuffle_auprc']:.4f}"
    )

    print(
        f"Real-Shuffle macro gap    : "
        f"{test_result['macro_real_auprc'] - test_result['macro_shuffle_auprc']:+.4f}"
    )

    print(
        f"Real pooled AUPRC         : "
        f"{test_result['pooled_real_auprc']:.4f}"
    )

    print(
        f"Real pooled AUROC         : "
        f"{test_result['pooled_real_auroc']:.4f}"
    )

    print(
        f"Shuffle pooled AUPRC      : "
        f"{test_result['pooled_shuffle_auprc']:.4f}"
    )

    print(
        f"Real-Shuffle pooled gap   : "
        f"{test_result['pooled_real_auprc'] - test_result['pooled_shuffle_auprc']:+.4f}"
    )

    print(
        f"Real > Shuffle wins       : "
        f"{real_wins}/"
        f"{test_result['num_ppis']}"
    )

    print(
        f"Accepted contributions    : "
        f"{accepted_contributions}"
    )

    print(
        f"Sampler failures          : "
        f"{sampler_failures}"
    )

    print(
        f"Too-small mask rejections : "
        f"{too_small_rejections}"
    )

    print(
        f"Total rejection rate      : "
        f"{100.0 * rejection_rate:.2f}%"
    )

    # =========================================================================
    # Per-PPI test output
    # =========================================================================

    print(
        "\nPer-PPI test results"
    )

    print(
        "-" * 140
    )

    for item in (
        test_result[
            "per_ppi"
        ]
    ):

        print(
            f"{item['ppi_id']:18s} | "
            f"N={item['n']:3d} | "
            f"Real PR={item['real_auprc']:.4f} "
            f"ROC={item['real_auroc']:.4f} | "
            f"Shuffle PR={item['shuffle_auprc']:.4f} "
            f"ROC={item['shuffle_auroc']:.4f} | "
            f"Delta="
            f"{item['real_auprc'] - item['shuffle_auprc']:+.4f}"
        )

    # =========================================================================
    # Diagnostic checks
    # =========================================================================

    print(
        "\nDiagnostic checks"
    )

    print(
        "-" * 140
    )

    checks = [
        (
            "1B-A Val Real > Shuffle macro AUPRC",

            best_val[
                "macro_real_auprc"
            ]
            >
            best_val[
                "macro_shuffle_auprc"
            ],
        ),

        (
            "1B-B Test Real > Shuffle macro AUPRC",

            test_result[
                "macro_real_auprc"
            ]
            >
            test_result[
                "macro_shuffle_auprc"
            ],
        ),

        (
            "1B-C Test Real macro AUPRC > 0.60",

            test_result[
                "macro_real_auprc"
            ]
            >
            0.60,
        ),

        (
            "1B-D Real beats Shuffle on majority",

            real_wins
            >
            test_result[
                "num_ppis"
            ]
            /
            2,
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
        "This experiment isolates optimization stability. "
        "Architecture, objective, negative definition, and dataset split "
        "remain unchanged from V4.2-Test1."
    )

    print(
        "If training no longer collapses toward BCE ~= 0.6931 and the "
        "Real-vs-Shuffle validation gap becomes persistent, the failure in "
        "V4.2-Test1 is consistent with noisy one-PPI optimization rather "
        "than failure of the Masked Cross-edge Recovery objective."
    )


if __name__ == "__main__":
    main()