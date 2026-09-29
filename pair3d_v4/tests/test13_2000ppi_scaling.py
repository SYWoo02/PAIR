"""
PAIR-3D v4.2
V4.2-Test2 / Repository Test13

Fresh 2,000-PPI Scaling
===============================================================================

Split
-------------------------------------------------------------------------------

Fresh dataset, excluding:

    - historical toy/development PPIs
    - all 200 PPIs used by V4.2-Test1 / Test1B

New split:

    Train      : 1600
    Validation : 200
    Test       : 200

Objective
-------------------------------------------------------------------------------

Edge-only Masked Cross-edge Recovery.

Optimization
-------------------------------------------------------------------------------

    Gradient accumulation : 8 PPI contributions
    Minimum train pairs   : 6
    Initial LR            : 3e-4
    Minimum LR            : 3e-5
    Optimizer updates     : 10,000

Validation
-------------------------------------------------------------------------------

Real geometry vs shuffled cross-relation geometry.

Test set is evaluated exactly once after restoring the best validation
checkpoint.
"""

from __future__ import annotations

import copy
import gc
import random

import numpy as np
import torch

from pair3d_v3.legacy_tests.test12.train_small_multi_ppi import (
    read_official_ppi_ids,
    build_ppi_bundle,
)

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
SPLIT_SEED = 52042

NUM_TRAIN_PPIS = 1600
NUM_VAL_PPIS = 200
NUM_TEST_PPIS = 200

TOTAL_REQUIRED = (
    NUM_TRAIN_PPIS
    +
    NUM_VAL_PPIS
    +
    NUM_TEST_PPIS
)

ACCUMULATION_PPIS = 8
MIN_TRAIN_PAIRS = 6

MAX_SAMPLE_ATTEMPTS_PER_UPDATE = 120

NUM_UPDATES = 10_000

INITIAL_LR = 3e-4
MIN_LR = 3e-5
WEIGHT_DECAY = 0.0

PRINT_EVERY = 50
EVAL_EVERY = 250

TRAIN_WINDOW = 100

TRAIN_MASK_BASE_SEED = 30_000_000
TRAIN_NEG_BASE_SEED = 30_100_000

VAL_MASK_BASE_SEED = 31_000_000
VAL_NEG_BASE_SEED = 31_100_000
VAL_SHUFFLE_BASE_SEED = 31_200_000

TEST_MASK_BASE_SEED = 32_000_000
TEST_NEG_BASE_SEED = 32_100_000
TEST_SHUFFLE_BASE_SEED = 32_200_000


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
# Recover all previously used 200-PPI pilot IDs
# =============================================================================

def collect_previous_200_ids():
    """
    Recreate the deterministic V4.2-Test1 split and retain only its PPI IDs.

    These PPIs are excluded from the new 2,000-PPI experiment because they
    have already participated in model development / evaluation.
    """

    print(
        "\nRecovering previous 200-PPI development split..."
    )

    (
        old_train,
        old_val,
        old_test,
        old_skipped,
    ) = t11.select_fresh_200_ppis()

    used_ids = {
        bundle.ppi_id
        for bundle in (
            old_train
            +
            old_val
            +
            old_test
        )
    }

    print(
        f"Previous 200-PPI IDs recovered: {len(used_ids)}"
    )

    del old_train
    del old_val
    del old_test

    gc.collect()

    return used_ids


# =============================================================================
# Fresh 2,000-PPI dataset
# =============================================================================

def select_fresh_2000_ppis():

    previous_200_ids = (
        collect_previous_200_ids()
    )

    excluded_ids = (
        set(
            t11.HISTORICAL_DEV_PPIS
        )
        |
        previous_200_ids
    )

    all_ppi_ids = (
        read_official_ppi_ids()
    )

    candidates = [
        ppi_id
        for ppi_id in all_ppi_ids
        if ppi_id not in excluded_ids
    ]

    rng = np.random.default_rng(
        SPLIT_SEED
    )

    rng.shuffle(
        candidates
    )

    cpu_device = torch.device(
        "cpu"
    )

    bundles = []
    skipped = []

    print(
        "\nCollecting fresh usable PPIs..."
    )

    for ppi_id in candidates:

        try:

            bundle = build_ppi_bundle(
                ppi_id=ppi_id,
                device=cpu_device,
            )

        except Exception as exc:

            skipped.append(
                (
                    ppi_id,
                    str(exc),
                )
            )

            continue

        bundles.append(
            bundle
        )

        if (
            len(bundles)
            %
            100
            ==
            0
        ):

            print(
                f"  collected "
                f"{len(bundles):4d}/"
                f"{TOTAL_REQUIRED}"
            )

        if (
            len(bundles)
            >=
            TOTAL_REQUIRED
        ):

            break

    if len(bundles) < TOTAL_REQUIRED:

        raise RuntimeError(
            "Could not collect enough usable PPIs.\n"
            f"required={TOTAL_REQUIRED}, "
            f"collected={len(bundles)}, "
            f"skipped={len(skipped)}"
        )

    train_bundles = (
        bundles[
            :NUM_TRAIN_PPIS
        ]
    )

    val_bundles = (
        bundles[
            NUM_TRAIN_PPIS:
            NUM_TRAIN_PPIS
            +
            NUM_VAL_PPIS
        ]
    )

    test_bundles = (
        bundles[
            NUM_TRAIN_PPIS
            +
            NUM_VAL_PPIS:
            TOTAL_REQUIRED
        ]
    )

    train_ids = {
        x.ppi_id
        for x in train_bundles
    }

    val_ids = {
        x.ppi_id
        for x in val_bundles
    }

    test_ids = {
        x.ppi_id
        for x in test_bundles
    }

    assert train_ids.isdisjoint(
        val_ids
    )

    assert train_ids.isdisjoint(
        test_ids
    )

    assert val_ids.isdisjoint(
        test_ids
    )

    assert train_ids.isdisjoint(
        excluded_ids
    )

    assert val_ids.isdisjoint(
        excluded_ids
    )

    assert test_ids.isdisjoint(
        excluded_ids
    )

    return (
        train_bundles,
        val_bundles,
        test_bundles,
        skipped,
        excluded_ids,
    )


# =============================================================================
# Evaluation helper
# =============================================================================

@torch.no_grad()
def evaluate_dataset(
    *,
    model,
    bundles,
    fixed_examples,
    mask_seeds,
    neg_seeds,
    device,
    shuffle_seed_base,
):

    t11.CURRENT_EVAL_MASK_SEEDS = (
        mask_seeds
    )

    t11.CURRENT_EVAL_NEG_SEEDS = (
        neg_seeds
    )

    return t11.evaluate_dataset(
        model=model,

        cpu_bundles=bundles,

        fixed_examples=(
            fixed_examples
        ),

        device=device,

        shuffle_seed_base=(
            shuffle_seed_base
        ),

        evaluate_shuffle=True,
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
        "=" * 144
    )

    print(
        "PAIR-3D v4.2 — V4.2-Test2: "
        "Fresh 2,000-PPI Scaling"
    )

    print(
        "=" * 144
    )

    print(
        f"\nDevice            : {device}"
    )

    print(
        f"Train PPIs        : {NUM_TRAIN_PPIS}"
    )

    print(
        f"Validation PPIs   : {NUM_VAL_PPIS}"
    )

    print(
        f"Test PPIs         : {NUM_TEST_PPIS}"
    )

    print(
        f"Accumulation      : {ACCUMULATION_PPIS}"
    )

    print(
        f"Min train pairs   : {MIN_TRAIN_PAIRS}"
    )

    print(
        f"Optimizer updates : {NUM_UPDATES}"
    )

    print(
        f"Initial LR        : {INITIAL_LR:.2e}"
    )

    # =========================================================================
    # New fresh split
    # =========================================================================

    (
        train_bundles,
        val_bundles,
        test_bundles,
        loading_skipped,
        excluded_ids,
    ) = select_fresh_2000_ppis()

    print(
        "\nFresh 2,000-PPI split"
    )

    print(
        "-" * 144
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

    print(
        f"Previously used IDs excluded : "
        f"{len(excluded_ids)}"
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

    print(
        "\nBuilding structural cache..."
    )

    structural_cache = (
        t11.build_structural_cache(
            all_bundles
        )
    )

    t11.STRUCTURAL_CACHE = (
        structural_cache
    )

    # =========================================================================
    # Fixed validation/test seeds
    # =========================================================================

    (
        val_mask_seeds,
        val_neg_seeds,
    ) = t11.register_eval_seeds(
        bundles=val_bundles,
        mask_base=VAL_MASK_BASE_SEED,
        neg_base=VAL_NEG_BASE_SEED,
    )

    (
        test_mask_seeds,
        test_neg_seeds,
    ) = t11.register_eval_seeds(
        bundles=test_bundles,
        mask_base=TEST_MASK_BASE_SEED,
        neg_base=TEST_NEG_BASE_SEED,
    )

    # =========================================================================
    # Validation/test example viability
    # =========================================================================

    (
        val_examples_cpu,
        val_skipped,
    ) = t11.build_fixed_examples(
        bundles=val_bundles,
        structural_cache=structural_cache,
        mask_seed_base=VAL_MASK_BASE_SEED,
        negative_seed_base=VAL_NEG_BASE_SEED,
    )

    (
        test_examples_cpu,
        test_skipped,
    ) = t11.build_fixed_examples(
        bundles=test_bundles,
        structural_cache=structural_cache,
        mask_seed_base=TEST_MASK_BASE_SEED,
        negative_seed_base=TEST_NEG_BASE_SEED,
    )

    print(
        "\nEvaluation viability"
    )

    print(
        "-" * 144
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

    if len(val_examples_cpu) < 180:

        raise RuntimeError(
            "Too few usable validation PPIs."
        )

    if len(test_examples_cpu) < 180:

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
            T_max=NUM_UPDATES,
            eta_min=MIN_LR,
        )
    )

    # =========================================================================
    # Initial validation
    # =========================================================================

    initial_val = evaluate_dataset(
        model=model,
        bundles=val_bundles,
        fixed_examples=val_examples_cpu,
        mask_seeds=val_mask_seeds,
        neg_seeds=val_neg_seeds,
        device=device,
        shuffle_seed_base=VAL_SHUFFLE_BASE_SEED,
    )

    print(
        "\nInitial validation"
    )

    print(
        "-" * 144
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

    best_update = 0

    best_state = copy.deepcopy(
        model.state_dict()
    )

    # =========================================================================
    # Training bookkeeping
    # =========================================================================

    rng = np.random.default_rng(
        SEED
        +
        1313
    )

    loss_history = []

    total_attempts = 0
    sampler_failures = 0
    too_small_rejections = 0
    duplicate_rejections = 0
    accepted_contributions = 0

    # =========================================================================
    # Training
    # =========================================================================

    print(
        "\nTraining"
    )

    print(
        "-" * 144
    )

    for update in range(
        1,
        NUM_UPDATES + 1,
    ):

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        losses = []
        pair_counts = []

        used_ppi_ids = set()

        accepted = 0
        attempts = 0

        # =====================================================================
        # Eight DISTINCT PPI contributions per optimizer update.
        # =====================================================================

        while accepted < ACCUMULATION_PPIS:

            attempts += 1
            total_attempts += 1

            if (
                attempts
                >
                MAX_SAMPLE_ATTEMPTS_PER_UPDATE
            ):

                raise RuntimeError(
                    f"Unable to construct effective batch "
                    f"at update={update}. "
                    f"accepted={accepted}/"
                    f"{ACCUMULATION_PPIS}"
                )

            cpu_bundle = (
                train_bundles[
                    int(
                        rng.integers(
                            0,
                            len(train_bundles),
                        )
                    )
                ]
            )

            if (
                cpu_bundle.ppi_id
                in used_ppi_ids
            ):

                duplicate_rejections += 1
                continue

            bundle = t11.move_bundle(
                cpu_bundle,
                device,
            )

            seed_offset = (
                update
                *
                MAX_SAMPLE_ATTEMPTS_PER_UPDATE
                +
                attempts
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

            if (
                example.retained_num_positive
                <
                MIN_TRAIN_PAIRS
            ):

                too_small_rejections += 1

                del bundle
                del example

                continue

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

            (
                raw_loss
                /
                ACCUMULATION_PPIS
            ).backward()

            losses.append(
                float(
                    raw_loss
                    .detach()
                    .item()
                )
            )

            pair_counts.append(
                int(
                    example
                    .retained_num_positive
                )
            )

            used_ppi_ids.add(
                bundle.ppi_id
            )

            accepted += 1
            accepted_contributions += 1

            del output
            del raw_loss
            del bundle
            del example

        # =====================================================================
        # Optimizer update
        # =====================================================================

        if not t6.gradients_finite(
            model
        ):

            raise RuntimeError(
                f"Non-finite gradient at update {update}."
            )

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
                losses
            )
        )

        mean_pairs = float(
            np.mean(
                pair_counts
            )
        )

        loss_history.append(
            update_loss
        )

        # =====================================================================
        # Training log
        # =====================================================================

        if (
            update == 1
            or
            update % PRINT_EVERY == 0
        ):

            window = min(
                TRAIN_WINDOW,
                len(loss_history),
            )

            moving_average = float(
                np.mean(
                    loss_history[
                        -window:
                    ]
                )
            )

            reject_total = (
                sampler_failures
                +
                too_small_rejections
                +
                duplicate_rejections
            )

            reject_rate = (
                reject_total
                /
                max(
                    1,
                    total_attempts
                )
            )

            current_lr = (
                optimizer
                .param_groups[0]["lr"]
            )

            print(
                f"Update {update:5d} | "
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

            val_result = evaluate_dataset(
                model=model,
                bundles=val_bundles,
                fixed_examples=val_examples_cpu,
                mask_seeds=val_mask_seeds,
                neg_seeds=val_neg_seeds,
                device=device,
                shuffle_seed_base=VAL_SHUFFLE_BASE_SEED,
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
                "             VAL | "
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
                "                 | "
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

                best_update = update

                best_state = copy.deepcopy(
                    model.state_dict()
                )

    # =========================================================================
    # Restore best checkpoint
    # =========================================================================

    model.load_state_dict(
        best_state
    )

    best_val = evaluate_dataset(
        model=model,
        bundles=val_bundles,
        fixed_examples=val_examples_cpu,
        mask_seeds=val_mask_seeds,
        neg_seeds=val_neg_seeds,
        device=device,
        shuffle_seed_base=VAL_SHUFFLE_BASE_SEED,
    )

    print(
        "\n"
        +
        "=" * 144
    )

    print(
        "BEST VALIDATION CHECKPOINT"
    )

    print(
        "=" * 144
    )

    print(
        f"Best update             : "
        f"{best_update}"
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
        f"Val macro gap           : "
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
    # TEST exactly once
    # =========================================================================

    print(
        "\nEvaluating TEST SET once..."
    )

    test_result = evaluate_dataset(
        model=model,
        bundles=test_bundles,
        fixed_examples=test_examples_cpu,
        mask_seeds=test_mask_seeds,
        neg_seeds=test_neg_seeds,
        device=device,
        shuffle_seed_base=TEST_SHUFFLE_BASE_SEED,
    )

    # =========================================================================
    # Final statistics
    # =========================================================================

    real_wins = sum(
        1
        for item
        in test_result[
            "per_ppi"
        ]
        if (
            item[
                "real_auprc"
            ]
            >
            item[
                "shuffle_auprc"
            ]
        )
    )

    reject_total = (
        sampler_failures
        +
        too_small_rejections
        +
        duplicate_rejections
    )

    rejection_rate = (
        reject_total
        /
        max(
            1,
            total_attempts
        )
    )

    print(
        "\n"
        +
        "=" * 144
    )

    print(
        "V4.2-Test2 FINAL TEST"
    )

    print(
        "=" * 144
    )

    print(
        f"Test PPIs evaluated      : "
        f"{test_result['num_ppis']}"
    )

    print(
        f"Real macro AUPRC         : "
        f"{test_result['macro_real_auprc']:.4f}"
    )

    print(
        f"Real macro AUROC         : "
        f"{test_result['macro_real_auroc']:.4f}"
    )

    print(
        f"Shuffle macro AUPRC      : "
        f"{test_result['macro_shuffle_auprc']:.4f}"
    )

    print(
        f"Real-Shuffle macro gap   : "
        f"{test_result['macro_real_auprc'] - test_result['macro_shuffle_auprc']:+.4f}"
    )

    print(
        f"Real pooled AUPRC        : "
        f"{test_result['pooled_real_auprc']:.4f}"
    )

    print(
        f"Real pooled AUROC        : "
        f"{test_result['pooled_real_auroc']:.4f}"
    )

    print(
        f"Shuffle pooled AUPRC     : "
        f"{test_result['pooled_shuffle_auprc']:.4f}"
    )

    print(
        f"Real-Shuffle pooled gap  : "
        f"{test_result['pooled_real_auprc'] - test_result['pooled_shuffle_auprc']:+.4f}"
    )

    print(
        f"Real > Shuffle wins      : "
        f"{real_wins}/"
        f"{test_result['num_ppis']}"
    )

    print(
        f"Accepted contributions   : "
        f"{accepted_contributions}"
    )

    print(
        f"Sampler failures         : "
        f"{sampler_failures}"
    )

    print(
        f"Too-small rejections     : "
        f"{too_small_rejections}"
    )

    print(
        f"Duplicate rejections     : "
        f"{duplicate_rejections}"
    )

    print(
        f"Total rejection rate     : "
        f"{100.0 * rejection_rate:.2f}%"
    )

    # =========================================================================
    # Diagnostics
    # =========================================================================

    print(
        "\nDiagnostic checks"
    )

    print(
        "-" * 144
    )

    checks = [
        (
            "2A Val Real > Shuffle macro AUPRC",
            best_val[
                "macro_real_auprc"
            ]
            >
            best_val[
                "macro_shuffle_auprc"
            ],
        ),

        (
            "2B Test Real > Shuffle macro AUPRC",
            test_result[
                "macro_real_auprc"
            ]
            >
            test_result[
                "macro_shuffle_auprc"
            ],
        ),

        (
            "2C Test Real macro AUPRC > 0.70",
            test_result[
                "macro_real_auprc"
            ]
            >
            0.70,
        ),

        (
            "2D Real beats Shuffle on majority",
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
        "This experiment tests whether the optimization recipe validated "
        "at 160 training PPIs remains stable when scaled to 1,600 fresh "
        "training PPIs."
    )

    print(
        "The central signal is not absolute AUPRC alone, but whether the "
        "correct Real cross-chain relations consistently outperform the "
        "relation-shuffled control on a fresh held-out test set."
    )


if __name__ == "__main__":
    main()