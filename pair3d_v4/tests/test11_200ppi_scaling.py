"""
PAIR-3D v4.2
V4.2-Test1 / Repository Test11

200-PPI Scaling Sanity
===============================================================================

Split
-------------------------------------------------------------------------------

Fresh PPIs only:

    Train      : 160
    Validation : 20
    Test       : 20

Previously used toy/development PPIs are excluded.

Objective
-------------------------------------------------------------------------------

    L = L_edge

No Direction auxiliary.
No Patch objective.
No Slot objective.

Positive:
    deleted physical cross-edge

Negative:
    endpoint-matched near-contact non-edge

Model:
    Real Full cross-chain context

Validation diagnostic:
    Same trained model evaluated with

        1. Real cross-chain geometry
        2. Shuffled cross-chain geometry

The shuffled condition is inference-only.

Test set
-------------------------------------------------------------------------------

The test set is NEVER evaluated during training.

It is evaluated exactly once after the best validation checkpoint is restored.
"""

from __future__ import annotations

import copy
import random
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F


from pair3d_v3.legacy_tests.test12.train_small_multi_ppi import (
    PPIBundle,
    read_official_ppi_ids,
    build_ppi_bundle,
)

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
SPLIT_SEED = 42042

NUM_TRAIN_PPIS = 160
NUM_VAL_PPIS = 20
NUM_TEST_PPIS = 20

TOTAL_REQUIRED = (
    NUM_TRAIN_PPIS
    +
    NUM_VAL_PPIS
    +
    NUM_TEST_PPIS
)

MASK_RATIO = 0.15

NUM_STEPS = 4000

INITIAL_LR = 1e-3
MIN_LR = 1e-4

WEIGHT_DECAY = 0.0

PRINT_EVERY = 50
EVAL_EVERY = 250

TRAIN_WINDOW = 100

TRAIN_MASK_BASE_SEED = 12_000_000
TRAIN_NEG_BASE_SEED = 12_100_000

VAL_MASK_BASE_SEED = 13_000_000
VAL_NEG_BASE_SEED = 13_100_000
VAL_SHUFFLE_BASE_SEED = 13_200_000

TEST_MASK_BASE_SEED = 14_000_000
TEST_NEG_BASE_SEED = 14_100_000
TEST_SHUFFLE_BASE_SEED = 14_200_000


# =============================================================================
# Previously used development PPIs
#
# Exclude them completely from the new 200-PPI pilot.
# =============================================================================

HISTORICAL_DEV_PPIS = {
    "3hch_A_B",

    # previous 20 train
    "2fgj_A_D",
    "2fhd_A_C",
    "1xjg_A_B",
    "4jxk_A_B",
    "3jcu_c_i",
    "1flg_A_B",
    "6l36_A_B",
    "4o1j_A_B",
    "8fwr_B_D",
    "8hs8_A_D",
    "7p3t_C_D",
    "5njk_A_F",
    "2bl8_A_B",
    "3zhg_A_C",
    "8c2e_A_P",
    "3i1l_B_C",
    "5n91_A_B",
    "2yms_B_C",
    "6pfy_H_R",
    "6ly5_E_M",

    # previous 5 validation
    "6trw_C_F",
    "3fzq_A_B",
    "3puh_A_B",
    "3s5f_A_B",
    "4xvj_A_H",
}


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
# Bundle movement
#
# Keep the full 200-PPI dataset on CPU.
# Move only the active PPI to GPU.
# =============================================================================

def move_bundle(
    bundle: PPIBundle,
    device: torch.device,
) -> PPIBundle:

    return PPIBundle(
        ppi_id=bundle.ppi_id,

        views=bundle.views,

        batch_a=(
            bundle
            .batch_a
            .to(
                device
            )
        ),

        batch_b=(
            bundle
            .batch_b
            .to(
                device
            )
        ),

        batch_i=(
            bundle
            .batch_i
            .to(
                device
            )
        ),

        len_a=bundle.len_a,

        len_b=bundle.len_b,

        num_cross_pairs=(
            bundle.num_cross_pairs
        ),
    )


# =============================================================================
# Fresh 200-PPI selection
# =============================================================================

def select_fresh_200_ppis():

    all_ppi_ids = (
        read_official_ppi_ids()
    )

    candidates = [
        ppi_id
        for ppi_id
        in all_ppi_ids
        if ppi_id
        not in HISTORICAL_DEV_PPIS
    ]

    rng = np.random.default_rng(
        SPLIT_SEED
    )

    rng.shuffle(
        candidates
    )

    bundles = []

    skipped = []

    cpu_device = torch.device(
        "cpu"
    )

    print(
        "\nCollecting fresh usable PPIs..."
    )

    for index, ppi_id in enumerate(
        candidates
    ):

        try:

            bundle = (
                build_ppi_bundle(
                    ppi_id=ppi_id,
                    device=cpu_device,
                )
            )

        except Exception as exc:

            skipped.append(
                (
                    ppi_id,
                    str(
                        exc
                    ),
                )
            )

            continue

        bundles.append(
            bundle
        )

        if (
            len(bundles)
            %
            25
            ==
            0
        ):

            print(
                f"  collected "
                f"{len(bundles):3d}/"
                f"{TOTAL_REQUIRED}"
            )

        if (
            len(bundles)
            >=
            TOTAL_REQUIRED
        ):

            break

    if (
        len(bundles)
        <
        TOTAL_REQUIRED
    ):

        raise RuntimeError(
            "Could not collect enough fresh PPIs.\n"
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
        bundle.ppi_id
        for bundle
        in train_bundles
    }

    val_ids = {
        bundle.ppi_id
        for bundle
        in val_bundles
    }

    test_ids = {
        bundle.ppi_id
        for bundle
        in test_bundles
    }

    assert (
        train_ids
        .isdisjoint(
            val_ids
        )
    )

    assert (
        train_ids
        .isdisjoint(
            test_ids
        )
    )

    assert (
        val_ids
        .isdisjoint(
            test_ids
        )
    )

    assert (
        train_ids
        .isdisjoint(
            HISTORICAL_DEV_PPIS
        )
    )

    assert (
        val_ids
        .isdisjoint(
            HISTORICAL_DEV_PPIS
        )
    )

    assert (
        test_ids
        .isdisjoint(
            HISTORICAL_DEV_PPIS
        )
    )

    return (
        train_bundles,
        val_bundles,
        test_bundles,
        skipped,
    )


# =============================================================================
# Structural cache
#
# Built while bundles are still on CPU.
# =============================================================================

def build_structural_cache(
    all_bundles,
):

    print(
        "\nBuilding structural cache..."
    )

    cache = (
        t8.build_structural_cache(
            all_bundles
        )
    )

    print(
        f"Cached {len(cache)} PPIs."
    )

    return cache


# =============================================================================
# Fixed evaluation examples
# =============================================================================

def build_fixed_examples(
    *,
    bundles,
    structural_cache,
    mask_seed_base,
    negative_seed_base,
):

    examples = {}

    skipped = {}

    for index, bundle in enumerate(
        bundles
    ):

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
                        mask_seed_base
                        +
                        index
                    ),

                    negative_seed=(
                        negative_seed_base
                        +
                        index
                    ),
                )
            )

        except Exception as exc:

            skipped[
                bundle.ppi_id
            ] = str(
                exc
            )

            continue

        examples[
            bundle.ppi_id
        ] = example

    return (
        examples,
        skipped,
    )


# =============================================================================
# Edge-only forward
# =============================================================================

def forward_real_edge_only(
    *,
    model,
    bundle,
    example,
):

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
    ) = (
        t8.candidate_tensors(
            example=example,
            device=device,
        )
    )

    positive_logits = (
        model
        .existence_head(
            node_states[
                positive_a
            ],
            node_states[
                positive_b
            ],
        )
    )

    negative_logits = (
        model
        .existence_head(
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

    return {
        "loss":
            loss,

        "logits":
            logits,

        "labels":
            labels,
    }


# =============================================================================
# Shuffled inference-only forward
# =============================================================================

def forward_shuffled_edge_only(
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

    node_states = (
        output.node_states
    )

    device = (
        node_states.device
    )

    (
        positive_a,
        positive_b,
        negative_a,
        negative_b,
    ) = (
        t8.candidate_tensors(
            example=example,
            device=device,
        )
    )

    positive_logits = (
        model
        .existence_head(
            node_states[
                positive_a
            ],
            node_states[
                positive_b
            ],
        )
    )

    negative_logits = (
        model
        .existence_head(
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

    return {
        "loss":
            loss,

        "logits":
            logits,

        "labels":
            labels,
    }


# =============================================================================
# Aggregate metrics
# =============================================================================

def metrics_from_logits(
    labels,
    logits,
):

    probabilities = torch.sigmoid(
        logits
    )

    return {
        "auprc":
            t6.binary_average_precision(
                labels,
                probabilities,
            ),

        "auroc":
            t6.binary_auroc(
                labels,
                probabilities,
            ),
    }


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate_dataset(
    *,
    model,
    cpu_bundles,
    fixed_examples,
    device,
    shuffle_seed_base,
    evaluate_shuffle,
):

    model.eval()

    macro_real_pr = []
    macro_real_roc = []

    macro_shuffle_pr = []
    macro_shuffle_roc = []

    pooled_real_logits = []
    pooled_real_labels = []

    pooled_shuffle_logits = []
    pooled_shuffle_labels = []

    per_ppi = []

    evaluated = 0

    for index, cpu_bundle in enumerate(
        cpu_bundles
    ):

        ppi_id = (
            cpu_bundle.ppi_id
        )

        if (
            ppi_id
            not in
            fixed_examples
        ):

            continue

        # ---------------------------------------------------------------------
        # Move only current PPI to GPU.
        # ---------------------------------------------------------------------

        bundle = (
            move_bundle(
                cpu_bundle,
                device,
            )
        )

        cpu_example = (
            fixed_examples[
                ppi_id
            ]
        )

        # Rebuild the example on GPU because the stored deletion batch/targets
        # were originally constructed from the CPU bundle.
        example = (
            t8.make_shortcut_audit_example(
                bundle=bundle,

                structure=(
                    STRUCTURAL_CACHE[
                        ppi_id
                    ]
                ),

                mask_seed=(
                    CURRENT_EVAL_MASK_SEEDS[
                        ppi_id
                    ]
                ),

                negative_seed=(
                    CURRENT_EVAL_NEG_SEEDS[
                        ppi_id
                    ]
                ),
            )
        )

        real_output = (
            forward_real_edge_only(
                model=model,
                bundle=bundle,
                example=example,
            )
        )

        real_metrics = (
            metrics_from_logits(
                real_output[
                    "labels"
                ],
                real_output[
                    "logits"
                ],
            )
        )

        macro_real_pr.append(
            real_metrics[
                "auprc"
            ]
        )

        macro_real_roc.append(
            real_metrics[
                "auroc"
            ]
        )

        pooled_real_logits.append(
            real_output[
                "logits"
            ]
            .detach()
            .cpu()
        )

        pooled_real_labels.append(
            real_output[
                "labels"
            ]
            .detach()
            .cpu()
        )

        record = {
            "ppi_id":
                ppi_id,

            "real_auprc":
                real_metrics[
                    "auprc"
                ],

            "real_auroc":
                real_metrics[
                    "auroc"
                ],

            "n":
                int(
                    real_output[
                        "labels"
                    ]
                    .numel()
                    //
                    2
                ),
        }

        if evaluate_shuffle:

            shuffled_output = (
                forward_shuffled_edge_only(
                    model=model,
                    bundle=bundle,
                    example=example,

                    shuffle_seed=(
                        shuffle_seed_base
                        +
                        index
                    ),
                )
            )

            shuffled_metrics = (
                metrics_from_logits(
                    shuffled_output[
                        "labels"
                    ],
                    shuffled_output[
                        "logits"
                    ],
                )
            )

            macro_shuffle_pr.append(
                shuffled_metrics[
                    "auprc"
                ]
            )

            macro_shuffle_roc.append(
                shuffled_metrics[
                    "auroc"
                ]
            )

            pooled_shuffle_logits.append(
                shuffled_output[
                    "logits"
                ]
                .detach()
                .cpu()
            )

            pooled_shuffle_labels.append(
                shuffled_output[
                    "labels"
                ]
                .detach()
                .cpu()
            )

            record[
                "shuffle_auprc"
            ] = (
                shuffled_metrics[
                    "auprc"
                ]
            )

            record[
                "shuffle_auroc"
            ] = (
                shuffled_metrics[
                    "auroc"
                ]
            )

        per_ppi.append(
            record
        )

        evaluated += 1

        # Explicitly release GPU references.
        del bundle
        del example
        del real_output

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

    if evaluated == 0:

        raise RuntimeError(
            "No PPIs evaluated."
        )

    pooled_real_logits = torch.cat(
        pooled_real_logits,
        dim=0,
    )

    pooled_real_labels = torch.cat(
        pooled_real_labels,
        dim=0,
    )

    pooled_real_metrics = (
        metrics_from_logits(
            pooled_real_labels,
            pooled_real_logits,
        )
    )

    result = {
        "num_ppis":
            evaluated,

        "macro_real_auprc":
            float(
                np.mean(
                    macro_real_pr
                )
            ),

        "macro_real_auroc":
            float(
                np.mean(
                    macro_real_roc
                )
            ),

        "pooled_real_auprc":
            pooled_real_metrics[
                "auprc"
            ],

        "pooled_real_auroc":
            pooled_real_metrics[
                "auroc"
            ],

        "per_ppi":
            per_ppi,
    }

    if evaluate_shuffle:

        pooled_shuffle_logits = torch.cat(
            pooled_shuffle_logits,
            dim=0,
        )

        pooled_shuffle_labels = torch.cat(
            pooled_shuffle_labels,
            dim=0,
        )

        pooled_shuffle_metrics = (
            metrics_from_logits(
                pooled_shuffle_labels,
                pooled_shuffle_logits,
            )
        )

        result.update(
            {
                "macro_shuffle_auprc":
                    float(
                        np.mean(
                            macro_shuffle_pr
                        )
                    ),

                "macro_shuffle_auroc":
                    float(
                        np.mean(
                            macro_shuffle_roc
                        )
                    ),

                "pooled_shuffle_auprc":
                    pooled_shuffle_metrics[
                        "auprc"
                    ],

                "pooled_shuffle_auroc":
                    pooled_shuffle_metrics[
                        "auroc"
                    ],
            }
        )

    return result


# =============================================================================
# Evaluation seed maps
#
# These globals let evaluate_dataset recreate exactly the same corruption
# after moving a CPU bundle to GPU.
# =============================================================================

STRUCTURAL_CACHE = {}

CURRENT_EVAL_MASK_SEEDS = {}
CURRENT_EVAL_NEG_SEEDS = {}


def register_eval_seeds(
    *,
    bundles,
    mask_base,
    neg_base,
):

    mask_map = {}

    neg_map = {}

    for index, bundle in enumerate(
        bundles
    ):

        mask_map[
            bundle.ppi_id
        ] = (
            mask_base
            +
            index
        )

        neg_map[
            bundle.ppi_id
        ] = (
            neg_base
            +
            index
        )

    return (
        mask_map,
        neg_map,
    )


# =============================================================================
# Main
# =============================================================================

def main():

    global STRUCTURAL_CACHE
    global CURRENT_EVAL_MASK_SEEDS
    global CURRENT_EVAL_NEG_SEEDS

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
        "PAIR-3D v4.2 — V4.2-Test1: "
        "200-PPI Scaling Sanity"
    )

    print(
        "=" * 132
    )

    print(
        f"\nDevice: {device}"
    )

    # =========================================================================
    # Fresh split
    # =========================================================================

    (
        train_bundles,
        val_bundles,
        test_bundles,
        loading_skipped,
    ) = select_fresh_200_ppis()

    print(
        "\nFresh split"
    )

    print(
        "-" * 132
    )

    print(
        f"Train      : "
        f"{len(train_bundles)}"
    )

    print(
        f"Validation : "
        f"{len(val_bundles)}"
    )

    print(
        f"Test       : "
        f"{len(test_bundles)}"
    )

    print(
        f"Load skips : "
        f"{len(loading_skipped)}"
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

    STRUCTURAL_CACHE = (
        build_structural_cache(
            all_bundles
        )
    )

    # =========================================================================
    # Fixed validation/test seed maps
    # =========================================================================

    (
        val_mask_seeds,
        val_neg_seeds,
    ) = register_eval_seeds(
        bundles=val_bundles,
        mask_base=VAL_MASK_BASE_SEED,
        neg_base=VAL_NEG_BASE_SEED,
    )

    (
        test_mask_seeds,
        test_neg_seeds,
    ) = register_eval_seeds(
        bundles=test_bundles,
        mask_base=TEST_MASK_BASE_SEED,
        neg_base=TEST_NEG_BASE_SEED,
    )

    # =========================================================================
    # Check validation example viability on CPU
    # =========================================================================

    (
        val_examples_cpu,
        val_skipped,
    ) = build_fixed_examples(
        bundles=val_bundles,
        structural_cache=(
            STRUCTURAL_CACHE
        ),
        mask_seed_base=(
            VAL_MASK_BASE_SEED
        ),
        negative_seed_base=(
            VAL_NEG_BASE_SEED
        ),
    )

    (
        test_examples_cpu,
        test_skipped,
    ) = build_fixed_examples(
        bundles=test_bundles,
        structural_cache=(
            STRUCTURAL_CACHE
        ),
        mask_seed_base=(
            TEST_MASK_BASE_SEED
        ),
        negative_seed_base=(
            TEST_NEG_BASE_SEED
        ),
    )

    print(
        "\nEvaluation viability"
    )

    print(
        "-" * 132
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

    # =========================================================================
    # Initial validation
    # =========================================================================

    CURRENT_EVAL_MASK_SEEDS = (
        val_mask_seeds
    )

    CURRENT_EVAL_NEG_SEEDS = (
        val_neg_seeds
    )

    initial_val = evaluate_dataset(
        model=model,
        cpu_bundles=val_bundles,
        fixed_examples=(
            val_examples_cpu
        ),
        device=device,
        shuffle_seed_base=(
            VAL_SHUFFLE_BASE_SEED
        ),
        evaluate_shuffle=True,
    )

    print(
        "\nInitial validation"
    )

    print(
        "-" * 132
    )

    print(
        f"Real macro AUPRC    : "
        f"{initial_val['macro_real_auprc']:.4f}"
    )

    print(
        f"Real pooled AUPRC   : "
        f"{initial_val['pooled_real_auprc']:.4f}"
    )

    print(
        f"Shuffle macro AUPRC : "
        f"{initial_val['macro_shuffle_auprc']:.4f}"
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

    rng = np.random.default_rng(
        SEED
        +
        4242
    )

    train_loss_history = []

    training_attempts = 0
    training_skips = 0

    # =========================================================================
    # Training
    # =========================================================================

    print(
        "\nTraining"
    )

    print(
        "-" * 132
    )

    for step in range(
        1,
        NUM_STEPS
        +
        1,
    ):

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

        training_attempts += 1

        bundle = (
            move_bundle(
                cpu_bundle,
                device,
            )
        )

        try:

            example = (
                t8.make_shortcut_audit_example(
                    bundle=bundle,

                    structure=(
                        STRUCTURAL_CACHE[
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

        except Exception as exc:

            training_skips += 1

            if (
                step == 1
                or
                step % PRINT_EVERY == 0
            ):

                print(
                    f"Step {step:4d} | "
                    f"SKIP {bundle.ppi_id}: "
                    f"{exc}"
                )

            del bundle

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            continue

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        output = (
            forward_real_edge_only(
                model=model,
                bundle=bundle,
                example=example,
            )
        )

        loss = (
            output[
                "loss"
            ]
        )

        loss.backward()

        if not t6.gradients_finite(
            model
        ):

            raise RuntimeError(
                "Non-finite gradient."
            )

        optimizer.step()
        scheduler.step()

        train_loss_history.append(
            float(
                loss.item()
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
                    train_loss_history
                ),
            )

            moving_average = float(
                np.mean(
                    train_loss_history[
                        -window:
                    ]
                )
            )

            skip_rate = (
                training_skips
                /
                training_attempts
            )

            print(
                f"Step {step:4d} | "
                f"PPI={bundle.ppi_id:18s} | "
                f"N={example.retained_num_positive:3d} | "
                f"loss={float(loss.item()):.4f} | "
                f"MA={moving_average:.4f} | "
                f"skip={100.0 * skip_rate:.2f}%"
            )

        del bundle
        del example
        del output

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

        # =====================================================================
        # Validation only
        # =====================================================================

        if (
            step % EVAL_EVERY
            ==
            0
        ):

            CURRENT_EVAL_MASK_SEEDS = (
                val_mask_seeds
            )

            CURRENT_EVAL_NEG_SEEDS = (
                val_neg_seeds
            )

            val_result = (
                evaluate_dataset(
                    model=model,
                    cpu_bundles=val_bundles,
                    fixed_examples=(
                        val_examples_cpu
                    ),
                    device=device,
                    shuffle_seed_base=(
                        VAL_SHUFFLE_BASE_SEED
                    ),
                    evaluate_shuffle=True,
                )
            )

            gap_macro = (
                val_result[
                    "macro_real_auprc"
                ]
                -
                val_result[
                    "macro_shuffle_auprc"
                ]
            )

            gap_pooled = (
                val_result[
                    "pooled_real_auprc"
                ]
                -
                val_result[
                    "pooled_shuffle_auprc"
                ]
            )

            print(
                "          VAL | "
                f"Real macro PR="
                f"{val_result['macro_real_auprc']:.4f} "
                f"ROC="
                f"{val_result['macro_real_auroc']:.4f} | "
                f"Shuffle PR="
                f"{val_result['macro_shuffle_auprc']:.4f} | "
                f"Gap="
                f"{gap_macro:+.4f}"
            )

            print(
                "              | "
                f"Real pooled PR="
                f"{val_result['pooled_real_auprc']:.4f} | "
                f"Shuffle pooled PR="
                f"{val_result['pooled_shuffle_auprc']:.4f} | "
                f"Gap="
                f"{gap_pooled:+.4f}"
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
                    step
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

    CURRENT_EVAL_MASK_SEEDS = (
        val_mask_seeds
    )

    CURRENT_EVAL_NEG_SEEDS = (
        val_neg_seeds
    )

    best_val = (
        evaluate_dataset(
            model=model,
            cpu_bundles=val_bundles,
            fixed_examples=(
                val_examples_cpu
            ),
            device=device,
            shuffle_seed_base=(
                VAL_SHUFFLE_BASE_SEED
            ),
            evaluate_shuffle=True,
        )
    )

    # =========================================================================
    # TEST SET
    #
    # First and only test evaluation.
    # =========================================================================

    print(
        "\n"
        +
        "=" * 132
    )

    print(
        "BEST VALIDATION CHECKPOINT"
    )

    print(
        "=" * 132
    )

    print(
        f"Best step            : "
        f"{best_step}"
    )

    print(
        f"Val Real macro AUPRC : "
        f"{best_val['macro_real_auprc']:.4f}"
    )

    print(
        f"Val Shuffle macro PR : "
        f"{best_val['macro_shuffle_auprc']:.4f}"
    )

    print(
        f"Val Real-Shuffle gap : "
        f"{best_val['macro_real_auprc'] - best_val['macro_shuffle_auprc']:+.4f}"
    )

    print(
        "\nEvaluating TEST SET once..."
    )

    CURRENT_EVAL_MASK_SEEDS = (
        test_mask_seeds
    )

    CURRENT_EVAL_NEG_SEEDS = (
        test_neg_seeds
    )

    test_result = (
        evaluate_dataset(
            model=model,
            cpu_bundles=test_bundles,
            fixed_examples=(
                test_examples_cpu
            ),
            device=device,
            shuffle_seed_base=(
                TEST_SHUFFLE_BASE_SEED
            ),
            evaluate_shuffle=True,
        )
    )

    # =========================================================================
    # Final report
    # =========================================================================

    skip_rate = (
        training_skips
        /
        max(
            1,
            training_attempts
        )
    )

    print(
        "\n"
        +
        "=" * 132
    )

    print(
        "V4.2-Test1 Final Test"
    )

    print(
        "=" * 132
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
        f"Real pooled AUPRC        : "
        f"{test_result['pooled_real_auprc']:.4f}"
    )

    print(
        f"Real pooled AUROC        : "
        f"{test_result['pooled_real_auroc']:.4f}"
    )

    print(
        f"Shuffle macro AUPRC      : "
        f"{test_result['macro_shuffle_auprc']:.4f}"
    )

    print(
        f"Shuffle pooled AUPRC     : "
        f"{test_result['pooled_shuffle_auprc']:.4f}"
    )

    print(
        f"Real-Shuffle macro gap   : "
        f"{test_result['macro_real_auprc'] - test_result['macro_shuffle_auprc']:+.4f}"
    )

    print(
        f"Real-Shuffle pooled gap  : "
        f"{test_result['pooled_real_auprc'] - test_result['pooled_shuffle_auprc']:+.4f}"
    )

    print(
        f"Training skip rate       : "
        f"{100.0 * skip_rate:.2f}%"
    )

    # =========================================================================
    # Per-PPI real vs shuffled wins
    # =========================================================================

    real_wins = 0

    print(
        "\nPer-PPI test results"
    )

    print(
        "-" * 132
    )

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
            f"{item['ppi_id']:18s} | "
            f"N={item['n']:3d} | "
            f"Real PR={item['real_auprc']:.4f} "
            f"ROC={item['real_auroc']:.4f} | "
            f"Shuffle PR={item['shuffle_auprc']:.4f} "
            f"ROC={item['shuffle_auroc']:.4f}"
        )

    print(
        "\nChecks"
    )

    print(
        "-" * 132
    )

    check_skip = (
        skip_rate
        <
        0.10
    )

    check_real_pr = (
        test_result[
            "macro_real_auprc"
        ]
        >
        0.60
    )

    check_shuffle = (
        test_result[
            "macro_real_auprc"
        ]
        >
        test_result[
            "macro_shuffle_auprc"
        ]
    )

    check_majority = (
        real_wins
        >
        test_result[
            "num_ppis"
        ]
        /
        2
    )

    checks = [
        (
            "V4.2-1A Training skip rate < 10%",
            check_skip,
        ),

        (
            "V4.2-1B Test macro AUPRC > 0.60",
            check_real_pr,
        ),

        (
            "V4.2-1C Real > Shuffle test macro AUPRC",
            check_shuffle,
        ),

        (
            "V4.2-1D Real beats Shuffle on majority of test PPIs",
            check_majority,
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
        f"\nReal > Shuffle wins: "
        f"{real_wins}/"
        f"{test_result['num_ppis']}"
    )

    print(
        "\nInterpretation:"
    )

    print(
        "This experiment tests whether Edge-only Masked Cross-edge Recovery "
        "remains learnable and useful when scaled from the previous 20-PPI "
        "development regime to 160 training PPIs."
    )

    print(
        "The test set was not used for checkpoint selection and is evaluated "
        "only after restoring the best validation checkpoint."
    )

    print(
        "A persistent Real > Shuffle gap supports the conclusion that correct "
        "cross-chain geometric relations remain informative at the larger "
        "pilot scale."
    )


if __name__ == "__main__":
    main()