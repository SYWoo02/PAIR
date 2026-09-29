from __future__ import annotations
import copy
import random
from dataclasses import replace
import numpy as np
import torch
import torch.nn.functional as F
from pair3d.data.dataset import PPIBundle, read_official_ppi_ids, build_ppi_bundle
from pair3d.training import model_helpers as t6
from pair3d.training import sampler as t8
from pair3d.objective.cross_relation_shuffle import shuffle_cross_relation_geometry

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

STRUCTURAL_CACHE = {}

CURRENT_EVAL_MASK_SEEDS = {}

CURRENT_EVAL_NEG_SEEDS = {}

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

