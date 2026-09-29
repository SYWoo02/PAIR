"""
PAIR-3D v4.1
V4.1-Test3 / Repository Test06
Multi-PPI Held-out Cross-edge Recovery: Context Ablation
===============================================================================

Scientific question
-------------------------------------------------------------------------------

Do remaining cross-chain interactions help recover a deleted interaction
on held-out PPIs?

Controlled comparison
-------------------------------------------------------------------------------

INTRA-ONLY
    Chain A and Chain B are encoded separately.
    No cross-chain message passing is available.

FULL
    Target physical cross edges are deleted.
    All other cross-chain edges remain available.

Both systems use:
    - same SharedGeometricEncoder architecture
    - same initial weights
    - same existence / Direction heads
    - same target positives
    - same endpoint-recombined hard negatives
    - same optimizer / schedule
    - same 20 train / 5 validation PPIs

Primary metric:
    held-out AUPRC

Secondary:
    AUROC
    Direction angular error

IMPORTANT
-------------------------------------------------------------------------------

This test uses endpoint-recombined hard negatives.

Distance-matched negatives are intentionally deferred until we establish
whether any held-out cross-context signal exists at all.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from pair3d_v3.model.encoder import (
    SharedGeometricEncoder,
)

from pair3d_v3.objective.masked_cross_geometry import (
    extract_cross_pair_edges,
)

from pair3d_v4.model.cross_edge_recovery import (
    CrossEdgeRecoveryModel,
)

from pair3d_v4.objective.cross_edge_denoising import (
    delete_physical_cross_edges,
)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

NUM_STEPS = 1200

MASK_RATIO = 0.15

INITIAL_LR = 1e-3
MIN_LR = 1e-4
WEIGHT_DECAY = 0.0

LAMBDA_DIRECTION = 1.0

PRINT_EVERY = 50
EVAL_EVERY = 100

TRAIN_WINDOW = 100

TRAIN_MASK_BASE_SEED = 2_000_000
TRAIN_NEG_BASE_SEED = 2_100_000

VAL_MASK_BASE_SEED = 3_000_000
VAL_NEG_BASE_SEED = 3_100_000


# =============================================================================
# Dataset
# =============================================================================

def load_small_dataset(device):

    try:
        from pair3d_v3.legacy_tests.test12.train_small_multi_ppi import (
            select_small_dataset,
        )

    except ModuleNotFoundError:
        from pair3d_v3.test12.train_small_multi_ppi import (
            select_small_dataset,
        )

    return select_small_dataset(
        device=device
    )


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
# Structures
# =============================================================================

@dataclass
class RecoveryExample:

    deletion: object

    positive_nodes_a: list

    positive_nodes_b: list

    negative_pairs: list


# =============================================================================
# Clean physical-pair lookup
# =============================================================================

def build_physical_cross_pair_set(bundle):

    records = extract_cross_pair_edges(
        graph=bundle.views.interface,
        len_a=bundle.len_a,
    )

    edge_index = (
        bundle
        .batch_i
        .edge_index
    )

    pair_set = set()

    for record in records:

        edge_ab = int(
            record["edge_ab"]
        )

        src = int(
            edge_index[
                0,
                edge_ab,
            ].item()
        )

        dst = int(
            edge_index[
                1,
                edge_ab,
            ].item()
        )

        if (
            src < bundle.len_a
            and
            dst >= bundle.len_a
        ):

            node_a = src
            node_b = dst

        elif (
            dst < bundle.len_a
            and
            src >= bundle.len_a
        ):

            node_a = dst
            node_b = src

        else:

            raise AssertionError(
                "Cross edge endpoint assignment failed."
            )

        pair_set.add(
            (
                node_a,
                node_b,
            )
        )

    return pair_set


# =============================================================================
# Positive endpoints
# =============================================================================

def extract_positive_endpoints(
    bundle,
    deletion,
):

    clean_edge_index = (
        bundle
        .batch_i
        .edge_index
    )

    nodes_a = []
    nodes_b = []

    for edge_tensor in (
        deletion
        .edge_ab_indices
    ):

        edge_id = int(
            edge_tensor.item()
        )

        src = int(
            clean_edge_index[
                0,
                edge_id,
            ].item()
        )

        dst = int(
            clean_edge_index[
                1,
                edge_id,
            ].item()
        )

        if (
            src < bundle.len_a
            and
            dst >= bundle.len_a
        ):

            node_a = src
            node_b = dst

        elif (
            dst < bundle.len_a
            and
            src >= bundle.len_a
        ):

            node_a = dst
            node_b = src

        else:

            raise AssertionError(
                "Deleted pair is not cross-chain."
            )

        nodes_a.append(
            node_a
        )

        nodes_b.append(
            node_b
        )

    return (
        nodes_a,
        nodes_b,
    )


# =============================================================================
# Endpoint-recombined hard negatives
# =============================================================================

def build_hard_negatives(
    *,
    bundle,
    positive_nodes_a,
    positive_nodes_b,
    num_negatives,
    seed,
):

    true_pairs = (
        build_physical_cross_pair_set(
            bundle
        )
    )

    candidates = set()

    for node_a in positive_nodes_a:

        for node_b in positive_nodes_b:

            pair = (
                int(node_a),
                int(node_b),
            )

            if pair in true_pairs:
                continue

            candidates.add(
                pair
            )

    candidates = list(
        candidates
    )

    if len(candidates) < num_negatives:

        raise RuntimeError(
            f"{bundle.ppi_id}: only "
            f"{len(candidates)} hard negatives for "
            f"{num_negatives} positives."
        )

    rng = np.random.default_rng(
        seed
    )

    indices = rng.choice(
        len(candidates),
        size=num_negatives,
        replace=False,
    )

    return [
        candidates[
            int(index)
        ]
        for index
        in indices
    ]


# =============================================================================
# Recovery example
# =============================================================================

def make_recovery_example(
    *,
    bundle,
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
        positive_nodes_a,
        positive_nodes_b,
    ) = extract_positive_endpoints(
        bundle,
        deletion,
    )

    negative_pairs = (
        build_hard_negatives(
            bundle=bundle,

            positive_nodes_a=(
                positive_nodes_a
            ),

            positive_nodes_b=(
                positive_nodes_b
            ),

            num_negatives=len(
                positive_nodes_a
            ),

            seed=negative_seed,
        )
    )

    return RecoveryExample(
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
    )


# =============================================================================
# Encoder helper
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
# Node-state construction
# =============================================================================

def full_context_states(
    model,
    example,
):

    output = encode(
        model.geometric_encoder,
        example
        .deletion
        .corrupted_batch,
    )

    return (
        output
        .node_states
    )


def intra_only_states(
    model,
    bundle,
):
    """
    Encode A and B separately with the SAME geometric encoder.

    Interface node ordering is assumed to be:

        A: [0, len_a)
        B: [len_a, len_a + len_b)

    as established in the existing PAIR-3D pipeline.
    """

    output_a = encode(
        model.geometric_encoder,
        bundle.batch_a,
    )

    output_b = encode(
        model.geometric_encoder,
        bundle.batch_b,
    )

    states_a = (
        output_a
        .node_states
    )

    states_b = (
        output_b
        .node_states
    )

    return torch.cat(
        [
            states_a,
            states_b,
        ],
        dim=0,
    )


# =============================================================================
# Metrics
# =============================================================================

def binary_auroc(
    labels,
    scores,
):

    labels = (
        labels
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.int64
        )
    )

    scores = (
        scores
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.float64
        )
    )

    positives = scores[
        labels == 1
    ]

    negatives = scores[
        labels == 0
    ]

    if (
        len(positives) == 0
        or
        len(negatives) == 0
    ):
        return float("nan")

    wins = 0.0

    total = (
        len(positives)
        *
        len(negatives)
    )

    for positive in positives:

        for negative in negatives:

            if positive > negative:
                wins += 1.0

            elif positive == negative:
                wins += 0.5

    return (
        wins
        /
        total
    )


def binary_average_precision(
    labels,
    scores,
):

    labels = (
        labels
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.int64
        )
    )

    scores = (
        scores
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.float64
        )
    )

    order = np.argsort(
        -scores
    )

    labels = labels[
        order
    ]

    num_positive = int(
        labels.sum()
    )

    if num_positive == 0:
        return float("nan")

    cumulative = np.cumsum(
        labels
    )

    precision = (
        cumulative
        /
        np.arange(
            1,
            len(labels) + 1,
        )
    )

    return float(
        (
            precision
            *
            labels
        )
        .sum()
        /
        num_positive
    )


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


def direction_angle(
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
# Forward objective
# =============================================================================

def forward_objective(
    *,
    model,
    bundle,
    example,
    mode,
):

    if mode == "full":

        node_states = (
            full_context_states(
                model,
                example,
            )
        )

    elif mode == "intra":

        node_states = (
            intra_only_states(
                model,
                bundle,
            )
        )

    else:

        raise ValueError(
            f"Unknown mode: {mode}"
        )

    device = (
        node_states
        .device
    )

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
            for pair in example.negative_pairs
        ],
        dtype=torch.long,
        device=device,
    )

    negative_b = torch.tensor(
        [
            pair[1]
            for pair in example.negative_pairs
        ],
        dtype=torch.long,
        device=device,
    )

    # =========================================================================
    # Edge existence
    # =========================================================================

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

    edge_loss = (
        F.binary_cross_entropy_with_logits(
            logits,
            labels,
        )
    )

    # =========================================================================
    # Direction — positives only
    # =========================================================================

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
        model
        .direction_head(
            h_a,
            h_b,
        )
    )

    prediction_ba = (
        model
        .direction_head(
            h_b,
            h_a,
        )
    )

    direction_ab = (
        direction_cosine_loss(
            prediction_ab,
            example
            .deletion
            .target_direction_ab,
        )
    )

    direction_ba = (
        direction_cosine_loss(
            prediction_ba,
            example
            .deletion
            .target_direction_ba,
        )
    )

    direction_loss = (
        0.5
        *
        (
            direction_ab
            +
            direction_ba
        )
    )

    total_loss = (
        edge_loss
        +
        LAMBDA_DIRECTION
        *
        direction_loss
    )

    # =========================================================================
    # Metrics
    # =========================================================================

    probabilities = torch.sigmoid(
        logits
    )

    auroc = binary_auroc(
        labels,
        probabilities,
    )

    auprc = binary_average_precision(
        labels,
        probabilities,
    )

    angles = torch.cat(
        [
            direction_angle(
                prediction_ab,
                example
                .deletion
                .target_direction_ab,
            ),

            direction_angle(
                prediction_ba,
                example
                .deletion
                .target_direction_ba,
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
    }


# =============================================================================
# Model initialization
# =============================================================================

def make_model(
    device,
):

    encoder = (
        SharedGeometricEncoder()
    )

    model = (
        CrossEdgeRecoveryModel(
            geometric_encoder=encoder,
            hidden_dim=128,
        )
        .to(device)
    )

    return model


def make_matched_models(
    device,
):

    set_seed(
        SEED
    )

    intra = make_model(
        device
    )

    full = make_model(
        device
    )

    # Exact matched initialization.
    full.load_state_dict(
        copy.deepcopy(
            intra.state_dict()
        )
    )

    return (
        intra,
        full,
    )


# =============================================================================
# Fixed validation examples
# =============================================================================

def build_validation_examples(
    val_bundles,
):

    result = {}

    for index, bundle in enumerate(
        val_bundles
    ):

        result[
            bundle.ppi_id
        ] = make_recovery_example(
            bundle=bundle,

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

    return result


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate(
    *,
    model,
    mode,
    val_bundles,
    validation_examples,
):

    model.eval()

    per_ppi = []

    for bundle in val_bundles:

        example = (
            validation_examples[
                bundle.ppi_id
            ]
        )

        result = (
            forward_objective(
                model=model,
                bundle=bundle,
                example=example,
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
                        ]
                        .item()
                    ),

                "edge_loss":
                    float(
                        result[
                            "edge_loss"
                        ]
                        .item()
                    ),

                "direction_loss":
                    float(
                        result[
                            "direction_loss"
                        ]
                        .item()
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
            }
        )

    # Macro-average over PPIs.
    return {
        "loss":
            float(
                np.mean(
                    [
                        x["loss"]
                        for x in per_ppi
                    ]
                )
            ),

        "auroc":
            float(
                np.mean(
                    [
                        x["auroc"]
                        for x in per_ppi
                    ]
                )
            ),

        "auprc":
            float(
                np.mean(
                    [
                        x["auprc"]
                        for x in per_ppi
                    ]
                )
            ),

        "angle":
            float(
                np.mean(
                    [
                        x["angle"]
                        for x in per_ppi
                    ]
                )
            ),

        "per_ppi":
            per_ppi,
    }


# =============================================================================
# Finite gradients
# =============================================================================

def gradients_finite(
    model,
):

    for parameter in model.parameters():

        if parameter.grad is None:
            continue

        if not torch.isfinite(
            parameter.grad
        ).all():
            return False

    return True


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
        "=" * 118
    )

    print(
        "PAIR-3D v4.1 — V4.1-Test3: "
        "Multi-PPI Held-out Cross-context Ablation"
    )

    print(
        "=" * 118
    )

    print(
        f"\nDevice: {device}"
    )

    (
        train_bundles,
        val_bundles,
        skipped,
    ) = load_small_dataset(
        device=device
    )

    print(
        f"Train PPIs : {len(train_bundles)}"
    )

    print(
        f"Val PPIs   : {len(val_bundles)}"
    )

    print(
        f"Skipped    : {len(skipped)}"
    )

    # =========================================================================
    # Fixed validation set
    # =========================================================================

    validation_examples = (
        build_validation_examples(
            val_bundles
        )
    )

    print(
        "\nValidation examples"
    )

    print(
        "-" * 118
    )

    for bundle in val_bundles:

        example = (
            validation_examples[
                bundle.ppi_id
            ]
        )

        print(
            f"{bundle.ppi_id:18s} | "
            f"positive="
            f"{len(example.positive_nodes_a):3d} | "
            f"negative="
            f"{len(example.negative_pairs):3d}"
        )

    # =========================================================================
    # Models
    # =========================================================================

    (
        intra_model,
        full_model,
    ) = make_matched_models(
        device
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

    intra_scheduler = (
        torch.optim
        .lr_scheduler
        .CosineAnnealingLR(
            intra_optimizer,
            T_max=NUM_STEPS,
            eta_min=MIN_LR,
        )
    )

    full_scheduler = (
        torch.optim
        .lr_scheduler
        .CosineAnnealingLR(
            full_optimizer,
            T_max=NUM_STEPS,
            eta_min=MIN_LR,
        )
    )

    # =========================================================================
    # Initial held-out
    # =========================================================================

    initial_intra = evaluate(
        model=intra_model,
        mode="intra",
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    initial_full = evaluate(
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
        "-" * 118
    )

    print(
        f"Intra | "
        f"AUPRC={initial_intra['auprc']:.4f} | "
        f"AUROC={initial_intra['auroc']:.4f} | "
        f"angle={initial_intra['angle']:.2f}°"
    )

    print(
        f"Full  | "
        f"AUPRC={initial_full['auprc']:.4f} | "
        f"AUROC={initial_full['auroc']:.4f} | "
        f"angle={initial_full['angle']:.2f}°"
    )

    # =========================================================================
    # Best state:
    # select by validation AUPRC.
    # =========================================================================

    best_intra_auprc = (
        initial_intra[
            "auprc"
        ]
    )

    best_full_auprc = (
        initial_full[
            "auprc"
        ]
    )

    best_intra_step = 0
    best_full_step = 0

    best_intra_state = copy.deepcopy(
        intra_model.state_dict()
    )

    best_full_state = copy.deepcopy(
        full_model.state_dict()
    )

    intra_history = []
    full_history = []

    rng = np.random.default_rng(
        SEED
        +
        777
    )

    # =========================================================================
    # Training
    # =========================================================================

    print(
        "\nTraining"
    )

    print(
        "-" * 118
    )

    for step in range(
        1,
        NUM_STEPS + 1,
    ):

        bundle_index = int(
            rng.integers(
                0,
                len(train_bundles),
            )
        )

        bundle = (
            train_bundles[
                bundle_index
            ]
        )

        # Same corruption and same negative set
        # for both model conditions.
        try:

            example = make_recovery_example(
                bundle=bundle,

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

        except RuntimeError as error:

            print(
                f"Step {step:4d} | "
                f"SKIP {bundle.ppi_id}: {error}"
            )

            continue

        # =====================================================================
        # Intra-only
        # =====================================================================

        intra_model.train()

        intra_optimizer.zero_grad(
            set_to_none=True
        )

        intra_result = (
            forward_objective(
                model=intra_model,
                bundle=bundle,
                example=example,
                mode="intra",
            )
        )

        intra_loss = (
            intra_result[
                "loss"
            ]
        )

        intra_loss.backward()

        if not gradients_finite(
            intra_model
        ):
            raise RuntimeError(
                "Non-finite Intra gradient."
            )

        intra_optimizer.step()
        intra_scheduler.step()

        intra_history.append(
            float(
                intra_loss.item()
            )
        )

        # =====================================================================
        # Full cross-context
        # =====================================================================

        full_model.train()

        full_optimizer.zero_grad(
            set_to_none=True
        )

        full_result = (
            forward_objective(
                model=full_model,
                bundle=bundle,
                example=example,
                mode="full",
            )
        )

        full_loss = (
            full_result[
                "loss"
            ]
        )

        full_loss.backward()

        if not gradients_finite(
            full_model
        ):
            raise RuntimeError(
                "Non-finite Full gradient."
            )

        full_optimizer.step()
        full_scheduler.step()

        full_history.append(
            float(
                full_loss.item()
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
                len(intra_history),
            )

            intra_ma = float(
                np.mean(
                    intra_history[
                        -window:
                    ]
                )
            )

            full_ma = float(
                np.mean(
                    full_history[
                        -window:
                    ]
                )
            )

            print(
                f"Step {step:4d} | "
                f"PPI={bundle.ppi_id:18s} | "
                f"Intra={float(intra_loss.item()):.4f} "
                f"(MA={intra_ma:.4f}) | "
                f"Full={float(full_loss.item()):.4f} "
                f"(MA={full_ma:.4f})"
            )

        # =====================================================================
        # Validation
        # =====================================================================

        if (
            step % EVAL_EVERY == 0
            or
            step == NUM_STEPS
        ):

            intra_val = evaluate(
                model=intra_model,
                mode="intra",
                val_bundles=val_bundles,
                validation_examples=(
                    validation_examples
                ),
            )

            full_val = evaluate(
                model=full_model,
                mode="full",
                val_bundles=val_bundles,
                validation_examples=(
                    validation_examples
                ),
            )

            if (
                intra_val[
                    "auprc"
                ]
                >
                best_intra_auprc
            ):

                best_intra_auprc = (
                    intra_val[
                        "auprc"
                    ]
                )

                best_intra_step = step

                best_intra_state = (
                    copy.deepcopy(
                        intra_model
                        .state_dict()
                    )
                )

            if (
                full_val[
                    "auprc"
                ]
                >
                best_full_auprc
            ):

                best_full_auprc = (
                    full_val[
                        "auprc"
                    ]
                )

                best_full_step = step

                best_full_state = (
                    copy.deepcopy(
                        full_model
                        .state_dict()
                    )
                )

            print(
                "          VAL | "
                f"Intra "
                f"AUPRC={intra_val['auprc']:.4f} "
                f"AUROC={intra_val['auroc']:.4f} "
                f"ang={intra_val['angle']:.1f}° | "
                f"Full "
                f"AUPRC={full_val['auprc']:.4f} "
                f"AUROC={full_val['auroc']:.4f} "
                f"ang={full_val['angle']:.1f}°"
            )

    # =========================================================================
    # Restore independently selected best checkpoints
    # =========================================================================

    intra_model.load_state_dict(
        best_intra_state
    )

    full_model.load_state_dict(
        best_full_state
    )

    best_intra = evaluate(
        model=intra_model,
        mode="intra",
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    best_full = evaluate(
        model=full_model,
        mode="full",
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    # =========================================================================
    # Final
    # =========================================================================

    auprc_gain = (
        best_full[
            "auprc"
        ]
        -
        best_intra[
            "auprc"
        ]
    )

    auroc_gain = (
        best_full[
            "auroc"
        ]
        -
        best_intra[
            "auroc"
        ]
    )

    angle_gain = (
        best_intra[
            "angle"
        ]
        -
        best_full[
            "angle"
        ]
    )

    full_auprc_wins = 0
    full_auroc_wins = 0
    full_angle_wins = 0

    intra_by_id = {
        item[
            "ppi_id"
        ]:
        item
        for item
        in best_intra[
            "per_ppi"
        ]
    }

    full_by_id = {
        item[
            "ppi_id"
        ]:
        item
        for item
        in best_full[
            "per_ppi"
        ]
    }

    print(
        "\n"
        +
        "=" * 118
    )

    print(
        "V4.1-Test3 Final Comparison"
    )

    print(
        "=" * 118
    )

    print(
        f"Intra best | "
        f"step={best_intra_step:4d} | "
        f"AUPRC={best_intra['auprc']:.4f} | "
        f"AUROC={best_intra['auroc']:.4f} | "
        f"angle={best_intra['angle']:.2f}°"
    )

    print(
        f"Full best  | "
        f"step={best_full_step:4d} | "
        f"AUPRC={best_full['auprc']:.4f} | "
        f"AUROC={best_full['auroc']:.4f} | "
        f"angle={best_full['angle']:.2f}°"
    )

    print(
        f"\nFull - Intra AUPRC : "
        f"{auprc_gain:+.4f}"
    )

    print(
        f"Full - Intra AUROC : "
        f"{auroc_gain:+.4f}"
    )

    print(
        f"Intra - Full angle : "
        f"{angle_gain:+.3f}°"
    )

    print(
        "\nPer-PPI"
    )

    print(
        "-" * 118
    )

    for bundle in val_bundles:

        ppi_id = (
            bundle.ppi_id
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
            full_item[
                "auprc"
            ]
            >
            intra_item[
                "auprc"
            ]
        ):
            full_auprc_wins += 1

        if (
            full_item[
                "auroc"
            ]
            >
            intra_item[
                "auroc"
            ]
        ):
            full_auroc_wins += 1

        if (
            full_item[
                "angle"
            ]
            <
            intra_item[
                "angle"
            ]
        ):
            full_angle_wins += 1

        print(
            f"{ppi_id:18s} | "
            f"Intra "
            f"PR={intra_item['auprc']:.4f} "
            f"ROC={intra_item['auroc']:.4f} "
            f"ang={intra_item['angle']:7.2f}° | "
            f"Full "
            f"PR={full_item['auprc']:.4f} "
            f"ROC={full_item['auroc']:.4f} "
            f"ang={full_item['angle']:7.2f}°"
        )

    print(
        "\nWin counts"
    )

    print(
        "-" * 118
    )

    print(
        f"Full AUPRC wins : "
        f"{full_auprc_wins}/5"
    )

    print(
        f"Full AUROC wins : "
        f"{full_auroc_wins}/5"
    )

    print(
        f"Full angle wins : "
        f"{full_angle_wins}/5"
    )

    # =========================================================================
    # Diagnostic checks
    # =========================================================================

    auprc_improvement_pass = (
        best_full[
            "auprc"
        ]
        >
        best_intra[
            "auprc"
        ]
    )

    majority_auprc_pass = (
        full_auprc_wins
        >=
        3
    )

    auroc_improvement_pass = (
        best_full[
            "auroc"
        ]
        >
        best_intra[
            "auroc"
        ]
    )

    print(
        "\nChecks"
    )

    print(
        "-" * 118
    )

    checks = [
        (
            "V4.1-3A Full improves held-out AUPRC",
            auprc_improvement_pass,
        ),

        (
            "V4.1-3B Full AUPRC wins >=3/5 PPIs",
            majority_auprc_pass,
        ),

        (
            "V4.1-3C Full improves held-out AUROC",
            auroc_improvement_pass,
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
        "The primary question is whether Full consistently improves AUPRC "
        "over Intra-only. A positive result would show incremental predictive "
        "value from the remaining cross-chain interaction context."
    )

    print(
        "This experiment still does NOT rule out distance-related shortcuts; "
        "distance-matched non-edge controls are the next validation step if "
        "a cross-context signal is observed."
    )


if __name__ == "__main__":
    main()