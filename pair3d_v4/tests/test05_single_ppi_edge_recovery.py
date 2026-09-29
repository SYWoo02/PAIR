"""
PAIR-3D v4.1
V4.1-Test2 / Repository Test05
Single-PPI Cross-edge Recovery Overfit
===============================================================================

Purpose
-------------------------------------------------------------------------------

Verify that the new topology-denoising objective is optimizable.

This is NOT a generalization experiment.

One PPI is repeatedly presented with:

    1. fixed deleted physical cross edges = positives
    2. endpoint-recombined non-edges      = hard negatives
    3. Direction targets for positives

Loss:

    L = L_edge + lambda_direction * L_direction

Edge task:
    BCEWithLogits

Direction:
    cosine loss for A->B and B->A

Critical negative control
-------------------------------------------------------------------------------

Negatives are constructed preferentially from the SAME endpoint residue set
as the deleted positives.

Therefore the classifier cannot simply distinguish:

    "residue touched by deletion"

from

    "residue not touched by deletion"

because positive and negative examples reuse the same endpoints.
"""

from __future__ import annotations

import math
import random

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

MASK_RATIO = 0.15

NUM_STEPS = 1500

LR = 1e-3

WEIGHT_DECAY = 0.0

LAMBDA_DIRECTION = 1.0

PRINT_EVERY = 100

# Optimization-sanity criteria only.
TARGET_AUROC = 0.95
TARGET_AUPRC = 0.95
TARGET_DIRECTION_ANGLE = 20.0


# =============================================================================
# Dataset
# =============================================================================

def load_small_dataset(
    device,
):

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
# Reproducibility
# =============================================================================

def set_seed(
    seed,
):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# =============================================================================
# Clean cross-edge set
# =============================================================================

def build_physical_cross_pair_set(
    bundle,
):
    """
    Return undirected physical pairs normalized as:

        (node_A, node_B)

    where:

        node_A < len_a
        node_B >= len_a
    """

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
            record[
                "edge_ab"
            ]
        )

        source = int(
            edge_index[
                0,
                edge_ab,
            ].item()
        )

        destination = int(
            edge_index[
                1,
                edge_ab,
            ].item()
        )

        if (
            source < bundle.len_a
            and
            destination >= bundle.len_a
        ):

            node_a = source
            node_b = destination

        elif (
            destination < bundle.len_a
            and
            source >= bundle.len_a
        ):

            node_a = destination
            node_b = source

        else:

            raise AssertionError(
                "Cross pair does not connect Chain A and Chain B."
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

def extract_deleted_positive_endpoints(
    bundle,
    deletion,
):
    """
    Determine Chain-A and Chain-B endpoint indices for every deleted
    physical pair using the clean graph.
    """

    clean_edge_index = (
        bundle
        .batch_i
        .edge_index
    )

    nodes_a = []

    nodes_b = []

    for edge_ab_tensor in (
        deletion
        .edge_ab_indices
    ):

        edge_id = int(
            edge_ab_tensor.item()
        )

        source = int(
            clean_edge_index[
                0,
                edge_id,
            ].item()
        )

        destination = int(
            clean_edge_index[
                1,
                edge_id,
            ].item()
        )

        if (
            source < bundle.len_a
            and
            destination >= bundle.len_a
        ):

            node_a = source
            node_b = destination

        elif (
            destination < bundle.len_a
            and
            source >= bundle.len_a
        ):

            node_a = destination
            node_b = source

        else:

            raise AssertionError(
                "Deleted pair does not connect Chain A and Chain B."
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

def build_endpoint_recombined_negatives(
    *,
    bundle,
    positive_nodes_a,
    positive_nodes_b,
    num_negatives,
    seed,
):
    """
    Construct non-edge A-B pairs preferentially using the same endpoint
    residue sets as the deleted positives.

    Candidate:

        A endpoint from deleted positive set
        B endpoint from deleted positive set

    Existing physical cross edges are forbidden.

    This is a topology-matched hard-negative control. It is NOT yet explicitly
    C-alpha-distance matched; distance-matching will be evaluated in the
    held-out experiment once this objective passes optimization sanity.
    """

    true_pairs = (
        build_physical_cross_pair_set(
            bundle
        )
    )

    candidates = []

    seen = set()

    for node_a in positive_nodes_a:

        for node_b in positive_nodes_b:

            pair = (
                int(node_a),
                int(node_b),
            )

            if pair in true_pairs:
                continue

            if pair in seen:
                continue

            seen.add(
                pair
            )

            candidates.append(
                pair
            )

    if len(candidates) == 0:

        raise RuntimeError(
            "No endpoint-recombined negative pairs available."
        )

    rng = np.random.default_rng(
        seed
    )

    rng.shuffle(
        candidates
    )

    # Prefer balanced 1:1 positives:negatives.
    # If the unique recombined pool is smaller, use all available negatives.
    chosen = candidates[
        :min(
            num_negatives,
            len(candidates),
        )
    ]

    return chosen


# =============================================================================
# Metrics
# =============================================================================

def binary_auroc(
    labels,
    scores,
):
    """
    Exact pairwise AUROC.

    Appropriate here because the overfit set is tiny.
    """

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

        return float(
            "nan"
        )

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
    """
    Average precision / AUPRC for binary labels.
    """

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

    sorted_labels = (
        labels[
            order
        ]
    )

    num_positive = int(
        sorted_labels.sum()
    )

    if num_positive == 0:

        return float(
            "nan"
        )

    cumulative_positive = np.cumsum(
        sorted_labels
    )

    ranks = np.arange(
        1,
        len(
            sorted_labels
        )
        +
        1,
    )

    precision = (
        cumulative_positive
        /
        ranks
    )

    return float(
        (
            precision
            *
            sorted_labels
        )
        .sum()
        /
        num_positive
    )


# =============================================================================
# Direction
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

    angle = torch.acos(
        cosine
    )

    return (
        angle
        *
        180.0
        /
        math.pi
    )


# =============================================================================
# Forward
# =============================================================================

def forward_objective(
    *,
    model,
    bundle,
    deletion,
    positive_nodes_a,
    positive_nodes_b,
    negative_pairs,
):

    output = model.encode(
        deletion.corrupted_batch
    )

    node_states = (
        output
        .node_states
    )

    device = (
        node_states
        .device
    )

    positive_a = torch.tensor(
        positive_nodes_a,
        dtype=torch.long,
        device=device,
    )

    positive_b = torch.tensor(
        positive_nodes_b,
        dtype=torch.long,
        device=device,
    )

    negative_a = torch.tensor(
        [
            pair[
                0
            ]
            for pair in negative_pairs
        ],
        dtype=torch.long,
        device=device,
    )

    negative_b = torch.tensor(
        [
            pair[
                1
            ]
            for pair in negative_pairs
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
    # Direction — positive deleted pairs only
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

    loss_ab = (
        direction_cosine_loss(
            prediction_ab,
            deletion.target_direction_ab,
        )
    )

    loss_ba = (
        direction_cosine_loss(
            prediction_ba,
            deletion.target_direction_ba,
        )
    )

    direction_loss = (
        0.5
        *
        (
            loss_ab
            +
            loss_ba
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
            direction_angle_degrees(
                prediction_ab,
                deletion.target_direction_ab,
            ),

            direction_angle_degrees(
                prediction_ba,
                deletion.target_direction_ba,
            ),
        ],
        dim=0,
    )

    mean_angle = float(
        angles
        .mean()
        .item()
    )

    median_angle = float(
        angles
        .median()
        .item()
    )

    return {
        "total_loss":
            total_loss,

        "edge_loss":
            edge_loss,

        "direction_loss":
            direction_loss,

        "auroc":
            auroc,

        "auprc":
            auprc,

        "mean_angle":
            mean_angle,

        "median_angle":
            median_angle,

        "positive_logits":
            positive_logits,

        "negative_logits":
            negative_logits,
    }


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
        "=" * 110
    )

    print(
        "PAIR-3D v4.1 — V4.1-Test2: "
        "Single-PPI Cross-edge Recovery Overfit"
    )

    print(
        "=" * 110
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

    bundle = (
        train_bundles[
            0
        ]
    )

    print(
        f"Test PPI: {bundle.ppi_id}"
    )

    # =========================================================================
    # Fixed topology corruption
    # =========================================================================

    deletion = delete_physical_cross_edges(
        bundle=bundle,
        mask_ratio=MASK_RATIO,
        seed=SEED,
    )

    (
        positive_nodes_a,
        positive_nodes_b,
    ) = extract_deleted_positive_endpoints(
        bundle,
        deletion,
    )

    num_positive = len(
        positive_nodes_a
    )

    negative_pairs = (
        build_endpoint_recombined_negatives(
            bundle=bundle,

            positive_nodes_a=(
                positive_nodes_a
            ),

            positive_nodes_b=(
                positive_nodes_b
            ),

            num_negatives=(
                num_positive
            ),

            seed=(
                SEED
                +
                1000
            ),
        )
    )

    num_negative = len(
        negative_pairs
    )

    print(
        "\nTraining set"
    )

    print(
        "-" * 110
    )

    print(
        f"Deleted positives       : "
        f"{num_positive}"
    )

    print(
        f"Endpoint hard negatives : "
        f"{num_negative}"
    )

    print(
        f"Positive:negative       : "
        f"{num_positive}:{num_negative}"
    )

    if num_negative < 2:

        raise RuntimeError(
            "Insufficient hard negatives."
        )

    positive_endpoints = set(
        zip(
            positive_nodes_a,
            positive_nodes_b,
        )
    )

    true_pairs = (
        build_physical_cross_pair_set(
            bundle
        )
    )

    negative_valid_pass = all(
        pair not in true_pairs
        for pair in negative_pairs
    )

    negative_a_set = {
        pair[0]
        for pair in negative_pairs
    }

    negative_b_set = {
        pair[1]
        for pair in negative_pairs
    }

    positive_a_set = set(
        positive_nodes_a
    )

    positive_b_set = set(
        positive_nodes_b
    )

    a_endpoint_overlap = (
        len(
            negative_a_set
            &
            positive_a_set
        )
        /
        max(
            1,
            len(
                negative_a_set
            ),
        )
    )

    b_endpoint_overlap = (
        len(
            negative_b_set
            &
            positive_b_set
        )
        /
        max(
            1,
            len(
                negative_b_set
            ),
        )
    )

    print(
        f"Negative validity       : "
        f"{negative_valid_pass}"
    )

    print(
        f"A endpoint reuse        : "
        f"{100.0 * a_endpoint_overlap:.1f}%"
    )

    print(
        f"B endpoint reuse        : "
        f"{100.0 * b_endpoint_overlap:.1f}%"
    )

    # =========================================================================
    # Model
    # =========================================================================

    geometric_encoder = (
        SharedGeometricEncoder()
    )

    model = (
        CrossEdgeRecoveryModel(
            geometric_encoder=(
                geometric_encoder
            ),

            hidden_dim=128,
        )
        .to(
            device
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    # =========================================================================
    # Initial state
    # =========================================================================

    model.eval()

    with torch.no_grad():

        initial = (
            forward_objective(
                model=model,
                bundle=bundle,
                deletion=deletion,
                positive_nodes_a=positive_nodes_a,
                positive_nodes_b=positive_nodes_b,
                negative_pairs=negative_pairs,
            )
        )

    print(
        "\nInitial"
    )

    print(
        "-" * 110
    )

    print(
        f"Total loss     : "
        f"{float(initial['total_loss'].item()):.6f}"
    )

    print(
        f"Edge BCE       : "
        f"{float(initial['edge_loss'].item()):.6f}"
    )

    print(
        f"Direction loss : "
        f"{float(initial['direction_loss'].item()):.6f}"
    )

    print(
        f"AUROC          : "
        f"{initial['auroc']:.4f}"
    )

    print(
        f"AUPRC          : "
        f"{initial['auprc']:.4f}"
    )

    print(
        f"Mean angle     : "
        f"{initial['mean_angle']:.3f}°"
    )

    print(
        f"Median angle   : "
        f"{initial['median_angle']:.3f}°"
    )

    # =========================================================================
    # Train
    # =========================================================================

    print(
        "\nTraining"
    )

    print(
        "-" * 110
    )

    final = None

    for step in range(
        1,
        NUM_STEPS
        +
        1,
    ):

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        result = forward_objective(
            model=model,
            bundle=bundle,
            deletion=deletion,
            positive_nodes_a=positive_nodes_a,
            positive_nodes_b=positive_nodes_b,
            negative_pairs=negative_pairs,
        )

        loss = (
            result[
                "total_loss"
            ]
        )

        loss.backward()

        # ---------------------------------------------------------------------
        # Finite gradient sanity
        # ---------------------------------------------------------------------

        gradients_finite = True

        for parameter in model.parameters():

            if parameter.grad is None:
                continue

            if not torch.isfinite(
                parameter.grad
            ).all():

                gradients_finite = False
                break

        if not gradients_finite:

            raise RuntimeError(
                "Non-finite gradient encountered."
            )

        optimizer.step()

        final = result

        if (
            step == 1
            or
            step % PRINT_EVERY == 0
        ):

            print(
                f"Step {step:4d} | "
                f"total={float(result['total_loss'].item()):.5f} | "
                f"BCE={float(result['edge_loss'].item()):.5f} | "
                f"Dir={float(result['direction_loss'].item()):.5f} | "
                f"AUROC={result['auroc']:.4f} | "
                f"AUPRC={result['auprc']:.4f} | "
                f"angle={result['mean_angle']:.2f}°"
            )

    # =========================================================================
    # Final eval AFTER final optimizer update
    # =========================================================================

    model.eval()

    with torch.no_grad():

        final = forward_objective(
            model=model,
            bundle=bundle,
            deletion=deletion,
            positive_nodes_a=positive_nodes_a,
            positive_nodes_b=positive_nodes_b,
            negative_pairs=negative_pairs,
        )

    print(
        "\n"
        +
        "=" * 110
    )

    print(
        "Final"
    )

    print(
        "=" * 110
    )

    print(
        f"Total loss     : "
        f"{float(final['total_loss'].item()):.8f}"
    )

    print(
        f"Edge BCE       : "
        f"{float(final['edge_loss'].item()):.8f}"
    )

    print(
        f"Direction loss : "
        f"{float(final['direction_loss'].item()):.8f}"
    )

    print(
        f"AUROC          : "
        f"{final['auroc']:.6f}"
    )

    print(
        f"AUPRC          : "
        f"{final['auprc']:.6f}"
    )

    print(
        f"Mean angle     : "
        f"{final['mean_angle']:.4f}°"
    )

    print(
        f"Median angle   : "
        f"{final['median_angle']:.4f}°"
    )

    positive_probability = torch.sigmoid(
        final[
            "positive_logits"
        ]
    )

    negative_probability = torch.sigmoid(
        final[
            "negative_logits"
        ]
    )

    print(
        f"Mean P(edge) positives : "
        f"{float(positive_probability.mean().item()):.6f}"
    )

    print(
        f"Mean P(edge) negatives : "
        f"{float(negative_probability.mean().item()):.6f}"
    )

    # =========================================================================
    # Checks
    # =========================================================================

    edge_overfit_pass = (
        final[
            "auroc"
        ]
        >=
        TARGET_AUROC
        and
        final[
            "auprc"
        ]
        >=
        TARGET_AUPRC
    )

    direction_overfit_pass = (
        final[
            "mean_angle"
        ]
        <=
        TARGET_DIRECTION_ANGLE
    )

    loss_reduced_pass = (
        float(
            final[
                "total_loss"
            ]
            .item()
        )
        <
        float(
            initial[
                "total_loss"
            ]
            .item()
        )
    )

    print(
        "\nChecks"
    )

    print(
        "-" * 110
    )

    print(
        "[V4.1-2A Hard negatives are true non-edges] "
        +
        (
            "PASS"
            if negative_valid_pass
            else
            "FAIL"
        )
    )

    print(
        "[V4.1-2B Total objective decreases] "
        +
        (
            "PASS"
            if loss_reduced_pass
            else
            "FAIL"
        )
    )

    print(
        "[V4.1-2C Edge recovery overfits "
        "(AUROC/AUPRC >= 0.95)] "
        +
        (
            "PASS"
            if edge_overfit_pass
            else
            "FAIL"
        )
    )

    print(
        "[V4.1-2D Direction overfits "
        "(mean angle <= 20 deg)] "
        +
        (
            "PASS"
            if direction_overfit_pass
            else
            "FAIL"
        )
    )

    overall_pass = (
        negative_valid_pass
        and
        loss_reduced_pass
        and
        edge_overfit_pass
        and
        direction_overfit_pass
    )

    print(
        "\n"
        +
        (
            "V4.1-Test2 OVERALL: PASS"
            if overall_pass
            else
            "V4.1-Test2 OVERALL: FAIL"
        )
    )

    print(
        "\nImportant:"
    )

    print(
        "PASS only establishes that the deleted-edge recovery objective "
        "can be optimized on one fixed PPI."
    )

    print(
        "It is NOT evidence of held-out generalization or transferable "
        "interface representation quality."
    )


if __name__ == "__main__":
    main()