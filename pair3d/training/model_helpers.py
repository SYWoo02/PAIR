from __future__ import annotations
import numpy as np
import torch
from pair3d.model.encoder import SharedGeometricEncoder
from pair3d.model.cross_edge_recovery import CrossEdgeRecoveryModel
from pair3d.objective.cross_edge_denoising import extract_cross_pair_edges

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

