"""
PAIR-3D v4.1
Cross-relation Shuffle Control
===============================================================================

Purpose
-------------------------------------------------------------------------------

Destroy the correct cross-chain geometric relations while preserving:

    - node set
    - edge_index
    - node degree
    - number of cross edges
    - target-edge deletion
    - intra-chain geometry

Cross-edge geometry is shuffled at the PHYSICAL PAIR level so that the
two directed edges belonging to one A-B physical pair stay paired.

This avoids changing degree/connectivity and specifically tests whether
correct cross-chain geometric relations contribute useful information.
"""

from __future__ import annotations

import copy
import random

import torch


def clone_batch(batch):
    """
    Clone a graph batch while preserving its Python type whenever possible.
    """

    result = copy.copy(
        batch
    )

    result.amino_acid_index = (
        batch.amino_acid_index.clone()
    )

    result.edge_index = (
        batch.edge_index.clone()
    )

    result.edge_geometry = (
        batch.edge_geometry.clone()
    )

    result.edge_type = (
        batch.edge_type.clone()
    )

    return result


def get_cross_directed_edges(
    *,
    edge_index,
    len_a,
):
    """
    Return indices of directed A<->B edges.
    """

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

    source_is_a = (
        source
        <
        len_a
    )

    destination_is_a = (
        destination
        <
        len_a
    )

    cross_mask = (
        source_is_a
        !=
        destination_is_a
    )

    return torch.nonzero(
        cross_mask,
        as_tuple=False,
    ).flatten()


def group_physical_cross_pairs(
    *,
    edge_index,
    len_a,
):
    """
    Group the two directed edges belonging to one physical A-B pair.

    Returns
    -------
    list[(edge_ab, edge_ba)]

    where edge_ab is A -> B and edge_ba is B -> A.
    """

    cross_edges = (
        get_cross_directed_edges(
            edge_index=edge_index,
            len_a=len_a,
        )
    )

    lookup = {}

    for edge_tensor in cross_edges:

        edge_id = int(
            edge_tensor.item()
        )

        source = int(
            edge_index[
                0,
                edge_id,
            ].item()
        )

        destination = int(
            edge_index[
                1,
                edge_id,
            ].item()
        )

        if (
            source < len_a
            and
            destination >= len_a
        ):

            node_a = source
            node_b = destination
            direction = "ab"

        elif (
            source >= len_a
            and
            destination < len_a
        ):

            node_a = destination
            node_b = source
            direction = "ba"

        else:

            raise AssertionError(
                "Expected a cross-chain edge."
            )

        key = (
            node_a,
            node_b,
        )

        if key not in lookup:

            lookup[
                key
            ] = {}

        lookup[
            key
        ][
            direction
        ] = edge_id

    physical_pairs = []

    for key, value in lookup.items():

        if (
            "ab" not in value
            or
            "ba" not in value
        ):

            raise AssertionError(
                f"Physical cross pair {key} does not have "
                f"both directed edges."
            )

        physical_pairs.append(
            (
                value["ab"],
                value["ba"],
            )
        )

    return physical_pairs


def shuffle_cross_relation_geometry(
    *,
    corrupted_batch,
    len_a,
    seed,
):
    """
    Shuffle cross-edge geometry between physical A-B pairs.

    Important
    -----------------------------------------------------------------------

    edge_index is NOT modified.

    Therefore every node retains exactly the same intra/cross degree.

    For each physical pair p:

        geometry_AB(p)
        geometry_BA(p)

    is replaced by the corresponding two geometries from another physical
    pair q.

    Thus AB/BA directional consistency from the donor pair is preserved,
    while correct endpoint<->geometry correspondence is destroyed.
    """

    shuffled_batch = clone_batch(
        corrupted_batch
    )

    physical_pairs = (
        group_physical_cross_pairs(
            edge_index=(
                corrupted_batch.edge_index
            ),
            len_a=len_a,
        )
    )

    num_pairs = len(
        physical_pairs
    )

    if num_pairs < 2:

        raise RuntimeError(
            "Need at least two remaining physical cross pairs "
            "for relation shuffling."
        )

    rng = random.Random(
        seed
    )

    permutation = list(
        range(
            num_pairs
        )
    )

    # -------------------------------------------------------------------------
    # Try to create a derangement so no pair keeps its own geometry.
    # -------------------------------------------------------------------------

    for _ in range(
        100
    ):

        rng.shuffle(
            permutation
        )

        if all(
            permutation[index]
            !=
            index
            for index
            in range(
                num_pairs
            )
        ):

            break

    else:

        # Deterministic cyclic fallback.
        permutation = list(
            range(
                1,
                num_pairs
            )
        ) + [0]

    original_geometry = (
        corrupted_batch
        .edge_geometry
        .clone()
    )

    for target_index, donor_index in enumerate(
        permutation
    ):

        (
            target_ab,
            target_ba,
        ) = physical_pairs[
            target_index
        ]

        (
            donor_ab,
            donor_ba,
        ) = physical_pairs[
            donor_index
        ]

        shuffled_batch.edge_geometry[
            target_ab
        ] = (
            original_geometry[
                donor_ab
            ]
        )

        shuffled_batch.edge_geometry[
            target_ba
        ] = (
            original_geometry[
                donor_ba
            ]
        )

    return (
        shuffled_batch,
        physical_pairs,
        permutation,
    )