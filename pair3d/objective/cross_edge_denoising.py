"""
PAIR-3D v4.1
Cross-edge Denoising Utilities
===============================================================================

Core idea
-------------------------------------------------------------------------------

For selected physical cross-chain pairs:

    (i,j)

remove BOTH directed graph edges:

    i -> j
    j -> i

from the encoder input.

This is fundamentally different from geometry masking:

    OLD:
        edge remains
        Direction or geometry component = 0

    NEW:
        edge itself is absent from message passing

The original clean graph is preserved and can be used to define targets.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import List

import numpy as np
import torch

from pair3d.data.graph_builder import EDGE_TYPE_CROSS
from pair3d.model.tensorize import GraphTensorBatch

def extract_cross_pair_edges(
    graph,
    len_a: int,
):
    """
    Interface GraphView에서 physical cross pair마다

        pair_id
        A -> B edge index
        B -> A edge index

    를 추출한다.

    node_partners encoding에 의존하지 않는다.

    Interface indexing:

        A : [0, len_a)
        B : [len_a, N)
    """

    edge_type = np.asarray(
        graph.edge_type
    )

    edge_pair_id = np.asarray(
        graph.edge_pair_id
    )

    cross_edge_indices = np.flatnonzero(
        edge_type
        ==
        EDGE_TYPE_CROSS
    )

    pair_ids = np.unique(
        edge_pair_id[
            cross_edge_indices
        ]
    )

    records = []

    for pair_id in pair_ids:

        pair_id = int(
            pair_id
        )

        indices = np.flatnonzero(
            (
                edge_pair_id
                ==
                pair_id
            )
            &
            (
                edge_type
                ==
                EDGE_TYPE_CROSS
            )
        )

        if len(indices) != 2:
            raise AssertionError(
                f"cross pair {pair_id}: "
                f"directed edge count="
                f"{len(indices)}, expected=2"
            )

        edge_ab = None
        edge_ba = None

        node_a = None
        node_b = None

        for edge_idx in indices:

            edge_idx = int(
                edge_idx
            )

            source = int(
                graph.edge_index[
                    0,
                    edge_idx
                ]
            )

            target = int(
                graph.edge_index[
                    1,
                    edge_idx
                ]
            )

            source_is_a = (
                source < len_a
            )

            target_is_a = (
                target < len_a
            )

            # A -> B
            if (
                source_is_a
                and
                not target_is_a
            ):
                edge_ab = edge_idx
                current_a = source
                current_b = target

            # B -> A
            elif (
                not source_is_a
                and
                target_is_a
            ):
                edge_ba = edge_idx
                current_a = target
                current_b = source

            else:
                raise AssertionError(
                    f"pair {pair_id} is not cross-chain: "
                    f"{source}->{target}"
                )

            if node_a is None:

                node_a = current_a
                node_b = current_b

            else:

                if (
                    node_a != current_a
                    or
                    node_b != current_b
                ):
                    raise AssertionError(
                        f"pair {pair_id}: "
                        "directional edges do not share "
                        "the same physical endpoints"
                    )

        if (
            edge_ab is None
            or
            edge_ba is None
        ):
            raise AssertionError(
                f"pair {pair_id}: "
                f"A->B={edge_ab}, B->A={edge_ba}"
            )

        records.append(
            {
                "pair_id": pair_id,
                "node_a": int(node_a),
                "node_b": int(node_b),
                "edge_ab": int(edge_ab),
                "edge_ba": int(edge_ba),
            }
        )

    records.sort(
        key=lambda x: x["pair_id"]
    )

    return records




# =============================================================================
# Output structure
# =============================================================================

@dataclass
class CrossEdgeDeletionResult:

    corrupted_batch: object

    selected_pair_ids: torch.Tensor

    removed_edge_indices: torch.Tensor

    edge_ab_indices: torch.Tensor

    edge_ba_indices: torch.Tensor

    target_direction_ab: torch.Tensor

    target_direction_ba: torch.Tensor

    keep_mask: torch.Tensor

    old_to_new_edge_index: torch.Tensor


# =============================================================================
# Main deletion function
# =============================================================================

def delete_physical_cross_edges(
    *,
    bundle,
    mask_ratio: float = 0.15,
    seed: int = 42,
) -> CrossEdgeDeletionResult:
    """
    Randomly select physical cross-chain pairs and remove both directed
    edges belonging to every selected pair.

    Parameters
    ----------
    bundle:
        Existing PPI bundle.

    mask_ratio:
        Fraction of PHYSICAL cross pairs to delete.

    seed:
        Deterministic selection seed.

    Returns
    -------
    CrossEdgeDeletionResult

    Notes
    -----
    Target Direction is copied from the CLEAN graph before deletion.

    Direction slices:
        edge_geometry[:, 16:19]
    """

    if not (
        0.0
        <
        mask_ratio
        <=
        1.0
    ):

        raise ValueError(
            "mask_ratio must satisfy 0 < mask_ratio <= 1."
        )

    records = extract_cross_pair_edges(
        graph=bundle.views.interface,
        len_a=bundle.len_a,
    )

    if len(records) == 0:

        raise ValueError(
            f"{bundle.ppi_id}: no physical cross-chain pairs."
        )

    num_selected = max(
        1,
        int(
            round(
                len(records)
                *
                mask_ratio
            )
        ),
    )

    num_selected = min(
        num_selected,
        len(records),
    )

    rng = np.random.default_rng(
        seed
    )

    selected_indices = rng.choice(
        len(records),
        size=num_selected,
        replace=False,
    )

    selected_records = [
        records[
            int(index)
        ]
        for index
        in selected_indices
    ]

    device = (
        bundle
        .batch_i
        .edge_index
        .device
    )

    # -------------------------------------------------------------------------
    # Selected physical pairs
    # -------------------------------------------------------------------------

    selected_pair_ids = torch.tensor(
        [
            int(
                record[
                    "pair_id"
                ]
            )
            for record
            in selected_records
        ],
        dtype=torch.long,
        device=device,
    )

    edge_ab_indices = torch.tensor(
        [
            int(
                record[
                    "edge_ab"
                ]
            )
            for record
            in selected_records
        ],
        dtype=torch.long,
        device=device,
    )

    edge_ba_indices = torch.tensor(
        [
            int(
                record[
                    "edge_ba"
                ]
            )
            for record
            in selected_records
        ],
        dtype=torch.long,
        device=device,
    )

    # -------------------------------------------------------------------------
    # Save Direction targets BEFORE deleting edges.
    # -------------------------------------------------------------------------

    clean_geometry = (
        bundle
        .batch_i
        .edge_geometry
    )

    target_direction_ab = (
        clean_geometry[
            edge_ab_indices,
            16:19,
        ]
        .clone()
    )

    target_direction_ba = (
        clean_geometry[
            edge_ba_indices,
            16:19,
        ]
        .clone()
    )

    # -------------------------------------------------------------------------
    # Directed edge deletion mask
    # -------------------------------------------------------------------------

    num_edges = int(
        bundle
        .batch_i
        .edge_index
        .shape[1]
    )

    keep_mask = torch.ones(
        num_edges,
        dtype=torch.bool,
        device=device,
    )

    keep_mask[
        edge_ab_indices
    ] = False

    keep_mask[
        edge_ba_indices
    ] = False

    removed_edge_indices = torch.cat(
        [
            edge_ab_indices,
            edge_ba_indices,
        ],
        dim=0,
    )

    # -------------------------------------------------------------------------
    # Strong sanity:
    #
    # Every physical target must correspond to TWO distinct directed edges.
    # -------------------------------------------------------------------------

    expected_removed = (
        2
        *
        num_selected
    )

    unique_removed = torch.unique(
        removed_edge_indices
    )

    if (
        unique_removed.numel()
        !=
        expected_removed
    ):

        raise AssertionError(
            "Selected physical pairs do not map to exactly two unique "
            "directed edges each."
        )

    # -------------------------------------------------------------------------
    # Construct corrupted encoder input.
    #
    # IMPORTANT:
    # We explicitly replace the edge tensors consumed by
    # SharedGeometricEncoder.
    # -------------------------------------------------------------------------

    corrupted_batch = copy.copy(
        bundle.batch_i
    )

    corrupted_batch.edge_index = (
        bundle
        .batch_i
        .edge_index[
            :,
            keep_mask,
        ]
        .clone()
    )

    corrupted_batch.edge_geometry = (
        bundle
        .batch_i
        .edge_geometry[
            keep_mask
        ]
        .clone()
    )

    corrupted_batch.edge_type = (
        bundle
        .batch_i
        .edge_type[
            keep_mask
        ]
        .clone()
    )

    # -------------------------------------------------------------------------
    # Mapping:
    #
    # clean edge index -> corrupted edge index
    #
    # Removed edges receive -1.
    # -------------------------------------------------------------------------

    old_to_new_edge_index = torch.full(
        (
            num_edges,
        ),
        -1,
        dtype=torch.long,
        device=device,
    )

    kept_old_indices = torch.nonzero(
        keep_mask,
        as_tuple=False,
    ).flatten()

    old_to_new_edge_index[
        kept_old_indices
    ] = torch.arange(
        kept_old_indices.numel(),
        dtype=torch.long,
        device=device,
    )

    return CrossEdgeDeletionResult(
        corrupted_batch=(
            corrupted_batch
        ),

        selected_pair_ids=(
            selected_pair_ids
        ),

        removed_edge_indices=(
            removed_edge_indices
        ),

        edge_ab_indices=(
            edge_ab_indices
        ),

        edge_ba_indices=(
            edge_ba_indices
        ),

        target_direction_ab=(
            target_direction_ab
        ),

        target_direction_ba=(
            target_direction_ba
        ),

        keep_mask=(
            keep_mask
        ),

        old_to_new_edge_index=(
            old_to_new_edge_index
        ),
    )


# =============================================================================
# Utility: edge tuple set
# =============================================================================

def directed_edge_set(
    edge_index: torch.Tensor,
):
    """
    Convert [2,E] edge_index to a Python set of:

        (source_node, destination_node)
    """

    result = set()

    for edge_id in range(
        edge_index.shape[1]
    ):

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

        result.add(
            (
                source,
                destination,
            )
        )

    return result