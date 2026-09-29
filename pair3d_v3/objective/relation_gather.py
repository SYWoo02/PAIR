"""
Helper functions for gathering canonical relation inputs
for selected physical cross pairs.

Masking된 pair만 골라 canonical relation을 만듦
"""

from __future__ import annotations

import torch


def gather_masked_relation_inputs(
    graph,
    masked_pair_ids: torch.Tensor,
    edge_ab_indices: torch.Tensor,
    edge_ba_indices: torch.Tensor,
    len_a: int,
    output_a,
    output_b,
    output_i,
):
    """
    masking된 physical pair에 대해
    CanonicalRelationEncoder 입력을 수집한다.

    graph:
        Interface GraphView

    output_a:
        Chain A encoder output

    output_b:
        Chain B encoder output

    output_i:
        CORRUPTED Interface encoder output
    """

    device = (
        output_i.node_states.device
    )

    edge_pair_id = torch.as_tensor(
        graph.edge_pair_id,
        dtype=torch.long,
        device=device,
    )

    node_a_indices = []
    node_b_global_indices = []

    for pair_id_tensor in masked_pair_ids:

        pair_id = int(
            pair_id_tensor.item()
        )

        pair_edge_indices = torch.nonzero(
            edge_pair_id
            ==
            pair_id,
            as_tuple=False,
        ).flatten()

        found_a = None
        found_b = None

        for edge_idx_tensor in pair_edge_indices:

            edge_idx = int(
                edge_idx_tensor.item()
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

            if (
                source_is_a
                and
                not target_is_a
            ):
                found_a = source
                found_b = target
                break

            if (
                not source_is_a
                and
                target_is_a
            ):
                found_a = target
                found_b = source
                break

        if (
            found_a is None
            or
            found_b is None
        ):
            raise AssertionError(
                f"Could not resolve endpoints "
                f"for pair_id={pair_id}"
            )

        node_a_indices.append(
            found_a
        )

        node_b_global_indices.append(
            found_b
        )

    node_a_indices = torch.tensor(
        node_a_indices,
        dtype=torch.long,
        device=device,
    )

    node_b_global_indices = torch.tensor(
        node_b_global_indices,
        dtype=torch.long,
        device=device,
    )

    node_b_local_indices = (
        node_b_global_indices
        -
        len_a
    )

    edge_ab = (
        output_i.edge_states[
            edge_ab_indices
        ]
    )

    edge_ba = (
        output_i.edge_states[
            edge_ba_indices
        ]
    )

    h_a_interface = (
        output_i.node_states[
            node_a_indices
        ]
    )

    h_b_interface = (
        output_i.node_states[
            node_b_global_indices
        ]
    )

    h_a_chain = (
        output_a.node_states[
            node_a_indices
        ]
    )

    h_b_chain = (
        output_b.node_states[
            node_b_local_indices
        ]
    )

    return (
        edge_ab,
        edge_ba,
        h_a_interface,
        h_b_interface,
        h_a_chain,
        h_b_chain,
    )