"""
PAIR-3D Objective 1
Masked Canonical Cross-Geometry Reconstruction (MCGR)

목적
===============================================================================

일부 physical cross-chain residue pair의 geometry를 가린 뒤,
주변 interface context를 이용해 canonical relation r_ij를 만들고,
원래 clean cross-pair geometry를 복원한다.

한 physical pair:

    A_i -> B_j
    B_j -> A_i

에 대해 두 directed geometry를 동시에 mask한다.

Clean target은 canonical relation의 symmetry와 일관되도록

    t_ij =
        [
            g_ab + g_ba
            |
            |g_ab - g_ba|
        ]

로 정의한다.

현재 directed geometry dim = 28이므로

    target dim = 56
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pair3d_v3.data.graph_builder import (
    EDGE_TYPE_CROSS,
)

from pair3d_v3.model.tensorize import (
    GraphTensorBatch,
)


GEOMETRY_DIM = 28
TARGET_DIM = 56
RELATION_DIM = 128


@dataclass(frozen=True)
class MaskedGeometryBatch:
    """
    geometry masking 결과.

    corrupted_batch:
        selected physical cross pair의 두 directed geometry가
        zero vector로 대체된 Interface batch.

    masked_pair_ids:
        선택된 physical pair ID.

    edge_ab_indices / edge_ba_indices:
        각 physical pair에 대응하는 두 directed edge index.

    clean_targets:
        [M, 56] canonical clean geometry target.
    """

    corrupted_batch: GraphTensorBatch

    masked_pair_ids: torch.Tensor

    edge_ab_indices: torch.Tensor
    edge_ba_indices: torch.Tensor

    clean_targets: torch.Tensor


class CrossGeometryDecoder(nn.Module):
    """
    canonical relation token r_ij에서
    canonical clean geometry target을 복원한다.

        128 -> 256 -> 56
    """

    def __init__(
        self,
        relation_dim: int = RELATION_DIM,
        hidden_dim: int = 256,
        target_dim: int = TARGET_DIM,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                relation_dim,
                hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                hidden_dim,
                target_dim,
            ),
        )

    def forward(
        self,
        relation_tokens: torch.Tensor,
    ) -> torch.Tensor:

        return self.net(
            relation_tokens
        )


def canonical_geometry_target(
    geometry_ab: torch.Tensor,
    geometry_ba: torch.Tensor,
) -> torch.Tensor:
    """
    두 directional geometry를 하나의 canonical target으로 만든다.

    input:
        geometry_ab : [..., 28]
        geometry_ba : [..., 28]

    output:
        [..., 56]

    정의:

        [
            g_ab + g_ba
            |
            |g_ab - g_ba|
        ]

    endpoint order swap에 invariant하다.
    """

    if geometry_ab.shape != geometry_ba.shape:
        raise ValueError(
            "geometry shape mismatch: "
            f"{tuple(geometry_ab.shape)} vs "
            f"{tuple(geometry_ba.shape)}"
        )

    return torch.cat(
        [
            geometry_ab + geometry_ba,
            torch.abs(
                geometry_ab - geometry_ba
            ),
        ],
        dim=-1,
    )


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


def mask_physical_cross_pairs(
    graph,
    batch_i: GraphTensorBatch,
    len_a: int,
    mask_ratio: float = 0.15,
    seed: int = 42,
) -> MaskedGeometryBatch:
    """
    physical cross pair 단위로 geometry를 mask한다.

    중요:
        pair가 선택되면 A->B / B->A geometry를 모두 mask한다.

    첫 구현에서는 masked geometry를 zero vector로 대체한다.

    topology와 edge_type은 유지한다.

    따라서 모델은

        "이 pair가 cross relation이라는 사실"

    은 알고 있지만,

        distance
        direction
        relative orientation

    정보는 직접 볼 수 없다.
    """

    if not (
        0.0
        <
        mask_ratio
        <=
        1.0
    ):
        raise ValueError(
            f"mask_ratio must be in (0, 1], "
            f"got {mask_ratio}"
        )

    records = extract_cross_pair_edges(
        graph=graph,
        len_a=len_a,
    )

    num_pairs = len(
        records
    )

    if num_pairs == 0:
        raise ValueError(
            "No cross physical pairs found."
        )

    num_masked = max(
        1,
        int(
            round(
                num_pairs
                *
                mask_ratio
            )
        ),
    )

    num_masked = min(
        num_masked,
        num_pairs,
    )

    rng = np.random.default_rng(
        seed
    )

    selected_indices = rng.choice(
        num_pairs,
        size=num_masked,
        replace=False,
    )

    selected_indices = np.sort(
        selected_indices
    )

    selected_records = [
        records[
            int(idx)
        ]
        for idx in selected_indices
    ]

    device = (
        batch_i.edge_geometry.device
    )

    edge_ab_indices = torch.tensor(
        [
            record["edge_ab"]
            for record in selected_records
        ],
        dtype=torch.long,
        device=device,
    )

    edge_ba_indices = torch.tensor(
        [
            record["edge_ba"]
            for record in selected_records
        ],
        dtype=torch.long,
        device=device,
    )

    pair_ids = torch.tensor(
        [
            record["pair_id"]
            for record in selected_records
        ],
        dtype=torch.long,
        device=device,
    )

    # -------------------------------------------------------------------------
    # Clean target는 corruption 전에 만든다.
    # -------------------------------------------------------------------------

    geometry_ab_clean = (
        batch_i.edge_geometry[
            edge_ab_indices
        ]
    )

    geometry_ba_clean = (
        batch_i.edge_geometry[
            edge_ba_indices
        ]
    )

    clean_targets = (
        canonical_geometry_target(
            geometry_ab_clean,
            geometry_ba_clean,
        )
    )

    # -------------------------------------------------------------------------
    # Corruption
    # -------------------------------------------------------------------------

    corrupted_geometry = (
        batch_i.edge_geometry.clone()
    )

    corrupted_geometry[
        edge_ab_indices
    ] = 0.0

    corrupted_geometry[
        edge_ba_indices
    ] = 0.0

    corrupted_batch = GraphTensorBatch(
        amino_acid_index=(
            batch_i.amino_acid_index.clone()
        ),
        edge_index=(
            batch_i.edge_index.clone()
        ),
        edge_geometry=corrupted_geometry,
        edge_type=(
            batch_i.edge_type.clone()
        ),
    )

    return MaskedGeometryBatch(
        corrupted_batch=corrupted_batch,
        masked_pair_ids=pair_ids,
        edge_ab_indices=edge_ab_indices,
        edge_ba_indices=edge_ba_indices,
        clean_targets=clean_targets,
    )


def masked_geometry_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """
    1차 구현에서는 simple MSE 사용.
    """

    if predictions.shape != targets.shape:
        raise ValueError(
            f"Prediction/target shape mismatch: "
            f"{tuple(predictions.shape)} vs "
            f"{tuple(targets.shape)}"
        )

    return F.mse_loss(
        predictions,
        targets,
    )