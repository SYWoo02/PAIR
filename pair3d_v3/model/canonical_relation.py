"""
PAIR-3D Canonical Interaction Relation

하나의 physical cross-chain residue pair (A_i, B_j)에 대해
두 개의 directed encoder edge state

    e_{i->j}
    e_{j->i}

와 endpoint node states를 이용하여 하나의 canonical relation token

    r_ij

를 생성한다.

정의
===============================================================================

Delta states:

    delta_h_i = h_i^I - h_i^C
    delta_h_j = h_j^I - h_j^C

Symmetric edge feature:

    s_edge_ij =
        [
            e_{i->j} + e_{j->i}
            |
            |e_{i->j} - e_{j->i}|
        ]

Symmetric node feature:

    s_node_ij =
        [
            h_i^I + h_j^I
            |
            |h_i^I - h_j^I|
        ]

Symmetric partner-context differential:

    s_delta_ij =
        [
            delta_h_i + delta_h_j
            |
            |delta_h_i - delta_h_j|
        ]

Final relation:

    z_ij =
        [
            s_edge_ij
            |
            s_node_ij
            |
            s_delta_ij
        ]

    r_ij = phi_R(z_ij)

현재:

    node dim = 128
    edge dim = 128

따라서

    s_edge  : 256
    s_node  : 256
    s_delta : 256

    z_ij    : 768

최종:

    r_ij in R^128


중요
===============================================================================

모든 pair combination이

    x + y
    |x - y|

형태이므로 endpoint order에 invariant하다.

따라서 relation module 자체에 대해

    r(i, j) = r(j, i)

가 성립하도록 설계되어 있다.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


NODE_DIM = 128
EDGE_DIM = 128
RELATION_DIM = 128
RELATION_HIDDEN_DIM = 256


@dataclass(frozen=True)
class CanonicalRelationOutput:
    """
    Canonical relation module 출력.

    relation_tokens:
        [P, 128]

    symmetric_features:
        relation MLP 직전 feature
        [P, 768]
    """

    relation_tokens: torch.Tensor
    symmetric_features: torch.Tensor


def symmetric_pair_feature(
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """
    Pair order invariant feature.

        [x + y || |x - y|]

    x, y:
        [..., D]

    output:
        [..., 2D]
    """

    if x.shape != y.shape:
        raise ValueError(
            f"Shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}"
        )

    return torch.cat(
        [
            x + y,
            torch.abs(x - y),
        ],
        dim=-1,
    )


class CanonicalRelationEncoder(nn.Module):
    """
    physical cross-chain residue pair 하나당
    하나의 canonical interaction relation token을 생성한다.
    """

    def __init__(
        self,
        node_dim: int = NODE_DIM,
        edge_dim: int = EDGE_DIM,
        relation_dim: int = RELATION_DIM,
        hidden_dim: int = RELATION_HIDDEN_DIM,
    ):
        super().__init__()

        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.relation_dim = relation_dim

        input_dim = (
            2 * edge_dim
            +
            2 * node_dim
            +
            2 * node_dim
        )

        self.input_dim = input_dim

        self.relation_mlp = nn.Sequential(
            nn.Linear(
                input_dim,
                hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                hidden_dim,
                relation_dim,
            ),
            nn.LayerNorm(
                relation_dim
            ),
        )

    def build_symmetric_features(
        self,
        edge_ab: torch.Tensor,
        edge_ba: torch.Tensor,
        node_a_interface: torch.Tensor,
        node_b_interface: torch.Tensor,
        node_a_chain: torch.Tensor,
        node_b_chain: torch.Tensor,
    ) -> torch.Tensor:
        """
        Canonical symmetric pair feature z_ij를 생성한다.

        입력 shape:

            edge_ab          [P, edge_dim]
            edge_ba          [P, edge_dim]

            node_a_interface [P, node_dim]
            node_b_interface [P, node_dim]

            node_a_chain     [P, node_dim]
            node_b_chain     [P, node_dim]

        출력:

            z_ij             [P, 768]
        """

        delta_a = (
            node_a_interface
            -
            node_a_chain
        )

        delta_b = (
            node_b_interface
            -
            node_b_chain
        )

        s_edge = symmetric_pair_feature(
            edge_ab,
            edge_ba,
        )

        s_node = symmetric_pair_feature(
            node_a_interface,
            node_b_interface,
        )

        s_delta = symmetric_pair_feature(
            delta_a,
            delta_b,
        )

        return torch.cat(
            [
                s_edge,
                s_node,
                s_delta,
            ],
            dim=-1,
        )

    def forward(
        self,
        edge_ab: torch.Tensor,
        edge_ba: torch.Tensor,
        node_a_interface: torch.Tensor,
        node_b_interface: torch.Tensor,
        node_a_chain: torch.Tensor,
        node_b_chain: torch.Tensor,
    ) -> CanonicalRelationOutput:

        z = self.build_symmetric_features(
            edge_ab=edge_ab,
            edge_ba=edge_ba,
            node_a_interface=node_a_interface,
            node_b_interface=node_b_interface,
            node_a_chain=node_a_chain,
            node_b_chain=node_b_chain,
        )

        relation_tokens = (
            self.relation_mlp(
                z
            )
        )

        return CanonicalRelationOutput(
            relation_tokens=relation_tokens,
            symmetric_features=z,
        )