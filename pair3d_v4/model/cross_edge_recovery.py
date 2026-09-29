"""
PAIR-3D v4.1
Cross-edge Recovery Heads
===============================================================================
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEdgeExistenceHead(nn.Module):
    """
    Symmetric physical-pair classifier.

    For endpoint embeddings h_i, h_j:

        z_ij = [
            h_i + h_j,
            |h_i - h_j|
        ]

    Therefore:

        z_ij = z_ji

    Output:
        raw binary-classification logit
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        decoder_dim: int = 128,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                2 * hidden_dim,
                decoder_dim,
            ),
            nn.SiLU(),

            nn.Linear(
                decoder_dim,
                decoder_dim,
            ),
            nn.SiLU(),

            nn.Linear(
                decoder_dim,
                1,
            ),
        )

    def forward(
        self,
        h_i: torch.Tensor,
        h_j: torch.Tensor,
    ) -> torch.Tensor:

        pair_feature = torch.cat(
            [
                h_i + h_j,
                torch.abs(
                    h_i - h_j
                ),
            ],
            dim=-1,
        )

        return (
            self.network(
                pair_feature
            )
            .squeeze(-1)
        )


class CrossEdgeDirectionHead(nn.Module):
    """
    Ordered Direction decoder.

    For source -> destination:

        z = [
            h_source,
            h_destination,
            h_source - h_destination
        ]

    Output:
        normalized 3D vector
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        decoder_dim: int = 256,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                3 * hidden_dim,
                decoder_dim,
            ),
            nn.SiLU(),

            nn.Linear(
                decoder_dim,
                decoder_dim,
            ),
            nn.SiLU(),

            nn.Linear(
                decoder_dim,
                3,
            ),
        )

    def forward(
        self,
        h_source: torch.Tensor,
        h_destination: torch.Tensor,
    ) -> torch.Tensor:

        feature = torch.cat(
            [
                h_source,
                h_destination,
                h_source - h_destination,
            ],
            dim=-1,
        )

        vector = self.network(
            feature
        )

        return F.normalize(
            vector,
            p=2,
            dim=-1,
            eps=1e-8,
        )


class CrossEdgeRecoveryModel(nn.Module):
    def __init__(
        self,
        geometric_encoder,
        hidden_dim: int = 128,
    ):
        super().__init__()

        self.geometric_encoder = (
            geometric_encoder
        )

        self.existence_head = (
            CrossEdgeExistenceHead(
                hidden_dim=hidden_dim
            )
        )

        self.direction_head = (
            CrossEdgeDirectionHead(
                hidden_dim=hidden_dim
            )
        )

    def encode(
        self,
        batch,
    ):

        return self.geometric_encoder(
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