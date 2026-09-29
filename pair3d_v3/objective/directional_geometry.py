"""
Directional Geometry Reconstruction objective for PAIR-3D.

Canonical relation:
    r_ij = r_ji

Directional prediction:
    g_hat_i_to_j = D(r_ij, h_i^I, h_j^I, h_i^C, h_j^C)
    g_hat_j_to_i = D(r_ij, h_j^I, h_i^I, h_j^C, h_i^C)

Directed geometry:
    [RBF16 | direction3 | orientation9] = 28 dims
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


RBF_SLICE = slice(0, 16)
DIRECTION_SLICE = slice(16, 19)
ORIENTATION_SLICE = slice(19, 28)


@dataclass
class DirectionalGeometryLoss:
    total: torch.Tensor
    rbf: torch.Tensor
    direction: torch.Tensor
    orientation: torch.Tensor

    forward_total: torch.Tensor
    reverse_total: torch.Tensor


class OrderedGeometryDecoder(nn.Module):
    """
    One shared decoder is used for both directions.

    Input:
        canonical relation r_ij       : [M, 128]
        source interface state        : [M, 128]
        destination interface state   : [M, 128]
        source chain state            : [M, 128]
        destination chain state       : [M, 128]

    Total:
        5 * 128 = 640

    Output:
        directed geometry             : [M, 28]
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        decoder_hidden_dim: int = 256,
        geometry_dim: int = 28,
    ):
        super().__init__()

        input_dim = 5 * hidden_dim

        self.network = nn.Sequential(
            nn.Linear(
                input_dim,
                decoder_hidden_dim,
            ),
            nn.SiLU(),

            nn.Linear(
                decoder_hidden_dim,
                decoder_hidden_dim,
            ),
            nn.SiLU(),

            nn.Linear(
                decoder_hidden_dim,
                geometry_dim,
            ),
        )

    def forward(
        self,
        relation_token,
        source_interface,
        destination_interface,
        source_chain,
        destination_chain,
    ):
        ordered_input = torch.cat(
            [
                relation_token,
                source_interface,
                destination_interface,
                source_chain,
                destination_chain,
            ],
            dim=-1,
        )

        return self.network(
            ordered_input
        )


def component_balanced_directional_loss(
    pred_ab: torch.Tensor,
    target_ab: torch.Tensor,
    pred_ba: torch.Tensor,
    target_ba: torch.Tensor,
) -> DirectionalGeometryLoss:
    """
    Component-balanced directional reconstruction loss.

    Each geometry family gets equal weight regardless of dimensionality:

        L = (L_rbf + L_dir + L_ori) / 3

    Each component already averages over:
        - both directions
        - all masked pairs
        - dimensions inside that component
    """

    def mse(
        prediction,
        target,
        component_slice,
    ):
        return torch.mean(
            (
                prediction[
                    :,
                    component_slice
                ]
                -
                target[
                    :,
                    component_slice
                ]
            )
            ** 2
        )

    # ------------------------------------------------------------------
    # A -> B
    # ------------------------------------------------------------------

    rbf_ab = mse(
        pred_ab,
        target_ab,
        RBF_SLICE,
    )

    dir_ab = mse(
        pred_ab,
        target_ab,
        DIRECTION_SLICE,
    )

    ori_ab = mse(
        pred_ab,
        target_ab,
        ORIENTATION_SLICE,
    )

    # ------------------------------------------------------------------
    # B -> A
    # ------------------------------------------------------------------

    rbf_ba = mse(
        pred_ba,
        target_ba,
        RBF_SLICE,
    )

    dir_ba = mse(
        pred_ba,
        target_ba,
        DIRECTION_SLICE,
    )

    ori_ba = mse(
        pred_ba,
        target_ba,
        ORIENTATION_SLICE,
    )

    # ------------------------------------------------------------------
    # Average directions
    # ------------------------------------------------------------------

    rbf_loss = 0.5 * (
        rbf_ab
        +
        rbf_ba
    )

    direction_loss = 0.5 * (
        dir_ab
        +
        dir_ba
    )

    orientation_loss = 0.5 * (
        ori_ab
        +
        ori_ba
    )

    total = (
        rbf_loss
        +
        direction_loss
        +
        orientation_loss
    ) / 3.0

    forward_total = (
        rbf_ab
        +
        dir_ab
        +
        ori_ab
    ) / 3.0

    reverse_total = (
        rbf_ba
        +
        dir_ba
        +
        ori_ba
    ) / 3.0

    return DirectionalGeometryLoss(
        total=total,
        rbf=rbf_loss,
        direction=direction_loss,
        orientation=orientation_loss,
        forward_total=forward_total,
        reverse_total=reverse_total,
    )