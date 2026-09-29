"""
PAIR-3D Test18-0
Side-chain Centroid Computational Path Sanity Check
===============================================================================

Purpose
-------------------------------------------------------------------------------

Test18-B adds node-level side-chain geometry:

    sidechain_direction : [N, 3]
        local CA -> side-chain heavy-atom centroid direction

    sidechain_mask : [N, 1]

Node initialization becomes:

    h_i^(0)
        =
        Emb(AA_i)
        +
        W_SC [
            sidechain_direction_i
            || sidechain_mask_i
        ]

Before running the full Orientation reconstruction experiment,
this test verifies that:

    1. side-chain ON changes encoder output

    2. side-chain OFF and explicit zero-sidechain are identical

    3. raw graph topology is unchanged

    4. raw 28D edge geometry is unchanged

    5. sidechain_projection actually receives gradient

This is a computational-path test only.

It does NOT test biological usefulness or generalization.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from pair3d_v3.data.ppiref_loader import (
    load_ppi,
)

from pair3d_v3.data.graph_builder import (
    build_graph_views,
)

from pair3d_v3.model.tensorize import (
    graph_to_tensors,
)

from pair3d_v3.model.encoder import (
    SharedGeometricEncoder,
)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

PPI_ID = "3hch_A_B"

DIFFERENCE_TOL = 1e-8
ZERO_EQUIVALENCE_TOL = 2e-6

GRADIENT_TOL = 1e-12


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(
    seed: int,
):

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# =============================================================================
# Encoder calls
# =============================================================================

def encode_sidechain_off(
    encoder,
    batch,
):
    """
    Original Test5-Test17 style call.

    No side-chain arguments are supplied.

    encoder.py should internally create zero side-chain features.
    """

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


def encode_explicit_zero(
    encoder,
    batch,
):
    """
    Explicitly provide zero side-chain features.

    This must be identical to encode_sidechain_off().
    """

    zero_direction = torch.zeros_like(
        batch.sidechain_direction
    )

    zero_mask = torch.zeros_like(
        batch.sidechain_mask
    )

    return encoder(
        amino_acid_index=(
            batch.amino_acid_index
        ),

        sidechain_direction=(
            zero_direction
        ),

        sidechain_mask=(
            zero_mask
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


def encode_sidechain_on(
    encoder,
    batch,
):
    """
    Test18-B path.

    Real side-chain centroid geometry is supplied.
    """

    return encoder(
        amino_acid_index=(
            batch.amino_acid_index
        ),

        sidechain_direction=(
            batch.sidechain_direction
        ),

        sidechain_mask=(
            batch.sidechain_mask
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
# Numerical helpers
# =============================================================================

def max_abs_difference(
    x: torch.Tensor,
    y: torch.Tensor,
) -> float:

    if x.shape != y.shape:

        raise ValueError(
            "Tensor shape mismatch: "
            f"{tuple(x.shape)} "
            f"vs "
            f"{tuple(y.shape)}"
        )

    if x.numel() == 0:

        return 0.0

    return float(
        torch.max(
            torch.abs(
                x
                -
                y
            )
        ).item()
    )


def mean_abs_difference(
    x: torch.Tensor,
    y: torch.Tensor,
) -> float:

    if x.shape != y.shape:

        raise ValueError(
            "Tensor shape mismatch."
        )

    if x.numel() == 0:

        return 0.0

    return float(
        torch.mean(
            torch.abs(
                x
                -
                y
            )
        ).item()
    )


# =============================================================================
# Gradient test
# =============================================================================

def sidechain_gradient_test(
    encoder,
    batch,
):
    """
    Verify that a loss on encoder output backpropagates into
    sidechain_projection.

    A deterministic non-uniform target is used so the test does not rely
    on sum(node_states), which can interact poorly with LayerNorm.
    """

    encoder.zero_grad(
        set_to_none=True
    )

    output = (
        encode_sidechain_on(
            encoder,
            batch,
        )
    )

    node_target = torch.linspace(
        -1.0,
        1.0,
        steps=(
            output
            .node_states
            .numel()
        ),
        dtype=(
            output
            .node_states
            .dtype
        ),
        device=(
            output
            .node_states
            .device
        ),
    ).reshape_as(
        output.node_states
    )

    edge_target = torch.linspace(
        1.0,
        -1.0,
        steps=(
            output
            .edge_states
            .numel()
        ),
        dtype=(
            output
            .edge_states
            .dtype
        ),
        device=(
            output
            .edge_states
            .device
        ),
    ).reshape_as(
        output.edge_states
    )

    loss_node = torch.mean(
        (
            output.node_states
            -
            node_target
        )
        ** 2
    )

    loss_edge = torch.mean(
        (
            output.edge_states
            -
            edge_target
        )
        ** 2
    )

    loss = (
        loss_node
        +
        loss_edge
    )

    loss.backward()

    gradient = (
        encoder
        .sidechain_projection
        .weight
        .grad
    )

    if gradient is None:

        return {
            "loss": float(
                loss.item()
            ),

            "grad_exists": False,

            "grad_norm": 0.0,

            "grad_finite": False,
        }

    gradient_norm = float(
        torch.linalg.norm(
            gradient
        ).item()
    )

    gradient_finite = bool(
        torch.isfinite(
            gradient
        ).all()
        .item()
    )

    return {
        "loss": float(
            loss.item()
        ),

        "grad_exists": True,

        "grad_norm": gradient_norm,

        "grad_finite": gradient_finite,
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
        "=" * 100
    )

    print(
        "PAIR-3D Test18-0: "
        "Side-chain Centroid Computational Path"
    )

    print(
        "=" * 100
    )

    print(
        f"\nDevice : {device}"
    )

    print(
        f"PPI    : {PPI_ID}"
    )

    # =========================================================================
    # Data
    # =========================================================================

    ppi = load_ppi(
        PPI_ID
    )

    views = build_graph_views(
        ppi
    )

    graphs = [
        (
            "Chain A",
            views.chain_a,
        ),

        (
            "Chain B",
            views.chain_b,
        ),

        (
            "Interface",
            views.interface,
        ),
    ]

    batches = {}

    print(
        "\nGraph / tensor sanity"
    )

    print(
        "-" * 100
    )

    for name, graph in graphs:

        batch = (
            graph_to_tensors(
                graph
            )
            .to(
                device
            )
        )

        batches[
            name
        ] = batch

        print(
            f"{name:10s} | "
            f"N={batch.amino_acid_index.shape[0]:3d} | "
            f"E={batch.edge_index.shape[1]:4d} | "
            f"geometry="
            f"{tuple(batch.edge_geometry.shape)} | "
            f"SC="
            f"{tuple(batch.sidechain_direction.shape)} | "
            f"valid_SC="
            f"{int(batch.sidechain_mask.sum().item())}"
        )

    # =========================================================================
    # Encoder
    # =========================================================================

    encoder = (
        SharedGeometricEncoder()
        .to(
            device
        )
    )

    encoder.eval()

    all_on_different = True
    all_zero_equal = True
    all_finite = True

    print(
        "\nSide-chain OFF / ZERO / ON comparison"
    )

    print(
        "-" * 100
    )

    with torch.no_grad():

        for name in (
            "Chain A",
            "Chain B",
            "Interface",
        ):

            batch = (
                batches[
                    name
                ]
            )

            output_off = (
                encode_sidechain_off(
                    encoder,
                    batch,
                )
            )

            output_zero = (
                encode_explicit_zero(
                    encoder,
                    batch,
                )
            )

            output_on = (
                encode_sidechain_on(
                    encoder,
                    batch,
                )
            )

            # -----------------------------------------------------------------
            # OFF vs explicit ZERO
            # -----------------------------------------------------------------

            node_off_zero_max = (
                max_abs_difference(
                    output_off.node_states,
                    output_zero.node_states,
                )
            )

            edge_off_zero_max = (
                max_abs_difference(
                    output_off.edge_states,
                    output_zero.edge_states,
                )
            )

            # -----------------------------------------------------------------
            # OFF vs ON
            # -----------------------------------------------------------------

            node_off_on_max = (
                max_abs_difference(
                    output_off.node_states,
                    output_on.node_states,
                )
            )

            node_off_on_mean = (
                mean_abs_difference(
                    output_off.node_states,
                    output_on.node_states,
                )
            )

            edge_off_on_max = (
                max_abs_difference(
                    output_off.edge_states,
                    output_on.edge_states,
                )
            )

            edge_off_on_mean = (
                mean_abs_difference(
                    output_off.edge_states,
                    output_on.edge_states,
                )
            )

            zero_equal = (
                node_off_zero_max
                <=
                ZERO_EQUIVALENCE_TOL
                and
                edge_off_zero_max
                <=
                ZERO_EQUIVALENCE_TOL
            )

            on_different = (
                node_off_on_max
                >
                DIFFERENCE_TOL
            )

            finite = (
                torch.isfinite(
                    output_off.node_states
                ).all()
                and
                torch.isfinite(
                    output_off.edge_states
                ).all()
                and
                torch.isfinite(
                    output_on.node_states
                ).all()
                and
                torch.isfinite(
                    output_on.edge_states
                ).all()
            )

            finite = bool(
                finite.item()
            )

            all_zero_equal = (
                all_zero_equal
                and
                zero_equal
            )

            all_on_different = (
                all_on_different
                and
                on_different
            )

            all_finite = (
                all_finite
                and
                finite
            )

            print(
                f"\n{name}"
            )

            print(
                f"  OFF vs ZERO node max : "
                f"{node_off_zero_max:.8e}"
            )

            print(
                f"  OFF vs ZERO edge max : "
                f"{edge_off_zero_max:.8e}"
            )

            print(
                f"  OFF vs ON node max   : "
                f"{node_off_on_max:.8e}"
            )

            print(
                f"  OFF vs ON node mean  : "
                f"{node_off_on_mean:.8e}"
            )

            print(
                f"  OFF vs ON edge max   : "
                f"{edge_off_on_max:.8e}"
            )

            print(
                f"  OFF vs ON edge mean  : "
                f"{edge_off_on_mean:.8e}"
            )

    # =========================================================================
    # Raw graph invariance
    #
    # Side-chain ON/OFF does not alter batch topology or edge geometry because
    # both modes use the exact same GraphTensorBatch.
    #
    # We explicitly verify expected original shapes for 3hch_A_B.
    # =========================================================================

    batch_a = (
        batches[
            "Chain A"
        ]
    )

    batch_b = (
        batches[
            "Chain B"
        ]
    )

    batch_i = (
        batches[
            "Interface"
        ]
    )

    topology_pass = (
        tuple(
            batch_a.edge_index.shape
        )
        ==
        (
            2,
            108,
        )
        and
        tuple(
            batch_b.edge_index.shape
        )
        ==
        (
            2,
            90,
        )
        and
        tuple(
            batch_i.edge_index.shape
        )
        ==
        (
            2,
            354,
        )
    )

    geometry_shape_pass = (
        batch_a.edge_geometry.shape[1]
        ==
        28
        and
        batch_b.edge_geometry.shape[1]
        ==
        28
        and
        batch_i.edge_geometry.shape[1]
        ==
        28
    )

    # =========================================================================
    # Gradient path
    # =========================================================================

    encoder.train()

    gradient_result = (
        sidechain_gradient_test(
            encoder,
            batch_i,
        )
    )

    gradient_pass = (
        gradient_result[
            "grad_exists"
        ]
        and
        gradient_result[
            "grad_finite"
        ]
        and
        gradient_result[
            "grad_norm"
        ]
        >
        GRADIENT_TOL
    )

    # =========================================================================
    # Side-chain input sanity
    # =========================================================================

    valid_sc = (
        batch_i
        .sidechain_mask[
            :,
            0
        ]
        >
        0.5
    )

    if torch.any(
        valid_sc
    ):

        sc_norms = torch.linalg.norm(
            batch_i
            .sidechain_direction[
                valid_sc
            ],
            dim=-1,
        )

        sc_norm_pass = bool(
            torch.allclose(
                sc_norms,
                torch.ones_like(
                    sc_norms
                ),
                atol=1e-5,
                rtol=1e-5,
            )
        )

        sc_norm_min = float(
            sc_norms.min().item()
        )

        sc_norm_max = float(
            sc_norms.max().item()
        )

    else:

        sc_norm_pass = False
        sc_norm_min = float("nan")
        sc_norm_max = float("nan")

    # =========================================================================
    # Report
    # =========================================================================

    print(
        "\n"
        +
        "=" * 100
    )

    print(
        "Test18-0 validation"
    )

    print(
        "=" * 100
    )

    print(
        f"\nValid SC direction norm "
        f"min/max : "
        f"{sc_norm_min:.8f} / "
        f"{sc_norm_max:.8f}"
    )

    print(
        f"Gradient loss             : "
        f"{gradient_result['loss']:.8f}"
    )

    print(
        f"SC projection grad norm   : "
        f"{gradient_result['grad_norm']:.8e}"
    )

    print(
        "\nChecks"
    )

    print(
        "-" * 100
    )

    checks = [
        (
            "18-0A Side-chain tensors finite/unit",
            sc_norm_pass,
        ),

        (
            "18-0B Original graph topology preserved",
            topology_pass,
        ),

        (
            "18-0C Edge geometry remains 28D",
            geometry_shape_pass,
        ),

        (
            "18-0D OFF == explicit ZERO",
            all_zero_equal,
        ),

        (
            "18-0E ON changes node representation",
            all_on_different,
        ),

        (
            "18-0F Encoder outputs finite",
            all_finite,
        ),

        (
            "18-0G Gradient reaches sidechain_projection",
            gradient_pass,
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

    final_pass = all(
        passed
        for _, passed
        in checks
    )

    print(
        "\n"
        +
        "=" * 100
    )

    if final_pass:

        print(
            "Test18-0 최종 결과: PASS"
        )

        print(
            "Side-chain centroid geometry is "
            "correctly connected to the encoder."
        )

    else:

        print(
            "Test18-0 최종 결과: FAIL"
        )

        print(
            "Do NOT start Test18-B training yet."
        )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()