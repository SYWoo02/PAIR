"""
PAIR-3D Test20
SO(3)-aware Orientation Reconstruction
===============================================================================

Purpose
-------------------------------------------------------------------------------

Test17 Orientation used:

    target:
        relative orientation R_ij [3,3] -> flattened 9D

    decoder:
        unconstrained R^9 output

    loss:
        element-wise MSE

Result:

    Global Mean       : 0.33062019
    Best PAIR-3D      : 0.32820431
    improvement       : ~0.73%

Test20 changes ONLY the orientation parameterization / loss.

Everything else remains backbone-only and follows Test17:

    - same 20 train PPIs
    - same 5 held-out validation PPIs
    - same 15% physical-pair masking
    - both A->B and B->A orientation components masked
    - same SharedGeometricEncoder
    - same CanonicalRelationEncoder
    - same ordered decoder conditioning
    - same 3000 steps
    - same optimizer and LR schedule

New formulation
-------------------------------------------------------------------------------

Decoder output:

    y in R^6

Interpret the first / second 3-vectors as:

    a1, a2

Construct a valid rotation using Gram-Schmidt:

    b1 = normalize(a1)

    b2 = normalize(
        a2 - <b1,a2>b1
    )

    b3 = b1 x b2

    R_hat = [b1, b2, b3]

Therefore:

    R_hat in SO(3)

Loss:

    theta(R_hat, R)
        =
        acos(
            (tr(R_hat^T R) - 1) / 2
        )

Training loss is mean angular error in radians.

Reporting additionally uses degrees.

Baseline
-------------------------------------------------------------------------------

The old component-wise 9D arithmetic mean is not necessarily a valid rotation.

Test20 therefore computes:

    M = mean(R_n)

then projects M onto SO(3) by SVD:

    M = U S V^T

    R_mean =
        U diag(1,1,det(UV^T)) V^T

This valid global rotation is evaluated using the same geodesic distance.
"""

from __future__ import annotations

import copy
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pair3d_v3.model.encoder import (
    SharedGeometricEncoder,
)

from pair3d_v3.model.canonical_relation import (
    CanonicalRelationEncoder,
)

from pair3d_v3.objective.masked_cross_geometry import (
    extract_cross_pair_edges,
)

from pair3d_v3.objective.relation_gather import (
    gather_masked_relation_inputs,
)

from pair3d_v3.test12.train_small_multi_ppi import (
    select_small_dataset,
)

from pair3d_v3.test17.partial_geometry_common import (
    mask_partial_geometry,
)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

COMPONENT = "orientation"

MASK_RATIO = 0.15

NUM_STEPS = 3000

INITIAL_LR = 1e-3
MIN_LR = 1e-4
WEIGHT_DECAY = 0.0

PRINT_EVERY = 50
EVAL_EVERY = 200

TRAIN_WINDOW = 100

TRAIN_MASK_BASE_SEED = 700000
VAL_MASK_BASE_SEED = 800000

ROTATION_6D_DIM = 6

EPS = 1e-8

# Reference only.
# Different loss units, so these values must NOT be compared numerically
# against Test20 angular error.
TEST17_ORIENTATION_MSE = 0.32820431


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
# Backbone-only encoder path
# =============================================================================

def encode_backbone_only(
    encoder,
    batch,
):
    """
    IMPORTANT:

    Test20 intentionally does NOT pass Test18 side-chain features.

    encoder.py falls back to zero side-chain input, reproducing the
    backbone-only Test17 path.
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


# =============================================================================
# 6D -> SO(3)
# =============================================================================

def rotation_6d_to_matrix(
    rotation_6d: torch.Tensor,
) -> torch.Tensor:
    """
    Convert [..., 6] unconstrained vectors to valid rotation matrices [...,3,3].

    The resulting columns form an orthonormal right-handed basis.

    Definition:

        a1 = y[..., 0:3]
        a2 = y[..., 3:6]

        b1 = normalize(a1)

        b2 = normalize(
            a2 - dot(b1,a2)b1
        )

        b3 = cross(b1,b2)

        R = [b1 b2 b3]
    """

    if rotation_6d.shape[-1] != 6:

        raise ValueError(
            "rotation_6d must end with dimension 6, "
            f"got {rotation_6d.shape}"
        )

    a1 = rotation_6d[
        ...,
        0:3,
    ]

    a2 = rotation_6d[
        ...,
        3:6,
    ]

    b1 = F.normalize(
        a1,
        dim=-1,
        eps=EPS,
    )

    projection = (
        torch.sum(
            b1
            *
            a2,
            dim=-1,
            keepdim=True,
        )
        *
        b1
    )

    b2_raw = (
        a2
        -
        projection
    )

    b2 = F.normalize(
        b2_raw,
        dim=-1,
        eps=EPS,
    )

    b3 = torch.cross(
        b1,
        b2,
        dim=-1,
    )

    rotation = torch.stack(
        [
            b1,
            b2,
            b3,
        ],
        dim=-1,
    )

    return rotation


# =============================================================================
# Rotation validation
# =============================================================================

def rotation_quality(
    rotation: torch.Tensor,
):
    """
    Diagnostic only.

    Returns maximum:

        ||R^T R - I||_max
        |det(R)-1|
    """

    identity = torch.eye(
        3,
        dtype=rotation.dtype,
        device=rotation.device,
    )

    rt_r = (
        rotation.transpose(
            -1,
            -2,
        )
        @
        rotation
    )

    orth_error = torch.max(
        torch.abs(
            rt_r
            -
            identity
        )
    )

    determinant = torch.linalg.det(
        rotation
    )

    det_error = torch.max(
        torch.abs(
            determinant
            -
            1.0
        )
    )

    return (
        float(
            orth_error.item()
        ),
        float(
            det_error.item()
        ),
    )


# =============================================================================
# Geodesic rotation distance
# =============================================================================

def geodesic_angles(
    prediction: torch.Tensor,
    target: torch.Tensor,
    training: bool,
) -> torch.Tensor:
    """
    prediction:
        [...,3,3]

    target:
        [...,3,3]

    Returns angular errors in radians:

        [...]

    Relative rotation:

        Delta = prediction^T target

    theta =
        acos(
            (trace(Delta)-1)/2
        )
    """

    relative = (
        prediction.transpose(
            -1,
            -2,
        )
        @
        target
    )

    trace = (
        relative[
            ...,
            0,
            0
        ]
        +
        relative[
            ...,
            1,
            1
        ]
        +
        relative[
            ...,
            2,
            2
        ]
    )

    cosine = (
        trace
        -
        1.0
    ) / 2.0

    # During training avoid acos derivative singularity at +/-1.
    if training:

        cosine = torch.clamp(
            cosine,
            min=-1.0 + 1e-6,
            max=1.0 - 1e-6,
        )

    else:

        cosine = torch.clamp(
            cosine,
            min=-1.0,
            max=1.0,
        )

    return torch.acos(
        cosine
    )


def mean_geodesic_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    training: bool,
) -> torch.Tensor:

    return geodesic_angles(
        prediction=prediction,
        target=target,
        training=training,
    ).mean()


# =============================================================================
# Target conversion
# =============================================================================

def orientation_9d_to_matrix(
    orientation: torch.Tensor,
) -> torch.Tensor:

    if orientation.shape[-1] != 9:

        raise ValueError(
            "Orientation target must end in 9 dims, "
            f"got {orientation.shape}"
        )

    return orientation.reshape(
        *orientation.shape[:-1],
        3,
        3,
    )


# =============================================================================
# Ordered 6D decoder
# =============================================================================

class OrderedRotation6DDecoder(
    nn.Module
):
    """
    Same conditioning as Test17 OrderedComponentDecoder.

    Input:

        canonical relation token    128
        source Interface state      128
        destination Interface state 128
        source Chain state          128
        destination Chain state     128

    Total:

        640

    Output:

        unconstrained 6D rotation representation
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        decoder_hidden_dim: int = 256,
    ):
        super().__init__()

        input_dim = (
            5
            *
            hidden_dim
        )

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
                ROTATION_6D_DIM,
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

        x = torch.cat(
            [
                relation_token,
                source_interface,
                destination_interface,
                source_chain,
                destination_chain,
            ],
            dim=-1,
        )

        rotation_6d = (
            self.network(
                x
            )
        )

        rotation_matrix = (
            rotation_6d_to_matrix(
                rotation_6d
            )
        )

        return {
            "rotation_6d":
                rotation_6d,

            "rotation":
                rotation_matrix,
        }


# =============================================================================
# Bidirectional SO(3) loss
# =============================================================================

def bidirectional_rotation_loss(
    pred_ab,
    target_ab,
    pred_ba,
    target_ba,
    training: bool,
):

    loss_ab = (
        mean_geodesic_loss(
            prediction=(
                pred_ab
            ),
            target=(
                target_ab
            ),
            training=(
                training
            ),
        )
    )

    loss_ba = (
        mean_geodesic_loss(
            prediction=(
                pred_ba
            ),
            target=(
                target_ba
            ),
            training=(
                training
            ),
        )
    )

    total = (
        0.5
        *
        (
            loss_ab
            +
            loss_ba
        )
    )

    return {
        "total":
            total,

        "ab":
            loss_ab,

        "ba":
            loss_ba,
    }


# =============================================================================
# Full PAIR-3D forward
# =============================================================================

def forward_so3_objective(
    encoder,
    relation_encoder,
    decoder,
    bundle,
    masked,
    training: bool,
):

    # -------------------------------------------------------------------------
    # Clean Chain views
    # -------------------------------------------------------------------------

    output_a = (
        encode_backbone_only(
            encoder,
            bundle.batch_a,
        )
    )

    output_b = (
        encode_backbone_only(
            encoder,
            bundle.batch_b,
        )
    )

    # -------------------------------------------------------------------------
    # Orientation-masked Interface view
    # -------------------------------------------------------------------------

    output_i = (
        encode_backbone_only(
            encoder,
            masked.corrupted_batch,
        )
    )

    (
        edge_ab,
        edge_ba,
        h_a_interface,
        h_b_interface,
        h_a_chain,
        h_b_chain,
    ) = gather_masked_relation_inputs(
        graph=(
            bundle.views.interface
        ),

        masked_pair_ids=(
            masked.masked_pair_ids
        ),

        edge_ab_indices=(
            masked.edge_ab_indices
        ),

        edge_ba_indices=(
            masked.edge_ba_indices
        ),

        len_a=(
            bundle.len_a
        ),

        output_a=(
            output_a
        ),

        output_b=(
            output_b
        ),

        output_i=(
            output_i
        ),
    )

    # -------------------------------------------------------------------------
    # Canonical relation token
    # -------------------------------------------------------------------------

    relation_output = (
        relation_encoder(
            edge_ab=(
                edge_ab
            ),

            edge_ba=(
                edge_ba
            ),

            node_a_interface=(
                h_a_interface
            ),

            node_b_interface=(
                h_b_interface
            ),

            node_a_chain=(
                h_a_chain
            ),

            node_b_chain=(
                h_b_chain
            ),
        )
    )

    relation_token = (
        relation_output
        .relation_tokens
    )

    # -------------------------------------------------------------------------
    # A -> B
    # -------------------------------------------------------------------------

    output_ab = (
        decoder(
            relation_token=(
                relation_token
            ),

            source_interface=(
                h_a_interface
            ),

            destination_interface=(
                h_b_interface
            ),

            source_chain=(
                h_a_chain
            ),

            destination_chain=(
                h_b_chain
            ),
        )
    )

    # -------------------------------------------------------------------------
    # B -> A
    # -------------------------------------------------------------------------

    output_ba = (
        decoder(
            relation_token=(
                relation_token
            ),

            source_interface=(
                h_b_interface
            ),

            destination_interface=(
                h_a_interface
            ),

            source_chain=(
                h_b_chain
            ),

            destination_chain=(
                h_a_chain
            ),
        )
    )

    target_ab = (
        orientation_9d_to_matrix(
            masked.target_ab
        )
    )

    target_ba = (
        orientation_9d_to_matrix(
            masked.target_ba
        )
    )

    losses = (
        bidirectional_rotation_loss(
            pred_ab=(
                output_ab[
                    "rotation"
                ]
            ),

            target_ab=(
                target_ab
            ),

            pred_ba=(
                output_ba[
                    "rotation"
                ]
            ),

            target_ba=(
                target_ba
            ),

            training=(
                training
            ),
        )
    )

    return {
        "losses":
            losses,

        "pred_ab":
            output_ab[
                "rotation"
            ],

        "pred_ba":
            output_ba[
                "rotation"
            ],

        "target_ab":
            target_ab,

        "target_ba":
            target_ba,
    }


# =============================================================================
# Project arbitrary matrix to SO(3)
# =============================================================================

def project_matrix_to_so3(
    matrix: torch.Tensor,
) -> torch.Tensor:
    """
    Orthogonal Procrustes projection:

        M = U S V^T

        R = U D V^T

    with:

        D = diag(1,1,det(UV^T))
    """

    if matrix.shape != (
        3,
        3,
    ):

        raise ValueError(
            f"Expected [3,3], got {matrix.shape}"
        )

    u, _, vh = torch.linalg.svd(
        matrix
    )

    uvh = (
        u
        @
        vh
    )

    determinant = torch.linalg.det(
        uvh
    )

    correction = torch.eye(
        3,
        dtype=matrix.dtype,
        device=matrix.device,
    )

    correction[
        2,
        2,
    ] = torch.where(
        determinant < 0,
        torch.tensor(
            -1.0,
            dtype=matrix.dtype,
            device=matrix.device,
        ),
        torch.tensor(
            1.0,
            dtype=matrix.dtype,
            device=matrix.device,
        ),
    )

    rotation = (
        u
        @
        correction
        @
        vh
    )

    return rotation


# =============================================================================
# SO(3) global baseline
# =============================================================================

@torch.no_grad()
def compute_projected_global_rotation(
    train_bundles,
):
    """
    Use ALL directed cross-chain orientations from training PPIs.

    Arithmetic mean is projected back onto SO(3).
    """

    rotations = []

    for bundle in train_bundles:

        records = (
            extract_cross_pair_edges(
                graph=(
                    bundle.views.interface
                ),

                len_a=(
                    bundle.len_a
                ),
            )
        )

        device = (
            bundle
            .batch_i
            .edge_geometry
            .device
        )

        edge_ab = torch.tensor(
            [
                int(
                    record[
                        "edge_ab"
                    ]
                )
                for record
                in records
            ],
            dtype=torch.long,
            device=device,
        )

        edge_ba = torch.tensor(
            [
                int(
                    record[
                        "edge_ba"
                    ]
                )
                for record
                in records
            ],
            dtype=torch.long,
            device=device,
        )

        geometry = (
            bundle
            .batch_i
            .edge_geometry
        )

        rotations.append(
            orientation_9d_to_matrix(
                geometry[
                    edge_ab,
                    19:28,
                ]
            )
        )

        rotations.append(
            orientation_9d_to_matrix(
                geometry[
                    edge_ba,
                    19:28,
                ]
            )
        )

    rotations = torch.cat(
        rotations,
        dim=0,
    )

    mean_matrix = (
        rotations.mean(
            dim=0
        )
    )

    projected_rotation = (
        project_matrix_to_so3(
            mean_matrix
        )
    )

    return (
        projected_rotation,
        int(
            rotations.shape[0]
        ),
    )


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate(
    encoder,
    relation_encoder,
    decoder,
    baseline_rotation,
    val_bundles,
    val_masks,
):

    encoder.eval()
    relation_encoder.eval()
    decoder.eval()

    per_ppi = []

    pooled_model_angles = []
    pooled_baseline_angles = []

    max_orth_error = 0.0
    max_det_error = 0.0

    for bundle in val_bundles:

        masked = (
            val_masks[
                bundle.ppi_id
            ]
        )

        output = (
            forward_so3_objective(
                encoder=(
                    encoder
                ),

                relation_encoder=(
                    relation_encoder
                ),

                decoder=(
                    decoder
                ),

                bundle=(
                    bundle
                ),

                masked=(
                    masked
                ),

                training=False,
            )
        )

        target_ab = (
            output[
                "target_ab"
            ]
        )

        target_ba = (
            output[
                "target_ba"
            ]
        )

        pred_ab = (
            output[
                "pred_ab"
            ]
        )

        pred_ba = (
            output[
                "pred_ba"
            ]
        )

        model_angles_ab = (
            geodesic_angles(
                prediction=(
                    pred_ab
                ),

                target=(
                    target_ab
                ),

                training=False,
            )
        )

        model_angles_ba = (
            geodesic_angles(
                prediction=(
                    pred_ba
                ),

                target=(
                    target_ba
                ),

                training=False,
            )
        )

        baseline_ab = (
            baseline_rotation
            .unsqueeze(
                0
            )
            .expand_as(
                target_ab
            )
        )

        baseline_ba = (
            baseline_rotation
            .unsqueeze(
                0
            )
            .expand_as(
                target_ba
            )
        )

        baseline_angles_ab = (
            geodesic_angles(
                prediction=(
                    baseline_ab
                ),

                target=(
                    target_ab
                ),

                training=False,
            )
        )

        baseline_angles_ba = (
            geodesic_angles(
                prediction=(
                    baseline_ba
                ),

                target=(
                    target_ba
                ),

                training=False,
            )
        )

        model_angles = torch.cat(
            [
                model_angles_ab,
                model_angles_ba,
            ],
            dim=0,
        )

        baseline_angles = torch.cat(
            [
                baseline_angles_ab,
                baseline_angles_ba,
            ],
            dim=0,
        )

        pooled_model_angles.append(
            model_angles
        )

        pooled_baseline_angles.append(
            baseline_angles
        )

        orth_ab, det_ab = (
            rotation_quality(
                pred_ab
            )
        )

        orth_ba, det_ba = (
            rotation_quality(
                pred_ba
            )
        )

        max_orth_error = max(
            max_orth_error,
            orth_ab,
            orth_ba,
        )

        max_det_error = max(
            max_det_error,
            det_ab,
            det_ba,
        )

        per_ppi.append(
            {
                "ppi_id":
                    bundle.ppi_id,

                "masked_pairs":
                    int(
                        masked
                        .masked_pair_ids
                        .numel()
                    ),

                "baseline_rad":
                    float(
                        baseline_angles.mean().item()
                    ),

                "model_rad":
                    float(
                        model_angles.mean().item()
                    ),

                "model_ab_rad":
                    float(
                        model_angles_ab.mean().item()
                    ),

                "model_ba_rad":
                    float(
                        model_angles_ba.mean().item()
                    ),
            }
        )

    # Match Test17 style:
    # average PPI-level means, rather than pooling PPIs by pair count.

    baseline_mean_rad = float(
        np.mean(
            [
                item[
                    "baseline_rad"
                ]
                for item
                in per_ppi
            ]
        )
    )

    model_mean_rad = float(
        np.mean(
            [
                item[
                    "model_rad"
                ]
                for item
                in per_ppi
            ]
        )
    )

    model_ab_rad = float(
        np.mean(
            [
                item[
                    "model_ab_rad"
                ]
                for item
                in per_ppi
            ]
        )
    )

    model_ba_rad = float(
        np.mean(
            [
                item[
                    "model_ba_rad"
                ]
                for item
                in per_ppi
            ]
        )
    )

    pooled_model_angles = torch.cat(
        pooled_model_angles,
        dim=0,
    )

    pooled_baseline_angles = torch.cat(
        pooled_baseline_angles,
        dim=0,
    )

    median_model_rad = float(
        pooled_model_angles
        .median()
        .item()
    )

    median_baseline_rad = float(
        pooled_baseline_angles
        .median()
        .item()
    )

    return {
        "baseline_rad":
            baseline_mean_rad,

        "model_rad":
            model_mean_rad,

        "model_ab_rad":
            model_ab_rad,

        "model_ba_rad":
            model_ba_rad,

        "baseline_deg":
            math.degrees(
                baseline_mean_rad
            ),

        "model_deg":
            math.degrees(
                model_mean_rad
            ),

        "model_ab_deg":
            math.degrees(
                model_ab_rad
            ),

        "model_ba_deg":
            math.degrees(
                model_ba_rad
            ),

        "median_model_deg":
            math.degrees(
                median_model_rad
            ),

        "median_baseline_deg":
            math.degrees(
                median_baseline_rad
            ),

        "max_orth_error":
            max_orth_error,

        "max_det_error":
            max_det_error,

        "per_ppi":
            per_ppi,
    }


# =============================================================================
# Gradient sanity
# =============================================================================

def gradients_are_finite(
    modules,
):

    for module_name, module in modules:

        for parameter_name, parameter in (
            module.named_parameters()
        ):

            if parameter.grad is None:
                continue

            if not torch.isfinite(
                parameter.grad
            ).all():

                return (
                    False,
                    f"{module_name}.{parameter_name}",
                )

    return (
        True,
        None,
    )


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
        "=" * 100,
        flush=True,
    )

    print(
        "PAIR-3D Test20: "
        "SO(3)-aware Orientation Reconstruction",
        flush=True,
    )

    print(
        "=" * 100,
        flush=True,
    )

    print(
        f"\nDevice : {device}",
        flush=True,
    )

    # =========================================================================
    # Same 20 / 5 split
    # =========================================================================

    print(
        "\nLoading dataset...",
        flush=True,
    )

    (
        train_bundles,
        val_bundles,
        skipped,
    ) = select_small_dataset(
        device=device
    )

    train_ids = {
        bundle.ppi_id
        for bundle
        in train_bundles
    }

    val_ids = {
        bundle.ppi_id
        for bundle
        in val_bundles
    }

    if not train_ids.isdisjoint(
        val_ids
    ):

        raise AssertionError(
            "Train/validation overlap."
        )

    print(
        f"Train PPIs      : {len(train_bundles)}",
        flush=True,
    )

    print(
        f"Validation PPIs : {len(val_bundles)}",
        flush=True,
    )

    print(
        f"Skipped         : {len(skipped)}",
        flush=True,
    )

    # =========================================================================
    # Fixed validation masks
    # =========================================================================

    val_masks = {}

    for index, bundle in enumerate(
        val_bundles
    ):

        val_masks[
            bundle.ppi_id
        ] = (
            mask_partial_geometry(
                bundle=(
                    bundle
                ),

                component=(
                    COMPONENT
                ),

                mask_ratio=(
                    MASK_RATIO
                ),

                seed=(
                    VAL_MASK_BASE_SEED
                    +
                    index
                ),
            )
        )

    # =========================================================================
    # Projected SO(3) baseline
    # =========================================================================

    (
        baseline_rotation,
        baseline_train_edges,
    ) = (
        compute_projected_global_rotation(
            train_bundles
        )
    )

    baseline_rotation = (
        baseline_rotation.to(
            device
        )
    )

    baseline_orth_error, baseline_det_error = (
        rotation_quality(
            baseline_rotation
            .unsqueeze(
                0
            )
        )
    )

    print(
        "\nProjected SO(3) baseline",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    print(
        f"Training directed edges : "
        f"{baseline_train_edges}",
        flush=True,
    )

    print(
        "R_mean:",
        flush=True,
    )

    print(
        baseline_rotation
        .detach()
        .cpu()
        .numpy(),
        flush=True,
    )

    print(
        f"Orthogonality error     : "
        f"{baseline_orth_error:.8e}",
        flush=True,
    )

    print(
        f"Determinant error       : "
        f"{baseline_det_error:.8e}",
        flush=True,
    )

    # =========================================================================
    # Model
    # =========================================================================

    encoder = (
        SharedGeometricEncoder()
        .to(
            device
        )
    )

    relation_encoder = (
        CanonicalRelationEncoder()
        .to(
            device
        )
    )

    decoder = (
        OrderedRotation6DDecoder()
        .to(
            device
        )
    )

    parameters = (
        list(
            encoder.parameters()
        )
        +
        list(
            relation_encoder.parameters()
        )
        +
        list(
            decoder.parameters()
        )
    )

    optimizer = (
        torch.optim.AdamW(
            parameters,
            lr=(
                INITIAL_LR
            ),
            weight_decay=(
                WEIGHT_DECAY
            ),
        )
    )

    scheduler = (
        torch.optim
        .lr_scheduler
        .CosineAnnealingLR(
            optimizer,
            T_max=(
                NUM_STEPS
            ),
            eta_min=(
                MIN_LR
            ),
        )
    )

    # =========================================================================
    # Initial validation
    # =========================================================================

    print(
        "\nRunning initial validation...",
        flush=True,
    )

    initial_val = (
        evaluate(
            encoder=(
                encoder
            ),

            relation_encoder=(
                relation_encoder
            ),

            decoder=(
                decoder
            ),

            baseline_rotation=(
                baseline_rotation
            ),

            val_bundles=(
                val_bundles
            ),

            val_masks=(
                val_masks
            ),
        )
    )

    print(
        "Initial validation complete.",
        flush=True,
    )

    best_loss = (
        initial_val[
            "model_rad"
        ]
    )

    best_step = 0

    best_state = {
        "encoder":
            copy.deepcopy(
                encoder.state_dict()
            ),

        "relation_encoder":
            copy.deepcopy(
                relation_encoder.state_dict()
            ),

        "decoder":
            copy.deepcopy(
                decoder.state_dict()
            ),
    }

    # =========================================================================
    # Tracking
    # =========================================================================

    rng = np.random.default_rng(
        SEED
        +
        777
    )

    train_history = []

    ppi_counts = {
        bundle.ppi_id: 0
        for bundle
        in train_bundles
    }

    numerical_stability = True

    # =========================================================================
    # Header
    # =========================================================================

    print(
        "\n"
        +
        "=" * 100,
        flush=True,
    )

    print(
        "Training configuration",
        flush=True,
    )

    print(
        "=" * 100,
        flush=True,
    )

    print(
        f"Mask ratio       : {MASK_RATIO:.2f}",
        flush=True,
    )

    print(
        f"Training steps   : {NUM_STEPS}",
        flush=True,
    )

    print(
        f"Initial LR       : {INITIAL_LR:.2e}",
        flush=True,
    )

    print(
        f"Minimum LR       : {MIN_LR:.2e}",
        flush=True,
    )

    print(
        "\nInitial held-out validation",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    print(
        f"SO(3) Mean baseline : "
        f"{initial_val['baseline_deg']:.4f} deg",
        flush=True,
    )

    print(
        f"Initial Full        : "
        f"{initial_val['model_deg']:.4f} deg",
        flush=True,
    )

    print(
        f"Initial median      : "
        f"{initial_val['median_model_deg']:.4f} deg",
        flush=True,
    )

    print(
        "\nTraining",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    # =========================================================================
    # Training
    # =========================================================================

    for step in range(
        1,
        NUM_STEPS
        +
        1,
    ):

        encoder.train()
        relation_encoder.train()
        decoder.train()

        bundle_index = int(
            rng.integers(
                0,
                len(
                    train_bundles
                ),
            )
        )

        bundle = (
            train_bundles[
                bundle_index
            ]
        )

        ppi_counts[
            bundle.ppi_id
        ] += 1

        masked = (
            mask_partial_geometry(
                bundle=(
                    bundle
                ),

                component=(
                    COMPONENT
                ),

                mask_ratio=(
                    MASK_RATIO
                ),

                seed=(
                    TRAIN_MASK_BASE_SEED
                    +
                    step
                ),
            )
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        output = (
            forward_so3_objective(
                encoder=(
                    encoder
                ),

                relation_encoder=(
                    relation_encoder
                ),

                decoder=(
                    decoder
                ),

                bundle=(
                    bundle
                ),

                masked=(
                    masked
                ),

                training=True,
            )
        )

        loss = (
            output[
                "losses"
            ][
                "total"
            ]
        )

        if not torch.isfinite(
            loss
        ):

            numerical_stability = False

            raise RuntimeError(
                f"Non-finite loss at step {step}"
            )

        loss.backward()

        (
            gradient_ok,
            bad_name,
        ) = gradients_are_finite(
            [
                (
                    "encoder",
                    encoder,
                ),

                (
                    "relation_encoder",
                    relation_encoder,
                ),

                (
                    "decoder",
                    decoder,
                ),
            ]
        )

        if not gradient_ok:

            numerical_stability = False

            raise RuntimeError(
                "Non-finite gradient "
                f"at step {step}: {bad_name}"
            )

        optimizer.step()
        scheduler.step()

        train_deg = math.degrees(
            float(
                loss.item()
            )
        )

        train_history.append(
            train_deg
        )

        # =====================================================================
        # Logging
        # =====================================================================

        if (
            step == 1
            or
            step % PRINT_EVERY == 0
        ):

            window = min(
                TRAIN_WINDOW,
                len(
                    train_history
                ),
            )

            train_ma = float(
                np.mean(
                    train_history[
                        -window:
                    ]
                )
            )

            ab_deg = math.degrees(
                float(
                    output[
                        "losses"
                    ][
                        "ab"
                    ].item()
                )
            )

            ba_deg = math.degrees(
                float(
                    output[
                        "losses"
                    ][
                        "ba"
                    ].item()
                )
            )

            current_lr = float(
                optimizer
                .param_groups[0][
                    "lr"
                ]
            )

            print(
                f"Step "
                f"{step:4d} | "
                f"PPI={bundle.ppi_id:18s} | "
                f"train={train_deg:8.3f}° | "
                f"MA{TRAIN_WINDOW}={train_ma:8.3f}° | "
                f"A->B={ab_deg:8.3f}° | "
                f"B->A={ba_deg:8.3f}° | "
                f"lr={current_lr:.2e}",
                flush=True,
            )

        # =====================================================================
        # Validation
        # =====================================================================

        if (
            step % EVAL_EVERY == 0
            or
            step == NUM_STEPS
        ):

            metrics = (
                evaluate(
                    encoder=(
                        encoder
                    ),

                    relation_encoder=(
                        relation_encoder
                    ),

                    decoder=(
                        decoder
                    ),

                    baseline_rotation=(
                        baseline_rotation
                    ),

                    val_bundles=(
                        val_bundles
                    ),

                    val_masks=(
                        val_masks
                    ),
                )
            )

            if (
                metrics[
                    "model_rad"
                ]
                <
                best_loss
            ):

                best_loss = (
                    metrics[
                        "model_rad"
                    ]
                )

                best_step = (
                    step
                )

                best_state = {
                    "encoder":
                        copy.deepcopy(
                            encoder.state_dict()
                        ),

                    "relation_encoder":
                        copy.deepcopy(
                            relation_encoder.state_dict()
                        ),

                    "decoder":
                        copy.deepcopy(
                            decoder.state_dict()
                        ),
                }

            print(
                "          VAL | "
                f"SO3Mean="
                f"{metrics['baseline_deg']:.3f}° | "
                f"Full="
                f"{metrics['model_deg']:.3f}° | "
                f"Full/Mean="
                f"{metrics['model_rad']/metrics['baseline_rad']:.4f} | "
                f"Median="
                f"{metrics['median_model_deg']:.3f}° | "
                f"A->B="
                f"{metrics['model_ab_deg']:.3f}° | "
                f"B->A="
                f"{metrics['model_ba_deg']:.3f}°",
                flush=True,
            )

    # =========================================================================
    # Final checkpoint
    # =========================================================================

    final_val = (
        evaluate(
            encoder=(
                encoder
            ),

            relation_encoder=(
                relation_encoder
            ),

            decoder=(
                decoder
            ),

            baseline_rotation=(
                baseline_rotation
            ),

            val_bundles=(
                val_bundles
            ),

            val_masks=(
                val_masks
            ),
        )
    )

    # =========================================================================
    # Restore best
    # =========================================================================

    encoder.load_state_dict(
        best_state[
            "encoder"
        ]
    )

    relation_encoder.load_state_dict(
        best_state[
            "relation_encoder"
        ]
    )

    decoder.load_state_dict(
        best_state[
            "decoder"
        ]
    )

    best_val = (
        evaluate(
            encoder=(
                encoder
            ),

            relation_encoder=(
                relation_encoder
            ),

            decoder=(
                decoder
            ),

            baseline_rotation=(
                baseline_rotation
            ),

            val_bundles=(
                val_bundles
            ),

            val_masks=(
                val_masks
            ),
        )
    )

    # =========================================================================
    # Statistics
    # =========================================================================

    window = min(
        TRAIN_WINDOW,
        len(
            train_history
        ),
    )

    initial_train_ma = float(
        np.mean(
            train_history[
                :window
            ]
        )
    )

    final_train_ma = float(
        np.mean(
            train_history[
                -window:
            ]
        )
    )

    baseline_deg = (
        best_val[
            "baseline_deg"
        ]
    )

    full_deg = (
        best_val[
            "model_deg"
        ]
    )

    relative_improvement = (
        (
            baseline_deg
            -
            full_deg
        )
        /
        baseline_deg
    )

    per_ppi_wins = sum(
        item[
            "model_rad"
        ]
        <
        item[
            "baseline_rad"
        ]
        for item
        in best_val[
            "per_ppi"
        ]
    )

    # =========================================================================
    # Diagnostics
    # =========================================================================

    split_pass = (
        train_ids.isdisjoint(
            val_ids
        )
    )

    coverage_pass = all(
        count > 0
        for count
        in ppi_counts.values()
    )

    optimization_pass = (
        final_train_ma
        <
        initial_train_ma
    )

    heldout_learning_pass = (
        best_loss
        <
        initial_val[
            "model_rad"
        ]
    )

    baseline_pass = (
        full_deg
        <
        baseline_deg
    )

    majority_pass = (
        per_ppi_wins
        >=
        3
    )

    meaningful_pass = (
        relative_improvement
        >=
        0.05
    )

    rotation_validity_pass = (
        best_val[
            "max_orth_error"
        ]
        <
        1e-4
        and
        best_val[
            "max_det_error"
        ]
        <
        1e-4
    )

    # =========================================================================
    # Final report
    # =========================================================================

    print(
        "\n"
        +
        "=" * 100,
        flush=True,
    )

    print(
        "Test20 Final Metrics",
        flush=True,
    )

    print(
        "=" * 100,
        flush=True,
    )

    print(
        "\nTraining",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    print(
        f"Initial MA{TRAIN_WINDOW} : "
        f"{initial_train_ma:.4f}°",
        flush=True,
    )

    print(
        f"Final MA{TRAIN_WINDOW}   : "
        f"{final_train_ma:.4f}°",
        flush=True,
    )

    print(
        "\nHeld-out validation",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    print(
        f"Projected SO(3) Mean     : "
        f"{baseline_deg:.4f}°",
        flush=True,
    )

    print(
        f"Initial Full             : "
        f"{initial_val['model_deg']:.4f}°",
        flush=True,
    )

    print(
        f"Final Full               : "
        f"{final_val['model_deg']:.4f}°",
        flush=True,
    )

    print(
        f"Best Full                : "
        f"{full_deg:.4f}° "
        f"(step {best_step})",
        flush=True,
    )

    print(
        f"Baseline median          : "
        f"{best_val['median_baseline_deg']:.4f}°",
        flush=True,
    )

    print(
        f"Full median              : "
        f"{best_val['median_model_deg']:.4f}°",
        flush=True,
    )

    print(
        f"Full / Mean              : "
        f"{best_val['model_rad']/best_val['baseline_rad']:.6f}",
        flush=True,
    )

    print(
        f"Relative improvement     : "
        f"{100.0 * relative_improvement:.2f}%",
        flush=True,
    )

    print(
        f"Per-PPI wins             : "
        f"{per_ppi_wins}/"
        f"{len(val_bundles)}",
        flush=True,
    )

    print(
        f"Max R^T R error          : "
        f"{best_val['max_orth_error']:.8e}",
        flush=True,
    )

    print(
        f"Max det(R)-1 error       : "
        f"{best_val['max_det_error']:.8e}",
        flush=True,
    )

    print(
        "\nPer-PPI validation",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    for item in (
        best_val[
            "per_ppi"
        ]
    ):

        baseline_item_deg = math.degrees(
            item[
                "baseline_rad"
            ]
        )

        model_item_deg = math.degrees(
            item[
                "model_rad"
            ]
        )

        improvement = (
            (
                baseline_item_deg
                -
                model_item_deg
            )
            /
            baseline_item_deg
        )

        print(
            f"{item['ppi_id']:20s} | "
            f"SO3Mean="
            f"{baseline_item_deg:8.3f}° | "
            f"Full="
            f"{model_item_deg:8.3f}° | "
            f"improvement="
            f"{100.0 * improvement:7.2f}%",
            flush=True,
        )

    print(
        "\nValidation checks",
        flush=True,
    )

    print(
        "-" * 100,
        flush=True,
    )

    checks = [
        (
            "20-A Numerical stability",
            numerical_stability,
        ),

        (
            "20-B Held-out PPI separation",
            split_pass,
        ),

        (
            "20-C Train PPI coverage",
            coverage_pass,
        ),

        (
            "20-D Multi-PPI optimization",
            optimization_pass,
        ),

        (
            "20-E Held-out learning",
            heldout_learning_pass,
        ),

        (
            "20-F Full vs projected SO(3) Mean",
            baseline_pass,
        ),

        (
            "20-G Per-PPI majority",
            majority_pass,
        ),

        (
            "20-H >=5% angular improvement",
            meaningful_pass,
        ),

        (
            "20-I Valid SO(3) predictions",
            rotation_validity_pass,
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
            ),
            flush=True,
        )

    print(
        "\n"
        +
        "=" * 100,
        flush=True,
    )

    print(
        "Interpretation",
        flush=True,
    )

    print(
        "=" * 100,
        flush=True,
    )

    if meaningful_pass:

        print(
            "SO(3)-aware orientation reconstruction shows "
            "a meaningful held-out angular improvement.",
            flush=True,
        )

    elif baseline_pass:

        print(
            "SO(3)-aware reconstruction beats the valid rotation baseline, "
            "but the held-out improvement remains modest.",
            flush=True,
        )

    else:

        print(
            "Even with an SO(3)-aware parameterization and geodesic loss, "
            "orientation reconstruction does not outperform the valid "
            "rotation baseline.",
            flush=True,
        )

    print(
        "\nNOTE: Test17 MSE=0.32820431 and Test20 angular error "
        "are different metrics and must NOT be compared numerically.",
        flush=True,
    )


if __name__ == "__main__":
    main()