"""
PAIR-3D Test14
Geometry Target Decomposition Diagnostic

===============================================================================
목적
===============================================================================

Test13에서 Full PAIR-3D가 Global Mean baseline과 거의 비슷한
held-out reconstruction loss를 보일 가능성이 관찰되었다.

하지만 전체 56D MSE 하나만 보면

    - distance-related RBF
    - relative direction
    - relative orientation

중 어느 component에서 Full model이 실제로 정보를 학습하는지 알 수 없다.

Test14에서는 canonical geometry target

    t_ij =
        [
            g_ab + g_ba
            |
            |g_ab - g_ba|
        ]

를 component별로 분해하여

    Global Mean
    AA-Pair Only
    Full PAIR-3D

세 모델을 비교한다.


Directed geometry
-------------------------------------------------------------------------------

g_ij ∈ R^28

    RBF distance      : 16 dims
    direction         :  3 dims
    orientation       :  9 dims


Canonical target
-------------------------------------------------------------------------------

t_ij ∈ R^56

    [0:16]   RBF sum
    [16:19]  Direction sum
    [19:28]  Orientation sum

    [28:44]  RBF abs-diff
    [44:47]  Direction abs-diff
    [47:56]  Orientation abs-diff


Diagnostic metrics
-------------------------------------------------------------------------------

각 component별:

    MSE
    MAE
    Target variance
    Normalized MSE

Normalized MSE:

    NMSE = MSE / (variance + epsilon)

해석:

    NMSE ≈ 1
        -> mean predictor 수준

    NMSE < 1
        -> mean보다 잘 설명

    NMSE << 1
        -> 해당 component에서 의미 있는 predictive signal

    NMSE > 1
        -> mean보다 못함


중요
-------------------------------------------------------------------------------

이 Test14는 새로운 representation 성능을 주장하는 실험이 아니라
MCGR objective가 어떤 geometric component를 실제로 학습하는지
진단하기 위한 mechanistic diagnostic이다.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from pair3d_v3.model.encoder import (
    SharedGeometricEncoder,
)

from pair3d_v3.model.canonical_relation import (
    CanonicalRelationEncoder,
)

from pair3d_v3.objective.masked_cross_geometry import (
    CrossGeometryDecoder,
    canonical_geometry_target,
    extract_cross_pair_edges,
    mask_physical_cross_pairs,
    masked_geometry_loss,
)

from pair3d_v3.objective.relation_gather import (
    gather_masked_relation_inputs,
)

from pair3d_v3.test12.train_small_multi_ppi import (
    PPIBundle,
    select_small_dataset,
)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

MASK_RATIO = 0.15

NUM_STEPS = 3000

INITIAL_LR = 1e-3
MIN_LR = 1e-4
WEIGHT_DECAY = 0.0

PRINT_EVERY = 250

TRAIN_MASK_BASE_SEED = 200000
VAL_MASK_BASE_SEED = 900000

AA_EMBED_DIM = 64
NUM_AMINO_ACIDS = 21

TARGET_DIM = 56

EPSILON = 1e-8


# =============================================================================
# Target decomposition
# =============================================================================

COMPONENTS = {
    "rbf_sum": slice(
        0,
        16,
    ),

    "direction_sum": slice(
        16,
        19,
    ),

    "orientation_sum": slice(
        19,
        28,
    ),

    "rbf_absdiff": slice(
        28,
        44,
    ),

    "direction_absdiff": slice(
        44,
        47,
    ),

    "orientation_absdiff": slice(
        47,
        56,
    ),
}


GEOMETRY_GROUPS = {
    "distance": [
        slice(
            0,
            16,
        ),
        slice(
            28,
            44,
        ),
    ],

    "direction": [
        slice(
            16,
            19,
        ),
        slice(
            44,
            47,
        ),
    ],

    "orientation": [
        slice(
            19,
            28,
        ),
        slice(
            47,
            56,
        ),
    ],
}


# =============================================================================
# Result dataclass
# =============================================================================

@dataclass(frozen=True)
class MetricResult:
    mse: float
    mae: float
    variance: float
    normalized_mse: float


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
# Helpers
# =============================================================================

def encode(
    encoder,
    batch,
):

    return encoder(
        amino_acid_index=batch.amino_acid_index,
        edge_index=batch.edge_index,
        edge_geometry=batch.edge_geometry,
        edge_type=batch.edge_type,
    )


def build_pair_lookup(
    bundle: PPIBundle,
):

    records = extract_cross_pair_edges(
        graph=bundle.views.interface,
        len_a=bundle.len_a,
    )

    lookup = {}

    for record in records:

        lookup[
            int(
                record["pair_id"]
            )
        ] = record

    return lookup


def gather_aa_pair_indices(
    bundle: PPIBundle,
    masked,
    pair_lookup,
):

    device = (
        bundle
        .batch_i
        .amino_acid_index
        .device
    )

    node_a = []
    node_b = []

    for pair_id_tensor in (
        masked.masked_pair_ids
    ):

        pair_id = int(
            pair_id_tensor.item()
        )

        record = (
            pair_lookup[
                pair_id
            ]
        )

        node_a.append(
            int(
                record["node_a"]
            )
        )

        node_b.append(
            int(
                record["node_b"]
            )
        )

    node_a = torch.tensor(
        node_a,
        dtype=torch.long,
        device=device,
    )

    node_b = torch.tensor(
        node_b,
        dtype=torch.long,
        device=device,
    )

    aa_a = (
        bundle
        .batch_i
        .amino_acid_index[
            node_a
        ]
    )

    aa_b = (
        bundle
        .batch_i
        .amino_acid_index[
            node_b
        ]
    )

    return (
        aa_a,
        aa_b,
    )


# =============================================================================
# AA-only baseline
# =============================================================================

class AAPairOnlyPredictor(
    nn.Module
):

    def __init__(
        self,
        num_amino_acids: int = NUM_AMINO_ACIDS,
        embedding_dim: int = AA_EMBED_DIM,
        hidden_dim: int = 256,
        target_dim: int = TARGET_DIM,
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            num_amino_acids,
            embedding_dim,
        )

        self.mlp = nn.Sequential(
            nn.Linear(
                2 * embedding_dim,
                hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                hidden_dim,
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
        aa_a,
        aa_b,
    ):

        e_a = self.embedding(
            aa_a
        )

        e_b = self.embedding(
            aa_b
        )

        pair_feature = torch.cat(
            [
                e_a + e_b,
                torch.abs(
                    e_a - e_b
                ),
            ],
            dim=-1,
        )

        return self.mlp(
            pair_feature
        )


# =============================================================================
# Full PAIR-3D forward
# =============================================================================

def forward_full_model(
    encoder,
    relation_encoder,
    decoder,
    bundle,
    masked,
):

    output_a = encode(
        encoder,
        bundle.batch_a,
    )

    output_b = encode(
        encoder,
        bundle.batch_b,
    )

    output_i = encode(
        encoder,
        masked.corrupted_batch,
    )

    (
        edge_ab,
        edge_ba,
        h_a_interface,
        h_b_interface,
        h_a_chain,
        h_b_chain,
    ) = gather_masked_relation_inputs(
        graph=bundle.views.interface,
        masked_pair_ids=masked.masked_pair_ids,
        edge_ab_indices=masked.edge_ab_indices,
        edge_ba_indices=masked.edge_ba_indices,
        len_a=bundle.len_a,
        output_a=output_a,
        output_b=output_b,
        output_i=output_i,
    )

    relation_output = (
        relation_encoder(
            edge_ab=edge_ab,
            edge_ba=edge_ba,
            node_a_interface=h_a_interface,
            node_b_interface=h_b_interface,
            node_a_chain=h_a_chain,
            node_b_chain=h_b_chain,
        )
    )

    predictions = (
        decoder(
            relation_output
            .relation_tokens
        )
    )

    loss = (
        masked_geometry_loss(
            predictions,
            masked.clean_targets,
        )
    )

    return (
        loss,
        predictions,
    )


# =============================================================================
# Global mean target
# =============================================================================

@torch.no_grad()
def compute_training_target_mean(
    train_bundles,
):

    all_targets = []

    for bundle in train_bundles:

        records = (
            extract_cross_pair_edges(
                graph=bundle.views.interface,
                len_a=bundle.len_a,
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
                    record["edge_ab"]
                )
                for record in records
            ],
            dtype=torch.long,
            device=device,
        )

        edge_ba = torch.tensor(
            [
                int(
                    record["edge_ba"]
                )
                for record in records
            ],
            dtype=torch.long,
            device=device,
        )

        geometry_ab = (
            bundle
            .batch_i
            .edge_geometry[
                edge_ab
            ]
        )

        geometry_ba = (
            bundle
            .batch_i
            .edge_geometry[
                edge_ba
            ]
        )

        targets = (
            canonical_geometry_target(
                geometry_ab,
                geometry_ba,
            )
        )

        all_targets.append(
            targets
        )

    all_targets = torch.cat(
        all_targets,
        dim=0,
    )

    mean_target = (
        all_targets.mean(
            dim=0
        )
    )

    return mean_target


# =============================================================================
# Metric calculation
# =============================================================================

def compute_metric(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> MetricResult:

    error = (
        prediction
        -
        target
    )

    mse = float(
        torch.mean(
            error ** 2
        ).item()
    )

    mae = float(
        torch.mean(
            torch.abs(
                error
            )
        ).item()
    )

    # 전체 target values의 population variance.
    variance = float(
        torch.var(
            target,
            unbiased=False,
        ).item()
    )

    normalized_mse = (
        mse
        /
        (
            variance
            +
            EPSILON
        )
    )

    return MetricResult(
        mse=mse,
        mae=mae,
        variance=variance,
        normalized_mse=normalized_mse,
    )


def concatenate_slices(
    tensor: torch.Tensor,
    slices,
):

    return torch.cat(
        [
            tensor[
                :,
                current_slice
            ]
            for current_slice in slices
        ],
        dim=-1,
    )


def decompose_predictions(
    predictions,
    targets,
):

    results = {}

    # =========================================================================
    # Six canonical components
    # =========================================================================

    for (
        component_name,
        component_slice,
    ) in COMPONENTS.items():

        component_target = (
            targets[
                :,
                component_slice
            ]
        )

        component_prediction = (
            predictions[
                :,
                component_slice
            ]
        )

        results[
            component_name
        ] = compute_metric(
            component_prediction,
            component_target,
        )

    # =========================================================================
    # Three geometry groups
    # =========================================================================

    for (
        group_name,
        slices,
    ) in GEOMETRY_GROUPS.items():

        group_target = (
            concatenate_slices(
                targets,
                slices,
            )
        )

        group_prediction = (
            concatenate_slices(
                predictions,
                slices,
            )
        )

        results[
            group_name
        ] = compute_metric(
            group_prediction,
            group_target,
        )

    # =========================================================================
    # Whole target
    # =========================================================================

    results[
        "overall"
    ] = compute_metric(
        predictions,
        targets,
    )

    return results


# =============================================================================
# Validation prediction collection
# =============================================================================

@torch.no_grad()
def collect_validation_predictions(
    train_mean_target,
    aa_model,
    encoder,
    relation_encoder,
    decoder,
    val_bundles,
    val_masks,
    pair_lookups,
):

    aa_model.eval()

    encoder.eval()
    relation_encoder.eval()
    decoder.eval()

    all_targets = []
    all_mean_predictions = []
    all_aa_predictions = []
    all_full_predictions = []

    per_ppi = []

    for bundle in val_bundles:

        masked = (
            val_masks[
                bundle.ppi_id
            ]
        )

        targets = (
            masked.clean_targets
        )

        # =====================================================================
        # Mean
        # =====================================================================

        mean_prediction = (
            train_mean_target
            .unsqueeze(0)
            .expand_as(
                targets
            )
        )

        # =====================================================================
        # AA
        # =====================================================================

        aa_a, aa_b = (
            gather_aa_pair_indices(
                bundle=bundle,
                masked=masked,
                pair_lookup=(
                    pair_lookups[
                        bundle.ppi_id
                    ]
                ),
            )
        )

        aa_prediction = (
            aa_model(
                aa_a,
                aa_b,
            )
        )

        # =====================================================================
        # Full
        # =====================================================================

        _, full_prediction = (
            forward_full_model(
                encoder=encoder,
                relation_encoder=relation_encoder,
                decoder=decoder,
                bundle=bundle,
                masked=masked,
            )
        )

        all_targets.append(
            targets.detach()
        )

        all_mean_predictions.append(
            mean_prediction.detach()
        )

        all_aa_predictions.append(
            aa_prediction.detach()
        )

        all_full_predictions.append(
            full_prediction.detach()
        )

        per_ppi.append(
            {
                "ppi_id": bundle.ppi_id,
                "num_pairs": int(
                    targets.shape[0]
                ),
            }
        )

    all_targets = torch.cat(
        all_targets,
        dim=0,
    )

    all_mean_predictions = torch.cat(
        all_mean_predictions,
        dim=0,
    )

    all_aa_predictions = torch.cat(
        all_aa_predictions,
        dim=0,
    )

    all_full_predictions = torch.cat(
        all_full_predictions,
        dim=0,
    )

    return {
        "targets": all_targets,
        "mean_predictions": (
            all_mean_predictions
        ),
        "aa_predictions": (
            all_aa_predictions
        ),
        "full_predictions": (
            all_full_predictions
        ),
        "per_ppi": per_ppi,
    }


# =============================================================================
# Training
# =============================================================================

def train_models(
    train_bundles,
    pair_lookups,
    aa_model,
    encoder,
    relation_encoder,
    decoder,
):

    aa_optimizer = (
        torch.optim.AdamW(
            aa_model.parameters(),
            lr=INITIAL_LR,
            weight_decay=WEIGHT_DECAY,
        )
    )

    aa_scheduler = (
        torch.optim.lr_scheduler
        .CosineAnnealingLR(
            aa_optimizer,
            T_max=NUM_STEPS,
            eta_min=MIN_LR,
        )
    )

    full_parameters = (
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

    full_optimizer = (
        torch.optim.AdamW(
            full_parameters,
            lr=INITIAL_LR,
            weight_decay=WEIGHT_DECAY,
        )
    )

    full_scheduler = (
        torch.optim.lr_scheduler
        .CosineAnnealingLR(
            full_optimizer,
            T_max=NUM_STEPS,
            eta_min=MIN_LR,
        )
    )

    rng = np.random.default_rng(
        SEED + 777
    )

    print(
        "\nTraining AA-only and Full models"
    )

    print(
        "-" * 100
    )

    for step in range(
        1,
        NUM_STEPS + 1,
    ):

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

        masked = (
            mask_physical_cross_pairs(
                graph=bundle.views.interface,
                batch_i=bundle.batch_i,
                len_a=bundle.len_a,
                mask_ratio=MASK_RATIO,
                seed=(
                    TRAIN_MASK_BASE_SEED
                    +
                    step
                ),
            )
        )

        # =====================================================================
        # AA-only
        # =====================================================================

        aa_model.train()

        aa_optimizer.zero_grad(
            set_to_none=True
        )

        aa_a, aa_b = (
            gather_aa_pair_indices(
                bundle=bundle,
                masked=masked,
                pair_lookup=(
                    pair_lookups[
                        bundle.ppi_id
                    ]
                ),
            )
        )

        aa_prediction = (
            aa_model(
                aa_a,
                aa_b,
            )
        )

        aa_loss = (
            masked_geometry_loss(
                aa_prediction,
                masked.clean_targets,
            )
        )

        if not torch.isfinite(
            aa_loss
        ):
            raise RuntimeError(
                f"Non-finite AA loss "
                f"at step {step}"
            )

        aa_loss.backward()

        aa_optimizer.step()
        aa_scheduler.step()

        # =====================================================================
        # Full
        # =====================================================================

        encoder.train()
        relation_encoder.train()
        decoder.train()

        full_optimizer.zero_grad(
            set_to_none=True
        )

        full_loss, _ = (
            forward_full_model(
                encoder=encoder,
                relation_encoder=relation_encoder,
                decoder=decoder,
                bundle=bundle,
                masked=masked,
            )
        )

        if not torch.isfinite(
            full_loss
        ):
            raise RuntimeError(
                f"Non-finite Full loss "
                f"at step {step}"
            )

        full_loss.backward()

        full_optimizer.step()
        full_scheduler.step()

        # =====================================================================
        # Logging
        # =====================================================================

        if (
            step == 1
            or
            step % PRINT_EVERY == 0
            or
            step == NUM_STEPS
        ):

            print(
                f"Step "
                f"{step:4d} | "
                f"PPI="
                f"{bundle.ppi_id:18s} | "
                f"AA="
                f"{float(aa_loss.item()):.6f} | "
                f"Full="
                f"{float(full_loss.item()):.6f}"
            )


# =============================================================================
# Printing helpers
# =============================================================================

def print_component_table(
    model_results,
):

    component_order = [
        "rbf_sum",
        "direction_sum",
        "orientation_sum",
        "rbf_absdiff",
        "direction_absdiff",
        "orientation_absdiff",
    ]

    print(
        "\nCanonical component decomposition"
    )

    print(
        "-" * 128
    )

    header = (
        f"{'Component':24s}"
        f"{'Mean MSE':>14s}"
        f"{'AA MSE':>14s}"
        f"{'Full MSE':>14s}"
        f"{'Variance':>14s}"
        f"{'Mean NMSE':>14s}"
        f"{'AA NMSE':>14s}"
        f"{'Full NMSE':>14s}"
    )

    print(
        header
    )

    print(
        "-" * 128
    )

    for component in component_order:

        mean_result = (
            model_results[
                "mean"
            ][
                component
            ]
        )

        aa_result = (
            model_results[
                "aa"
            ][
                component
            ]
        )

        full_result = (
            model_results[
                "full"
            ][
                component
            ]
        )

        print(
            f"{component:24s}"
            f"{mean_result.mse:14.6f}"
            f"{aa_result.mse:14.6f}"
            f"{full_result.mse:14.6f}"
            f"{mean_result.variance:14.6f}"
            f"{mean_result.normalized_mse:14.4f}"
            f"{aa_result.normalized_mse:14.4f}"
            f"{full_result.normalized_mse:14.4f}"
        )


def print_group_table(
    model_results,
):

    group_order = [
        "distance",
        "direction",
        "orientation",
        "overall",
    ]

    print(
        "\nGeometry-group decomposition"
    )

    print(
        "-" * 128
    )

    header = (
        f"{'Group':24s}"
        f"{'Mean MSE':>14s}"
        f"{'AA MSE':>14s}"
        f"{'Full MSE':>14s}"
        f"{'Variance':>14s}"
        f"{'Mean NMSE':>14s}"
        f"{'AA NMSE':>14s}"
        f"{'Full NMSE':>14s}"
    )

    print(
        header
    )

    print(
        "-" * 128
    )

    for group in group_order:

        mean_result = (
            model_results[
                "mean"
            ][
                group
            ]
        )

        aa_result = (
            model_results[
                "aa"
            ][
                group
            ]
        )

        full_result = (
            model_results[
                "full"
            ][
                group
            ]
        )

        print(
            f"{group:24s}"
            f"{mean_result.mse:14.6f}"
            f"{aa_result.mse:14.6f}"
            f"{full_result.mse:14.6f}"
            f"{mean_result.variance:14.6f}"
            f"{mean_result.normalized_mse:14.4f}"
            f"{aa_result.normalized_mse:14.4f}"
            f"{full_result.normalized_mse:14.4f}"
        )


# =============================================================================
# Main
# =============================================================================

def main():

    # =========================================================================
    # Setup
    # =========================================================================

    set_seed(
        SEED
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else
        "cpu"
    )

    # =========================================================================
    # Same deterministic Test12/13 dataset
    # =========================================================================

    (
        train_bundles,
        val_bundles,
        skipped,
    ) = select_small_dataset(
        device=device
    )

    # =========================================================================
    # Pair lookup
    # =========================================================================

    pair_lookups = {}

    for bundle in (
        train_bundles
        +
        val_bundles
    ):

        pair_lookups[
            bundle.ppi_id
        ] = (
            build_pair_lookup(
                bundle
            )
        )

    # =========================================================================
    # Fixed validation masks
    # =========================================================================

    val_masks = {}

    for val_index, bundle in enumerate(
        val_bundles
    ):

        val_masks[
            bundle.ppi_id
        ] = (
            mask_physical_cross_pairs(
                graph=bundle.views.interface,
                batch_i=bundle.batch_i,
                len_a=bundle.len_a,
                mask_ratio=MASK_RATIO,
                seed=(
                    VAL_MASK_BASE_SEED
                    +
                    val_index
                ),
            )
        )

    # =========================================================================
    # Global mean predictor
    # =========================================================================

    train_mean_target = (
        compute_training_target_mean(
            train_bundles
        )
    )

    # =========================================================================
    # Models
    # =========================================================================

    aa_model = (
        AAPairOnlyPredictor()
        .to(
            device
        )
    )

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
        CrossGeometryDecoder()
        .to(
            device
        )
    )

    # =========================================================================
    # Header
    # =========================================================================

    print(
        "=" * 100
    )

    print(
        "PAIR-3D Test14: Geometry Target Decomposition Diagnostic"
    )

    print(
        "=" * 100
    )

    print(
        f"\nDevice          : {device}"
    )

    print(
        f"Train PPIs      : "
        f"{len(train_bundles)}"
    )

    print(
        f"Validation PPIs : "
        f"{len(val_bundles)}"
    )

    print(
        f"Training steps  : "
        f"{NUM_STEPS}"
    )

    print(
        f"Mask ratio      : "
        f"{MASK_RATIO:.2f}"
    )

    # =========================================================================
    # Train
    # =========================================================================

    train_models(
        train_bundles=train_bundles,
        pair_lookups=pair_lookups,
        aa_model=aa_model,
        encoder=encoder,
        relation_encoder=relation_encoder,
        decoder=decoder,
    )

    # =========================================================================
    # Collect validation predictions
    # =========================================================================

    collected = (
        collect_validation_predictions(
            train_mean_target=(
                train_mean_target
            ),
            aa_model=aa_model,
            encoder=encoder,
            relation_encoder=relation_encoder,
            decoder=decoder,
            val_bundles=val_bundles,
            val_masks=val_masks,
            pair_lookups=pair_lookups,
        )
    )

    targets = (
        collected[
            "targets"
        ]
    )

    mean_predictions = (
        collected[
            "mean_predictions"
        ]
    )

    aa_predictions = (
        collected[
            "aa_predictions"
        ]
    )

    full_predictions = (
        collected[
            "full_predictions"
        ]
    )

    # =========================================================================
    # Decomposition
    # =========================================================================

    model_results = {
        "mean": (
            decompose_predictions(
                mean_predictions,
                targets,
            )
        ),

        "aa": (
            decompose_predictions(
                aa_predictions,
                targets,
            )
        ),

        "full": (
            decompose_predictions(
                full_predictions,
                targets,
            )
        ),
    }

    # =========================================================================
    # Report
    # =========================================================================

    print(
        "\n"
        + "=" * 100
    )

    print(
        "Validation diagnostic"
    )

    print(
        "=" * 100
    )

    print(
        f"\nTotal masked validation pairs : "
        f"{targets.shape[0]}"
    )

    print(
        f"Target shape                  : "
        f"{tuple(targets.shape)}"
    )

    print_component_table(
        model_results
    )

    print_group_table(
        model_results
    )

    # =========================================================================
    # Relative improvements
    # =========================================================================

    print(
        "\nFull PAIR-3D relative improvement over Global Mean"
    )

    print(
        "-" * 100
    )

    for group in [
        "distance",
        "direction",
        "orientation",
        "overall",
    ]:

        mean_mse = (
            model_results[
                "mean"
            ][
                group
            ].mse
        )

        full_mse = (
            model_results[
                "full"
            ][
                group
            ].mse
        )

        improvement = (
            (
                mean_mse
                -
                full_mse
            )
            /
            mean_mse
        )

        print(
            f"{group:16s} : "
            f"{100.0 * improvement:8.3f}% "
            f"lower loss"
        )

    # =========================================================================
    # Simple diagnostic interpretation
    # =========================================================================

    distance_better = (
        model_results[
            "full"
        ][
            "distance"
        ].mse
        <
        model_results[
            "mean"
        ][
            "distance"
        ].mse
    )

    direction_better = (
        model_results[
            "full"
        ][
            "direction"
        ].mse
        <
        model_results[
            "mean"
        ][
            "direction"
        ].mse
    )

    orientation_better = (
        model_results[
            "full"
        ][
            "orientation"
        ].mse
        <
        model_results[
            "mean"
        ][
            "orientation"
        ].mse
    )

    print(
        "\nDiagnostic summary"
    )

    print(
        "-" * 100
    )

    print(
        f"Distance    : "
        f"{'Full < Mean' if distance_better else 'Full >= Mean'}"
    )

    print(
        f"Direction   : "
        f"{'Full < Mean' if direction_better else 'Full >= Mean'}"
    )

    print(
        f"Orientation : "
        f"{'Full < Mean' if orientation_better else 'Full >= Mean'}"
    )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "Test14 완료"
    )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()