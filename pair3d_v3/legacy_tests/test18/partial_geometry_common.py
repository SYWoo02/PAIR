"""
PAIR-3D Test18-B
Side-chain-aware Partial Geometry Reconstruction

===============================================================================
Purpose
===============================================================================

Test17-Orientation showed:

    Global Mean:
        0.33062019

    Best backbone-only Full:
        0.32820431

    Relative improvement over Mean:
        ~0.73%

Therefore the current question is:

    Does explicit side-chain conformation information improve
    held-out orientation reconstruction?

Test18-B adds:

    local CA -> side-chain heavy-atom centroid direction [3]
    side-chain validity mask [1]

to the residue node input.

Everything else is intentionally kept identical to Test17:

    - same 20 train PPIs
    - same 5 held-out validation PPIs
    - same mask ratio
    - same mask seeds
    - same orientation corruption
    - same relation encoder
    - same ordered decoder
    - same optimizer
    - same LR schedule
    - same 3000 training steps

This makes Test18-B a controlled feature ablation.

===============================================================================
Orientation task
===============================================================================

Input cross-edge geometry:

    [RBF | Direction | 0_Orientation]

Target:

    Orientation [9]

For every masked physical pair:

    A -> B
    B -> A

are BOTH corrupted.

This avoids reverse-edge leakage.

===============================================================================
Side-chain information
===============================================================================

For every residue i:

    s_i =
        O_i^T
        normalize(
            sidechain_centroid_i - CA_i
        )

Encoder node initialization:

    h_i^(0)
        =
        Emb(AA_i)
        +
        W_SC [
            s_i
            ||
            mask_i
        ]

The side-chain feature is NOT corrupted in Test18-B.

This experiment asks whether side-chain conformation provides useful
conditional information for reconstructing masked backbone-frame orientation.
"""

from __future__ import annotations

import copy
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
    extract_cross_pair_edges,
)

from pair3d_v3.objective.relation_gather import (
    gather_masked_relation_inputs,
)

from pair3d_v3.test12.train_small_multi_ppi import (
    PPIBundle,
    select_small_dataset,
)


# =============================================================================
# Geometry components
# =============================================================================

GEOMETRY_COMPONENTS = {
    "rbf": {
        "slice": slice(
            0,
            16,
        ),
        "dim": 16,
    },

    "direction": {
        "slice": slice(
            16,
            19,
        ),
        "dim": 3,
    },

    "orientation": {
        "slice": slice(
            19,
            28,
        ),
        "dim": 9,
    },
}


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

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


# =============================================================================
# Test17 reference
# =============================================================================

# Final held-out result from the backbone-only Test17 Orientation experiment.
#
# This is NOT used for optimization.
# It is reported only for direct controlled comparison.

TEST17_BACKBONE_BEST = 0.32820431

TEST17_GLOBAL_MEAN = 0.33062019


# =============================================================================
# Dataclass
# =============================================================================

@dataclass
class PartialMaskBatch:
    """
    One partially corrupted Interface View.

    corrupted_batch:
        GraphTensorBatch whose selected geometry component has been zeroed.

    masked_pair_ids:
        physical cross-chain pair IDs.

    edge_ab_indices:
        directed A -> B edge indices.

    edge_ba_indices:
        directed B -> A edge indices.

    target_ab / target_ba:
        clean orientation targets.
    """

    corrupted_batch: object

    masked_pair_ids: torch.Tensor

    edge_ab_indices: torch.Tensor
    edge_ba_indices: torch.Tensor

    target_ab: torch.Tensor
    target_ba: torch.Tensor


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
# Encoder helper
# =============================================================================

def encode(
    encoder,
    batch,
):
    """
    Test18-B encoder path.

    IMPORTANT
    ---------------------------------------------------------------------------

    Test17 passed only:

        AA
        edge_index
        edge_geometry
        edge_type

    Test18-B additionally passes:

        sidechain_direction
        sidechain_mask

    This is the ONLY representation-level change from Test17.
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
# Gradient validation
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
# Partial geometry corruption
# =============================================================================

def mask_partial_geometry(
    bundle: PPIBundle,
    component: str,
    mask_ratio: float,
    seed: int,
):
    """
    Zero exactly one geometry component for selected physical cross pairs.

    Orientation task:

        clean:
            [RBF | Direction | Orientation]

        corrupted:
            [RBF | Direction | 0]

    Both directed edges belonging to the same physical pair are masked.

    Side-chain node features are intentionally left untouched.
    """

    if component not in GEOMETRY_COMPONENTS:

        raise ValueError(
            f"Unknown component: {component}"
        )

    component_slice = (
        GEOMETRY_COMPONENTS[
            component
        ][
            "slice"
        ]
    )

    records = (
        extract_cross_pair_edges(
            graph=bundle.views.interface,
            len_a=bundle.len_a,
        )
    )

    num_pairs = len(
        records
    )

    if num_pairs == 0:

        raise ValueError(
            "No physical cross pairs for "
            f"{bundle.ppi_id}"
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

    selected_indices = (
        rng.choice(
            num_pairs,
            size=num_masked,
            replace=False,
        )
    )

    selected_records = [
        records[
            int(
                index
            )
        ]
        for index
        in selected_indices
    ]

    device = (
        bundle
        .batch_i
        .edge_geometry
        .device
    )

    pair_ids = torch.tensor(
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

    # =========================================================================
    # Clean targets before corruption
    # =========================================================================

    clean_geometry = (
        bundle
        .batch_i
        .edge_geometry
    )

    target_ab = (
        clean_geometry[
            edge_ab_indices,
            component_slice,
        ]
        .clone()
    )

    target_ba = (
        clean_geometry[
            edge_ba_indices,
            component_slice,
        ]
        .clone()
    )

    # =========================================================================
    # Shallow-copy GraphTensorBatch
    #
    # Important:
    #     sidechain_direction and sidechain_mask remain exactly the same tensors.
    #
    # Only edge_geometry is replaced with a corrupted clone.
    # =========================================================================

    corrupted_batch = copy.copy(
        bundle.batch_i
    )

    corrupted_geometry = (
        bundle
        .batch_i
        .edge_geometry
        .clone()
    )

    corrupted_geometry[
        edge_ab_indices,
        component_slice,
    ] = 0.0

    corrupted_geometry[
        edge_ba_indices,
        component_slice,
    ] = 0.0

    corrupted_batch.edge_geometry = (
        corrupted_geometry
    )

    return PartialMaskBatch(
        corrupted_batch=(
            corrupted_batch
        ),

        masked_pair_ids=(
            pair_ids
        ),

        edge_ab_indices=(
            edge_ab_indices
        ),

        edge_ba_indices=(
            edge_ba_indices
        ),

        target_ab=(
            target_ab
        ),

        target_ba=(
            target_ba
        ),
    )


# =============================================================================
# Ordered component decoder
# =============================================================================

class OrderedComponentDecoder(
    nn.Module
):
    """
    Same decoder as Test17.

    Inputs:

        canonical relation token       128
        source Interface state         128
        destination Interface state    128
        source Chain state             128
        destination Chain state        128

    Total:

        640

    Output:

        selected geometry component

    For Orientation:

        9D
    """

    def __init__(
        self,
        output_dim: int,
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
                output_dim,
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


# =============================================================================
# Loss
# =============================================================================

def bidirectional_component_loss(
    pred_ab,
    target_ab,
    pred_ba,
    target_ba,
):

    loss_ab = torch.mean(
        (
            pred_ab
            -
            target_ab
        )
        **
        2
    )

    loss_ba = torch.mean(
        (
            pred_ba
            -
            target_ba
        )
        **
        2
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
        "total": total,
        "ab": loss_ab,
        "ba": loss_ba,
    }


# =============================================================================
# Full forward
# =============================================================================

def forward_partial_objective(
    encoder,
    relation_encoder,
    decoder,
    bundle,
    masked,
):
    """
    Shared encoder is used for:

        Chain A
        Chain B
        corrupted Interface

    All three views receive their corresponding side-chain centroid features.
    """

    # =========================================================================
    # Clean Chain Views
    # =========================================================================

    output_a = encode(
        encoder,
        bundle.batch_a,
    )

    output_b = encode(
        encoder,
        bundle.batch_b,
    )

    # =========================================================================
    # Corrupted Interface View
    # =========================================================================

    output_i = encode(
        encoder,
        masked.corrupted_batch,
    )

    # =========================================================================
    # Gather masked physical-pair representations
    # =========================================================================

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

    # =========================================================================
    # Canonical relation
    # =========================================================================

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

    relation_tokens = (
        relation_output
        .relation_tokens
    )

    # =========================================================================
    # Ordered A -> B prediction
    # =========================================================================

    prediction_ab = (
        decoder(
            relation_token=(
                relation_tokens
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

    # =========================================================================
    # Ordered B -> A prediction
    # =========================================================================

    prediction_ba = (
        decoder(
            relation_token=(
                relation_tokens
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

    losses = (
        bidirectional_component_loss(
            pred_ab=(
                prediction_ab
            ),

            target_ab=(
                masked.target_ab
            ),

            pred_ba=(
                prediction_ba
            ),

            target_ba=(
                masked.target_ba
            ),
        )
    )

    return {
        "losses": losses,

        "prediction_ab": (
            prediction_ab
        ),

        "prediction_ba": (
            prediction_ba
        ),
    }


# =============================================================================
# Training-set Global Mean baseline
# =============================================================================

@torch.no_grad()
def compute_component_global_mean(
    train_bundles,
    component,
):

    component_slice = (
        GEOMETRY_COMPONENTS[
            component
        ][
            "slice"
        ]
    )

    values = []

    for bundle in train_bundles:

        records = (
            extract_cross_pair_edges(
                graph=(
                    bundle
                    .views
                    .interface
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

        values.append(
            geometry[
                edge_ab,
                component_slice,
            ]
        )

        values.append(
            geometry[
                edge_ba,
                component_slice,
            ]
        )

    values = torch.cat(
        values,
        dim=0,
    )

    global_mean = (
        values.mean(
            dim=0
        )
    )

    return (
        global_mean,

        int(
            values.shape[0]
        ),
    )


# =============================================================================
# Validation
# =============================================================================

@torch.no_grad()
def evaluate_validation_set(
    component,
    global_mean,
    encoder,
    relation_encoder,
    decoder,
    val_bundles,
    val_masks,
):

    encoder.eval()
    relation_encoder.eval()
    decoder.eval()

    per_ppi = []

    for bundle in val_bundles:

        masked = (
            val_masks[
                bundle.ppi_id
            ]
        )

        # =====================================================================
        # Global Mean
        # =====================================================================

        mean_pred_ab = (
            global_mean
            .unsqueeze(
                0
            )
            .expand_as(
                masked.target_ab
            )
        )

        mean_pred_ba = (
            global_mean
            .unsqueeze(
                0
            )
            .expand_as(
                masked.target_ba
            )
        )

        mean_losses = (
            bidirectional_component_loss(
                pred_ab=(
                    mean_pred_ab
                ),

                target_ab=(
                    masked.target_ab
                ),

                pred_ba=(
                    mean_pred_ba
                ),

                target_ba=(
                    masked.target_ba
                ),
            )
        )

        # =====================================================================
        # Side-chain-aware model
        # =====================================================================

        output = (
            forward_partial_objective(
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
            )
        )

        full_losses = (
            output[
                "losses"
            ]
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

                "mean_total":
                    float(
                        mean_losses[
                            "total"
                        ].item()
                    ),

                "full_total":
                    float(
                        full_losses[
                            "total"
                        ].item()
                    ),

                "full_ab":
                    float(
                        full_losses[
                            "ab"
                        ].item()
                    ),

                "full_ba":
                    float(
                        full_losses[
                            "ba"
                        ].item()
                    ),
            }
        )

    mean_baseline = float(
        np.mean(
            [
                x[
                    "mean_total"
                ]
                for x
                in per_ppi
            ]
        )
    )

    full_total = float(
        np.mean(
            [
                x[
                    "full_total"
                ]
                for x
                in per_ppi
            ]
        )
    )

    full_ab = float(
        np.mean(
            [
                x[
                    "full_ab"
                ]
                for x
                in per_ppi
            ]
        )
    )

    full_ba = float(
        np.mean(
            [
                x[
                    "full_ba"
                ]
                for x
                in per_ppi
            ]
        )
    )

    return {
        "mean_total": (
            mean_baseline
        ),

        "full_total": (
            full_total
        ),

        "full_ab": (
            full_ab
        ),

        "full_ba": (
            full_ba
        ),

        "per_ppi": (
            per_ppi
        ),
    }


# =============================================================================
# Main experiment
# =============================================================================

def run_experiment(
    component: str = "orientation",
):

    if component not in (
        GEOMETRY_COMPONENTS
    ):

        raise ValueError(
            component
        )

    set_seed(
        SEED
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else
        "cpu"
    )

    component_dim = (
        GEOMETRY_COMPONENTS[
            component
        ][
            "dim"
        ]
    )

    # =========================================================================
    # Same deterministic 20 / 5 Test17 split
    # =========================================================================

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

    # =========================================================================
    # Sanity: Test18 tensors must actually exist
    # =========================================================================

    all_bundles = (
        train_bundles
        +
        val_bundles
    )

    for bundle in all_bundles:

        for view_name, batch in (
            (
                "A",
                bundle.batch_a,
            ),
            (
                "B",
                bundle.batch_b,
            ),
            (
                "I",
                bundle.batch_i,
            ),
        ):

            if not hasattr(
                batch,
                "sidechain_direction",
            ):

                raise RuntimeError(
                    "Missing sidechain_direction "
                    f"for {bundle.ppi_id} "
                    f"view={view_name}"
                )

            if not hasattr(
                batch,
                "sidechain_mask",
            ):

                raise RuntimeError(
                    "Missing sidechain_mask "
                    f"for {bundle.ppi_id} "
                    f"view={view_name}"
                )

            if (
                batch
                .sidechain_direction
                .shape[-1]
                !=
                3
            ):

                raise RuntimeError(
                    "Unexpected sidechain "
                    "direction dimension."
                )

            if (
                batch
                .sidechain_mask
                .shape[-1]
                !=
                1
            ):

                raise RuntimeError(
                    "Unexpected sidechain "
                    "mask dimension."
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
                    component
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
    # Global Mean
    # =========================================================================

    (
        global_mean,
        num_mean_edges,
    ) = (
        compute_component_global_mean(
            train_bundles=(
                train_bundles
            ),

            component=(
                component
            ),
        )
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
        OrderedComponentDecoder(
            output_dim=(
                component_dim
            )
        )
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

    initial_val = (
        evaluate_validation_set(
            component=(
                component
            ),

            global_mean=(
                global_mean
            ),

            encoder=(
                encoder
            ),

            relation_encoder=(
                relation_encoder
            ),

            decoder=(
                decoder
            ),

            val_bundles=(
                val_bundles
            ),

            val_masks=(
                val_masks
            ),
        )
    )

    best_full_loss = (
        initial_val[
            "full_total"
        ]
    )

    best_step = 0

    # IMPORTANT:
    # Keep the initial state as a valid best checkpoint.
    # This avoids a mismatch if training never improves over step 0.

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
        "=" * 100
    )

    print(
        "PAIR-3D Test18-B: "
        "Orientation Masking + "
        "Side-chain Centroid Direction"
    )

    print(
        "=" * 100
    )

    print(
        f"\nDevice                  : "
        f"{device}"
    )

    print(
        f"Component               : "
        f"{component}"
    )

    print(
        f"Component dim           : "
        f"{component_dim}"
    )

    print(
        f"Train PPIs              : "
        f"{len(train_bundles)}"
    )

    print(
        f"Validation PPIs         : "
        f"{len(val_bundles)}"
    )

    print(
        f"Mask ratio              : "
        f"{MASK_RATIO:.2f}"
    )

    print(
        f"Training steps          : "
        f"{NUM_STEPS}"
    )

    print(
        f"Global mean train edges : "
        f"{num_mean_edges}"
    )

    print(
        f"Skipped candidates      : "
        f"{len(skipped)}"
    )

    print(
        "\nControlled comparison"
    )

    print(
        "-" * 100
    )

    print(
        "Test17 input : "
        "AA + backbone geometry"
    )

    print(
        "Test18 input : "
        "AA + backbone geometry "
        "+ side-chain centroid direction"
    )

    print(
        f"Test17 best orientation : "
        f"{TEST17_BACKBONE_BEST:.8f}"
    )

    print(
        "\nInitial held-out validation"
    )

    print(
        "-" * 100
    )

    print(
        f"Global Mean : "
        f"{initial_val['mean_total']:.8f}"
    )

    print(
        f"SC model    : "
        f"{initial_val['full_total']:.8f}"
    )

    print(
        "\nTraining"
    )

    print(
        "-" * 100
    )

    # =========================================================================
    # Training loop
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
                    component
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
            forward_partial_objective(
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
            )
        )

        loss = (
            output[
                "losses"
            ][
                "total"
            ]
        )

        # =====================================================================
        # Numerical stability
        # =====================================================================

        if not torch.isfinite(
            loss
        ):

            numerical_stability = False

            raise RuntimeError(
                "Non-finite loss "
                f"at step {step}"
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
                f"at step {step}: "
                f"{bad_name}"
            )

        optimizer.step()

        scheduler.step()

        train_history.append(
            float(
                loss.item()
            )
        )

        # =====================================================================
        # Training log
        # =====================================================================

        if (
            step == 1
            or
            step
            %
            PRINT_EVERY
            ==
            0
        ):

            window_size = min(
                TRAIN_WINDOW,
                len(
                    train_history
                ),
            )

            train_ma = float(
                np.mean(
                    train_history[
                        -window_size:
                    ]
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
                f"PPI="
                f"{bundle.ppi_id:18s} | "
                f"train="
                f"{float(loss.item()):.6f} | "
                f"MA{TRAIN_WINDOW}="
                f"{train_ma:.6f} | "
                f"A->B="
                f"{float(output['losses']['ab'].item()):.6f} | "
                f"B->A="
                f"{float(output['losses']['ba'].item()):.6f} | "
                f"lr="
                f"{current_lr:.2e}"
            )

        # =====================================================================
        # Validation
        # =====================================================================

        if (
            step
            %
            EVAL_EVERY
            ==
            0
            or
            step
            ==
            NUM_STEPS
        ):

            metrics = (
                evaluate_validation_set(
                    component=(
                        component
                    ),

                    global_mean=(
                        global_mean
                    ),

                    encoder=(
                        encoder
                    ),

                    relation_encoder=(
                        relation_encoder
                    ),

                    decoder=(
                        decoder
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
                    "full_total"
                ]
                <
                best_full_loss
            ):

                best_full_loss = (
                    metrics[
                        "full_total"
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

            ratio_mean = (
                metrics[
                    "full_total"
                ]
                /
                metrics[
                    "mean_total"
                ]
            )

            ratio_test17 = (
                metrics[
                    "full_total"
                ]
                /
                TEST17_BACKBONE_BEST
            )

            print(
                "          "
                "VAL | "
                f"Mean="
                f"{metrics['mean_total']:.6f} | "
                f"SC="
                f"{metrics['full_total']:.6f} | "
                f"SC/Mean="
                f"{ratio_mean:.4f} | "
                f"SC/Test17="
                f"{ratio_test17:.4f} | "
                f"A->B="
                f"{metrics['full_ab']:.6f} | "
                f"B->A="
                f"{metrics['full_ba']:.6f}"
            )

    # =========================================================================
    # Final current checkpoint
    # =========================================================================

    final_val = (
        evaluate_validation_set(
            component=(
                component
            ),

            global_mean=(
                global_mean
            ),

            encoder=(
                encoder
            ),

            relation_encoder=(
                relation_encoder
            ),

            decoder=(
                decoder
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
    # Restore best checkpoint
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
        evaluate_validation_set(
            component=(
                component
            ),

            global_mean=(
                global_mean
            ),

            encoder=(
                encoder
            ),

            relation_encoder=(
                relation_encoder
            ),

            decoder=(
                decoder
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
    # Training statistics
    # =========================================================================

    window_size = min(
        TRAIN_WINDOW,
        len(
            train_history
        ),
    )

    initial_train_ma = float(
        np.mean(
            train_history[
                :window_size
            ]
        )
    )

    final_train_ma = float(
        np.mean(
            train_history[
                -window_size:
            ]
        )
    )

    # =========================================================================
    # Main metrics
    # =========================================================================

    baseline = (
        best_val[
            "mean_total"
        ]
    )

    sidechain_full = (
        best_val[
            "full_total"
        ]
    )

    improvement_vs_mean = (
        (
            baseline
            -
            sidechain_full
        )
        /
        baseline
    )

    improvement_vs_test17 = (
        (
            TEST17_BACKBONE_BEST
            -
            sidechain_full
        )
        /
        TEST17_BACKBONE_BEST
    )

    per_ppi_wins = sum(
        item[
            "full_total"
        ]
        <
        item[
            "mean_total"
        ]
        for item
        in best_val[
            "per_ppi"
        ]
    )

    # =========================================================================
    # Diagnostic rules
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
        best_full_loss
        <
        initial_val[
            "full_total"
        ]
    )

    baseline_pass = (
        sidechain_full
        <
        baseline
    )

    majority_pass = (
        per_ppi_wins
        >=
        3
    )

    meaningful_mean_pass = (
        improvement_vs_mean
        >=
        0.05
    )

    improves_test17_pass = (
        sidechain_full
        <
        TEST17_BACKBONE_BEST
    )

    meaningful_test17_pass = (
        improvement_vs_test17
        >=
        0.05
    )

    final_pass = (
        numerical_stability
        and
        split_pass
        and
        coverage_pass
        and
        optimization_pass
        and
        heldout_learning_pass
        and
        baseline_pass
        and
        majority_pass
    )

    # =========================================================================
    # Report
    # =========================================================================

    print(
        "\n"
        +
        "=" * 100
    )

    print(
        "Final metrics "
        "[TEST18-B ORIENTATION + SIDE-CHAIN]"
    )

    print(
        "=" * 100
    )

    print(
        "\nTraining"
    )

    print(
        "-" * 100
    )

    print(
        f"Initial MA{TRAIN_WINDOW} : "
        f"{initial_train_ma:.8f}"
    )

    print(
        f"Final MA{TRAIN_WINDOW}   : "
        f"{final_train_ma:.8f}"
    )

    print(
        "\nHeld-out validation"
    )

    print(
        "-" * 100
    )

    print(
        f"Global Mean              : "
        f"{baseline:.8f}"
    )

    print(
        f"Test17 Backbone Best     : "
        f"{TEST17_BACKBONE_BEST:.8f}"
    )

    print(
        f"Initial Side-chain Full  : "
        f"{initial_val['full_total']:.8f}"
    )

    print(
        f"Final Side-chain Full    : "
        f"{final_val['full_total']:.8f}"
    )

    print(
        f"Best Side-chain Full     : "
        f"{sidechain_full:.8f} "
        f"(step {best_step})"
    )

    print(
        f"SC / Global Mean         : "
        f"{sidechain_full / baseline:.6f}"
    )

    print(
        f"SC / Test17 Backbone     : "
        f"{sidechain_full / TEST17_BACKBONE_BEST:.6f}"
    )

    print(
        f"Improvement vs Mean      : "
        f"{100.0 * improvement_vs_mean:.2f}%"
    )

    print(
        f"Improvement vs Test17    : "
        f"{100.0 * improvement_vs_test17:.2f}%"
    )

    print(
        f"Per-PPI wins vs Mean     : "
        f"{per_ppi_wins}/"
        f"{len(val_bundles)}"
    )

    print(
        "\nPer-PPI held-out validation"
    )

    print(
        "-" * 100
    )

    for item in (
        best_val[
            "per_ppi"
        ]
    ):

        ppi_improvement = (
            (
                item[
                    "mean_total"
                ]
                -
                item[
                    "full_total"
                ]
            )
            /
            item[
                "mean_total"
            ]
        )

        print(
            f"{item['ppi_id']:20s} | "
            f"Mean="
            f"{item['mean_total']:.6f} | "
            f"SC="
            f"{item['full_total']:.6f} | "
            f"improvement="
            f"{100.0 * ppi_improvement:7.2f}%"
        )

    print(
        "\nValidation checks"
    )

    print(
        "-" * 100
    )

    checks = [
        (
            "18-B-A Numerical stability",
            numerical_stability,
        ),

        (
            "18-B-B Held-out PPI separation",
            split_pass,
        ),

        (
            "18-B-C Train PPI coverage",
            coverage_pass,
        ),

        (
            "18-B-D Multi-PPI optimization",
            optimization_pass,
        ),

        (
            "18-B-E Held-out learning",
            heldout_learning_pass,
        ),

        (
            "18-B-F Side-chain Full vs Global Mean",
            baseline_pass,
        ),

        (
            "18-B-G Per-PPI majority vs Mean",
            majority_pass,
        ),

        (
            "18-B-H >=5% vs Mean diagnostic",
            meaningful_mean_pass,
        ),

        (
            "18-B-I Better than Test17 backbone",
            improves_test17_pass,
        ),

        (
            "18-B-J >=5% vs Test17 diagnostic",
            meaningful_test17_pass,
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

    print(
        "\n"
        +
        "=" * 100
    )

    if final_pass:

        print(
            "Test18-B 최종 실행 결과: PASS"
        )

    else:

        print(
            "Test18-B 최종 실행 결과: FAIL"
        )

    print(
        "=" * 100
    )

    # =========================================================================
    # Interpretation helper
    # =========================================================================

    print(
        "\nInterpretation"
    )

    print(
        "-" * 100
    )

    if improvement_vs_test17 >= 0.05:

        print(
            "Side-chain centroid direction provides "
            "a substantial positive orientation-reconstruction signal "
            "relative to the Test17 backbone-only model."
        )

    elif improvement_vs_test17 > 0.0:

        print(
            "Side-chain centroid direction improves over "
            "the Test17 backbone-only model, but the gain is modest."
        )

    else:

        print(
            "Side-chain centroid direction does not improve "
            "held-out orientation reconstruction over Test17."
        )

    print(
        "\nIMPORTANT:"
    )

    print(
        "This experiment measures reconstruction utility only. "
        "It does not yet establish that side-chain geometry improves "
        "downstream PPI representation quality."
    )