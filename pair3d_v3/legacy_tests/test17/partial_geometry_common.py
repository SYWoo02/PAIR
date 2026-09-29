"""
PAIR-3D Test17
Partial Geometry Masking / Conditional Geometry Reconstruction

===============================================================================
Motivation
===============================================================================

Test15:
    Full 28D geometry masking on a single PPI
    -> almost perfect reconstruction

Test16:
    Full 28D geometry masking across multiple PPIs
    -> held-out performance remained near Global Mean

Possible explanation:
    reconstructing ALL geometry components simultaneously from zeroed pair
    geometry may be too difficult for unseen PPIs.

Test17 asks:

    If only ONE geometric component is hidden while the others remain visible,
    can the model reconstruct that component on unseen PPIs?

Tasks
-------------------------------------------------------------------------------

A. RBF masking

    input edge geometry:
        [0_RBF | Direction | Orientation]

    target:
        RBF [16]


B. Direction masking

    input:
        [RBF | 0_Direction | Orientation]

    target:
        Direction [3]


C. Orientation masking

    input:
        [RBF | Direction | 0_Orientation]

    target:
        Orientation [9]


Important
-------------------------------------------------------------------------------

For a masked physical pair, BOTH directed edges are corrupted:

    i -> j
    j -> i

This avoids leakage through the reverse edge.

The decoder predicts only the masked component.

Baseline:
    training-set component-wise Global Mean.

Train:
    20 PPIs

Validation:
    5 held-out PPIs

Same deterministic subset selection as Test12-16.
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
# Geometry slices
# =============================================================================

GEOMETRY_COMPONENTS = {
    "rbf": {
        "slice": slice(0, 16),
        "dim": 16,
    },

    "direction": {
        "slice": slice(16, 19),
        "dim": 3,
    },

    "orientation": {
        "slice": slice(19, 28),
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
# Dataclass
# =============================================================================

@dataclass
class PartialMaskBatch:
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
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
# Partial mask construction
# =============================================================================

def mask_partial_geometry(
    bundle: PPIBundle,
    component: str,
    mask_ratio: float,
    seed: int,
):
    """
    Select physical cross pairs and zero ONLY one geometry component.

    For every selected physical pair:

        edge A -> B
        edge B -> A

    get the same component masked.

    Returns clean targets only for the masked component.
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

    num_pairs = len(records)

    if num_pairs == 0:
        raise ValueError(
            f"No physical cross pairs for "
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
            int(index)
        ]
        for index in selected_indices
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
            for record in selected_records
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
            for record in selected_records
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
            for record in selected_records
        ],
        dtype=torch.long,
        device=device,
    )

    # -------------------------------------------------------------------------
    # Clean targets BEFORE corruption
    # -------------------------------------------------------------------------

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

    # -------------------------------------------------------------------------
    # Clone tensor batch
    #
    # We avoid mutating bundle.batch_i.
    # -------------------------------------------------------------------------

    corrupted_batch = copy.copy(
        bundle.batch_i
    )

    corrupted_geometry = (
        bundle
        .batch_i
        .edge_geometry
        .clone()
    )

    # Both directions masked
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
        corrupted_batch=corrupted_batch,
        masked_pair_ids=pair_ids,
        edge_ab_indices=edge_ab_indices,
        edge_ba_indices=edge_ba_indices,
        target_ab=target_ab,
        target_ba=target_ba,
    )


# =============================================================================
# Ordered component decoder
# =============================================================================

class OrderedComponentDecoder(
    nn.Module
):
    """
    Shared directional decoder.

    Inputs:

        canonical relation token
        source interface state
        destination interface state
        source chain state
        destination chain state

    5 * 128 = 640 dims

    Output:
        masked geometry component only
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
        ** 2
    )

    loss_ba = torch.mean(
        (
            pred_ba
            -
            target_ba
        )
        ** 2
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
    # -------------------------------------------------------------------------
    # Clean single-chain views
    # -------------------------------------------------------------------------

    output_a = encode(
        encoder,
        bundle.batch_a,
    )

    output_b = encode(
        encoder,
        bundle.batch_b,
    )

    # -------------------------------------------------------------------------
    # Partially corrupted interface
    # -------------------------------------------------------------------------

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
        masked_pair_ids=(
            masked.masked_pair_ids
        ),
        edge_ab_indices=(
            masked.edge_ab_indices
        ),
        edge_ba_indices=(
            masked.edge_ba_indices
        ),
        len_a=bundle.len_a,
        output_a=output_a,
        output_b=output_b,
        output_i=output_i,
    )

    relation_output = (
        relation_encoder(
            edge_ab=edge_ab,
            edge_ba=edge_ba,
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

    # -------------------------------------------------------------------------
    # A -> B
    # -------------------------------------------------------------------------

    prediction_ab = (
        decoder(
            relation_token=relation_tokens,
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

    prediction_ba = (
        decoder(
            relation_token=relation_tokens,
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
            pred_ab=prediction_ab,
            target_ab=masked.target_ab,
            pred_ba=prediction_ba,
            target_ba=masked.target_ba,
        )
    )

    return {
        "losses": losses,
        "prediction_ab": prediction_ab,
        "prediction_ba": prediction_ba,
    }


# =============================================================================
# Global mean baseline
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
                    record[
                        "edge_ab"
                    ]
                )
                for record in records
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
                for record in records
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
# Evaluation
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

        # ---------------------------------------------------------------------
        # Global mean predictions
        # -------------------------------------------------------------------------

        mean_pred_ab = (
            global_mean
            .unsqueeze(0)
            .expand_as(
                masked.target_ab
            )
        )

        mean_pred_ba = (
            global_mean
            .unsqueeze(0)
            .expand_as(
                masked.target_ba
            )
        )

        mean_losses = (
            bidirectional_component_loss(
                pred_ab=mean_pred_ab,
                target_ab=(
                    masked.target_ab
                ),
                pred_ba=mean_pred_ba,
                target_ba=(
                    masked.target_ba
                ),
            )
        )

        # ---------------------------------------------------------------------
        # Full model
        # -------------------------------------------------------------------------

        output = (
            forward_partial_objective(
                encoder=encoder,
                relation_encoder=(
                    relation_encoder
                ),
                decoder=decoder,
                bundle=bundle,
                masked=masked,
            )
        )

        full_losses = (
            output[
                "losses"
            ]
        )

        per_ppi.append(
            {
                "ppi_id": bundle.ppi_id,

                "masked_pairs": int(
                    masked
                    .masked_pair_ids
                    .numel()
                ),

                "mean_total": float(
                    mean_losses[
                        "total"
                    ].item()
                ),

                "full_total": float(
                    full_losses[
                        "total"
                    ].item()
                ),

                "full_ab": float(
                    full_losses[
                        "ab"
                    ].item()
                ),

                "full_ba": float(
                    full_losses[
                        "ba"
                    ].item()
                ),
            }
        )

    mean_baseline = float(
        np.mean(
            [
                x["mean_total"]
                for x in per_ppi
            ]
        )
    )

    full_total = float(
        np.mean(
            [
                x["full_total"]
                for x in per_ppi
            ]
        )
    )

    full_ab = float(
        np.mean(
            [
                x["full_ab"]
                for x in per_ppi
            ]
        )
    )

    full_ba = float(
        np.mean(
            [
                x["full_ba"]
                for x in per_ppi
            ]
        )
    )

    return {
        "mean_total": mean_baseline,
        "full_total": full_total,
        "full_ab": full_ab,
        "full_ba": full_ba,
        "per_ppi": per_ppi,
    }


# =============================================================================
# Main experiment
# =============================================================================

def run_experiment(
    component: str,
):
    if component not in GEOMETRY_COMPONENTS:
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
    # Same 20/5 subset
    # =========================================================================

    (
        train_bundles,
        val_bundles,
        skipped,
    ) = select_small_dataset(
        device=device
    )

    train_ids = {
        x.ppi_id
        for x in train_bundles
    }

    val_ids = {
        x.ppi_id
        for x in val_bundles
    }

    if not train_ids.isdisjoint(
        val_ids
    ):
        raise AssertionError(
            "Train/validation overlap."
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
                bundle=bundle,
                component=component,
                mask_ratio=MASK_RATIO,
                seed=(
                    VAL_MASK_BASE_SEED
                    +
                    index
                ),
            )
        )

    # =========================================================================
    # Global mean
    # =========================================================================

    (
        global_mean,
        num_mean_edges,
    ) = compute_component_global_mean(
        train_bundles=train_bundles,
        component=component,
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
            lr=INITIAL_LR,
            weight_decay=WEIGHT_DECAY,
        )
    )

    scheduler = (
        torch.optim.lr_scheduler
        .CosineAnnealingLR(
            optimizer,
            T_max=NUM_STEPS,
            eta_min=MIN_LR,
        )
    )

    # =========================================================================
    # Initial validation
    # =========================================================================

    initial_val = (
        evaluate_validation_set(
            component=component,
            global_mean=global_mean,
            encoder=encoder,
            relation_encoder=(
                relation_encoder
            ),
            decoder=decoder,
            val_bundles=val_bundles,
            val_masks=val_masks,
        )
    )

    best_full_loss = (
        initial_val[
            "full_total"
        ]
    )

    best_step = 0

    best_state = None

    # =========================================================================
    # Tracking
    # =========================================================================

    rng = np.random.default_rng(
        SEED + 777
    )

    train_history = []

    ppi_counts = {
        bundle.ppi_id: 0
        for bundle in train_bundles
    }

    numerical_stability = True

    # =========================================================================
    # Header
    # =========================================================================

    print(
        "=" * 100
    )

    print(
        f"PAIR-3D Test17: "
        f"Partial Geometry Masking "
        f"[{component.upper()}]"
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
        f"Full model  : "
        f"{initial_val['full_total']:.8f}"
    )

    print(
        "\nTraining"
    )

    print(
        "-" * 100
    )

    # =========================================================================
    # Training
    # =========================================================================

    for step in range(
        1,
        NUM_STEPS + 1,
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
                bundle=bundle,
                component=component,
                mask_ratio=MASK_RATIO,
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
                encoder=encoder,
                relation_encoder=(
                    relation_encoder
                ),
                decoder=decoder,
                bundle=bundle,
                masked=masked,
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
                f"Non-finite loss "
                f"at step {step}"
            )

        loss.backward()

        gradient_ok, bad_name = (
            gradients_are_finite(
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
        )

        if not gradient_ok:
            numerical_stability = False

            raise RuntimeError(
                f"Non-finite gradient "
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

        if (
            step == 1
            or
            step % PRINT_EVERY == 0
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
            step % EVAL_EVERY == 0
            or
            step == NUM_STEPS
        ):

            metrics = (
                evaluate_validation_set(
                    component=component,
                    global_mean=global_mean,
                    encoder=encoder,
                    relation_encoder=(
                        relation_encoder
                    ),
                    decoder=decoder,
                    val_bundles=val_bundles,
                    val_masks=val_masks,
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

                best_step = step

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

            ratio = (
                metrics[
                    "full_total"
                ]
                /
                metrics[
                    "mean_total"
                ]
            )

            print(
                "          "
                "VAL | "
                f"Mean="
                f"{metrics['mean_total']:.6f} | "
                f"Full="
                f"{metrics['full_total']:.6f} | "
                f"Full/Mean="
                f"{ratio:.4f} | "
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
            component=component,
            global_mean=global_mean,
            encoder=encoder,
            relation_encoder=(
                relation_encoder
            ),
            decoder=decoder,
            val_bundles=val_bundles,
            val_masks=val_masks,
        )
    )

    # =========================================================================
    # Restore best
    # =========================================================================

    if best_state is not None:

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
            component=component,
            global_mean=global_mean,
            encoder=encoder,
            relation_encoder=(
                relation_encoder
            ),
            decoder=decoder,
            val_bundles=val_bundles,
            val_masks=val_masks,
        )
    )

    # =========================================================================
    # Train statistics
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
    # Metrics
    # =========================================================================

    baseline = (
        best_val[
            "mean_total"
        ]
    )

    full = (
        best_val[
            "full_total"
        ]
    )

    improvement = (
        (
            baseline
            -
            full
        )
        /
        baseline
    )

    per_ppi_wins = sum(
        x[
            "full_total"
        ]
        <
        x[
            "mean_total"
        ]
        for x in (
            best_val[
                "per_ppi"
            ]
        )
    )

    # =========================================================================
    # Diagnostic PASS rules
    # =========================================================================

    split_pass = (
        train_ids.isdisjoint(
            val_ids
        )
    )

    coverage_pass = all(
        x > 0
        for x in (
            ppi_counts.values()
        )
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
        full
        <
        baseline
    )

    majority_pass = (
        per_ppi_wins
        >= 3
    )

    # diagnostic-only threshold
    meaningful_improvement_pass = (
        improvement
        >= 0.05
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
        + "=" * 100
    )

    print(
        f"Final metrics [{component.upper()}]"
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
        f"Global Mean       : "
        f"{baseline:.8f}"
    )

    print(
        f"Initial Full      : "
        f"{initial_val['full_total']:.8f}"
    )

    print(
        f"Final Full        : "
        f"{final_val['full_total']:.8f}"
    )

    print(
        f"Best Full         : "
        f"{full:.8f} "
        f"(step {best_step})"
    )

    print(
        f"Full / Mean       : "
        f"{full / baseline:.6f}"
    )

    print(
        f"Relative improvement : "
        f"{100.0 * improvement:.2f}%"
    )

    print(
        f"Per-PPI wins      : "
        f"{per_ppi_wins}/"
        f"{len(val_bundles)}"
    )

    print(
        "\nPer-PPI validation"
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
            f"Full="
            f"{item['full_total']:.6f} | "
            f"improvement="
            f"{100.0 * ppi_improvement:7.2f}%"
        )

    print(
        "\nValidation results"
    )

    print(
        "-" * 100
    )

    print(
        "[17-A Numerical stability] "
        +
        (
            "PASS"
            if numerical_stability
            else
            "FAIL"
        )
    )

    print(
        "[17-B Held-out PPI separation] "
        +
        (
            "PASS"
            if split_pass
            else
            "FAIL"
        )
    )

    print(
        "[17-C Train PPI coverage] "
        +
        (
            "PASS"
            if coverage_pass
            else
            "FAIL"
        )
    )

    print(
        "[17-D Multi-PPI optimization] "
        +
        (
            "PASS"
            if optimization_pass
            else
            "FAIL"
        )
    )

    print(
        "[17-E Held-out learning] "
        +
        (
            "PASS"
            if heldout_learning_pass
            else
            "FAIL"
        )
    )

    print(
        "[17-F Full vs Global Mean] "
        +
        (
            "PASS"
            if baseline_pass
            else
            "FAIL"
        )
    )

    print(
        "[17-G Per-PPI majority] "
        +
        (
            "PASS"
            if majority_pass
            else
            "FAIL"
        )
    )

    print(
        "[17-H >=5% improvement diagnostic] "
        +
        (
            "PASS"
            if meaningful_improvement_pass
            else
            "FAIL"
        )
    )

    print(
        "\n"
        + "=" * 100
    )

    if final_pass:

        print(
            f"Test17-{component.upper()} "
            f"최종 결과: PASS"
        )

    else:

        print(
            f"Test17-{component.upper()} "
            f"최종 결과: FAIL"
        )

    print(
        "=" * 100
    )