"""
PAIR-3D Test16
Multi-PPI Directional Geometry Generalization

===============================================================================
Purpose
===============================================================================

Test15 showed that the new directional geometry reconstruction objective is
fully optimizable on a single PPI with random masks.

Test16 asks the first real generalization question for this new objective:

    Can a model trained on multiple PPIs reconstruct directional geometry
    on completely unseen held-out PPIs?

Train:
    20 PPIs

Validation:
    5 held-out PPIs

Objective:
    canonical relation r_ij
        +
    ordered endpoint states
        ->
    g_i->j [28]
    g_j->i [28]

Baseline:
    Directional Global Mean

    A single 28D geometry vector calculated from ALL directed cross edges
    in TRAIN PPIs only.

Evaluation:
    component-balanced loss

        L = (
            L_RBF
            + L_direction
            + L_orientation
        ) / 3

Important:
    validation PPIs are never used for optimizer updates.

This remains a small-scale mechanistic generalization experiment,
not yet a publication-level benchmark.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import torch

from pair3d_v3.model.encoder import (
    SharedGeometricEncoder,
)

from pair3d_v3.model.canonical_relation import (
    CanonicalRelationEncoder,
)

from pair3d_v3.objective.masked_cross_geometry import (
    extract_cross_pair_edges,
    mask_physical_cross_pairs,
)

from pair3d_v3.objective.relation_gather import (
    gather_masked_relation_inputs,
)

from pair3d_v3.objective.directional_geometry import (
    OrderedGeometryDecoder,
    component_balanced_directional_loss,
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

PRINT_EVERY = 50
EVAL_EVERY = 200

TRAIN_WINDOW = 100

TRAIN_MASK_BASE_SEED = 500000
VAL_MASK_BASE_SEED = 600000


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
# Directional targets
# =============================================================================

def gather_directional_targets(
    clean_interface_batch,
    masked,
):
    """
    Clean directed geometry for masked physical pairs.

    Returns
    -------
    target_ab : [M, 28]
    target_ba : [M, 28]
    """

    target_ab = (
        clean_interface_batch
        .edge_geometry[
            masked.edge_ab_indices
        ]
    )

    target_ba = (
        clean_interface_batch
        .edge_geometry[
            masked.edge_ba_indices
        ]
    )

    return (
        target_ab,
        target_ba,
    )


# =============================================================================
# Full directional forward
# =============================================================================

def forward_directional_objective(
    encoder,
    relation_encoder,
    decoder,
    bundle: PPIBundle,
    masked,
):
    # -------------------------------------------------------------------------
    # Clean chain views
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
    # Corrupted interface
    # -------------------------------------------------------------------------

    output_i = encode(
        encoder,
        masked.corrupted_batch,
    )

    # -------------------------------------------------------------------------
    # Gather relation inputs
    # -------------------------------------------------------------------------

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

    # -------------------------------------------------------------------------
    # Canonical relation
    # -------------------------------------------------------------------------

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

    relation_tokens = (
        relation_output.relation_tokens
    )

    # -------------------------------------------------------------------------
    # A -> B prediction
    # -------------------------------------------------------------------------

    prediction_ab = (
        decoder(
            relation_token=relation_tokens,
            source_interface=h_a_interface,
            destination_interface=h_b_interface,
            source_chain=h_a_chain,
            destination_chain=h_b_chain,
        )
    )

    # -------------------------------------------------------------------------
    # B -> A prediction
    # -------------------------------------------------------------------------

    prediction_ba = (
        decoder(
            relation_token=relation_tokens,
            source_interface=h_b_interface,
            destination_interface=h_a_interface,
            source_chain=h_b_chain,
            destination_chain=h_a_chain,
        )
    )

    (
        target_ab,
        target_ba,
    ) = gather_directional_targets(
        clean_interface_batch=(
            bundle.batch_i
        ),
        masked=masked,
    )

    losses = (
        component_balanced_directional_loss(
            pred_ab=prediction_ab,
            target_ab=target_ab,
            pred_ba=prediction_ba,
            target_ba=target_ba,
        )
    )

    return {
        "losses": losses,

        "prediction_ab": prediction_ab,
        "prediction_ba": prediction_ba,

        "target_ab": target_ab,
        "target_ba": target_ba,
    }


# =============================================================================
# Global directional mean baseline
# =============================================================================

@torch.no_grad()
def compute_directional_global_mean(
    train_bundles,
):
    """
    Calculate ONE 28D global directed-geometry mean from TRAIN PPIs only.

    Both directions of every physical pair are pooled.

    Important:
        We do NOT calculate separate A->B and B->A means because chain
        ordering is arbitrary and should not create an artificial baseline
        advantage.
    """

    all_directed_geometry = []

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

        all_directed_geometry.append(
            geometry_ab
        )

        all_directed_geometry.append(
            geometry_ba
        )

    all_directed_geometry = (
        torch.cat(
            all_directed_geometry,
            dim=0,
        )
    )

    global_mean = (
        all_directed_geometry.mean(
            dim=0
        )
    )

    return (
        global_mean,
        int(
            all_directed_geometry.shape[0]
        ),
    )


# =============================================================================
# Baseline evaluation
# =============================================================================

@torch.no_grad()
def evaluate_global_mean(
    global_mean,
    bundle,
    masked,
):
    (
        target_ab,
        target_ba,
    ) = gather_directional_targets(
        clean_interface_batch=(
            bundle.batch_i
        ),
        masked=masked,
    )

    prediction_ab = (
        global_mean
        .unsqueeze(0)
        .expand_as(
            target_ab
        )
    )

    prediction_ba = (
        global_mean
        .unsqueeze(0)
        .expand_as(
            target_ba
        )
    )

    losses = (
        component_balanced_directional_loss(
            pred_ab=prediction_ab,
            target_ab=target_ab,
            pred_ba=prediction_ba,
            target_ba=target_ba,
        )
    )

    return {
        "total": float(
            losses.total.item()
        ),

        "rbf": float(
            losses.rbf.item()
        ),

        "direction": float(
            losses.direction.item()
        ),

        "orientation": float(
            losses.orientation.item()
        ),
    }


# =============================================================================
# Held-out validation
# =============================================================================

@torch.no_grad()
def evaluate_validation_set(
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
        # Mean baseline
        # ---------------------------------------------------------------------

        mean_metrics = (
            evaluate_global_mean(
                global_mean=global_mean,
                bundle=bundle,
                masked=masked,
            )
        )

        # ---------------------------------------------------------------------
        # Full model
        # ---------------------------------------------------------------------

        full_output = (
            forward_directional_objective(
                encoder=encoder,
                relation_encoder=relation_encoder,
                decoder=decoder,
                bundle=bundle,
                masked=masked,
            )
        )

        full_losses = (
            full_output[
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

                "physical_pairs": (
                    bundle.num_cross_pairs
                ),

                "mean_total": float(
                    mean_metrics[
                        "total"
                    ]
                ),

                "mean_rbf": float(
                    mean_metrics[
                        "rbf"
                    ]
                ),

                "mean_direction": float(
                    mean_metrics[
                        "direction"
                    ]
                ),

                "mean_orientation": float(
                    mean_metrics[
                        "orientation"
                    ]
                ),

                "full_total": float(
                    full_losses.total.item()
                ),

                "full_rbf": float(
                    full_losses.rbf.item()
                ),

                "full_direction": float(
                    full_losses.direction.item()
                ),

                "full_orientation": float(
                    full_losses.orientation.item()
                ),
            }
        )

    def mean_metric(
        name,
    ):
        return float(
            np.mean(
                [
                    item[name]
                    for item in per_ppi
                ]
            )
        )

    return {
        "mean_total": mean_metric(
            "mean_total"
        ),

        "mean_rbf": mean_metric(
            "mean_rbf"
        ),

        "mean_direction": mean_metric(
            "mean_direction"
        ),

        "mean_orientation": mean_metric(
            "mean_orientation"
        ),

        "full_total": mean_metric(
            "full_total"
        ),

        "full_rbf": mean_metric(
            "full_rbf"
        ),

        "full_direction": mean_metric(
            "full_direction"
        ),

        "full_orientation": mean_metric(
            "full_orientation"
        ),

        "per_ppi": per_ppi,
    }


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
    # Same deterministic 20/5 subset as Test12-14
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
        for bundle in train_bundles
    }

    val_ids = {
        bundle.ppi_id
        for bundle in val_bundles
    }

    if not train_ids.isdisjoint(
        val_ids
    ):
        raise AssertionError(
            "Train and validation PPI IDs overlap."
        )

    # =========================================================================
    # Fixed held-out validation masks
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
    # Directional global mean
    # =========================================================================

    (
        global_mean,
        num_mean_edges,
    ) = compute_directional_global_mean(
        train_bundles
    )

    # =========================================================================
    # Full model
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
        OrderedGeometryDecoder()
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
            global_mean=global_mean,
            encoder=encoder,
            relation_encoder=relation_encoder,
            decoder=decoder,
            val_bundles=val_bundles,
            val_masks=val_masks,
        )
    )

    best_full_total = (
        initial_val[
            "full_total"
        ]
    )

    best_full_step = 0

    best_state = None

    # =========================================================================
    # Training tracking
    # =========================================================================

    rng = np.random.default_rng(
        SEED + 777
    )

    train_history = []

    train_ppi_frequency = {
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
        "PAIR-3D Test16: Multi-PPI Directional Geometry Generalization"
    )

    print(
        "=" * 100
    )

    print(
        f"\nDevice                  : {device}"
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
        f"Initial LR              : "
        f"{INITIAL_LR:.1e}"
    )

    print(
        f"Minimum LR              : "
        f"{MIN_LR:.1e}"
    )

    print(
        f"Global-mean train edges : "
        f"{num_mean_edges}"
    )

    print(
        f"Skipped candidates      : "
        f"{len(skipped)}"
    )

    # -------------------------------------------------------------------------
    # Dataset
    # -------------------------------------------------------------------------

    print(
        "\nTrain subset"
    )

    print(
        "-" * 100
    )

    for index, bundle in enumerate(
        train_bundles,
        start=1,
    ):

        print(
            f"{index:2d}. "
            f"{bundle.ppi_id:20s} | "
            f"A={bundle.len_a:4d} "
            f"B={bundle.len_b:4d} | "
            f"cross pairs="
            f"{bundle.num_cross_pairs:4d}"
        )

    print(
        "\nHeld-out validation subset"
    )

    print(
        "-" * 100
    )

    for index, bundle in enumerate(
        val_bundles,
        start=1,
    ):

        num_masked = int(
            val_masks[
                bundle.ppi_id
            ]
            .masked_pair_ids
            .numel()
        )

        print(
            f"{index:2d}. "
            f"{bundle.ppi_id:20s} | "
            f"A={bundle.len_a:4d} "
            f"B={bundle.len_b:4d} | "
            f"cross pairs="
            f"{bundle.num_cross_pairs:4d} | "
            f"masked="
            f"{num_masked:3d}"
        )

    # =========================================================================
    # Initial validation report
    # =========================================================================

    print(
        "\nInitial held-out validation"
    )

    print(
        "-" * 100
    )

    print(
        "Global Mean"
    )

    print(
        f"    total       : "
        f"{initial_val['mean_total']:.8f}"
    )

    print(
        f"    RBF         : "
        f"{initial_val['mean_rbf']:.8f}"
    )

    print(
        f"    Direction   : "
        f"{initial_val['mean_direction']:.8f}"
    )

    print(
        f"    Orientation : "
        f"{initial_val['mean_orientation']:.8f}"
    )

    print(
        "Initial Full PAIR-3D"
    )

    print(
        f"    total       : "
        f"{initial_val['full_total']:.8f}"
    )

    print(
        f"    RBF         : "
        f"{initial_val['full_rbf']:.8f}"
    )

    print(
        f"    Direction   : "
        f"{initial_val['full_direction']:.8f}"
    )

    print(
        f"    Orientation : "
        f"{initial_val['full_orientation']:.8f}"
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
        NUM_STEPS + 1,
    ):

        encoder.train()
        relation_encoder.train()
        decoder.train()

        # ---------------------------------------------------------------------
        # Uniform random PPI sampling
        # ---------------------------------------------------------------------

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

        train_ppi_frequency[
            bundle.ppi_id
        ] += 1

        # ---------------------------------------------------------------------
        # Random mask
        # ---------------------------------------------------------------------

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

        optimizer.zero_grad(
            set_to_none=True
        )

        output = (
            forward_directional_objective(
                encoder=encoder,
                relation_encoder=relation_encoder,
                decoder=decoder,
                bundle=bundle,
                masked=masked,
            )
        )

        losses = (
            output[
                "losses"
            ]
        )

        loss = (
            losses.total
        )

        if not torch.isfinite(
            loss
        ):
            numerical_stability = False

            raise RuntimeError(
                f"Non-finite loss at "
                f"step {step}"
            )

        loss.backward()

        gradient_ok, bad_gradient = (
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
                f"{bad_gradient}"
            )

        optimizer.step()
        scheduler.step()

        train_history.append(
            float(
                loss.item()
            )
        )

        # ---------------------------------------------------------------------
        # Logging
        # ---------------------------------------------------------------------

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

            moving_average = float(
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
                f"{moving_average:.6f} | "
                f"RBF="
                f"{float(losses.rbf.item()):.4f} | "
                f"Dir="
                f"{float(losses.direction.item()):.4f} | "
                f"Ori="
                f"{float(losses.orientation.item()):.4f} | "
                f"lr="
                f"{current_lr:.2e}"
            )

        # ---------------------------------------------------------------------
        # Held-out evaluation
        # ---------------------------------------------------------------------

        if (
            step % EVAL_EVERY == 0
            or
            step == NUM_STEPS
        ):

            val_metrics = (
                evaluate_validation_set(
                    global_mean=global_mean,
                    encoder=encoder,
                    relation_encoder=relation_encoder,
                    decoder=decoder,
                    val_bundles=val_bundles,
                    val_masks=val_masks,
                )
            )

            if (
                val_metrics[
                    "full_total"
                ]
                <
                best_full_total
            ):

                best_full_total = (
                    val_metrics[
                        "full_total"
                    ]
                )

                best_full_step = (
                    step
                )

                best_state = {
                    "encoder": copy.deepcopy(
                        encoder.state_dict()
                    ),
                    "relation_encoder": copy.deepcopy(
                        relation_encoder.state_dict()
                    ),
                    "decoder": copy.deepcopy(
                        decoder.state_dict()
                    ),
                }

            ratio_to_mean = (
                val_metrics[
                    "full_total"
                ]
                /
                val_metrics[
                    "mean_total"
                ]
            )

            print(
                "          "
                "VAL | "
                f"Mean="
                f"{val_metrics['mean_total']:.6f} | "
                f"Full="
                f"{val_metrics['full_total']:.6f} | "
                f"Full/Mean="
                f"{ratio_to_mean:.4f} | "
                f"RBF="
                f"{val_metrics['full_rbf']:.4f} | "
                f"Dir="
                f"{val_metrics['full_direction']:.4f} | "
                f"Ori="
                f"{val_metrics['full_orientation']:.4f}"
            )

    # =========================================================================
    # Final current model evaluation
    # =========================================================================

    final_val = (
        evaluate_validation_set(
            global_mean=global_mean,
            encoder=encoder,
            relation_encoder=relation_encoder,
            decoder=decoder,
            val_bundles=val_bundles,
            val_masks=val_masks,
        )
    )

    # =========================================================================
    # Restore best validation checkpoint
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
            global_mean=global_mean,
            encoder=encoder,
            relation_encoder=relation_encoder,
            decoder=decoder,
            val_bundles=val_bundles,
            val_masks=val_masks,
        )
    )

    # =========================================================================
    # Training stats
    # =========================================================================

    first_window = min(
        TRAIN_WINDOW,
        len(
            train_history
        ),
    )

    initial_train_ma = float(
        np.mean(
            train_history[
                :first_window
            ]
        )
    )

    final_train_ma = float(
        np.mean(
            train_history[
                -first_window:
            ]
        )
    )

    # =========================================================================
    # Comparisons
    # =========================================================================

    mean_total = (
        best_val[
            "mean_total"
        ]
    )

    full_total = (
        best_val[
            "full_total"
        ]
    )

    full_vs_mean_improvement = (
        (
            mean_total
            -
            full_total
        )
        /
        mean_total
    )

    # -------------------------------------------------------------------------
    # Per component
    # -------------------------------------------------------------------------

    component_improvements = {}

    for component in [
        "rbf",
        "direction",
        "orientation",
    ]:

        baseline_value = (
            best_val[
                f"mean_{component}"
            ]
        )

        full_value = (
            best_val[
                f"full_{component}"
            ]
        )

        component_improvements[
            component
        ] = (
            (
                baseline_value
                -
                full_value
            )
            /
            baseline_value
        )

    # -------------------------------------------------------------------------
    # Per PPI
    # -------------------------------------------------------------------------

    full_beats_mean_count = sum(
        item[
            "full_total"
        ]
        <
        item[
            "mean_total"
        ]
        for item in (
            best_val[
                "per_ppi"
            ]
        )
    )

    # =========================================================================
    # PASS conditions
    # =========================================================================

    split_pass = (
        train_ids.isdisjoint(
            val_ids
        )
    )

    train_coverage_pass = all(
        count > 0
        for count in (
            train_ppi_frequency.values()
        )
    )

    optimization_pass = (
        final_train_ma
        <
        initial_train_ma
    )

    heldout_improvement_pass = (
        best_full_total
        <
        initial_val[
            "full_total"
        ]
    )

    overall_baseline_pass = (
        best_val[
            "full_total"
        ]
        <
        best_val[
            "mean_total"
        ]
    )

    component_baseline_pass = (
        best_val[
            "full_rbf"
        ]
        <
        best_val[
            "mean_rbf"
        ]
        and
        best_val[
            "full_direction"
        ]
        <
        best_val[
            "mean_direction"
        ]
        and
        best_val[
            "full_orientation"
        ]
        <
        best_val[
            "mean_orientation"
        ]
    )

    per_ppi_pass = (
        full_beats_mean_count
        >=
        3
    )

    final_pass = (
        numerical_stability
        and
        split_pass
        and
        train_coverage_pass
        and
        optimization_pass
        and
        heldout_improvement_pass
        and
        overall_baseline_pass
        and
        component_baseline_pass
        and
        per_ppi_pass
    )

    # =========================================================================
    # Final report
    # =========================================================================

    print(
        "\n"
        + "=" * 100
    )

    print(
        "Final metrics"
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
        f"Initial Full total : "
        f"{initial_val['full_total']:.8f}"
    )

    print(
        f"Final Full total   : "
        f"{final_val['full_total']:.8f}"
    )

    print(
        f"Best Full total    : "
        f"{best_val['full_total']:.8f} "
        f"(step {best_full_step})"
    )

    print(
        "\nBest checkpoint: Global Mean vs Full"
    )

    print(
        "-" * 100
    )

    print(
        f"{'Component':16s}"
        f"{'Global Mean':>16s}"
        f"{'Full':>16s}"
        f"{'Improvement':>16s}"
    )

    print(
        "-" * 64
    )

    for (
        label,
        key,
    ) in [
        (
            "RBF",
            "rbf",
        ),
        (
            "Direction",
            "direction",
        ),
        (
            "Orientation",
            "orientation",
        ),
    ]:

        baseline_value = (
            best_val[
                f"mean_{key}"
            ]
        )

        full_value = (
            best_val[
                f"full_{key}"
            ]
        )

        improvement = (
            100.0
            *
            component_improvements[
                key
            ]
        )

        print(
            f"{label:16s}"
            f"{baseline_value:16.6f}"
            f"{full_value:16.6f}"
            f"{improvement:15.2f}%"
        )

    print(
        "-" * 64
    )

    print(
        f"{'Overall':16s}"
        f"{best_val['mean_total']:16.6f}"
        f"{best_val['full_total']:16.6f}"
        f"{100.0 * full_vs_mean_improvement:15.2f}%"
    )

    # =========================================================================
    # Per-PPI
    # =========================================================================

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

        improvement = (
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
            f"{100.0 * improvement:7.2f}% | "
            f"masked="
            f"{item['masked_pairs']}/"
            f"{item['physical_pairs']}"
        )

    print(
        "\nPer-PPI wins"
    )

    print(
        "-" * 100
    )

    print(
        f"Full < Global Mean : "
        f"{full_beats_mean_count}/"
        f"{len(val_bundles)}"
    )

    # =========================================================================
    # Validation results
    # =========================================================================

    print(
        "\nValidation results"
    )

    print(
        "-" * 100
    )

    print(
        "[16-A Numerical stability] "
        +
        (
            "PASS"
            if numerical_stability
            else
            "FAIL"
        )
    )

    print(
        "[16-B Held-out PPI separation] "
        +
        (
            "PASS"
            if split_pass
            else
            "FAIL"
        )
    )

    print(
        "[16-C Train PPI coverage] "
        +
        (
            "PASS"
            if train_coverage_pass
            else
            "FAIL"
        )
    )

    print(
        "[16-D Multi-PPI optimization] "
        +
        (
            "PASS"
            if optimization_pass
            else
            "FAIL"
        )
    )

    print(
        "[16-E Held-out model improvement] "
        +
        (
            "PASS"
            if heldout_improvement_pass
            else
            "FAIL"
        )
    )

    print(
        "[16-F Full vs Global Mean overall] "
        +
        (
            "PASS"
            if overall_baseline_pass
            else
            "FAIL"
        )
    )

    print(
        "[16-G All geometry components vs Mean] "
        +
        (
            "PASS"
            if component_baseline_pass
            else
            "FAIL"
        )
    )

    print(
        "[16-H Per-PPI majority advantage] "
        +
        (
            "PASS"
            if per_ppi_pass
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
            "Test16 최종 결과: PASS"
        )

    else:

        print(
            "Test16 최종 결과: FAIL"
        )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()