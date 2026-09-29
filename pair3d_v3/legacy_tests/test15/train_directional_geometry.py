"""
PAIR-3D Test15
Directional Geometry Reconstruction from Canonical Relation

===============================================================================
Purpose
===============================================================================

Test14 showed that the old canonical 56D target

    [g_ab + g_ba | |g_ab - g_ba|]

did not outperform a global-mean geometry predictor on unseen PPIs.

Test15 replaces the TARGET formulation while keeping:

    - graph construction
    - shared geometric encoder
    - canonical relation r_ij

unchanged.

New idea:

    r_ij remains endpoint-order invariant,

but geometry reconstruction is directional:

    D(r_ij, A, B) -> g_A->B
    D(r_ij, B, A) -> g_B->A

The same decoder D is shared across both directions.

This first test is intentionally performed on one PPI with random masks.
It tests optimization/identifiability of the new objective before returning
to multi-PPI generalization.

===============================================================================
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

from pair3d_v3.model.canonical_relation import (
    CanonicalRelationEncoder,
)

from pair3d_v3.objective.masked_cross_geometry import (
    mask_physical_cross_pairs,
)

from pair3d_v3.objective.relation_gather import (
    gather_masked_relation_inputs,
)

from pair3d_v3.objective.directional_geometry import (
    OrderedGeometryDecoder,
    component_balanced_directional_loss,
)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

PPI_ID = "3hch_A_B"

MASK_RATIO = 0.15

NUM_STEPS = 1500

INITIAL_LR = 1e-3
MIN_LR = 1e-4

WEIGHT_DECAY = 0.0

PRINT_EVERY = 50
EVAL_EVERY = 100

TRAIN_WINDOW = 50

TRAIN_MASK_BASE_SEED = 300000

EVAL_MASK_SEED = 399991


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
# Target extraction
# =============================================================================

def gather_directional_targets(
    clean_interface_batch,
    masked,
):
    """
    The mask object already tells us which directed edge corresponds to
    each masked physical pair.

    clean_interface_batch.edge_geometry is untouched clean geometry.

    Returns:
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
# Forward
# =============================================================================

def forward_directional_objective(
    encoder,
    relation_encoder,
    decoder,
    views,
    batch_a,
    batch_b,
    batch_i,
    len_a,
    masked,
):
    # -------------------------------------------------------------------------
    # Clean chain views
    # -------------------------------------------------------------------------

    output_a = encode(
        encoder,
        batch_a,
    )

    output_b = encode(
        encoder,
        batch_b,
    )

    # -------------------------------------------------------------------------
    # Corrupted interface view
    # -------------------------------------------------------------------------

    output_i = encode(
        encoder,
        masked.corrupted_batch,
    )

    # -------------------------------------------------------------------------
    # Gather the same states used by canonical relation construction
    # -------------------------------------------------------------------------

    (
        edge_ab,
        edge_ba,
        h_a_interface,
        h_b_interface,
        h_a_chain,
        h_b_chain,
    ) = gather_masked_relation_inputs(
        graph=views.interface,
        masked_pair_ids=masked.masked_pair_ids,
        edge_ab_indices=masked.edge_ab_indices,
        edge_ba_indices=masked.edge_ba_indices,
        len_a=len_a,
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
    # A -> B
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
    # B -> A
    #
    # Same relation token.
    # Same decoder.
    # Only ordered endpoint inputs are swapped.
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

    # -------------------------------------------------------------------------
    # Original clean directed geometry
    # -------------------------------------------------------------------------

    (
        target_ab,
        target_ba,
    ) = gather_directional_targets(
        clean_interface_batch=batch_i,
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

        "relation_tokens": relation_tokens,
    }


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate(
    encoder,
    relation_encoder,
    decoder,
    views,
    batch_a,
    batch_b,
    batch_i,
    len_a,
    eval_mask,
):
    encoder.eval()
    relation_encoder.eval()
    decoder.eval()

    output = (
        forward_directional_objective(
            encoder=encoder,
            relation_encoder=relation_encoder,
            decoder=decoder,
            views=views,
            batch_a=batch_a,
            batch_b=batch_b,
            batch_i=batch_i,
            len_a=len_a,
            masked=eval_mask,
        )
    )

    losses = (
        output["losses"]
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

        "forward": float(
            losses.forward_total.item()
        ),

        "reverse": float(
            losses.reverse_total.item()
        ),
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
    # PPI
    # =========================================================================

    ppi = load_ppi(
        PPI_ID
    )

    views = build_graph_views(
        ppi
    )

    len_a = (
        views.chain_a.num_nodes
    )

    len_b = (
        views.chain_b.num_nodes
    )

    batch_a = (
        graph_to_tensors(
            views.chain_a
        )
        .to(
            device
        )
    )

    batch_b = (
        graph_to_tensors(
            views.chain_b
        )
        .to(
            device
        )
    )

    batch_i = (
        graph_to_tensors(
            views.interface
        )
        .to(
            device
        )
    )

    # =========================================================================
    # Fixed evaluation mask
    # =========================================================================

    eval_mask = (
        mask_physical_cross_pairs(
            graph=views.interface,
            batch_i=batch_i,
            len_a=len_a,
            mask_ratio=MASK_RATIO,
            seed=EVAL_MASK_SEED,
        )
    )

    # =========================================================================
    # Models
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
    # Initial evaluation
    # =========================================================================

    initial_eval = evaluate(
        encoder=encoder,
        relation_encoder=relation_encoder,
        decoder=decoder,
        views=views,
        batch_a=batch_a,
        batch_b=batch_b,
        batch_i=batch_i,
        len_a=len_a,
        eval_mask=eval_mask,
    )

    best_eval_total = (
        initial_eval[
            "total"
        ]
    )

    best_eval_step = 0

    # =========================================================================
    # Logging
    # =========================================================================

    print(
        "=" * 100
    )

    print(
        "PAIR-3D Test15: Directional Geometry Reconstruction"
    )

    print(
        "=" * 100
    )

    print(
        f"\nDevice                : {device}"
    )

    print(
        f"PPI ID                : {PPI_ID}"
    )

    print(
        f"Nodes                 : "
        f"A={len_a}, B={len_b}"
    )

    print(
        f"Mask ratio            : {MASK_RATIO:.2f}"
    )

    print(
        f"Masked eval pairs     : "
        f"{int(eval_mask.masked_pair_ids.numel())}"
    )

    print(
        f"Training steps        : {NUM_STEPS}"
    )

    print(
        f"Initial LR            : "
        f"{INITIAL_LR:.1e}"
    )

    print(
        f"Minimum LR            : "
        f"{MIN_LR:.1e}"
    )

    print(
        "\nObjective"
    )

    print(
        "-" * 100
    )

    print(
        "canonical r_ij + ordered endpoint states"
    )

    print(
        "    -> directed g_A->B [28]"
    )

    print(
        "    -> directed g_B->A [28]"
    )

    print(
        "loss = mean(RBF loss, Direction loss, Orientation loss)"
    )

    print(
        "\nInitial fixed-mask evaluation"
    )

    print(
        "-" * 100
    )

    print(
        f"Total       : "
        f"{initial_eval['total']:.8f}"
    )

    print(
        f"RBF         : "
        f"{initial_eval['rbf']:.8f}"
    )

    print(
        f"Direction   : "
        f"{initial_eval['direction']:.8f}"
    )

    print(
        f"Orientation : "
        f"{initial_eval['orientation']:.8f}"
    )

    print(
        f"A -> B      : "
        f"{initial_eval['forward']:.8f}"
    )

    print(
        f"B -> A      : "
        f"{initial_eval['reverse']:.8f}"
    )

    print(
        "\nTraining"
    )

    print(
        "-" * 100
    )

    # =========================================================================
    # Train
    # =========================================================================

    train_history = []

    numerical_stability = True

    for step in range(
        1,
        NUM_STEPS + 1,
    ):

        encoder.train()
        relation_encoder.train()
        decoder.train()

        # ---------------------------------------------------------------------
        # New random physical-pair mask every step
        # ---------------------------------------------------------------------

        masked = (
            mask_physical_cross_pairs(
                graph=views.interface,
                batch_i=batch_i,
                len_a=len_a,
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
                views=views,
                batch_a=batch_a,
                batch_b=batch_b,
                batch_i=batch_i,
                len_a=len_a,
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
                f"Non-finite loss "
                f"at step {step}: "
                f"{loss.item()}"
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
        # Print training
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

            current_lr = (
                optimizer
                .param_groups[0]["lr"]
            )

            print(
                f"Step "
                f"{step:4d} | "
                f"train="
                f"{float(loss.item()):.6f} | "
                f"MA{TRAIN_WINDOW}="
                f"{moving_average:.6f} | "
                f"RBF="
                f"{float(losses.rbf.item()):.5f} | "
                f"Dir="
                f"{float(losses.direction.item()):.5f} | "
                f"Ori="
                f"{float(losses.orientation.item()):.5f} | "
                f"lr="
                f"{current_lr:.2e}"
            )

        # ---------------------------------------------------------------------
        # Fixed mask evaluation
        # ---------------------------------------------------------------------

        if (
            step % EVAL_EVERY == 0
            or
            step == NUM_STEPS
        ):

            eval_metrics = evaluate(
                encoder=encoder,
                relation_encoder=relation_encoder,
                decoder=decoder,
                views=views,
                batch_a=batch_a,
                batch_b=batch_b,
                batch_i=batch_i,
                len_a=len_a,
                eval_mask=eval_mask,
            )

            if (
                eval_metrics[
                    "total"
                ]
                <
                best_eval_total
            ):
                best_eval_total = (
                    eval_metrics[
                        "total"
                    ]
                )

                best_eval_step = (
                    step
                )

            ratio = (
                eval_metrics[
                    "total"
                ]
                /
                initial_eval[
                    "total"
                ]
            )

            print(
                "          "
                "EVAL | "
                f"total="
                f"{eval_metrics['total']:.6f} | "
                f"ratio="
                f"{ratio:.4f} | "
                f"RBF="
                f"{eval_metrics['rbf']:.5f} | "
                f"Dir="
                f"{eval_metrics['direction']:.5f} | "
                f"Ori="
                f"{eval_metrics['orientation']:.5f}"
            )

    # =========================================================================
    # Final evaluation
    # =========================================================================

    final_eval = evaluate(
        encoder=encoder,
        relation_encoder=relation_encoder,
        decoder=decoder,
        views=views,
        batch_a=batch_a,
        batch_b=batch_b,
        batch_i=batch_i,
        len_a=len_a,
        eval_mask=eval_mask,
    )

    initial_train_window = min(
        TRAIN_WINDOW,
        len(
            train_history
        ),
    )

    initial_train_ma = float(
        np.mean(
            train_history[
                :initial_train_window
            ]
        )
    )

    final_train_ma = float(
        np.mean(
            train_history[
                -initial_train_window:
            ]
        )
    )

    final_ratio = (
        final_eval[
            "total"
        ]
        /
        initial_eval[
            "total"
        ]
    )

    best_ratio = (
        best_eval_total
        /
        initial_eval[
            "total"
        ]
    )

    # =========================================================================
    # PASS conditions
    # =========================================================================

    train_pass = (
        final_train_ma
        <
        initial_train_ma
    )

    eval_pass = (
        best_eval_total
        <
        initial_eval[
            "total"
        ]
    )

    strong_reconstruction_pass = (
        best_ratio
        <=
        0.50
    )

    component_pass = (
        final_eval[
            "rbf"
        ]
        <
        initial_eval[
            "rbf"
        ]
        and
        final_eval[
            "direction"
        ]
        <
        initial_eval[
            "direction"
        ]
        and
        final_eval[
            "orientation"
        ]
        <
        initial_eval[
            "orientation"
        ]
    )

    final_pass = (
        numerical_stability
        and
        train_pass
        and
        eval_pass
        and
        strong_reconstruction_pass
        and
        component_pass
    )

    # =========================================================================
    # Report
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
        "\nFixed-mask evaluation"
    )

    print(
        "-" * 100
    )

    print(
        f"Initial total : "
        f"{initial_eval['total']:.8f}"
    )

    print(
        f"Final total   : "
        f"{final_eval['total']:.8f}"
    )

    print(
        f"Best total    : "
        f"{best_eval_total:.8f} "
        f"(step {best_eval_step})"
    )

    print(
        f"Final ratio   : "
        f"{final_ratio:.6f}"
    )

    print(
        f"Best ratio    : "
        f"{best_ratio:.6f}"
    )

    print(
        "\nComponent reconstruction"
    )

    print(
        "-" * 100
    )

    print(
        f"RBF         : "
        f"{initial_eval['rbf']:.6f} "
        f"-> "
        f"{final_eval['rbf']:.6f}"
    )

    print(
        f"Direction   : "
        f"{initial_eval['direction']:.6f} "
        f"-> "
        f"{final_eval['direction']:.6f}"
    )

    print(
        f"Orientation : "
        f"{initial_eval['orientation']:.6f} "
        f"-> "
        f"{final_eval['orientation']:.6f}"
    )

    print(
        "\nDirectional reconstruction"
    )

    print(
        "-" * 100
    )

    print(
        f"A -> B : "
        f"{initial_eval['forward']:.6f} "
        f"-> "
        f"{final_eval['forward']:.6f}"
    )

    print(
        f"B -> A : "
        f"{initial_eval['reverse']:.6f} "
        f"-> "
        f"{final_eval['reverse']:.6f}"
    )

    print(
        "\nValidation results"
    )

    print(
        "-" * 100
    )

    print(
        "[15-A Numerical stability] "
        +
        (
            "PASS"
            if numerical_stability
            else
            "FAIL"
        )
    )

    print(
        "[15-B Random-mask optimization] "
        +
        (
            "PASS"
            if train_pass
            else
            "FAIL"
        )
    )

    print(
        "[15-C Fixed-mask improvement] "
        +
        (
            "PASS"
            if eval_pass
            else
            "FAIL"
        )
    )

    print(
        "[15-D Strong directional reconstruction] "
        +
        (
            "PASS"
            if strong_reconstruction_pass
            else
            "FAIL"
        )
    )

    print(
        "[15-E All geometry components improve] "
        +
        (
            "PASS"
            if component_pass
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
            "Test15 최종 결과: PASS"
        )
    else:
        print(
            "Test15 최종 결과: FAIL"
        )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()