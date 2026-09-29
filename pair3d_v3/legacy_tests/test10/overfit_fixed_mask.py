"""
PAIR-3D Test10
Single-PPI Fixed-Mask Overfit Test

목적
===============================================================================

Test9에서 확인한 것:

    mask
      ->
    shared geometric encoder
      ->
    canonical relation encoder
      ->
    geometry decoder
      ->
    MCGR loss

경로로 gradient가 정상적으로 전달된다.

Test10에서는 한 단계 더 나아가 실제 optimization을 수행한다.


핵심 질문
-------------------------------------------------------------------------------

3hch_A_B 하나와 동일한 fixed masked physical pairs를 반복해서 학습했을 때

    MCGR loss

를 충분히 낮출 수 있는가?


이 테스트는 generalization 평가가 아니다.

단일 PPI / fixed target에 대한 overfit이므로,
성공해야 정상적인 optimization path가 있다고 판단할 수 있다.


구성
-------------------------------------------------------------------------------

PPI:
    3hch_A_B

Physical cross pairs:
    78

Mask ratio:
    0.15

Masked pairs:
    약 12개

Mask:
    학습 전체 동안 고정

Optimizer:
    AdamW

Learning rate:
    1e-3

Weight decay:
    0

Steps:
    1500


판정 기준
-------------------------------------------------------------------------------

1. 모든 loss finite
2. best loss < initial loss
3. best loss <= initial loss * 0.10

즉 initial loss 대비 최소 90% 이상 감소하면 PASS.

이 기준은 representation quality가 아니라
"이 objective를 모델이 실제로 최적화할 수 있는가?"만 검증한다.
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
    CrossGeometryDecoder,
    mask_physical_cross_pairs,
    masked_geometry_loss,
)

from pair3d_v3.objective.relation_gather import (
    gather_masked_relation_inputs,
)


# =============================================================================
# Configuration
# =============================================================================

PPI_ID = "3hch_A_B"

SEED = 42

MASK_RATIO = 0.15

NUM_STEPS = 1500

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 0.0

PRINT_EVERY = 100

PASS_REDUCTION_RATIO = 0.10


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

    return encoder(
        amino_acid_index=batch.amino_acid_index,
        edge_index=batch.edge_index,
        edge_geometry=batch.edge_geometry,
        edge_type=batch.edge_type,
    )


# =============================================================================
# Evaluation helper
# =============================================================================

@torch.no_grad()
def evaluate_fixed_mask(
    encoder,
    relation_encoder,
    decoder,
    views,
    batch_a,
    batch_b,
    masked,
    len_a,
):

    encoder.eval()
    relation_encoder.eval()
    decoder.eval()

    # -------------------------------------------------------------------------
    # Chain View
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
    # Corrupted Interface View
    # -------------------------------------------------------------------------

    output_i = encode(
        encoder,
        masked.corrupted_batch,
    )

    # -------------------------------------------------------------------------
    # Selected physical pair states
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

    # -------------------------------------------------------------------------
    # Geometry prediction
    # -------------------------------------------------------------------------

    predictions = (
        decoder(
            relation_output.relation_tokens
        )
    )

    targets = (
        masked.clean_targets
    )

    loss = masked_geometry_loss(
        predictions,
        targets,
    )

    mae = torch.mean(
        torch.abs(
            predictions
            -
            targets
        )
    )

    rmse = torch.sqrt(
        torch.mean(
            (
                predictions
                -
                targets
            )
            ** 2
        )
    )

    return {
        "loss": float(
            loss.item()
        ),
        "mae": float(
            mae.item()
        ),
        "rmse": float(
            rmse.item()
        ),
        "predictions": (
            predictions.detach().clone()
        ),
        "targets": (
            targets.detach().clone()
        ),
        "relation_tokens": (
            relation_output
            .relation_tokens
            .detach()
            .clone()
        ),
    }


# =============================================================================
# Main
# =============================================================================

def main():

    set_seed(
        SEED
    )

    # =========================================================================
    # Device
    # =========================================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else
        "cpu"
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

    len_a = (
        views.chain_a.num_nodes
    )

    len_b = (
        views.chain_b.num_nodes
    )

    batch_a = (
        graph_to_tensors(
            views.chain_a
        ).to(
            device
        )
    )

    batch_b = (
        graph_to_tensors(
            views.chain_b
        ).to(
            device
        )
    )

    batch_i = (
        graph_to_tensors(
            views.interface
        ).to(
            device
        )
    )

    # =========================================================================
    # Fixed mask
    #
    # 여기서 딱 한 번 mask를 생성한다.
    #
    # 이후 1500 step 동안 동일한 physical pairs를 사용한다.
    # =========================================================================

    masked = (
        mask_physical_cross_pairs(
            graph=views.interface,
            batch_i=batch_i,
            len_a=len_a,
            mask_ratio=MASK_RATIO,
            seed=SEED,
        )
    )

    num_masked_pairs = int(
        masked.masked_pair_ids.numel()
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
        CrossGeometryDecoder()
        .to(
            device
        )
    )

    # =========================================================================
    # Optimizer
    # =========================================================================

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

    optimizer = torch.optim.AdamW(
        parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # =========================================================================
    # Initial evaluation
    # =========================================================================

    initial = evaluate_fixed_mask(
        encoder=encoder,
        relation_encoder=relation_encoder,
        decoder=decoder,
        views=views,
        batch_a=batch_a,
        batch_b=batch_b,
        masked=masked,
        len_a=len_a,
    )

    initial_loss = (
        initial["loss"]
    )

    best_loss = (
        initial_loss
    )

    best_step = 0

    loss_history = [
        initial_loss
    ]

    # =========================================================================
    # Header
    # =========================================================================

    print(
        "=" * 100
    )

    print(
        "PAIR-3D Test10: Single-PPI Fixed-Mask Overfit Test"
    )

    print(
        "=" * 100
    )

    print(
        f"\nDevice            : {device}"
    )

    print(
        f"PPI ID            : {PPI_ID}"
    )

    print(
        f"Nodes             : "
        f"A={len_a}, "
        f"B={len_b}"
    )

    print(
        f"Mask ratio        : "
        f"{MASK_RATIO:.2f}"
    )

    print(
        f"Masked pairs      : "
        f"{num_masked_pairs}"
    )

    print(
        f"Training steps    : "
        f"{NUM_STEPS}"
    )

    print(
        f"Learning rate     : "
        f"{LEARNING_RATE:.1e}"
    )

    print(
        f"Weight decay      : "
        f"{WEIGHT_DECAY}"
    )

    print(
        "\nInitial metrics"
    )

    print(
        "-" * 100
    )

    print(
        f"Loss : "
        f"{initial['loss']:.8f}"
    )

    print(
        f"MAE  : "
        f"{initial['mae']:.8f}"
    )

    print(
        f"RMSE : "
        f"{initial['rmse']:.8f}"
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

        optimizer.zero_grad(
            set_to_none=True
        )

        # ---------------------------------------------------------------------
        # Chain View
        #
        # shared encoder의 parameter가 매 step 바뀌므로
        # Chain View도 매번 다시 계산한다.
        # ---------------------------------------------------------------------

        output_a = encode(
            encoder,
            batch_a,
        )

        output_b = encode(
            encoder,
            batch_b,
        )

        # ---------------------------------------------------------------------
        # Fixed corrupted Interface
        # ---------------------------------------------------------------------

        output_i = encode(
            encoder,
            masked.corrupted_batch,
        )

        # ---------------------------------------------------------------------
        # Masked physical pair inputs
        # ---------------------------------------------------------------------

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

        # ---------------------------------------------------------------------
        # Canonical relations
        # ---------------------------------------------------------------------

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

        # ---------------------------------------------------------------------
        # Predict clean geometry
        # ---------------------------------------------------------------------

        predictions = (
            decoder(
                relation_output.relation_tokens
            )
        )

        targets = (
            masked.clean_targets
        )

        loss = masked_geometry_loss(
            predictions,
            targets,
        )

        # ---------------------------------------------------------------------
        # Numerical check
        # ---------------------------------------------------------------------

        if not torch.isfinite(
            loss
        ):
            raise RuntimeError(
                f"Non-finite loss at step {step}: "
                f"{loss.item()}"
            )

        # ---------------------------------------------------------------------
        # Backward
        # ---------------------------------------------------------------------

        loss.backward()

        # ---------------------------------------------------------------------
        # Gradient finite check
        # ---------------------------------------------------------------------

        for name, parameter in (
            list(
                encoder.named_parameters()
            )
            +
            [
                (
                    f"canonical_relation.{name}",
                    parameter,
                )
                for name, parameter
                in relation_encoder.named_parameters()
            ]
            +
            [
                (
                    f"decoder.{name}",
                    parameter,
                )
                for name, parameter
                in decoder.named_parameters()
            ]
        ):

            if parameter.grad is None:
                continue

            if not torch.isfinite(
                parameter.grad
            ).all():

                raise RuntimeError(
                    f"Non-finite gradient at step "
                    f"{step}: {name}"
                )

        # ---------------------------------------------------------------------
        # Optimizer step
        # ---------------------------------------------------------------------

        optimizer.step()

        current_loss = float(
            loss.item()
        )

        loss_history.append(
            current_loss
        )

        if current_loss < best_loss:

            best_loss = (
                current_loss
            )

            best_step = (
                step
            )

        # ---------------------------------------------------------------------
        # Logging
        # ---------------------------------------------------------------------

        if (
            step == 1
            or
            step % PRINT_EVERY == 0
            or
            step == NUM_STEPS
        ):

            ratio = (
                current_loss
                /
                initial_loss
            )

            print(
                f"Step "
                f"{step:4d} | "
                f"loss="
                f"{current_loss:.8f} | "
                f"ratio="
                f"{ratio:.4f}"
            )

    # =========================================================================
    # Final evaluation
    # =========================================================================

    final = evaluate_fixed_mask(
        encoder=encoder,
        relation_encoder=relation_encoder,
        decoder=decoder,
        views=views,
        batch_a=batch_a,
        batch_b=batch_b,
        masked=masked,
        len_a=len_a,
    )

    final_loss = (
        final["loss"]
    )

    final_ratio = (
        final_loss
        /
        initial_loss
    )

    best_ratio = (
        best_loss
        /
        initial_loss
    )

    reduction_percent = (
        100.0
        *
        (
            1.0
            -
            final_ratio
        )
    )

    # =========================================================================
    # Validation
    # =========================================================================

    all_losses_finite = all(
        np.isfinite(
            value
        )
        for value in loss_history
    )

    optimization_improved = (
        best_loss
        <
        initial_loss
    )

    overfit_success = (
        best_ratio
        <=
        PASS_REDUCTION_RATIO
    )

    # =========================================================================
    # Report
    # =========================================================================

    print(
        "\nFinal metrics"
    )

    print(
        "-" * 100
    )

    print(
        f"Initial loss : "
        f"{initial_loss:.8f}"
    )

    print(
        f"Final loss   : "
        f"{final_loss:.8f}"
    )

    print(
        f"Best loss    : "
        f"{best_loss:.8f} "
        f"(step {best_step})"
    )

    print(
        f"Final ratio  : "
        f"{final_ratio:.6f}"
    )

    print(
        f"Best ratio   : "
        f"{best_ratio:.6f}"
    )

    print(
        f"Loss reduction : "
        f"{reduction_percent:.2f}%"
    )

    print(
        f"Final MAE    : "
        f"{final['mae']:.8f}"
    )

    print(
        f"Final RMSE   : "
        f"{final['rmse']:.8f}"
    )

    print(
        "\nValidation results"
    )

    print(
        "-" * 100
    )

    if all_losses_finite:

        print(
            "[10-A Numerical stability] PASS"
        )

        print(
            "    all training losses finite"
        )

    else:

        print(
            "[10-A Numerical stability] FAIL"
        )

    if optimization_improved:

        print(
            "[10-B Optimization direction] PASS"
        )

        print(
            "    best loss < initial loss"
        )

    else:

        print(
            "[10-B Optimization direction] FAIL"
        )

    if overfit_success:

        print(
            "[10-C Fixed-mask overfit] PASS"
        )

        print(
            f"    best loss ratio="
            f"{best_ratio:.6f} "
            f"<= "
            f"{PASS_REDUCTION_RATIO:.2f}"
        )

    else:

        print(
            "[10-C Fixed-mask overfit] FAIL"
        )

        print(
            f"    best loss ratio="
            f"{best_ratio:.6f} "
            f"> "
            f"{PASS_REDUCTION_RATIO:.2f}"
        )

    # =========================================================================
    # Final verdict
    # =========================================================================

    final_pass = (
        all_losses_finite
        and
        optimization_improved
        and
        overfit_success
    )

    print(
        "\n"
        + "=" * 100
    )

    if final_pass:

        print(
            "Test10 최종 결과: PASS"
        )

    else:

        print(
            "Test10 최종 결과: FAIL"
        )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()