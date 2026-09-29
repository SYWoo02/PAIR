"""
PAIR-3D Test11
Single-PPI Random-Mask MCGR Training

===============================================================================
목적
===============================================================================

Test10:
    하나의 PPI + 하나의 fixed mask configuration
    -> objective가 optimization 가능한지 확인

Test11:
    하나의 PPI + 매 step random mask configuration
    -> 특정 12개 masked pair만 암기하지 않고
       다양한 cross-pair masking 조건에서도 MCGR를 학습할 수 있는지 확인


Training:
    M_t ~ RandomMask(mask_ratio)

Evaluation:
    별도의 fixed evaluation mask M_eval 사용


중요한 해석
-------------------------------------------------------------------------------

Test11은 아직 PPI 간 generalization 실험이 아니다.

같은 3hch_A_B 구조를 반복 사용하므로 모델은 장기적으로
해당 PPI의 여러 pair geometry 자체를 학습할 수 있다.

따라서 Test11에서 확인하는 것은:

    1. random masking에서도 optimization이 안정적인가?
    2. 다양한 mask configuration을 처리할 수 있는가?
    3. fixed-mask memorization보다 어려운 조건에서도 MCGR가 작동하는가?

이다.

진정한 representation generalization은 이후 multi-PPI experiment에서 검증한다.

결과 : MCGR는 하나의 고정 Mask를 외우는 경우뿐 아니라, 다양한 masking pattern에서도 안정적으로 최적화된다.
"""

from __future__ import annotations

import random
from collections import deque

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

# Training mask와 evaluation mask의 random stream을 분리한다.
TRAIN_MASK_BASE_SEED = 1000
EVAL_MASK_SEED = 99991

MASK_RATIO = 0.15

NUM_STEPS = 2000

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0

EVAL_EVERY = 100
PRINT_EVERY = 50

# 최근 training loss의 moving average
TRAIN_WINDOW = 50

# -------------------------------------------------------------------------
# Test11 판정 기준
#
# 1. numerical stability
# 2. evaluation loss가 initial보다 감소
# 3. best evaluation loss가 initial evaluation loss의 50% 이하
#
# 50%는 representation quality 기준이 아니라
# random-mask optimization이 의미 있게 진행되는지 보는 1차 기준이다.
# -------------------------------------------------------------------------

PASS_EVAL_RATIO = 0.50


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
# Forward helper
# =============================================================================

def forward_masked_objective(
    encoder,
    relation_encoder,
    decoder,
    views,
    batch_a,
    batch_b,
    masked,
    len_a,
):
    """
    하나의 MaskedGeometryBatch에 대해 MCGR forward를 수행한다.

    반환:
        loss
        predictions
        targets
        relation_tokens
    """

    # -------------------------------------------------------------------------
    # Chain View
    #
    # Chain View는 clean graph를 사용한다.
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
    # Interface View
    #
    # selected physical cross pairs의 geometry가 zero-masked된 graph.
    # -------------------------------------------------------------------------

    output_i = encode(
        encoder,
        masked.corrupted_batch,
    )

    # -------------------------------------------------------------------------
    # Masked physical pair에 필요한 states 수집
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
    # Canonical interaction relation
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
    # Clean canonical geometry prediction
    # -------------------------------------------------------------------------

    predictions = (
        decoder(
            relation_tokens
        )
    )

    targets = (
        masked.clean_targets
    )

    loss = masked_geometry_loss(
        predictions,
        targets,
    )

    return {
        "loss": loss,
        "predictions": predictions,
        "targets": targets,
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
    eval_mask,
    len_a,
):
    """
    고정 evaluation mask에서 reconstruction 성능을 측정한다.
    """

    encoder.eval()
    relation_encoder.eval()
    decoder.eval()

    output = forward_masked_objective(
        encoder=encoder,
        relation_encoder=relation_encoder,
        decoder=decoder,
        views=views,
        batch_a=batch_a,
        batch_b=batch_b,
        masked=eval_mask,
        len_a=len_a,
    )

    predictions = (
        output["predictions"]
    )

    targets = (
        output["targets"]
    )

    loss = (
        output["loss"]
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
    }


# =============================================================================
# Gradient check
# =============================================================================

def gradients_are_finite(
    modules,
):
    """
    모든 존재하는 gradient가 finite인지 확인한다.
    """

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
# Mask utility
# =============================================================================

def masked_pair_id_tuple(
    masked,
):
    """
    logging / diversity 확인용.
    """

    return tuple(
        int(x)
        for x in (
            masked
            .masked_pair_ids
            .detach()
            .cpu()
            .tolist()
        )
    )


# =============================================================================
# Main
# =============================================================================

def main():

    # =========================================================================
    # Seed
    # =========================================================================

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
    #
    # Training random masks와 별도의 seed 사용.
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

    num_masked_pairs = int(
        eval_mask
        .masked_pair_ids
        .numel()
    )

    eval_pair_ids = (
        masked_pair_id_tuple(
            eval_mask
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

    initial_eval = evaluate(
        encoder=encoder,
        relation_encoder=relation_encoder,
        decoder=decoder,
        views=views,
        batch_a=batch_a,
        batch_b=batch_b,
        eval_mask=eval_mask,
        len_a=len_a,
    )

    initial_eval_loss = (
        initial_eval["loss"]
    )

    best_eval_loss = (
        initial_eval_loss
    )

    best_eval_step = 0

    # =========================================================================
    # Tracking
    # =========================================================================

    train_loss_history = []
    eval_history = [
        (
            0,
            initial_eval_loss,
        )
    ]

    recent_train_losses = deque(
        maxlen=TRAIN_WINDOW
    )

    # random mask configuration diversity
    observed_train_masks = set()

    # pair-wise mask frequency
    mask_frequency = {}

    all_numerically_stable = True

    # =========================================================================
    # Header
    # =========================================================================

    print(
        "=" * 100
    )

    print(
        "PAIR-3D Test11: Single-PPI Random-Mask MCGR Training"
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
        f"A={len_a}, "
        f"B={len_b}"
    )

    print(
        f"Mask ratio            : "
        f"{MASK_RATIO:.2f}"
    )

    print(
        f"Masked pairs / step   : "
        f"{num_masked_pairs}"
    )

    print(
        f"Training steps        : "
        f"{NUM_STEPS}"
    )

    print(
        f"Learning rate         : "
        f"{LEARNING_RATE:.1e}"
    )

    print(
        f"Weight decay          : "
        f"{WEIGHT_DECAY}"
    )

    print(
        f"Evaluation interval   : "
        f"{EVAL_EVERY}"
    )

    print(
        f"Evaluation mask seed  : "
        f"{EVAL_MASK_SEED}"
    )

    print(
        "\nFixed evaluation mask"
    )

    print(
        "-" * 100
    )

    print(
        "Pair IDs:"
    )

    print(
        eval_pair_ids
    )

    print(
        "\nInitial evaluation"
    )

    print(
        "-" * 100
    )

    print(
        f"Loss : "
        f"{initial_eval['loss']:.8f}"
    )

    print(
        f"MAE  : "
        f"{initial_eval['mae']:.8f}"
    )

    print(
        f"RMSE : "
        f"{initial_eval['rmse']:.8f}"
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

        # ---------------------------------------------------------------------
        # 매 step 새로운 random mask
        #
        # seed를 step과 deterministic하게 연결해서
        # 전체 experiment reproducibility를 유지한다.
        # ---------------------------------------------------------------------

        train_mask_seed = (
            TRAIN_MASK_BASE_SEED
            +
            step
        )

        train_mask = (
            mask_physical_cross_pairs(
                graph=views.interface,
                batch_i=batch_i,
                len_a=len_a,
                mask_ratio=MASK_RATIO,
                seed=train_mask_seed,
            )
        )

        train_pair_ids = (
            masked_pair_id_tuple(
                train_mask
            )
        )

        observed_train_masks.add(
            train_pair_ids
        )

        for pair_id in train_pair_ids:

            mask_frequency[
                pair_id
            ] = (
                mask_frequency.get(
                    pair_id,
                    0,
                )
                +
                1
            )

        # ---------------------------------------------------------------------
        # Forward
        # ---------------------------------------------------------------------

        optimizer.zero_grad(
            set_to_none=True
        )

        output = (
            forward_masked_objective(
                encoder=encoder,
                relation_encoder=relation_encoder,
                decoder=decoder,
                views=views,
                batch_a=batch_a,
                batch_b=batch_b,
                masked=train_mask,
                len_a=len_a,
            )
        )

        loss = (
            output["loss"]
        )

        # ---------------------------------------------------------------------
        # Numerical check
        # ---------------------------------------------------------------------

        if not torch.isfinite(
            loss
        ):

            all_numerically_stable = False

            raise RuntimeError(
                f"Non-finite loss at step "
                f"{step}: {loss.item()}"
            )

        # ---------------------------------------------------------------------
        # Backward
        # ---------------------------------------------------------------------

        loss.backward()

        gradient_ok, bad_gradient = (
            gradients_are_finite(
                [
                    (
                        "encoder",
                        encoder,
                    ),
                    (
                        "canonical_relation",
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

            all_numerically_stable = False

            raise RuntimeError(
                f"Non-finite gradient at "
                f"step {step}: "
                f"{bad_gradient}"
            )

        # ---------------------------------------------------------------------
        # Optimizer
        # ---------------------------------------------------------------------

        optimizer.step()

        # ---------------------------------------------------------------------
        # Training metrics
        # ---------------------------------------------------------------------

        current_train_loss = float(
            loss.item()
        )

        train_loss_history.append(
            current_train_loss
        )

        recent_train_losses.append(
            current_train_loss
        )

        moving_train_loss = float(
            np.mean(
                recent_train_losses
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

            print(
                f"Step "
                f"{step:4d} | "
                f"train="
                f"{current_train_loss:.8f} | "
                f"train_ma{TRAIN_WINDOW}="
                f"{moving_train_loss:.8f}"
            )

        # ---------------------------------------------------------------------
        # Fixed-mask evaluation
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
                eval_mask=eval_mask,
                len_a=len_a,
            )

            eval_loss = (
                eval_metrics["loss"]
            )

            eval_history.append(
                (
                    step,
                    eval_loss,
                )
            )

            if eval_loss < best_eval_loss:

                best_eval_loss = (
                    eval_loss
                )

                best_eval_step = (
                    step
                )

            eval_ratio = (
                eval_loss
                /
                initial_eval_loss
            )

            print(
                f"          "
                f"EVAL | "
                f"loss="
                f"{eval_loss:.8f} | "
                f"ratio="
                f"{eval_ratio:.4f} | "
                f"MAE="
                f"{eval_metrics['mae']:.6f} | "
                f"RMSE="
                f"{eval_metrics['rmse']:.6f}"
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
        eval_mask=eval_mask,
        len_a=len_a,
    )

    final_eval_loss = (
        final_eval["loss"]
    )

    final_eval_ratio = (
        final_eval_loss
        /
        initial_eval_loss
    )

    best_eval_ratio = (
        best_eval_loss
        /
        initial_eval_loss
    )

    # =========================================================================
    # Training statistics
    # =========================================================================

    initial_train_window = float(
        np.mean(
            train_loss_history[
                :min(
                    TRAIN_WINDOW,
                    len(
                        train_loss_history
                    ),
                )
            ]
        )
    )

    final_train_window = float(
        np.mean(
            train_loss_history[
                -min(
                    TRAIN_WINDOW,
                    len(
                        train_loss_history
                    ),
                ):
            ]
        )
    )

    train_window_ratio = (
        final_train_window
        /
        initial_train_window
    )

    # -------------------------------------------------------------------------
    # Mask coverage
    # -------------------------------------------------------------------------

    total_unique_pairs_seen = len(
        mask_frequency
    )

    mask_counts = np.asarray(
        list(
            mask_frequency.values()
        ),
        dtype=np.float64,
    )

    min_mask_count = int(
        np.min(
            mask_counts
        )
    )

    max_mask_count = int(
        np.max(
            mask_counts
        )
    )

    mean_mask_count = float(
        np.mean(
            mask_counts
        )
    )

    # =========================================================================
    # Validation
    # =========================================================================

    all_train_losses_finite = all(
        np.isfinite(
            value
        )
        for value in train_loss_history
    )

    all_eval_losses_finite = all(
        np.isfinite(
            loss
        )
        for _, loss in eval_history
    )

    numerical_pass = (
        all_numerically_stable
        and
        all_train_losses_finite
        and
        all_eval_losses_finite
    )

    train_improved = (
        final_train_window
        <
        initial_train_window
    )

    eval_improved = (
        best_eval_loss
        <
        initial_eval_loss
    )

    eval_threshold_pass = (
        best_eval_ratio
        <=
        PASS_EVAL_RATIO
    )

    mask_diversity_pass = (
        len(
            observed_train_masks
        )
        >
        1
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
        "\nTraining loss"
    )

    print(
        "-" * 100
    )

    print(
        f"Initial MA{TRAIN_WINDOW} : "
        f"{initial_train_window:.8f}"
    )

    print(
        f"Final MA{TRAIN_WINDOW}   : "
        f"{final_train_window:.8f}"
    )

    print(
        f"MA ratio          : "
        f"{train_window_ratio:.6f}"
    )

    print(
        "\nFixed evaluation mask"
    )

    print(
        "-" * 100
    )

    print(
        f"Initial loss : "
        f"{initial_eval_loss:.8f}"
    )

    print(
        f"Final loss   : "
        f"{final_eval_loss:.8f}"
    )

    print(
        f"Best loss    : "
        f"{best_eval_loss:.8f} "
        f"(step {best_eval_step})"
    )

    print(
        f"Final ratio  : "
        f"{final_eval_ratio:.6f}"
    )

    print(
        f"Best ratio   : "
        f"{best_eval_ratio:.6f}"
    )

    print(
        f"Final MAE    : "
        f"{final_eval['mae']:.8f}"
    )

    print(
        f"Final RMSE   : "
        f"{final_eval['rmse']:.8f}"
    )

    print(
        "\nRandom-mask coverage"
    )

    print(
        "-" * 100
    )

    print(
        f"Unique mask configurations : "
        f"{len(observed_train_masks)}"
    )

    print(
        f"Unique physical pairs seen : "
        f"{total_unique_pairs_seen}"
    )

    print(
        f"Mask count / pair          : "
        f"min={min_mask_count}, "
        f"mean={mean_mask_count:.2f}, "
        f"max={max_mask_count}"
    )

    # =========================================================================
    # Validation report
    # =========================================================================

    print(
        "\nValidation results"
    )

    print(
        "-" * 100
    )

    if numerical_pass:

        print(
            "[11-A Numerical stability] PASS"
        )

        print(
            "    all train/eval losses and gradients finite"
        )

    else:

        print(
            "[11-A Numerical stability] FAIL"
        )

    if mask_diversity_pass:

        print(
            "[11-B Random-mask diversity] PASS"
        )

        print(
            f"    observed "
            f"{len(observed_train_masks)} "
            f"distinct mask configurations"
        )

    else:

        print(
            "[11-B Random-mask diversity] FAIL"
        )

    if train_improved:

        print(
            "[11-C Random-mask optimization] PASS"
        )

        print(
            f"    training MA{TRAIN_WINDOW}: "
            f"{initial_train_window:.6f} "
            f"-> "
            f"{final_train_window:.6f}"
        )

    else:

        print(
            "[11-C Random-mask optimization] FAIL"
        )

    if eval_improved:

        print(
            "[11-D Fixed evaluation improvement] PASS"
        )

        print(
            f"    best eval loss "
            f"{best_eval_loss:.6f} "
            f"< initial "
            f"{initial_eval_loss:.6f}"
        )

    else:

        print(
            "[11-D Fixed evaluation improvement] FAIL"
        )

    if eval_threshold_pass:

        print(
            "[11-E Random-mask reconstruction] PASS"
        )

        print(
            f"    best eval ratio="
            f"{best_eval_ratio:.6f} "
            f"<= "
            f"{PASS_EVAL_RATIO:.2f}"
        )

    else:

        print(
            "[11-E Random-mask reconstruction] FAIL"
        )

        print(
            f"    best eval ratio="
            f"{best_eval_ratio:.6f} "
            f"> "
            f"{PASS_EVAL_RATIO:.2f}"
        )

    # =========================================================================
    # Final verdict
    # =========================================================================

    final_pass = (
        numerical_pass
        and
        mask_diversity_pass
        and
        train_improved
        and
        eval_improved
        and
        eval_threshold_pass
    )

    print(
        "\n"
        + "=" * 100
    )

    if final_pass:

        print(
            "Test11 최종 결과: PASS"
        )

    else:

        print(
            "Test11 최종 결과: FAIL"
        )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()