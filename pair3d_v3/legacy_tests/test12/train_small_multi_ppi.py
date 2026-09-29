"""
PAIR-3D Test12
Small Multi-PPI Generalization Test

===============================================================================
목적
===============================================================================

Test10:
    1 PPI + fixed mask
    -> objective가 overfit 가능한가?

Test11:
    1 PPI + random mask
    -> 다양한 masking pattern에서도 학습 가능한가?

Test12:
    여러 train PPI + unseen validation PPI
    -> 학습에 사용하지 않은 PPI의 masked cross geometry도
       reconstruction할 수 있는가?


Train:
    20 PPIs
    매 step:
        - train PPI 하나 random sampling
        - 해당 PPI physical cross pair의 15% random masking
        - MCGR optimization

Validation:
    5 held-out PPIs
    optimizer update에 절대 사용하지 않음
    PPI별 fixed evaluation mask 사용


중요한 해석
-------------------------------------------------------------------------------

Test12는 small-scale mechanistic generalization test이다.

현재 subset은 official PPIRef 6A clustered list에서 deterministic하게
선택하지만, 이것 자체가 publication-level train/test split을 의미하지 않는다.

따라서 PASS 시 주장 가능한 것은:

    "small held-out PPI subset에서도 masked geometry reconstruction
     improvement가 관찰되었다."

까지이다.

최종 generalization 주장은 별도의 엄밀한 dataset split audit 후 수행해야 한다.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from pair3d_v3.data.ppiref_loader import (
    load_ppi,
)

from pair3d_v3.data.graph_builder import (
    EDGE_TYPE_CROSS,
    build_graph_views,
)

from pair3d_v3.model.tensorize import (
    GraphTensorBatch,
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

SEED = 42

NUM_TRAIN_PPIS = 20
NUM_VAL_PPIS = 5

# 너무 작은 interface는 이번 small generalization test에서 제외
MIN_PHYSICAL_CROSS_PAIRS = 20

MASK_RATIO = 0.15

NUM_STEPS = 3000

INITIAL_LR = 1e-3
MIN_LR = 1e-4
WEIGHT_DECAY = 0.0

PRINT_EVERY = 50
EVAL_EVERY = 200

TRAIN_WINDOW = 100

# validation mean loss가 initial의 50% 이하이면 1차 PASS
PASS_VAL_RATIO = 0.50

# subset selection seed
SUBSET_SEED = 12042

# train masking seed stream
TRAIN_MASK_BASE_SEED = 200000

# validation mask seed stream
VAL_MASK_BASE_SEED = 900000

# 지금까지 sanity-check에 사용했던 PPI는 subset에서 제외
EXCLUDED_PPI_IDS = {
    "3hch_A_B",
}


# =============================================================================
# Paths
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent

SPLIT_PATH = (
    PROJECT_ROOT
    / "PPIRef"
    / "ppiref"
    / "data"
    / "splits"
    / "ppiref_6A_filtered_clustered_04.json"
)


# =============================================================================
# Dataclass
# =============================================================================

@dataclass
class PPIBundle:
    ppi_id: str

    views: object

    batch_a: GraphTensorBatch
    batch_b: GraphTensorBatch
    batch_i: GraphTensorBatch

    len_a: int
    len_b: int

    num_cross_pairs: int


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
# Basic helpers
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


def count_physical_cross_pairs(
    graph,
) -> int:
    """
    directed cross edge가 아닌 physical pair 수를 계산한다.
    """

    edge_type = np.asarray(
        graph.edge_type
    )

    edge_pair_id = np.asarray(
        graph.edge_pair_id
    )

    cross_pair_ids = np.unique(
        edge_pair_id[
            edge_type == EDGE_TYPE_CROSS
        ]
    )

    return int(
        len(cross_pair_ids)
    )


# =============================================================================
# PPIRef subset loading
# =============================================================================

def read_official_ppi_ids():
    """
    ppiref_6A_filtered_clustered_04.json의 folds['whole']을 읽는다.
    """

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"PPIRef split file not found:\n{SPLIT_PATH}"
        )

    with SPLIT_PATH.open(
        "r",
        encoding="utf-8",
    ) as handle:
        data = json.load(
            handle
        )

    if "folds" not in data:
        raise KeyError(
            "Split JSON does not contain 'folds'."
        )

    if "whole" not in data["folds"]:
        raise KeyError(
            "Split JSON does not contain folds['whole']."
        )

    ppi_ids = list(
        data["folds"]["whole"]
    )

    return ppi_ids


def build_ppi_bundle(
    ppi_id: str,
    device: torch.device,
):
    """
    하나의 PPI를 graph + tensor bundle로 변환한다.

    실패하면 caller에서 catch할 수 있게 exception을 그대로 전달한다.
    """

    ppi = load_ppi(
        ppi_id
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

    num_cross_pairs = (
        count_physical_cross_pairs(
            views.interface
        )
    )

    if num_cross_pairs < MIN_PHYSICAL_CROSS_PAIRS:
        raise ValueError(
            f"too few physical cross pairs: "
            f"{num_cross_pairs}"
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

    return PPIBundle(
        ppi_id=ppi_id,
        views=views,
        batch_a=batch_a,
        batch_b=batch_b,
        batch_i=batch_i,
        len_a=len_a,
        len_b=len_b,
        num_cross_pairs=num_cross_pairs,
    )


def select_small_dataset(
    device: torch.device,
):
    """
    official clustered list에서 deterministic하게
    train 20 / validation 5 PPI를 선택한다.

    load 실패, graph construction 실패,
    cross pair가 너무 적은 sample은 skip한다.
    """

    all_ppi_ids = (
        read_official_ppi_ids()
    )

    candidates = [
        ppi_id
        for ppi_id in all_ppi_ids
        if ppi_id not in EXCLUDED_PPI_IDS
    ]

    rng = np.random.default_rng(
        SUBSET_SEED
    )

    rng.shuffle(
        candidates
    )

    required = (
        NUM_TRAIN_PPIS
        +
        NUM_VAL_PPIS
    )

    bundles = []

    skipped = []

    for ppi_id in candidates:

        try:
            bundle = build_ppi_bundle(
                ppi_id=ppi_id,
                device=device,
            )

        except Exception as exc:
            skipped.append(
                (
                    ppi_id,
                    str(exc),
                )
            )
            continue

        bundles.append(
            bundle
        )

        if len(bundles) >= required:
            break

    if len(bundles) < required:
        raise RuntimeError(
            "Could not collect enough usable PPIs.\n"
            f"required={required}, "
            f"collected={len(bundles)}, "
            f"skipped={len(skipped)}"
        )

    train_bundles = (
        bundles[
            :NUM_TRAIN_PPIS
        ]
    )

    val_bundles = (
        bundles[
            NUM_TRAIN_PPIS:
            NUM_TRAIN_PPIS
            +
            NUM_VAL_PPIS
        ]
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

    return (
        train_bundles,
        val_bundles,
        skipped,
    )


# =============================================================================
# MCGR forward
# =============================================================================

def forward_masked_objective(
    encoder,
    relation_encoder,
    decoder,
    bundle: PPIBundle,
    masked,
):
    """
    하나의 PPI / 하나의 mask configuration에서 MCGR forward.
    """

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

    return {
        "loss": loss,
        "predictions": predictions,
        "targets": targets,
    }


# =============================================================================
# Validation
# =============================================================================

@torch.no_grad()
def evaluate_validation_set(
    encoder,
    relation_encoder,
    decoder,
    val_bundles,
    val_masks,
):
    """
    held-out validation PPIs 전체 평가.

    반환:
        mean loss
        mean MAE
        mean RMSE
        PPI별 metrics

    여기서는 각 PPI에 동일 weight를 준다.
    즉 pair 수가 많은 PPI가 metric을 지배하지 않도록 한다.
    """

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

        output = (
            forward_masked_objective(
                encoder=encoder,
                relation_encoder=relation_encoder,
                decoder=decoder,
                bundle=bundle,
                masked=masked,
            )
        )

        predictions = (
            output["predictions"]
        )

        targets = (
            output["targets"]
        )

        loss = float(
            output["loss"].item()
        )

        mae = float(
            torch.mean(
                torch.abs(
                    predictions
                    -
                    targets
                )
            ).item()
        )

        rmse = float(
            torch.sqrt(
                torch.mean(
                    (
                        predictions
                        -
                        targets
                    )
                    ** 2
                )
            ).item()
        )

        per_ppi.append(
            {
                "ppi_id": bundle.ppi_id,
                "loss": loss,
                "mae": mae,
                "rmse": rmse,
                "masked_pairs": int(
                    masked.masked_pair_ids.numel()
                ),
                "physical_pairs": bundle.num_cross_pairs,
            }
        )

    mean_loss = float(
        np.mean(
            [
                item["loss"]
                for item in per_ppi
            ]
        )
    )

    mean_mae = float(
        np.mean(
            [
                item["mae"]
                for item in per_ppi
            ]
        )
    )

    mean_rmse = float(
        np.mean(
            [
                item["rmse"]
                for item in per_ppi
            ]
        )
    )

    return {
        "mean_loss": mean_loss,
        "mean_mae": mean_mae,
        "mean_rmse": mean_rmse,
        "per_ppi": per_ppi,
    }


# =============================================================================
# Gradient numerical check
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

    # =========================================================================
    # Seed / Device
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
    # Build deterministic small dataset
    # =========================================================================

    (
        train_bundles,
        val_bundles,
        skipped,
    ) = select_small_dataset(
        device=device
    )

    # =========================================================================
    # Fixed validation masks
    # =========================================================================

    val_masks = {}

    for val_index, bundle in enumerate(
        val_bundles
    ):

        val_mask_seed = (
            VAL_MASK_BASE_SEED
            +
            val_index
        )

        val_masks[
            bundle.ppi_id
        ] = (
            mask_physical_cross_pairs(
                graph=bundle.views.interface,
                batch_i=bundle.batch_i,
                len_a=bundle.len_a,
                mask_ratio=MASK_RATIO,
                seed=val_mask_seed,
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
        lr=INITIAL_LR,
        weight_decay=WEIGHT_DECAY,
    )

    # Test11 후반 fluctuation을 고려해 cosine decay 사용
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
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
            encoder=encoder,
            relation_encoder=relation_encoder,
            decoder=decoder,
            val_bundles=val_bundles,
            val_masks=val_masks,
        )
    )

    initial_val_loss = (
        initial_val["mean_loss"]
    )

    best_val_loss = (
        initial_val_loss
    )

    best_val_step = 0

    # =========================================================================
    # Tracking
    # =========================================================================

    train_loss_history = []

    val_history = [
        (
            0,
            initial_val_loss,
        )
    ]

    train_ppi_frequency = {
        bundle.ppi_id: 0
        for bundle in train_bundles
    }

    all_numerically_stable = True

    rng = np.random.default_rng(
        SEED + 777
    )

    # =========================================================================
    # Header
    # =========================================================================

    print(
        "=" * 100
    )

    print(
        "PAIR-3D Test12: Small Multi-PPI Generalization Test"
    )

    print(
        "=" * 100
    )

    print(
        f"\nDevice              : {device}"
    )

    print(
        f"Train PPIs          : {len(train_bundles)}"
    )

    print(
        f"Validation PPIs     : {len(val_bundles)}"
    )

    print(
        f"Mask ratio          : {MASK_RATIO:.2f}"
    )

    print(
        f"Training steps      : {NUM_STEPS}"
    )

    print(
        f"Initial LR          : {INITIAL_LR:.1e}"
    )

    print(
        f"Minimum LR          : {MIN_LR:.1e}"
    )

    print(
        f"LR schedule         : cosine"
    )

    print(
        f"Min cross pairs/PPI : "
        f"{MIN_PHYSICAL_CROSS_PAIRS}"
    )

    print(
        f"Skipped candidates  : "
        f"{len(skipped)}"
    )

    # -------------------------------------------------------------------------
    # Dataset listing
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
        "\nValidation subset"
    )

    print(
        "-" * 100
    )

    for index, bundle in enumerate(
        val_bundles,
        start=1,
    ):

        masked_pairs = int(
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
            f"eval masked="
            f"{masked_pairs:3d}"
        )

    # -------------------------------------------------------------------------
    # Initial validation
    # -------------------------------------------------------------------------

    print(
        "\nInitial held-out validation"
    )

    print(
        "-" * 100
    )

    print(
        f"Mean loss : "
        f"{initial_val['mean_loss']:.8f}"
    )

    print(
        f"Mean MAE  : "
        f"{initial_val['mean_mae']:.8f}"
    )

    print(
        f"Mean RMSE : "
        f"{initial_val['mean_rmse']:.8f}"
    )

    for item in initial_val["per_ppi"]:

        print(
            f"  {item['ppi_id']:20s} | "
            f"loss={item['loss']:.6f} | "
            f"masked="
            f"{item['masked_pairs']}/"
            f"{item['physical_pairs']}"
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
        # Uniformly sample one train PPI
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
        # Random mask for this PPI / this step
        # ---------------------------------------------------------------------

        mask_seed = (
            TRAIN_MASK_BASE_SEED
            +
            step
        )

        masked = (
            mask_physical_cross_pairs(
                graph=bundle.views.interface,
                batch_i=bundle.batch_i,
                len_a=bundle.len_a,
                mask_ratio=MASK_RATIO,
                seed=mask_seed,
            )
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
                bundle=bundle,
                masked=masked,
            )
        )

        loss = (
            output["loss"]
        )

        if not torch.isfinite(
            loss
        ):
            all_numerically_stable = False

            raise RuntimeError(
                f"Non-finite loss at "
                f"step {step}: "
                f"{loss.item()}"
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

        optimizer.step()
        scheduler.step()

        current_loss = float(
            loss.item()
        )

        train_loss_history.append(
            current_loss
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
                    train_loss_history
                ),
            )

            moving_loss = float(
                np.mean(
                    train_loss_history[
                        -window_size:
                    ]
                )
            )

            current_lr = float(
                optimizer.param_groups[
                    0
                ]["lr"]
            )

            print(
                f"Step "
                f"{step:4d} | "
                f"PPI="
                f"{bundle.ppi_id:18s} | "
                f"train="
                f"{current_loss:.6f} | "
                f"MA{TRAIN_WINDOW}="
                f"{moving_loss:.6f} | "
                f"lr="
                f"{current_lr:.2e}"
            )

        # ---------------------------------------------------------------------
        # Held-out validation
        # ---------------------------------------------------------------------

        if (
            step % EVAL_EVERY == 0
            or
            step == NUM_STEPS
        ):

            val_metrics = (
                evaluate_validation_set(
                    encoder=encoder,
                    relation_encoder=relation_encoder,
                    decoder=decoder,
                    val_bundles=val_bundles,
                    val_masks=val_masks,
                )
            )

            val_loss = (
                val_metrics[
                    "mean_loss"
                ]
            )

            val_history.append(
                (
                    step,
                    val_loss,
                )
            )

            if val_loss < best_val_loss:

                best_val_loss = (
                    val_loss
                )

                best_val_step = (
                    step
                )

            val_ratio = (
                val_loss
                /
                initial_val_loss
            )

            print(
                f"          "
                f"VAL | "
                f"mean loss="
                f"{val_loss:.6f} | "
                f"ratio="
                f"{val_ratio:.4f} | "
                f"MAE="
                f"{val_metrics['mean_mae']:.5f} | "
                f"RMSE="
                f"{val_metrics['mean_rmse']:.5f}"
            )

    # =========================================================================
    # Final validation
    # =========================================================================

    final_val = (
        evaluate_validation_set(
            encoder=encoder,
            relation_encoder=relation_encoder,
            decoder=decoder,
            val_bundles=val_bundles,
            val_masks=val_masks,
        )
    )

    final_val_loss = (
        final_val[
            "mean_loss"
        ]
    )

    final_val_ratio = (
        final_val_loss
        /
        initial_val_loss
    )

    best_val_ratio = (
        best_val_loss
        /
        initial_val_loss
    )

    # =========================================================================
    # Train statistics
    # =========================================================================

    first_window = min(
        TRAIN_WINDOW,
        len(
            train_loss_history
        ),
    )

    initial_train_ma = float(
        np.mean(
            train_loss_history[
                :first_window
            ]
        )
    )

    final_train_ma = float(
        np.mean(
            train_loss_history[
                -first_window:
            ]
        )
    )

    train_ma_ratio = (
        final_train_ma
        /
        initial_train_ma
    )

    # =========================================================================
    # Validation conditions
    # =========================================================================

    numerical_pass = (
        all_numerically_stable
        and
        all(
            np.isfinite(
                x
            )
            for x in train_loss_history
        )
        and
        all(
            np.isfinite(
                x
            )
            for _, x in val_history
        )
    )

    split_pass = (
        {
            bundle.ppi_id
            for bundle in train_bundles
        }
        .isdisjoint(
            {
                bundle.ppi_id
                for bundle in val_bundles
            }
        )
    )

    train_improved = (
        final_train_ma
        <
        initial_train_ma
    )

    val_improved = (
        best_val_loss
        <
        initial_val_loss
    )

    val_threshold_pass = (
        best_val_ratio
        <=
        PASS_VAL_RATIO
    )

    # 모든 train PPI가 실제 optimizer update에 사용되었는가
    all_train_ppis_seen = all(
        count > 0
        for count in (
            train_ppi_frequency.values()
        )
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
        f"MA ratio        : "
        f"{train_ma_ratio:.6f}"
    )

    print(
        "\nHeld-out validation"
    )

    print(
        "-" * 100
    )

    print(
        f"Initial mean loss : "
        f"{initial_val_loss:.8f}"
    )

    print(
        f"Final mean loss   : "
        f"{final_val_loss:.8f}"
    )

    print(
        f"Best mean loss    : "
        f"{best_val_loss:.8f} "
        f"(step {best_val_step})"
    )

    print(
        f"Final ratio       : "
        f"{final_val_ratio:.6f}"
    )

    print(
        f"Best ratio        : "
        f"{best_val_ratio:.6f}"
    )

    print(
        f"Final mean MAE    : "
        f"{final_val['mean_mae']:.8f}"
    )

    print(
        f"Final mean RMSE   : "
        f"{final_val['mean_rmse']:.8f}"
    )

    print(
        "\nFinal per-PPI validation"
    )

    print(
        "-" * 100
    )

    for item in final_val[
        "per_ppi"
    ]:

        print(
            f"{item['ppi_id']:20s} | "
            f"loss="
            f"{item['loss']:.6f} | "
            f"MAE="
            f"{item['mae']:.5f} | "
            f"RMSE="
            f"{item['rmse']:.5f} | "
            f"masked="
            f"{item['masked_pairs']}/"
            f"{item['physical_pairs']}"
        )

    print(
        "\nTrain PPI sampling"
    )

    print(
        "-" * 100
    )

    counts = list(
        train_ppi_frequency.values()
    )

    print(
        f"Updates / train PPI : "
        f"min={min(counts)}, "
        f"mean="
        f"{np.mean(counts):.2f}, "
        f"max={max(counts)}"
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
            "[12-A Numerical stability] PASS"
        )
        print(
            "    all train/validation losses "
            "and gradients finite"
        )
    else:
        print(
            "[12-A Numerical stability] FAIL"
        )

    if split_pass:
        print(
            "[12-B PPI hold-out separation] PASS"
        )
        print(
            "    train and validation PPI IDs "
            "are disjoint"
        )
    else:
        print(
            "[12-B PPI hold-out separation] FAIL"
        )

    if all_train_ppis_seen:
        print(
            "[12-C Train PPI coverage] PASS"
        )
        print(
            "    all train PPIs received "
            "optimizer updates"
        )
    else:
        print(
            "[12-C Train PPI coverage] FAIL"
        )

    if train_improved:
        print(
            "[12-D Multi-PPI optimization] PASS"
        )
        print(
            f"    train MA{TRAIN_WINDOW}: "
            f"{initial_train_ma:.6f} "
            f"-> "
            f"{final_train_ma:.6f}"
        )
    else:
        print(
            "[12-D Multi-PPI optimization] FAIL"
        )

    if val_improved:
        print(
            "[12-E Held-out PPI improvement] PASS"
        )
        print(
            f"    best validation "
            f"{best_val_loss:.6f} "
            f"< initial "
            f"{initial_val_loss:.6f}"
        )
    else:
        print(
            "[12-E Held-out PPI improvement] FAIL"
        )

    if val_threshold_pass:
        print(
            "[12-F Small-set generalization] PASS"
        )
        print(
            f"    best validation ratio="
            f"{best_val_ratio:.6f} "
            f"<= "
            f"{PASS_VAL_RATIO:.2f}"
        )
    else:
        print(
            "[12-F Small-set generalization] FAIL"
        )
        print(
            f"    best validation ratio="
            f"{best_val_ratio:.6f} "
            f"> "
            f"{PASS_VAL_RATIO:.2f}"
        )

    # =========================================================================
    # Final verdict
    # =========================================================================

    final_pass = (
        numerical_pass
        and
        split_pass
        and
        all_train_ppis_seen
        and
        train_improved
        and
        val_improved
        and
        val_threshold_pass
    )

    print(
        "\n"
        + "=" * 100
    )

    if final_pass:
        print(
            "Test12 최종 결과: PASS"
        )
    else:
        print(
            "Test12 최종 결과: FAIL"
        )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()