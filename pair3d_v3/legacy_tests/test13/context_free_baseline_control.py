r"""
PAIR-3D Test13
Context-Free Baseline Control

===============================================================================
목적
===============================================================================

Test12에서 held-out PPI의 MCGR reconstruction loss가 감소했다.

하지만 그 감소가 실제 interface context 학습 때문인지,
아니면 다음과 같은 단순 prior 때문인지는 아직 알 수 없다.

    1. 전체 cross geometry의 평균
    2. amino-acid pair identity

Test13에서는 동일한 train/validation PPI와 동일한 masking schedule에서

    A. Global Mean Predictor : graph도 residue identity도 보지 않고 train target의 평균 56D vector만 항상 출력
    B. AA-Pair-Only Predictor : 두 residue의 amino-acid identity만 보고 geometry 예측. 주변 구조와 geometry는 전혀 사용하지 않음
    C. Full PAIR-3D : 지금까지 만든 Chain/Interface graph + Shared Geometric Encoder + $$r_{ij}$$ 사용

를 비교한다.


Baseline A
-------------------------------------------------------------------------------

    t_hat_ij = mean training target

graph:
    사용하지 않음

AA:
    사용하지 않음

geometry/context:
    사용하지 않음


Baseline B
-------------------------------------------------------------------------------

입력:

    amino acid identity of residue i
    amino acid identity of residue j

symmetric representation:

    [emb_i + emb_j || |emb_i - emb_j|]

출력:

    56D canonical geometry target

graph:
    사용하지 않음

3D geometry:
    사용하지 않음

neighbor context:
    사용하지 않음


Full PAIR-3D
-------------------------------------------------------------------------------

    Chain View
    Interface View
    Shared Geometric Encoder
    Canonical relation r_ij
    Cross Geometry Decoder

를 모두 사용한다.


핵심 질문
-------------------------------------------------------------------------------

Full PAIR-3D가 context-free baseline보다 held-out PPI에서
더 낮은 reconstruction error를 보이는가?


주의
-------------------------------------------------------------------------------

이 실험도 small-scale mechanistic control이다.

5개의 validation PPI를 사용하므로 publication-level statistical
evidence는 아니다.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from pair3d_v3.data.graph_builder import (
    EDGE_TYPE_CROSS,
)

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

# -------------------------------------------------------------------------
# Test12와 정확히 같은 deterministic subset-selection code를 재사용한다.
# -------------------------------------------------------------------------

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

PRINT_EVERY = 100
EVAL_EVERY = 200

TRAIN_MASK_BASE_SEED = 200000
VAL_MASK_BASE_SEED = 900000

AA_EMBED_DIM = 64

NUM_AMINO_ACIDS = 21

TARGET_DIM = 56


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


def mean_value(
    values,
):

    return float(
        np.mean(
            values
        )
    )


# =============================================================================
# Physical pair endpoint lookup
# =============================================================================

def build_pair_lookup(
    bundle: PPIBundle,
):
    """
    physical pair ID -> endpoint / directed edge mapping.

    반환:

        {
            pair_id: {
                node_a,
                node_b,
                edge_ab,
                edge_ba
            }
        }
    """

    records = (
        extract_cross_pair_edges(
            graph=bundle.views.interface,
            len_a=bundle.len_a,
        )
    )

    lookup = {}

    for record in records:

        pair_id = int(
            record["pair_id"]
        )

        lookup[
            pair_id
        ] = record

    return lookup


def gather_aa_pair_indices(
    bundle: PPIBundle,
    masked,
    pair_lookup,
):
    """
    masking된 physical pair들의 endpoint amino-acid index를 추출한다.

    반환:

        aa_a : [M]
        aa_b : [M]
    """

    device = (
        bundle.batch_i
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
        bundle.batch_i
        .amino_acid_index[
            node_a
        ]
    )

    aa_b = (
        bundle.batch_i
        .amino_acid_index[
            node_b
        ]
    )

    return (
        aa_a,
        aa_b,
    )


# =============================================================================
# Baseline B: AA-pair-only predictor
# =============================================================================

class AAPairOnlyPredictor(
    nn.Module
):
    """
    Context-free residue-pair baseline.

    입력:
        AA identity i
        AA identity j

    symmetry:
        [e_i + e_j || |e_i - e_j|]

    출력:
        canonical geometry target [56]

    Graph / coordinates / neighbor information은 전혀 사용하지 않는다.
    """

    def __init__(
        self,
        num_amino_acids: int = NUM_AMINO_ACIDS,
        embedding_dim: int = AA_EMBED_DIM,
        hidden_dim: int = 256,
        target_dim: int = TARGET_DIM,
    ):

        super().__init__()

        self.embedding = (
            nn.Embedding(
                num_amino_acids,
                embedding_dim,
            )
        )

        input_dim = (
            2
            *
            embedding_dim
        )

        self.mlp = nn.Sequential(
            nn.Linear(
                input_dim,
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

        e_a = (
            self.embedding(
                aa_a
            )
        )

        e_b = (
            self.embedding(
                aa_b
            )
        )

        symmetric = torch.cat(
            [
                e_a + e_b,
                torch.abs(
                    e_a - e_b
                ),
            ],
            dim=-1,
        )

        return self.mlp(
            symmetric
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

    loss = masked_geometry_loss(
        predictions,
        masked.clean_targets,
    )

    return (
        loss,
        predictions,
    )


# =============================================================================
# Mean baseline construction
# =============================================================================

@torch.no_grad()
def compute_training_target_mean(
    train_bundles,
):
    """
    모든 TRAIN PPI의 모든 physical cross pair target을 사용하여
    MSE-optimal constant predictor를 계산한다.

        mu_train = mean(t_ij)

    validation PPI target은 절대로 사용하지 않는다.
    """

    all_targets = []

    for bundle in train_bundles:

        records = (
            extract_cross_pair_edges(
                graph=bundle.views.interface,
                len_a=bundle.len_a,
            )
        )

        edge_ab = torch.tensor(
            [
                int(
                    record["edge_ab"]
                )
                for record in records
            ],
            dtype=torch.long,
            device=(
                bundle
                .batch_i
                .edge_geometry
                .device
            ),
        )

        edge_ba = torch.tensor(
            [
                int(
                    record["edge_ba"]
                )
                for record in records
            ],
            dtype=torch.long,
            device=(
                bundle
                .batch_i
                .edge_geometry
                .device
            ),
        )

        g_ab = (
            bundle
            .batch_i
            .edge_geometry[
                edge_ab
            ]
        )

        g_ba = (
            bundle
            .batch_i
            .edge_geometry[
                edge_ba
            ]
        )

        targets = (
            canonical_geometry_target(
                g_ab,
                g_ba,
            )
        )

        all_targets.append(
            targets
        )

    all_targets = torch.cat(
        all_targets,
        dim=0,
    )

    target_mean = (
        all_targets.mean(
            dim=0
        )
    )

    return (
        target_mean,
        int(
            all_targets.shape[0]
        ),
    )


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate_models(
    train_mean_target,
    aa_model,
    encoder,
    relation_encoder,
    decoder,
    val_bundles,
    val_masks,
    pair_lookups,
):
    """
    동일 validation masks에서

        Global Mean
        AA Pair Only
        Full PAIR-3D

    를 동시에 평가한다.
    """

    aa_model.eval()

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

        targets = (
            masked.clean_targets
        )

        # =====================================================================
        # A. Global mean predictor
        # =====================================================================

        mean_prediction = (
            train_mean_target
            .unsqueeze(0)
            .expand_as(
                targets
            )
        )

        mean_loss = float(
            masked_geometry_loss(
                mean_prediction,
                targets,
            ).item()
        )

        # =====================================================================
        # B. AA-pair-only predictor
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

        aa_loss = float(
            masked_geometry_loss(
                aa_prediction,
                targets,
            ).item()
        )

        # =====================================================================
        # C. Full PAIR-3D
        # =====================================================================

        full_loss_tensor, _ = (
            forward_full_model(
                encoder=encoder,
                relation_encoder=relation_encoder,
                decoder=decoder,
                bundle=bundle,
                masked=masked,
            )
        )

        full_loss = float(
            full_loss_tensor.item()
        )

        per_ppi.append(
            {
                "ppi_id": bundle.ppi_id,
                "mean_loss": mean_loss,
                "aa_loss": aa_loss,
                "full_loss": full_loss,
                "masked_pairs": int(
                    masked
                    .masked_pair_ids
                    .numel()
                ),
            }
        )

    return {
        "mean_loss": mean_value(
            [
                x["mean_loss"]
                for x in per_ppi
            ]
        ),
        "aa_loss": mean_value(
            [
                x["aa_loss"]
                for x in per_ppi
            ]
        ),
        "full_loss": mean_value(
            [
                x["full_loss"]
                for x in per_ppi
            ]
        ),
        "per_ppi": per_ppi,
    }


# =============================================================================
# Gradient finite check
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
                    f"{module_name}."
                    f"{parameter_name}",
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
    # Same 20 / 5 dataset construction as Test12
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
            "Train/validation PPI overlap."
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
    #
    # Test12와 같은 seed convention 사용.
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
    # Baseline A
    # Global mean target
    # =========================================================================

    (
        train_mean_target,
        num_train_targets,
    ) = compute_training_target_mean(
        train_bundles
    )

    # =========================================================================
    # Baseline B
    # AA-pair-only
    # =========================================================================

    aa_model = (
        AAPairOnlyPredictor()
        .to(
            device
        )
    )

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
        CrossGeometryDecoder()
        .to(
            device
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

    # =========================================================================
    # Initial evaluation
    # =========================================================================

    initial_metrics = (
        evaluate_models(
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

    best_aa_loss = (
        initial_metrics[
            "aa_loss"
        ]
    )

    best_aa_step = 0

    best_full_loss = (
        initial_metrics[
            "full_loss"
        ]
    )

    best_full_step = 0

    # =========================================================================
    # Train PPI RNG
    # =========================================================================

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
        "PAIR-3D Test13: Context-Free Baseline Control"
    )

    print(
        "=" * 100
    )

    print(
        f"\nDevice              : "
        f"{device}"
    )

    print(
        f"Train PPIs          : "
        f"{len(train_bundles)}"
    )

    print(
        f"Validation PPIs     : "
        f"{len(val_bundles)}"
    )

    print(
        f"Training targets "
        f"for global mean : "
        f"{num_train_targets}"
    )

    print(
        f"Training steps      : "
        f"{NUM_STEPS}"
    )

    print(
        f"Mask ratio          : "
        f"{MASK_RATIO:.2f}"
    )

    print(
        "\nModels"
    )

    print(
        "-" * 100
    )

    print(
        "A. Global Mean       : "
        "no AA / no graph / no geometry / no context"
    )

    print(
        "B. AA-Pair Only      : "
        "endpoint amino-acid identities only"
    )

    print(
        "C. Full PAIR-3D      : "
        "Chain + Interface + geometry + message passing + r_ij"
    )

    print(
        "\nInitial held-out validation"
    )

    print(
        "-" * 100
    )

    print(
        f"Global Mean : "
        f"{initial_metrics['mean_loss']:.8f}"
    )

    print(
        f"AA-Pair     : "
        f"{initial_metrics['aa_loss']:.8f}"
    )

    print(
        f"Full        : "
        f"{initial_metrics['full_loss']:.8f}"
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

        # ---------------------------------------------------------------------
        # Same sampled PPI for BOTH trainable models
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

        # ---------------------------------------------------------------------
        # Same random mask for BOTH models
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

        # =====================================================================
        # B. AA-pair-only training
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
                f"at step {step}."
            )

        aa_loss.backward()

        gradient_ok, bad_name = (
            gradients_are_finite(
                [
                    (
                        "aa_model",
                        aa_model,
                    ),
                ]
            )
        )

        if not gradient_ok:
            raise RuntimeError(
                f"Non-finite AA gradient "
                f"at step {step}: "
                f"{bad_name}"
            )

        aa_optimizer.step()
        aa_scheduler.step()

        # =====================================================================
        # C. Full PAIR-3D training
        # =====================================================================

        encoder.train()
        relation_encoder.train()
        decoder.train()

        full_optimizer.zero_grad(
            set_to_none=True
        )

        (
            full_loss,
            _,
        ) = forward_full_model(
            encoder=encoder,
            relation_encoder=relation_encoder,
            decoder=decoder,
            bundle=bundle,
            masked=masked,
        )

        if not torch.isfinite(
            full_loss
        ):
            raise RuntimeError(
                f"Non-finite full loss "
                f"at step {step}."
            )

        full_loss.backward()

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
            raise RuntimeError(
                f"Non-finite full-model "
                f"gradient at step "
                f"{step}: {bad_name}"
            )

        full_optimizer.step()
        full_scheduler.step()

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
                f"PPI="
                f"{bundle.ppi_id:18s} | "
                f"AA="
                f"{float(aa_loss.item()):.6f} | "
                f"Full="
                f"{float(full_loss.item()):.6f}"
            )

        # ---------------------------------------------------------------------
        # Held-out validation
        # ---------------------------------------------------------------------

        if (
            step % EVAL_EVERY == 0
            or
            step == NUM_STEPS
        ):

            metrics = (
                evaluate_models(
                    train_mean_target=(
                        train_mean_target
                    ),
                    aa_model=aa_model,
                    encoder=encoder,
                    relation_encoder=(
                        relation_encoder
                    ),
                    decoder=decoder,
                    val_bundles=val_bundles,
                    val_masks=val_masks,
                    pair_lookups=pair_lookups,
                )
            )

            if (
                metrics["aa_loss"]
                <
                best_aa_loss
            ):

                best_aa_loss = (
                    metrics["aa_loss"]
                )

                best_aa_step = step

            if (
                metrics["full_loss"]
                <
                best_full_loss
            ):

                best_full_loss = (
                    metrics["full_loss"]
                )

                best_full_step = step

            print(
                "          "
                "VAL | "
                f"Mean="
                f"{metrics['mean_loss']:.6f} | "
                f"AA="
                f"{metrics['aa_loss']:.6f} | "
                f"Full="
                f"{metrics['full_loss']:.6f}"
            )

    # =========================================================================
    # Final evaluation
    # =========================================================================

    final_metrics = (
        evaluate_models(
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

    mean_loss = (
        final_metrics[
            "mean_loss"
        ]
    )

    aa_loss_final = (
        final_metrics[
            "aa_loss"
        ]
    )

    full_loss_final = (
        final_metrics[
            "full_loss"
        ]
    )

    # =========================================================================
    # Context advantage
    # =========================================================================

    full_vs_mean_improvement = (
        (
            mean_loss
            -
            full_loss_final
        )
        /
        mean_loss
    )

    full_vs_aa_improvement = (
        (
            aa_loss_final
            -
            full_loss_final
        )
        /
        aa_loss_final
    )

    # -------------------------------------------------------------------------
    # Per-PPI wins
    # -------------------------------------------------------------------------

    full_beats_mean_count = sum(
        item["full_loss"]
        <
        item["mean_loss"]
        for item in (
            final_metrics[
                "per_ppi"
            ]
        )
    )

    full_beats_aa_count = sum(
        item["full_loss"]
        <
        item["aa_loss"]
        for item in (
            final_metrics[
                "per_ppi"
            ]
        )
    )

    # =========================================================================
    # Validation
    # =========================================================================

    baseline_order_valid = (
        np.isfinite(
            mean_loss
        )
        and
        np.isfinite(
            aa_loss_final
        )
        and
        np.isfinite(
            full_loss_final
        )
    )

    full_beats_mean = (
        full_loss_final
        <
        mean_loss
    )

    full_beats_aa = (
        full_loss_final
        <
        aa_loss_final
    )

    majority_mean_win = (
        full_beats_mean_count
        >=
        3
    )

    majority_aa_win = (
        full_beats_aa_count
        >=
        3
    )

    final_pass = (
        baseline_order_valid
        and
        full_beats_mean
        and
        full_beats_aa
        and
        majority_mean_win
        and
        majority_aa_win
    )

    # =========================================================================
    # Report
    # =========================================================================

    print(
        "\n"
        + "=" * 100
    )

    print(
        "Final held-out validation comparison"
    )

    print(
        "=" * 100
    )

    print(
        f"\nGlobal Mean loss : "
        f"{mean_loss:.8f}"
    )

    print(
        f"AA-Pair loss     : "
        f"{aa_loss_final:.8f}"
    )

    print(
        f"Full PAIR-3D     : "
        f"{full_loss_final:.8f}"
    )

    print(
        f"\nBest AA-Pair loss : "
        f"{best_aa_loss:.8f} "
        f"(step {best_aa_step})"
    )

    print(
        f"Best Full loss    : "
        f"{best_full_loss:.8f} "
        f"(step {best_full_step})"
    )

    print(
        "\nFull-model relative advantage"
    )

    print(
        "-" * 100
    )

    print(
        "vs Global Mean : "
        f"{100.0 * full_vs_mean_improvement:.2f}% "
        "lower loss"
    )

    print(
        "vs AA-Pair     : "
        f"{100.0 * full_vs_aa_improvement:.2f}% "
        "lower loss"
    )

    print(
        "\nPer-PPI validation"
    )

    print(
        "-" * 100
    )

    for item in (
        final_metrics[
            "per_ppi"
        ]
    ):

        print(
            f"{item['ppi_id']:20s} | "
            f"Mean="
            f"{item['mean_loss']:.6f} | "
            f"AA="
            f"{item['aa_loss']:.6f} | "
            f"Full="
            f"{item['full_loss']:.6f}"
        )

    print(
        "\nPer-PPI wins"
    )

    print(
        "-" * 100
    )

    print(
        f"Full < Mean : "
        f"{full_beats_mean_count}/"
        f"{len(val_bundles)}"
    )

    print(
        f"Full < AA   : "
        f"{full_beats_aa_count}/"
        f"{len(val_bundles)}"
    )

    print(
        "\nValidation results"
    )

    print(
        "-" * 100
    )

    if baseline_order_valid:

        print(
            "[13-A Baseline evaluation] PASS"
        )

        print(
            "    all held-out losses finite"
        )

    else:

        print(
            "[13-A Baseline evaluation] FAIL"
        )

    if full_beats_mean:

        print(
            "[13-B Full vs Global Mean] PASS"
        )

        print(
            f"    {full_loss_final:.6f} "
            f"< {mean_loss:.6f}"
        )

    else:

        print(
            "[13-B Full vs Global Mean] FAIL"
        )

    if full_beats_aa:

        print(
            "[13-C Full vs AA-Pair] PASS"
        )

        print(
            f"    {full_loss_final:.6f} "
            f"< {aa_loss_final:.6f}"
        )

    else:

        print(
            "[13-C Full vs AA-Pair] FAIL"
        )

    if (
        majority_mean_win
        and
        majority_aa_win
    ):

        print(
            "[13-D Per-PPI context advantage] PASS"
        )

        print(
            f"    Full beats Mean on "
            f"{full_beats_mean_count}/"
            f"{len(val_bundles)}, "
            f"AA on "
            f"{full_beats_aa_count}/"
            f"{len(val_bundles)}"
        )

    else:

        print(
            "[13-D Per-PPI context advantage] FAIL"
        )

    print(
        "\n"
        + "=" * 100
    )

    if final_pass:

        print(
            "Test13 최종 결과: PASS"
        )

    else:

        print(
            "Test13 최종 결과: FAIL"
        )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()