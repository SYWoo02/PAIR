"""
PAIR-3D Test9
Masked Canonical Cross-Geometry Objective Validation

검증 목적
===============================================================================

1. 78 physical cross pair 중 일부만 mask되는가?
2. 선택된 pair의 A->B / B->A geometry가 모두 mask되는가?
3. unmasked geometry는 정확히 보존되는가?
4. masked Interface graph에서 canonical r_ij를 만들 수 있는가?
5. r_ij -> clean canonical geometry prediction이 가능한 shape인가?
6. loss가 finite한가?
7. loss gradient가
       decoder
       canonical relation encoder
       shared geometric encoder
   로 전달되는가?

이 테스트는 성능 평가가 아니다.
random initialization 상태의 computational-path validation이다.
"""

from __future__ import annotations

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


PPI_ID = "3hch_A_B"

SEED = 42
MASK_RATIO = 0.15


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


def grad_norm(
    parameter,
):
    if parameter.grad is None:
        return 0.0

    return float(
        parameter.grad.norm().item()
    )


def main():

    torch.manual_seed(
        SEED
    )

    np.random.seed(
        SEED
    )

    # =========================================================================
    # Graph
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

    batch_a = graph_to_tensors(
        views.chain_a
    )

    batch_b = graph_to_tensors(
        views.chain_b
    )

    batch_i = graph_to_tensors(
        views.interface
    )

    # =========================================================================
    # Mask physical cross pairs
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

    num_cross_pairs = int(
        len(
            np.unique(
                np.asarray(
                    views.interface.edge_pair_id
                )[
                    np.asarray(
                        views.interface.edge_type
                    )
                    == 1
                ]
            )
        )
    )

    num_masked_pairs = int(
        masked.masked_pair_ids.numel()
    )

    # -------------------------------------------------------------------------
    # mask 검증
    # -------------------------------------------------------------------------

    if num_cross_pairs != 78:
        raise AssertionError(
            f"Expected 78 cross pairs, "
            f"observed {num_cross_pairs}"
        )

    expected_masked = max(
        1,
        int(
            round(
                num_cross_pairs
                *
                MASK_RATIO
            )
        ),
    )

    if num_masked_pairs != expected_masked:
        raise AssertionError(
            f"Masked pair count mismatch: "
            f"expected={expected_masked}, "
            f"observed={num_masked_pairs}"
        )

    # 선택된 두 방향 geometry는 모두 zero
    if not torch.equal(
        masked.corrupted_batch.edge_geometry[
            masked.edge_ab_indices
        ],
        torch.zeros_like(
            masked.corrupted_batch.edge_geometry[
                masked.edge_ab_indices
            ]
        ),
    ):
        raise AssertionError(
            "Masked A->B geometry is not zero."
        )

    if not torch.equal(
        masked.corrupted_batch.edge_geometry[
            masked.edge_ba_indices
        ],
        torch.zeros_like(
            masked.corrupted_batch.edge_geometry[
                masked.edge_ba_indices
            ]
        ),
    ):
        raise AssertionError(
            "Masked B->A geometry is not zero."
        )

    # -------------------------------------------------------------------------
    # unmasked geometry가 변경되지 않았는지 확인
    # -------------------------------------------------------------------------

    masked_edge_mask = torch.zeros(
        batch_i.edge_geometry.shape[0],
        dtype=torch.bool,
    )

    masked_edge_mask[
        masked.edge_ab_indices
    ] = True

    masked_edge_mask[
        masked.edge_ba_indices
    ] = True

    unmasked_edge_mask = (
        ~masked_edge_mask
    )

    if not torch.equal(
        batch_i.edge_geometry[
            unmasked_edge_mask
        ],
        masked.corrupted_batch.edge_geometry[
            unmasked_edge_mask
        ],
    ):
        raise AssertionError(
            "Unmasked geometry changed."
        )

    # =========================================================================
    # Model
    # =========================================================================

    encoder = (
        SharedGeometricEncoder()
    )

    relation_encoder = (
        CanonicalRelationEncoder()
    )

    decoder = (
        CrossGeometryDecoder()
    )

    encoder.train()
    relation_encoder.train()
    decoder.train()

    # =========================================================================
    # Forward
    # =========================================================================

    # Chain View는 clean.
    output_a = encode(
        encoder,
        batch_a,
    )

    output_b = encode(
        encoder,
        batch_b,
    )

    # Interface View만 corrupted geometry 사용.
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
        graph=views.interface,
        masked_pair_ids=masked.masked_pair_ids,
        edge_ab_indices=masked.edge_ab_indices,
        edge_ba_indices=masked.edge_ba_indices,
        len_a=len_a,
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

    # =========================================================================
    # Shape / finite checks
    # =========================================================================

    if relation_output.relation_tokens.shape != (
        num_masked_pairs,
        128,
    ):
        raise AssertionError(
            "Relation token shape mismatch: "
            f"{tuple(relation_output.relation_tokens.shape)}"
        )

    if predictions.shape != (
        num_masked_pairs,
        56,
    ):
        raise AssertionError(
            "Prediction shape mismatch: "
            f"{tuple(predictions.shape)}"
        )

    if targets.shape != (
        num_masked_pairs,
        56,
    ):
        raise AssertionError(
            "Target shape mismatch: "
            f"{tuple(targets.shape)}"
        )

    if not torch.isfinite(
        predictions
    ).all():
        raise AssertionError(
            "Prediction contains non-finite values."
        )

    if not torch.isfinite(
        targets
    ).all():
        raise AssertionError(
            "Target contains non-finite values."
        )

    # =========================================================================
    # Loss
    # =========================================================================

    loss = masked_geometry_loss(
        predictions,
        targets,
    )

    if not torch.isfinite(
        loss
    ):
        raise AssertionError(
            "Loss is non-finite."
        )

    # =========================================================================
    # Backward
    # =========================================================================

    encoder.zero_grad(
        set_to_none=True
    )

    relation_encoder.zero_grad(
        set_to_none=True
    )

    decoder.zero_grad(
        set_to_none=True
    )

    loss.backward()

    # =========================================================================
    # Gradient checks
    # =========================================================================

    grad_checks = {
    # ---------------------------------------------------------
    # Shared Geometric Encoder
    # ---------------------------------------------------------

        "encoder.amino_acid_embedding": (
            grad_norm(
                encoder.amino_acid_embedding.weight
            )
        ),

        "encoder.edge_type_embedding": (
            grad_norm(
                encoder
                .relation_initializer
                .edge_type_embedding
                .weight
            )
        ),

        "encoder.relation_initializer": (
            grad_norm(
                encoder
                .relation_initializer
                .mlp[0]
                .weight
            )
        ),

        "encoder.layer0.edge_update": (
            grad_norm(
                encoder
                .layers[0]
                .edge_update[0]
                .weight
            )
        ),

        "encoder.layer0.query": (
            grad_norm(
                encoder
                .layers[0]
                .query_projection
                .weight
            )
        ),

        "encoder.layer0.key": (
            grad_norm(
                encoder
                .layers[0]
                .key_projection
                .weight
            )
        ),

        "encoder.layer0.value": (
            grad_norm(
                encoder
                .layers[0]
                .value_projection
                .weight
            )
        ),

        "encoder.layer0.ffn": (
            grad_norm(
                encoder
                .layers[0]
                .ffn[0]
                .weight
            )
        ),

        # ---------------------------------------------------------
        # Canonical Relation Encoder
        # ---------------------------------------------------------

        "canonical_relation_encoder": (
            grad_norm(
                next(
                    relation_encoder.parameters()
                )
            )
        ),

        # ---------------------------------------------------------
        # Cross Geometry Decoder
        # ---------------------------------------------------------

        "cross_geometry_decoder": (
            grad_norm(
                next(
                    decoder.parameters()
                )
            )
        ),
    }

    for name, value in grad_checks.items():

        if not np.isfinite(
            value
        ):
            raise AssertionError(
                f"{name} gradient is non-finite."
            )

        if value <= 0.0:
            raise AssertionError(
                f"{name} gradient is zero."
            )

    # =========================================================================
    # Report
    # =========================================================================

    print(
        "=" * 100
    )

    print(
        "PAIR-3D Test9: Masked Canonical Cross-Geometry Objective"
    )

    print(
        "=" * 100
    )

    print(
        f"\nPPI ID            : {PPI_ID}"
    )

    print(
        f"Physical pairs    : {num_cross_pairs}"
    )

    print(
        f"Mask ratio        : {MASK_RATIO:.2f}"
    )

    print(
        f"Masked pairs      : {num_masked_pairs}"
    )

    print(
        f"Masked directed edges : "
        f"{2 * num_masked_pairs}"
    )

    print(
        "\nTensor shapes"
    )

    print(
        "-" * 100
    )

    print(
        f"r_ij        : "
        f"{tuple(relation_output.relation_tokens.shape)}"
    )

    print(
        f"prediction  : "
        f"{tuple(predictions.shape)}"
    )

    print(
        f"target      : "
        f"{tuple(targets.shape)}"
    )

    print(
        "\nObjective"
    )

    print(
        "-" * 100
    )

    print(
        f"Initial MCGR loss : "
        f"{float(loss.item()):.6f}"
    )

    print(
        "\nGradient flow"
    )

    print(
        "-" * 100
    )

    for name, value in grad_checks.items():

        print(
            f"{name:35s} : "
            f"{value:.6e}"
        )

    print(
        "\nValidation results"
    )

    print(
        "-" * 100
    )

    print(
        "[9-A Physical-pair masking] PASS"
    )

    print(
        f"    {num_masked_pairs}/{num_cross_pairs} "
        f"physical pairs masked"
    )

    print(
        "[9-B Bidirectional leakage blocking] PASS"
    )

    print(
        f"    {2 * num_masked_pairs} directed "
        f"target geometries removed"
    )

    print(
        "[9-C Canonical target construction] PASS"
    )

    print(
        f"    target shape="
        f"{tuple(targets.shape)}"
    )

    print(
        "[9-D Objective forward/backward] PASS"
    )

    print(
        "    loss finite and gradients reach "
        "encoder / relation encoder / decoder"
    )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "Test9 최종 결과: PASS"
    )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()