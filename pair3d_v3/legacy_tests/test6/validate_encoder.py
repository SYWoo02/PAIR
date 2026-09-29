"""
PAIR-3D Test6
Shared Geometric Encoder 검증

검증 목적
========================================================================

현재 단계에서는 모델의 학습 성능을 평가하지 않는다.

다음 구조가 구현 수준에서 올바르게 동작하는지만 검증한다.

    G_A^C  ──┐
    G_B^C  ──┼──> 동일한 SharedGeometricEncoder f_theta
    G_AB^I ──┘

출력:

    H_A^C, E_A^C
    H_B^C, E_B^C
    H_AB^I, E_AB^I

Interface node ordering은

    [A residues][B residues]

이므로

    H_A^I = H_AB^I[:L_A]
    H_B^I = H_AB^I[L_A:]

로 분리한다.


중요한 해석
------------------------------------------------------------------------

Chain View와 Interface View는 동일한 bound-state residue 좌표를 사용한다.

따라서

    H_A^I - H_A^C

를 실제 결합 전후 conformational change로 해석하면 안 된다.

현재 Test6에서 확인하는 것은 오직

    "cross-chain edge가 존재할 때 partner information이
     encoder의 message-passing 경로를 통해 전달될 수 있는가?"

이다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

from pair3d_v3.data.graph_builder import (
    EDGE_TYPE_CROSS,
    build_graph_views,
)

from pair3d_v3.data.ppiref_loader import load_ppi

from pair3d_v3.model.encoder import (
    EDGE_DIM,
    NODE_DIM,
    EncoderOutput,
    SharedGeometricEncoder,
)

from pair3d_v3.model.tensorize import (
    GraphTensorBatch,
    graph_to_tensors,
)


# ============================================================================
# 기본 설정
# ============================================================================

PPI_ID = "3hch_A_B"

SEED = 42

ABS_TOL = 1e-6
REL_TOL = 1e-6


# ============================================================================
# 검증 결과
# ============================================================================

@dataclass(frozen=True)
class ValidationResult:
    """
    하나의 검증 결과.
    """

    name: str
    passed: bool
    detail: str


# ============================================================================
# Encoder 실행 helper
# ============================================================================

def encode_graph(
    encoder: SharedGeometricEncoder,
    batch: GraphTensorBatch,
) -> EncoderOutput:
    """
    GraphTensorBatch를 encoder에 전달한다.
    """

    return encoder(
        amino_acid_index=batch.amino_acid_index,
        edge_index=batch.edge_index,
        edge_geometry=batch.edge_geometry,
        edge_type=batch.edge_type,
    )


# ============================================================================
# Test 1
# Tensorization
# ============================================================================

def validate_tensorization(
    views,
    batch_a: GraphTensorBatch,
    batch_b: GraphTensorBatch,
    batch_i: GraphTensorBatch,
) -> ValidationResult:
    """
    GraphView -> PyTorch tensor 변환이 올바른지 확인한다.
    """

    expected = [
        (
            "G_A^C",
            views.chain_a,
            batch_a,
        ),
        (
            "G_B^C",
            views.chain_b,
            batch_b,
        ),
        (
            "G_AB^I",
            views.interface,
            batch_i,
        ),
    ]

    for name, graph, batch in expected:

        if batch.amino_acid_index.shape != (
            graph.num_nodes,
        ):
            raise AssertionError(
                f"{name}: amino_acid_index shape 오류\n"
                f"실제={tuple(batch.amino_acid_index.shape)}, "
                f"기대={(graph.num_nodes,)}"
            )

        if batch.edge_index.shape != (
            2,
            graph.num_edges,
        ):
            raise AssertionError(
                f"{name}: edge_index shape 오류"
            )

        if batch.edge_geometry.shape != (
            graph.num_edges,
            28,
        ):
            raise AssertionError(
                f"{name}: edge_geometry shape 오류"
            )

        if batch.edge_type.shape != (
            graph.num_edges,
        ):
            raise AssertionError(
                f"{name}: edge_type shape 오류"
            )

        if batch.amino_acid_index.dtype != torch.long:
            raise AssertionError(
                f"{name}: amino_acid_index dtype이 "
                "torch.long이 아닙니다."
            )

        if batch.edge_index.dtype != torch.long:
            raise AssertionError(
                f"{name}: edge_index dtype이 "
                "torch.long이 아닙니다."
            )

        if batch.edge_geometry.dtype != torch.float32:
            raise AssertionError(
                f"{name}: edge_geometry dtype이 "
                "torch.float32가 아닙니다."
            )

        if batch.edge_type.dtype != torch.long:
            raise AssertionError(
                f"{name}: edge_type dtype이 "
                "torch.long이 아닙니다."
            )

    return ValidationResult(
        name="Graph tensorization",
        passed=True,
        detail=(
            "세 Graph View가 encoder 입력 tensor로 정상 변환됨"
        ),
    )


# ============================================================================
# Test 2
# Encoder output shape
# ============================================================================

def validate_output_shapes(
    views,
    output_a: EncoderOutput,
    output_b: EncoderOutput,
    output_i: EncoderOutput,
) -> ValidationResult:
    """
    encoder 출력 shape가 graph 크기와 정확히 대응하는지 확인한다.
    """

    expected = [
        (
            "G_A^C",
            views.chain_a,
            output_a,
        ),
        (
            "G_B^C",
            views.chain_b,
            output_b,
        ),
        (
            "G_AB^I",
            views.interface,
            output_i,
        ),
    ]

    for name, graph, output in expected:

        expected_node_shape = (
            graph.num_nodes,
            NODE_DIM,
        )

        expected_edge_shape = (
            graph.num_edges,
            EDGE_DIM,
        )

        if output.node_states.shape != expected_node_shape:
            raise AssertionError(
                f"{name}: node output shape 오류\n"
                f"실제={tuple(output.node_states.shape)}, "
                f"기대={expected_node_shape}"
            )

        if output.edge_states.shape != expected_edge_shape:
            raise AssertionError(
                f"{name}: edge output shape 오류\n"
                f"실제={tuple(output.edge_states.shape)}, "
                f"기대={expected_edge_shape}"
            )

    return ValidationResult(
        name="Encoder output shapes",
        passed=True,
        detail=(
            f"node dim={NODE_DIM}, edge dim={EDGE_DIM}"
        ),
    )


# ============================================================================
# Test 3
# Finite output
# ============================================================================

def validate_finite_outputs(
    output_a: EncoderOutput,
    output_b: EncoderOutput,
    output_i: EncoderOutput,
) -> ValidationResult:
    """
    NaN / Inf가 발생하지 않는지 확인한다.
    """

    tensors = {
        "H_A^C": output_a.node_states,
        "E_A^C": output_a.edge_states,
        "H_B^C": output_b.node_states,
        "E_B^C": output_b.edge_states,
        "H_AB^I": output_i.node_states,
        "E_AB^I": output_i.edge_states,
    }

    for name, tensor in tensors.items():

        if not torch.isfinite(
            tensor
        ).all():
            raise AssertionError(
                f"{name}에서 NaN 또는 Inf가 발견되었습니다."
            )

    return ValidationResult(
        name="Finite encoder outputs",
        passed=True,
        detail="모든 node/edge state가 finite",
    )


# ============================================================================
# Test 4
# Initial node identity
# ============================================================================

def validate_initial_node_identity(
    encoder: SharedGeometricEncoder,
    batch_a: GraphTensorBatch,
    batch_b: GraphTensorBatch,
    batch_i: GraphTensorBatch,
) -> ValidationResult:
    """
    동일 residue는 Chain View와 Interface View에서
    동일한 초기 AA embedding을 가져야 한다.

    이 검증은 message passing 전 상태를 비교한다.
    """

    len_a = batch_a.amino_acid_index.shape[0]
    len_b = batch_b.amino_acid_index.shape[0]

    # ------------------------------------------------------------------------
    # AA index 자체가 동일한지 먼저 확인
    # ------------------------------------------------------------------------

    if not torch.equal(
        batch_a.amino_acid_index,
        batch_i.amino_acid_index[:len_a],
    ):
        raise AssertionError(
            "Partner A의 AA index가 "
            "Chain/Interface View에서 다릅니다."
        )

    if not torch.equal(
        batch_b.amino_acid_index,
        batch_i.amino_acid_index[
            len_a:
            len_a + len_b
        ],
    ):
        raise AssertionError(
            "Partner B의 AA index가 "
            "Chain/Interface View에서 다릅니다."
        )

    # ------------------------------------------------------------------------
    # 동일 shared embedding table을 직접 적용한다.
    # ------------------------------------------------------------------------

    h_a_0 = encoder.amino_acid_embedding(
        batch_a.amino_acid_index
    )

    h_b_0 = encoder.amino_acid_embedding(
        batch_b.amino_acid_index
    )

    h_i_0 = encoder.amino_acid_embedding(
        batch_i.amino_acid_index
    )

    max_diff_a = float(
        torch.max(
            torch.abs(
                h_a_0
                -
                h_i_0[:len_a]
            )
        ).item()
    )

    max_diff_b = float(
        torch.max(
            torch.abs(
                h_b_0
                -
                h_i_0[
                    len_a:
                    len_a + len_b
                ]
            )
        ).item()
    )

    if not torch.allclose(
        h_a_0,
        h_i_0[:len_a],
        atol=ABS_TOL,
        rtol=REL_TOL,
    ):
        raise AssertionError(
            "Partner A 초기 embedding이 "
            "Chain/Interface View에서 다릅니다."
        )

    if not torch.allclose(
        h_b_0,
        h_i_0[
            len_a:
            len_a + len_b
        ],
        atol=ABS_TOL,
        rtol=REL_TOL,
    ):
        raise AssertionError(
            "Partner B 초기 embedding이 "
            "Chain/Interface View에서 다릅니다."
        )

    return ValidationResult(
        name="Initial node identity",
        passed=True,
        detail=(
            f"A max diff={max_diff_a:.3e}, "
            f"B max diff={max_diff_b:.3e}"
        ),
    )


# ============================================================================
# Test 5
# Partner-visible context propagation
# ============================================================================

def validate_context_difference(
    batch_a: GraphTensorBatch,
    batch_b: GraphTensorBatch,
    output_a: EncoderOutput,
    output_b: EncoderOutput,
    output_i: EncoderOutput,
) -> ValidationResult:
    """
    동일한 초기 residue embedding에서 출발하더라도,
    Interface View에는 cross-chain message path가 존재하므로
    최종 node representation이 Chain View와 달라질 수 있어야 한다.

    중요:
    이것은 random initialization 상태에서의 구조적 검증이다.

    차이가 존재한다고 해서 생물학적으로 의미 있는
    partner-specific representation을 학습했다는 뜻은 아니다.
    """

    len_a = batch_a.amino_acid_index.shape[0]
    len_b = batch_b.amino_acid_index.shape[0]

    h_a_c = output_a.node_states
    h_b_c = output_b.node_states

    h_a_i = output_i.node_states[
        :len_a
    ]

    h_b_i = output_i.node_states[
        len_a:
        len_a + len_b
    ]

    diff_a = torch.linalg.vector_norm(
        h_a_i - h_a_c,
        dim=-1,
    )

    diff_b = torch.linalg.vector_norm(
        h_b_i - h_b_c,
        dim=-1,
    )

    mean_diff_a = float(
        diff_a.mean().item()
    )

    mean_diff_b = float(
        diff_b.mean().item()
    )

    max_diff_a = float(
        diff_a.max().item()
    )

    max_diff_b = float(
        diff_b.max().item()
    )

    # 완전히 동일하면 cross context가 node representation에
    # 전혀 전달되지 않는 구현 오류를 의심해야 한다.
    if torch.allclose(
        h_a_i,
        h_a_c,
        atol=ABS_TOL,
        rtol=REL_TOL,
    ):
        raise AssertionError(
            "Partner A의 최종 Chain/Interface representation이 "
            "완전히 동일합니다."
        )

    if torch.allclose(
        h_b_i,
        h_b_c,
        atol=ABS_TOL,
        rtol=REL_TOL,
    ):
        raise AssertionError(
            "Partner B의 최종 Chain/Interface representation이 "
            "완전히 동일합니다."
        )

    return ValidationResult(
        name="Partner-visible context propagation",
        passed=True,
        detail=(
            f"A mean L2 diff={mean_diff_a:.4f}, "
            f"max={max_diff_a:.4f} | "
            f"B mean L2 diff={mean_diff_b:.4f}, "
            f"max={max_diff_b:.4f}"
        ),
    )


# ============================================================================
# Test 6
# Cross relation extraction
# ============================================================================

def validate_cross_relation_output(
    views,
    output_i: EncoderOutput,
) -> ValidationResult:
    """
    Interface encoder 출력에서 cross relation state를
    정상적으로 선택할 수 있는지 확인한다.

    현재 3hch_A_B에는

        78 unique physical cross pairs
        156 directed cross edges

    가 존재한다.
    """

    edge_type = torch.as_tensor(
        views.interface.edge_type,
        dtype=torch.long,
        device=output_i.edge_states.device,
    )

    cross_mask = (
        edge_type
        ==
        EDGE_TYPE_CROSS
    )

    cross_relations = (
        output_i.edge_states[
            cross_mask
        ]
    )

    expected_cross_edges = (
        views.interface.num_cross_edges
    )

    if cross_relations.shape != (
        expected_cross_edges,
        EDGE_DIM,
    ):
        raise AssertionError(
            "Cross relation output shape 오류\n"
            f"실제={tuple(cross_relations.shape)}, "
            f"기대={(expected_cross_edges, EDGE_DIM)}"
        )

    if not torch.isfinite(
        cross_relations
    ).all():
        raise AssertionError(
            "Cross relation state에서 NaN/Inf 발견"
        )

    return ValidationResult(
        name="Cross relation extraction",
        passed=True,
        detail=(
            f"{cross_relations.shape[0]} directed cross relations "
            f"x {cross_relations.shape[1]} dimensions"
        ),
    )


# ============================================================================
# Test 7
# Gradient flow
# ============================================================================

def validate_gradient_flow(
    encoder: SharedGeometricEncoder,
    output_a: EncoderOutput,
    output_b: EncoderOutput,
    output_i: EncoderOutput,
) -> ValidationResult:
    """
    임시 scalar loss를 만들어 backward를 수행한다.

    여기서 사용하는 loss는 학습 objective가 아니다.

    오직 encoder 전체에 gradient가 흐르는지 확인하기 위한
    구현 검증용 scalar이다.
    """

    encoder.zero_grad(
        set_to_none=True
    )

    # 단순 sum을 사용하면 LayerNorm 등의 특성 때문에
    # 일부 gradient가 매우 작아질 수 있다.
    #
    # 따라서 squared mean을 이용해 모든 출력 state가
    # computational graph에 참여하도록 한다.
    loss = (
        output_a.node_states.pow(2).mean()
        +
        output_a.edge_states.pow(2).mean()
        +
        output_b.node_states.pow(2).mean()
        +
        output_b.edge_states.pow(2).mean()
        +
        output_i.node_states.pow(2).mean()
        +
        output_i.edge_states.pow(2).mean()
    )

    loss.backward()

    # 핵심 module별 gradient 존재 여부를 확인한다.
    parameters_to_check = {
        "AA embedding": (
            encoder
            .amino_acid_embedding
            .weight
        ),

        "Edge type embedding": (
            encoder
            .relation_initializer
            .edge_type_embedding
            .weight
        ),

        "Relation initializer": (
            encoder
            .relation_initializer
            .mlp[0]
            .weight
        ),

        "Layer0 edge update": (
            encoder
            .layers[0]
            .edge_update[0]
            .weight
        ),

        "Layer0 query": (
            encoder
            .layers[0]
            .query_projection
            .weight
        ),

        "Layer0 key": (
            encoder
            .layers[0]
            .key_projection
            .weight
        ),

        "Layer0 value": (
            encoder
            .layers[0]
            .value_projection
            .weight
        ),

        "Layer0 FFN": (
            encoder
            .layers[0]
            .ffn[0]
            .weight
        ),
    }

    gradient_norms: Dict[
        str,
        float,
    ] = {}

    for name, parameter in (
        parameters_to_check.items()
    ):

        if parameter.grad is None:
            raise AssertionError(
                f"{name}: gradient가 없습니다."
            )

        if not torch.isfinite(
            parameter.grad
        ).all():
            raise AssertionError(
                f"{name}: gradient에 NaN/Inf가 있습니다."
            )

        grad_norm = float(
            parameter.grad.norm().item()
        )

        gradient_norms[
            name
        ] = grad_norm

        if grad_norm <= 0.0:
            raise AssertionError(
                f"{name}: gradient norm이 0입니다."
            )

    min_grad = min(
        gradient_norms.values()
    )

    max_grad = max(
        gradient_norms.values()
    )

    return ValidationResult(
        name="Gradient flow",
        passed=True,
        detail=(
            f"loss={loss.item():.6f}, "
            f"checked grad norm range="
            f"[{min_grad:.3e}, {max_grad:.3e}]"
        ),
    )


# ============================================================================
# 전체 실행
# ============================================================================

def main():
    """
    3hch_A_B를 이용하여 Shared Geometric Encoder를 검증한다.
    """

    torch.manual_seed(
        SEED
    )

    # ------------------------------------------------------------------------
    # 1. PPI 로드 및 Graph View 생성
    # ------------------------------------------------------------------------

    ppi = load_ppi(
        PPI_ID
    )

    views = build_graph_views(
        ppi
    )

    # ------------------------------------------------------------------------
    # 2. Graph -> Tensor
    # ------------------------------------------------------------------------

    batch_a = graph_to_tensors(
        views.chain_a
    )

    batch_b = graph_to_tensors(
        views.chain_b
    )

    batch_i = graph_to_tensors(
        views.interface
    )

    # ------------------------------------------------------------------------
    # 3. 단 하나의 shared encoder instance 생성
    # ------------------------------------------------------------------------

    encoder = SharedGeometricEncoder()

    encoder.train()

    # ------------------------------------------------------------------------
    # 4. 동일 encoder를 세 view에 반복 적용
    # ------------------------------------------------------------------------

    output_a = encode_graph(
        encoder,
        batch_a,
    )

    output_b = encode_graph(
        encoder,
        batch_b,
    )

    output_i = encode_graph(
        encoder,
        batch_i,
    )

    # ------------------------------------------------------------------------
    # 5. 검증
    # ------------------------------------------------------------------------

    results = []

    results.append(
        validate_tensorization(
            views,
            batch_a,
            batch_b,
            batch_i,
        )
    )

    results.append(
        validate_output_shapes(
            views,
            output_a,
            output_b,
            output_i,
        )
    )

    results.append(
        validate_finite_outputs(
            output_a,
            output_b,
            output_i,
        )
    )

    results.append(
        validate_initial_node_identity(
            encoder,
            batch_a,
            batch_b,
            batch_i,
        )
    )

    results.append(
        validate_context_difference(
            batch_a,
            batch_b,
            output_a,
            output_b,
            output_i,
        )
    )

    results.append(
        validate_cross_relation_output(
            views,
            output_i,
        )
    )

    # gradient 검증은 마지막에 수행한다.
    results.append(
        validate_gradient_flow(
            encoder,
            output_a,
            output_b,
            output_i,
        )
    )

    # ------------------------------------------------------------------------
    # 6. Interface node representation 분리
    # ------------------------------------------------------------------------

    len_a = views.chain_a.num_nodes
    len_b = views.chain_b.num_nodes

    h_a_i = output_i.node_states[
        :len_a
    ]

    h_b_i = output_i.node_states[
        len_a:
        len_a + len_b
    ]

    # ------------------------------------------------------------------------
    # 7. 출력
    # ------------------------------------------------------------------------

    print(
        "=" * 100
    )

    print(
        "PAIR-3D Test6: Shared Geometric Encoder Validation"
    )

    print(
        "=" * 100
    )

    print(
        f"\nPPI ID : {PPI_ID}"
    )

    print(
        f"Encoder parameters : "
        f"{sum(p.numel() for p in encoder.parameters()):,}"
    )

    print(
        "\nEncoder 출력"
    )

    print(
        "-" * 100
    )

    print(
        f"H_A^C    : {tuple(output_a.node_states.shape)}"
    )

    print(
        f"E_A^C    : {tuple(output_a.edge_states.shape)}"
    )

    print(
        f"H_B^C    : {tuple(output_b.node_states.shape)}"
    )

    print(
        f"E_B^C    : {tuple(output_b.edge_states.shape)}"
    )

    print(
        f"H_AB^I   : {tuple(output_i.node_states.shape)}"
    )

    print(
        f"E_AB^I   : {tuple(output_i.edge_states.shape)}"
    )

    print(
        f"H_A^I    : {tuple(h_a_i.shape)}"
    )

    print(
        f"H_B^I    : {tuple(h_b_i.shape)}"
    )

    print(
        "\n검증 결과"
    )

    print(
        "-" * 100
    )

    for index, result in enumerate(
        results,
        start=1,
    ):

        print(
            f"[{index}] {result.name}"
        )

        print(
            "    결과 : PASS"
        )

        print(
            f"    상세 : {result.detail}"
        )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "Test6 최종 결과: PASS"
    )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()