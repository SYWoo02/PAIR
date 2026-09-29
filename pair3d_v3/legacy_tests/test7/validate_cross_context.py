"""
PAIR-3D Test7
Cross-chain Context Causal Control

목적
===============================================================================

Test6에서는 다음을 확인했다.

    H_A^C != H_A^I
    H_B^C != H_B^I

하지만 이것만으로 representation 차이의 원인이 정말
cross-chain information path인지 충분히 확인할 수는 없다.

Test7에서는 두 가지 controlled intervention을 수행한다.


7-A. Cross Removal Control
-------------------------------------------------------------------------------

Interface graph에서 cross edge만 제거한다.

    G_AB^I
        |
        | remove cross edges
        v
    G_AB^(I,-cross)

node tensor에는 A와 B가 모두 존재하지만 topology는

    A component     B component

로 완전히 분리된다.

동일한 SharedGeometricEncoder를 사용하므로 다음이 성립해야 한다.

    H_A^(I,-cross) ~= H_A^C
    H_B^(I,-cross) ~= H_B^C

그리고 intra relation state 역시

    E_A^(I,-cross) ~= E_A^C
    E_B^(I,-cross) ~= E_B^C

이어야 한다.


7-B. Cross Geometry Permutation Control
-------------------------------------------------------------------------------

Interface topology는 그대로 유지한다.

    - amino-acid identity
    - node ordering
    - edge_index
    - edge_type
    - intra geometry

는 모두 고정한다.

대신 cross edge의 geometry만 physical pair 단위로 permutation한다.

각 physical cross pair에는

    A -> B
    B -> A

두 개의 directed edge가 존재한다.

따라서 두 directed geometry를 독립적으로 섞지 않고,
physical pair 단위로 묶어서 permutation한다.

이 테스트는

    "cross geometry가 실제 encoder computation에 영향을 주는가?"

만 확인한다.

주의:
이것은 실제 partner pose perturbation을 의미하지 않는다.
실제 rigid-body pose perturbation은 별도 실험으로 다루는 것이 적절하다.


중요한 구현 원칙
-------------------------------------------------------------------------------

본 Test7에서는 GraphView.node_partners의 내부 encoding에 의존하지 않는다.

Test5에서 검증한 Interface View node ordering을 사용한다.

    Partner A : [0, L_A)
    Partner B : [L_A, L_A + L_B)

따라서 A/B 판별은 node index만으로 수행한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from pair3d_v3.data.graph_builder import (
    EDGE_TYPE_CROSS,
    EDGE_TYPE_INTRA,
    build_graph_views,
)

from pair3d_v3.data.ppiref_loader import load_ppi

from pair3d_v3.model.encoder import (
    EncoderOutput,
    SharedGeometricEncoder,
)

from pair3d_v3.model.tensorize import (
    GraphTensorBatch,
    graph_to_tensors,
)


# =============================================================================
# 설정
# =============================================================================

PPI_ID = "3hch_A_B"

SEED = 42

ABS_TOL = 1e-5
REL_TOL = 1e-5


# =============================================================================
# 검증 결과
# =============================================================================

@dataclass(frozen=True)
class ValidationResult:
    """
    하나의 Test7 검증 결과.
    """

    name: str
    passed: bool
    detail: str


# =============================================================================
# 기본 helper
# =============================================================================

def encode_graph(
    encoder: SharedGeometricEncoder,
    batch: GraphTensorBatch,
) -> EncoderOutput:
    """
    GraphTensorBatch를 SharedGeometricEncoder에 전달한다.
    """

    return encoder(
        amino_acid_index=batch.amino_acid_index,
        edge_index=batch.edge_index,
        edge_geometry=batch.edge_geometry,
        edge_type=batch.edge_type,
    )


def max_abs_difference(
    x: torch.Tensor,
    y: torch.Tensor,
) -> float:
    """
    두 tensor 사이의 최대 absolute difference.
    """

    if x.shape != y.shape:
        raise AssertionError(
            f"Tensor shape mismatch: "
            f"{tuple(x.shape)} vs {tuple(y.shape)}"
        )

    if x.numel() == 0:
        return 0.0

    return float(
        torch.max(
            torch.abs(
                x - y
            )
        ).item()
    )


def mean_l2_difference(
    x: torch.Tensor,
    y: torch.Tensor,
) -> float:
    """
    마지막 dimension을 representation dimension으로 보고
    row별 L2 distance의 평균을 계산한다.
    """

    if x.shape != y.shape:
        raise AssertionError(
            f"Tensor shape mismatch: "
            f"{tuple(x.shape)} vs {tuple(y.shape)}"
        )

    if x.numel() == 0:
        return 0.0

    return float(
        torch.linalg.vector_norm(
            x - y,
            dim=-1,
        ).mean().item()
    )


def node_is_partner_a(
    node_index: int,
    len_a: int,
) -> bool:
    """
    Interface View의 node ordering을 이용해
    node가 Partner A에 속하는지 판별한다.

        A : [0, len_a)
        B : [len_a, N)
    """

    return node_index < len_a


# =============================================================================
# 7-A
# Cross Removal Control
# =============================================================================

def remove_cross_edges(
    batch_i: GraphTensorBatch,
) -> GraphTensorBatch:
    """
    Interface graph tensor에서 cross edge만 제거한다.

    node는 전혀 변경하지 않는다.

    따라서

        [A nodes][B nodes]

    는 그대로 유지되지만

        A <-> B

    message path만 사라진다.
    """

    keep_mask = (
        batch_i.edge_type
        ==
        EDGE_TYPE_INTRA
    )

    return GraphTensorBatch(
        amino_acid_index=(
            batch_i.amino_acid_index.clone()
        ),
        edge_index=(
            batch_i.edge_index[
                :,
                keep_mask
            ].clone()
        ),
        edge_geometry=(
            batch_i.edge_geometry[
                keep_mask
            ].clone()
        ),
        edge_type=(
            batch_i.edge_type[
                keep_mask
            ].clone()
        ),
    )


def validate_cross_removal_structure(
    batch_i: GraphTensorBatch,
    batch_no_cross: GraphTensorBatch,
) -> ValidationResult:
    """
    cross removal intervention 자체가 의도대로 수행됐는지 확인한다.

    확인 사항:

    1. node identity 동일
    2. cross edge 0개
    3. 남은 edge는 모두 intra
    4. 남은 edge 수 = 원래 intra edge 수
    """

    if not torch.equal(
        batch_i.amino_acid_index,
        batch_no_cross.amino_acid_index,
    ):
        raise AssertionError(
            "Cross removal 과정에서 node identity가 변경되었습니다."
        )

    original_intra_count = int(
        (
            batch_i.edge_type
            ==
            EDGE_TYPE_INTRA
        ).sum().item()
    )

    original_cross_count = int(
        (
            batch_i.edge_type
            ==
            EDGE_TYPE_CROSS
        ).sum().item()
    )

    control_intra_count = int(
        (
            batch_no_cross.edge_type
            ==
            EDGE_TYPE_INTRA
        ).sum().item()
    )

    control_cross_count = int(
        (
            batch_no_cross.edge_type
            ==
            EDGE_TYPE_CROSS
        ).sum().item()
    )

    if control_cross_count != 0:
        raise AssertionError(
            f"Cross removal 이후 cross edge가 "
            f"{control_cross_count}개 남아 있습니다."
        )

    if control_intra_count != original_intra_count:
        raise AssertionError(
            "Cross removal 이후 intra edge 수가 변경되었습니다.\n"
            f"original={original_intra_count}, "
            f"control={control_intra_count}"
        )

    if batch_no_cross.edge_index.shape[1] != (
        original_intra_count
    ):
        raise AssertionError(
            "No-cross graph의 edge 수가 예상과 다릅니다."
        )

    return ValidationResult(
        name="7-A Cross removal structure",
        passed=True,
        detail=(
            f"original intra={original_intra_count}, "
            f"original cross={original_cross_count}, "
            f"control cross={control_cross_count}"
        ),
    )


def validate_cross_removal_node_states(
    len_a: int,
    len_b: int,
    output_a: EncoderOutput,
    output_b: EncoderOutput,
    output_no_cross: EncoderOutput,
) -> ValidationResult:
    """
    cross edge를 제거한 Interface graph의 node state가
    독립 Chain View의 node state와 동일한지 확인한다.

    기대:

        H_A^(I,-cross) ~= H_A^C
        H_B^(I,-cross) ~= H_B^C
    """

    h_a_control = (
        output_no_cross.node_states[
            :len_a
        ]
    )

    h_b_control = (
        output_no_cross.node_states[
            len_a:
            len_a + len_b
        ]
    )

    diff_a = max_abs_difference(
        output_a.node_states,
        h_a_control,
    )

    diff_b = max_abs_difference(
        output_b.node_states,
        h_b_control,
    )

    if not torch.allclose(
        output_a.node_states,
        h_a_control,
        atol=ABS_TOL,
        rtol=REL_TOL,
    ):
        raise AssertionError(
            "Cross 제거 후 Partner A node representation이 "
            "Chain View와 일치하지 않습니다.\n"
            f"max diff={diff_a:.6e}"
        )

    if not torch.allclose(
        output_b.node_states,
        h_b_control,
        atol=ABS_TOL,
        rtol=REL_TOL,
    ):
        raise AssertionError(
            "Cross 제거 후 Partner B node representation이 "
            "Chain View와 일치하지 않습니다.\n"
            f"max diff={diff_b:.6e}"
        )

    return ValidationResult(
        name="7-A Node causal control",
        passed=True,
        detail=(
            f"A max diff={diff_a:.3e}, "
            f"B max diff={diff_b:.3e}"
        ),
    )


# =============================================================================
# Directed edge lookup
# =============================================================================

def build_directed_edge_lookup(
    graph,
):
    """
    directed edge를 residue key pair로 lookup한다.

        key =
        (
            source residue key,
            target residue key
        )

    edge ordering 자체에 의존하지 않기 위해 사용한다.
    """

    lookup = {}

    for edge_idx in range(
        graph.num_edges
    ):

        source_idx = int(
            graph.edge_index[
                0,
                edge_idx
            ]
        )

        target_idx = int(
            graph.edge_index[
                1,
                edge_idx
            ]
        )

        source_key = (
            graph.node_keys[
                source_idx
            ]
        )

        target_key = (
            graph.node_keys[
                target_idx
            ]
        )

        key = (
            source_key,
            target_key,
        )

        if key in lookup:
            raise AssertionError(
                f"중복 directed edge 발견: {key}"
            )

        lookup[key] = edge_idx

    return lookup


# =============================================================================
# 7-A Relation state control
# =============================================================================

def validate_cross_removal_edge_states(
    views,
    output_a: EncoderOutput,
    output_b: EncoderOutput,
    output_no_cross: EncoderOutput,
    batch_no_cross: GraphTensorBatch,
) -> ValidationResult:
    """
    cross edge 제거 후 Interface graph의 intra relation state가
    Chain View relation state와 동일한지 확인한다.

    node_partners의 내부 encoding은 사용하지 않는다.

    Interface View의 node ordering:

        A : [0, len_a)
        B : [len_a, len_a + len_b)

    을 사용한다.
    """

    interface_graph = (
        views.interface
    )

    len_a = (
        views.chain_a.num_nodes
    )

    # -------------------------------------------------------------------------
    # No-cross batch에는 intra edge만 존재해야 한다.
    # -------------------------------------------------------------------------

    if not torch.all(
        batch_no_cross.edge_type
        ==
        EDGE_TYPE_INTRA
    ):
        raise AssertionError(
            "No-cross batch에 cross edge가 남아 있습니다."
        )

    # -------------------------------------------------------------------------
    # Chain graph directed-edge lookup
    # -------------------------------------------------------------------------

    lookup_a = (
        build_directed_edge_lookup(
            views.chain_a
        )
    )

    lookup_b = (
        build_directed_edge_lookup(
            views.chain_b
        )
    )

    # -------------------------------------------------------------------------
    # remove_cross_edges()는 original Interface edge ordering을
    # 유지하면서 cross edge만 제거한다.
    #
    # 따라서 control_idx와 original_intra_indices의 순서는 대응한다.
    # -------------------------------------------------------------------------

    original_intra_indices = (
        np.flatnonzero(
            np.asarray(
                views.interface.edge_type
            )
            ==
            EDGE_TYPE_INTRA
        )
    )

    if len(
        original_intra_indices
    ) != output_no_cross.edge_states.shape[0]:
        raise AssertionError(
            "No-cross output edge 수와 "
            "Interface intra edge 수가 다릅니다.\n"
            f"Interface intra="
            f"{len(original_intra_indices)}, "
            f"control output="
            f"{output_no_cross.edge_states.shape[0]}"
        )

    max_diff_a = 0.0
    max_diff_b = 0.0

    num_a = 0
    num_b = 0

    for (
        control_idx,
        original_idx,
    ) in enumerate(
        original_intra_indices
    ):

        original_idx = int(
            original_idx
        )

        source_idx = int(
            interface_graph.edge_index[
                0,
                original_idx
            ]
        )

        target_idx = int(
            interface_graph.edge_index[
                1,
                original_idx
            ]
        )

        source_is_a = (
            node_is_partner_a(
                source_idx,
                len_a,
            )
        )

        target_is_a = (
            node_is_partner_a(
                target_idx,
                len_a,
            )
        )

        # intra edge이므로 source와 target은
        # 반드시 같은 partner에 속해야 한다.
        if source_is_a != target_is_a:
            raise AssertionError(
                "Interface intra edge가 A-B 사이를 연결합니다.\n"
                f"edge={source_idx} -> {target_idx}"
            )

        source_key = (
            interface_graph.node_keys[
                source_idx
            ]
        )

        target_key = (
            interface_graph.node_keys[
                target_idx
            ]
        )

        directed_key = (
            source_key,
            target_key,
        )

        control_state = (
            output_no_cross.edge_states[
                control_idx
            ]
        )

        # ---------------------------------------------------------------------
        # Partner A intra edge
        # ---------------------------------------------------------------------

        if source_is_a:

            if directed_key not in lookup_a:
                raise AssertionError(
                    "A intra edge가 Chain View에 없습니다.\n"
                    f"edge={directed_key}"
                )

            chain_idx = (
                lookup_a[
                    directed_key
                ]
            )

            chain_state = (
                output_a.edge_states[
                    chain_idx
                ]
            )

            diff = float(
                torch.max(
                    torch.abs(
                        chain_state
                        -
                        control_state
                    )
                ).item()
            )

            max_diff_a = max(
                max_diff_a,
                diff,
            )

            num_a += 1

        # ---------------------------------------------------------------------
        # Partner B intra edge
        # ---------------------------------------------------------------------

        else:

            if directed_key not in lookup_b:
                raise AssertionError(
                    "B intra edge가 Chain View에 없습니다.\n"
                    f"edge={directed_key}"
                )

            chain_idx = (
                lookup_b[
                    directed_key
                ]
            )

            chain_state = (
                output_b.edge_states[
                    chain_idx
                ]
            )

            diff = float(
                torch.max(
                    torch.abs(
                        chain_state
                        -
                        control_state
                    )
                ).item()
            )

            max_diff_b = max(
                max_diff_b,
                diff,
            )

            num_b += 1

    if max_diff_a > ABS_TOL:
        raise AssertionError(
            "A intra relation state가 "
            "Chain View와 일치하지 않습니다.\n"
            f"max diff={max_diff_a:.6e}"
        )

    if max_diff_b > ABS_TOL:
        raise AssertionError(
            "B intra relation state가 "
            "Chain View와 일치하지 않습니다.\n"
            f"max diff={max_diff_b:.6e}"
        )

    return ValidationResult(
        name="7-A Relation causal control",
        passed=True,
        detail=(
            f"A edges={num_a}, "
            f"max diff={max_diff_a:.3e} | "
            f"B edges={num_b}, "
            f"max diff={max_diff_b:.3e}"
        ),
    )


# =============================================================================
# 7-B
# Cross Geometry Permutation
# =============================================================================

def permute_cross_geometry_by_pair(
    graph,
    batch_i: GraphTensorBatch,
    len_a: int,
    seed: int,
) -> GraphTensorBatch:
    """
    cross geometry만 physical pair 단위로 permutation한다.

    유지되는 것:

        amino_acid_index
        edge_index
        edge_type
        intra geometry

    변경되는 것:

        cross geometry

    각 physical cross pair는 두 directed edge를 가진다.

        A -> B
        B -> A

    따라서 pair 단위로 두 방향 geometry를 함께 permutation한다.
    """

    rng = np.random.default_rng(
        seed
    )

    edge_pair_id = np.asarray(
        graph.edge_pair_id
    )

    edge_type = np.asarray(
        graph.edge_type
    )

    # -------------------------------------------------------------------------
    # Cross edge / pair 추출
    # -------------------------------------------------------------------------

    cross_edge_indices = (
        np.flatnonzero(
            edge_type
            ==
            EDGE_TYPE_CROSS
        )
    )

    cross_pair_ids = np.unique(
        edge_pair_id[
            cross_edge_indices
        ]
    )

    if len(
        cross_pair_ids
    ) < 2:
        raise AssertionError(
            "Cross physical pair가 2개 미만이라 "
            "geometry permutation을 수행할 수 없습니다."
        )

    # -------------------------------------------------------------------------
    # 각 cross physical pair는 정확히 directed edge 2개를 가져야 한다.
    # -------------------------------------------------------------------------

    pair_to_edges = {}

    for pair_id in cross_pair_ids:

        pair_id = int(
            pair_id
        )

        indices = np.flatnonzero(
            (
                edge_pair_id
                ==
                pair_id
            )
            &
            (
                edge_type
                ==
                EDGE_TYPE_CROSS
            )
        )

        if len(indices) != 2:
            raise AssertionError(
                f"Cross pair {pair_id}: "
                f"directed edge 수가 {len(indices)}개입니다. "
                f"기대값은 2입니다."
            )

        pair_to_edges[
            pair_id
        ] = indices

    # -------------------------------------------------------------------------
    # 각 physical pair에서 A->B / B->A directed edge를 찾는다.
    #
    # node_partners를 사용하지 않는다.
    #
    # A : node_idx < len_a
    # B : node_idx >= len_a
    # -------------------------------------------------------------------------

    def directional_edges(
        pair_id: int,
    ):
        indices = (
            pair_to_edges[
                pair_id
            ]
        )

        a_to_b = None
        b_to_a = None

        for edge_idx in indices:

            edge_idx = int(
                edge_idx
            )

            source_idx = int(
                graph.edge_index[
                    0,
                    edge_idx
                ]
            )

            target_idx = int(
                graph.edge_index[
                    1,
                    edge_idx
                ]
            )

            source_is_a = (
                node_is_partner_a(
                    source_idx,
                    len_a,
                )
            )

            target_is_a = (
                node_is_partner_a(
                    target_idx,
                    len_a,
                )
            )

            # A -> B
            if (
                source_is_a
                and
                not target_is_a
            ):
                if a_to_b is not None:
                    raise AssertionError(
                        f"Cross pair {pair_id}에 "
                        "A->B edge가 두 개 이상 존재합니다."
                    )

                a_to_b = (
                    edge_idx
                )

            # B -> A
            elif (
                not source_is_a
                and
                target_is_a
            ):
                if b_to_a is not None:
                    raise AssertionError(
                        f"Cross pair {pair_id}에 "
                        "B->A edge가 두 개 이상 존재합니다."
                    )

                b_to_a = (
                    edge_idx
                )

            else:
                raise AssertionError(
                    f"Cross pair {pair_id}에 "
                    "cross가 아닌 edge가 포함되어 있습니다.\n"
                    f"edge={source_idx} -> {target_idx}"
                )

        if (
            a_to_b is None
            or
            b_to_a is None
        ):
            raise AssertionError(
                f"Cross pair {pair_id}의 양방향 edge를 "
                "확인할 수 없습니다.\n"
                f"A->B={a_to_b}, "
                f"B->A={b_to_a}"
            )

        return (
            a_to_b,
            b_to_a,
        )

    # -------------------------------------------------------------------------
    # 모든 cross pair 방향 sanity check
    # -------------------------------------------------------------------------

    for pair_id in cross_pair_ids:
        directional_edges(
            int(pair_id)
        )

    # -------------------------------------------------------------------------
    # Pair permutation 생성
    #
    # 단순히 identity permutation만 피하는 것이 아니라
    # 가능한 경우 derangement를 만들어 모든 pair가 다른 pair의
    # geometry를 받도록 한다.
    # -------------------------------------------------------------------------

    permuted_pair_ids = (
        cross_pair_ids.copy()
    )

    max_attempts = 1000

    for _ in range(
        max_attempts
    ):

        rng.shuffle(
            permuted_pair_ids
        )

        if np.all(
            permuted_pair_ids
            !=
            cross_pair_ids
        ):
            break

    else:
        # 매우 드문 경우 deterministic cyclic shift 사용
        permuted_pair_ids = np.roll(
            cross_pair_ids,
            1,
        )

    # -------------------------------------------------------------------------
    # Geometry permutation
    # -------------------------------------------------------------------------

    original_geometry = (
        batch_i.edge_geometry.clone()
    )

    new_geometry = (
        batch_i.edge_geometry.clone()
    )

    for (
        destination_pair,
        source_pair,
    ) in zip(
        cross_pair_ids,
        permuted_pair_ids,
    ):

        destination_pair = int(
            destination_pair
        )

        source_pair = int(
            source_pair
        )

        dst_ab, dst_ba = (
            directional_edges(
                destination_pair
            )
        )

        src_ab, src_ba = (
            directional_edges(
                source_pair
            )
        )

        # A -> B geometry
        new_geometry[
            dst_ab
        ] = original_geometry[
            src_ab
        ]

        # B -> A geometry
        new_geometry[
            dst_ba
        ] = original_geometry[
            src_ba
        ]

    return GraphTensorBatch(
        amino_acid_index=(
            batch_i.amino_acid_index.clone()
        ),
        edge_index=(
            batch_i.edge_index.clone()
        ),
        edge_geometry=new_geometry,
        edge_type=(
            batch_i.edge_type.clone()
        ),
    )


# =============================================================================
# 7-B Perturbation scope
# =============================================================================

def validate_perturbation_scope(
    original: GraphTensorBatch,
    perturbed: GraphTensorBatch,
) -> ValidationResult:
    """
    geometry perturbation이 cross geometry에만 적용되었는지 확인한다.

    다음은 완전히 동일해야 한다.

        amino_acid_index
        edge_index
        edge_type
        intra geometry

    cross geometry만 달라야 한다.
    """

    if not torch.equal(
        original.amino_acid_index,
        perturbed.amino_acid_index,
    ):
        raise AssertionError(
            "Geometry permutation 중 "
            "amino_acid_index가 변경되었습니다."
        )

    if not torch.equal(
        original.edge_index,
        perturbed.edge_index,
    ):
        raise AssertionError(
            "Geometry permutation 중 "
            "edge topology가 변경되었습니다."
        )

    if not torch.equal(
        original.edge_type,
        perturbed.edge_type,
    ):
        raise AssertionError(
            "Geometry permutation 중 "
            "edge_type이 변경되었습니다."
        )

    intra_mask = (
        original.edge_type
        ==
        EDGE_TYPE_INTRA
    )

    cross_mask = (
        original.edge_type
        ==
        EDGE_TYPE_CROSS
    )

    intra_diff = (
        max_abs_difference(
            original.edge_geometry[
                intra_mask
            ],
            perturbed.edge_geometry[
                intra_mask
            ],
        )
    )

    cross_diff = (
        max_abs_difference(
            original.edge_geometry[
                cross_mask
            ],
            perturbed.edge_geometry[
                cross_mask
            ],
        )
    )

    changed_cross_edges = int(
        torch.any(
            torch.abs(
                original.edge_geometry[
                    cross_mask
                ]
                -
                perturbed.edge_geometry[
                    cross_mask
                ]
            )
            >
            0.0,
            dim=-1,
        ).sum().item()
    )

    total_cross_edges = int(
        cross_mask.sum().item()
    )

    if intra_diff != 0.0:
        raise AssertionError(
            "Intra geometry가 변경되었습니다.\n"
            f"max diff={intra_diff:.6e}"
        )

    if cross_diff <= 0.0:
        raise AssertionError(
            "Cross geometry가 실제로 변경되지 않았습니다."
        )

    if changed_cross_edges == 0:
        raise AssertionError(
            "변경된 cross edge가 없습니다."
        )

    return ValidationResult(
        name="7-B Perturbation scope",
        passed=True,
        detail=(
            f"intra max diff={intra_diff:.3e}, "
            f"cross max diff={cross_diff:.3e}, "
            f"changed cross edges="
            f"{changed_cross_edges}/{total_cross_edges}"
        ),
    )


# =============================================================================
# 7-B Geometry sensitivity
# =============================================================================

def validate_geometry_sensitivity(
    len_a: int,
    len_b: int,
    original_output: EncoderOutput,
    perturbed_output: EncoderOutput,
    original_batch: GraphTensorBatch,
) -> ValidationResult:
    """
    cross geometry만 변경했을 때 Interface representation이
    실제로 변화하는지 확인한다.

    확인 대상:

        H_A^I
        H_B^I
        E_cross^I
    """

    h_a_original = (
        original_output.node_states[
            :len_a
        ]
    )

    h_a_perturbed = (
        perturbed_output.node_states[
            :len_a
        ]
    )

    h_b_original = (
        original_output.node_states[
            len_a:
            len_a + len_b
        ]
    )

    h_b_perturbed = (
        perturbed_output.node_states[
            len_a:
            len_a + len_b
        ]
    )

    node_diff_a = (
        mean_l2_difference(
            h_a_original,
            h_a_perturbed,
        )
    )

    node_diff_b = (
        mean_l2_difference(
            h_b_original,
            h_b_perturbed,
        )
    )

    node_max_a = (
        max_abs_difference(
            h_a_original,
            h_a_perturbed,
        )
    )

    node_max_b = (
        max_abs_difference(
            h_b_original,
            h_b_perturbed,
        )
    )

    cross_mask = (
        original_batch.edge_type
        ==
        EDGE_TYPE_CROSS
    )

    cross_original = (
        original_output.edge_states[
            cross_mask
        ]
    )

    cross_perturbed = (
        perturbed_output.edge_states[
            cross_mask
        ]
    )

    cross_relation_diff = (
        mean_l2_difference(
            cross_original,
            cross_perturbed,
        )
    )

    cross_relation_max = (
        max_abs_difference(
            cross_original,
            cross_perturbed,
        )
    )

    # -------------------------------------------------------------------------
    # Node sensitivity
    # -------------------------------------------------------------------------

    if torch.allclose(
        h_a_original,
        h_a_perturbed,
        atol=ABS_TOL,
        rtol=REL_TOL,
    ):
        raise AssertionError(
            "Cross geometry 변경에도 "
            "Partner A node representation이 동일합니다."
        )

    if torch.allclose(
        h_b_original,
        h_b_perturbed,
        atol=ABS_TOL,
        rtol=REL_TOL,
    ):
        raise AssertionError(
            "Cross geometry 변경에도 "
            "Partner B node representation이 동일합니다."
        )

    # -------------------------------------------------------------------------
    # Relation sensitivity
    # -------------------------------------------------------------------------

    if torch.allclose(
        cross_original,
        cross_perturbed,
        atol=ABS_TOL,
        rtol=REL_TOL,
    ):
        raise AssertionError(
            "Cross geometry 변경에도 "
            "cross relation state가 동일합니다."
        )

    return ValidationResult(
        name="7-B Cross geometry sensitivity",
        passed=True,
        detail=(
            f"A node mean L2={node_diff_a:.4f}, "
            f"max abs={node_max_a:.4f} | "
            f"B node mean L2={node_diff_b:.4f}, "
            f"max abs={node_max_b:.4f} | "
            f"cross relation mean L2="
            f"{cross_relation_diff:.4f}, "
            f"max abs={cross_relation_max:.4f}"
        ),
    )


# =============================================================================
# Main
# =============================================================================

def main():

    # -------------------------------------------------------------------------
    # Reproducibility
    # -------------------------------------------------------------------------

    torch.manual_seed(
        SEED
    )

    np.random.seed(
        SEED
    )

    # -------------------------------------------------------------------------
    # 1. PPI 로드
    # -------------------------------------------------------------------------

    ppi = load_ppi(
        PPI_ID
    )

    # -------------------------------------------------------------------------
    # 2. Graph Views 생성
    #
    # G_A^C
    # G_B^C
    # G_AB^I
    # -------------------------------------------------------------------------

    views = build_graph_views(
        ppi
    )

    len_a = (
        views.chain_a.num_nodes
    )

    len_b = (
        views.chain_b.num_nodes
    )

    # -------------------------------------------------------------------------
    # 3. Tensorization
    # -------------------------------------------------------------------------

    batch_a = graph_to_tensors(
        views.chain_a
    )

    batch_b = graph_to_tensors(
        views.chain_b
    )

    batch_i = graph_to_tensors(
        views.interface
    )

    # -------------------------------------------------------------------------
    # 4. Shared Encoder
    #
    # 하나의 encoder instance만 생성한다.
    # -------------------------------------------------------------------------

    encoder = (
        SharedGeometricEncoder()
    )

    encoder.eval()

    # -------------------------------------------------------------------------
    # 5. Original outputs
    # -------------------------------------------------------------------------

    with torch.no_grad():

        output_a = (
            encode_graph(
                encoder,
                batch_a,
            )
        )

        output_b = (
            encode_graph(
                encoder,
                batch_b,
            )
        )

        output_i = (
            encode_graph(
                encoder,
                batch_i,
            )
        )

    # =========================================================================
    # Test 7-A
    # Cross Removal Causal Control
    # =========================================================================

    batch_no_cross = (
        remove_cross_edges(
            batch_i
        )
    )

    result_7a_structure = (
        validate_cross_removal_structure(
            batch_i,
            batch_no_cross,
        )
    )

    with torch.no_grad():

        output_no_cross = (
            encode_graph(
                encoder,
                batch_no_cross,
            )
        )

    result_7a_node = (
        validate_cross_removal_node_states(
            len_a=len_a,
            len_b=len_b,
            output_a=output_a,
            output_b=output_b,
            output_no_cross=output_no_cross,
        )
    )

    result_7a_edge = (
        validate_cross_removal_edge_states(
            views=views,
            output_a=output_a,
            output_b=output_b,
            output_no_cross=output_no_cross,
            batch_no_cross=batch_no_cross,
        )
    )

    # =========================================================================
    # Test 7-B
    # Cross Geometry Permutation
    # =========================================================================

    batch_perturbed = (
        permute_cross_geometry_by_pair(
            graph=views.interface,
            batch_i=batch_i,
            len_a=len_a,
            seed=SEED,
        )
    )

    result_7b_scope = (
        validate_perturbation_scope(
            original=batch_i,
            perturbed=batch_perturbed,
        )
    )

    with torch.no_grad():

        output_perturbed = (
            encode_graph(
                encoder,
                batch_perturbed,
            )
        )

    result_7b_sensitivity = (
        validate_geometry_sensitivity(
            len_a=len_a,
            len_b=len_b,
            original_output=output_i,
            perturbed_output=output_perturbed,
            original_batch=batch_i,
        )
    )

    # =========================================================================
    # 추가 통계
    # =========================================================================

    h_a_c = (
        output_a.node_states
    )

    h_b_c = (
        output_b.node_states
    )

    h_a_i = (
        output_i.node_states[
            :len_a
        ]
    )

    h_b_i = (
        output_i.node_states[
            len_a:
            len_a + len_b
        ]
    )

    h_a_no_cross = (
        output_no_cross.node_states[
            :len_a
        ]
    )

    h_b_no_cross = (
        output_no_cross.node_states[
            len_a:
            len_a + len_b
        ]
    )

    h_a_perturbed = (
        output_perturbed.node_states[
            :len_a
        ]
    )

    h_b_perturbed = (
        output_perturbed.node_states[
            len_a:
            len_a + len_b
        ]
    )

    # =========================================================================
    # 출력
    # =========================================================================

    print(
        "=" * 100
    )

    print(
        "PAIR-3D Test7: Cross-chain Context Causal Control"
    )

    print(
        "=" * 100
    )

    print(
        f"\nPPI ID : {PPI_ID}"
    )

    print(
        f"Nodes   : "
        f"A={len_a}, "
        f"B={len_b}, "
        f"Interface={views.interface.num_nodes}"
    )

    print(
        f"Original Interface directed edges : "
        f"{batch_i.edge_index.shape[1]}"
    )

    print(
        f"  - intra : "
        f"{int((batch_i.edge_type == EDGE_TYPE_INTRA).sum().item())}"
    )

    print(
        f"  - cross : "
        f"{int((batch_i.edge_type == EDGE_TYPE_CROSS).sum().item())}"
    )

    print(
        f"No-cross Interface directed edges : "
        f"{batch_no_cross.edge_index.shape[1]}"
    )

    # -------------------------------------------------------------------------
    # 7-A 출력
    # -------------------------------------------------------------------------

    print(
        "\n"
        + "=" * 100
    )

    print(
        "7-A. Cross Removal Control"
    )

    print(
        "=" * 100
    )

    print(
        "\nNode representation comparison"
    )

    print(
        "-" * 100
    )

    print(
        "H_A^C vs H_A^(I,-cross) "
        f"max abs diff : "
        f"{max_abs_difference(h_a_c, h_a_no_cross):.6e}"
    )

    print(
        "H_B^C vs H_B^(I,-cross) "
        f"max abs diff : "
        f"{max_abs_difference(h_b_c, h_b_no_cross):.6e}"
    )

    print(
        "H_A^C vs H_A^I "
        f"mean L2 diff          : "
        f"{mean_l2_difference(h_a_c, h_a_i):.6f}"
    )

    print(
        "H_B^C vs H_B^I "
        f"mean L2 diff          : "
        f"{mean_l2_difference(h_b_c, h_b_i):.6f}"
    )

    print(
        "\n검증 결과"
    )

    print(
        "-" * 100
    )

    for result in [
        result_7a_structure,
        result_7a_node,
        result_7a_edge,
    ]:

        print(
            f"[{result.name}] PASS"
        )

        print(
            f"    {result.detail}"
        )

    # -------------------------------------------------------------------------
    # 7-B 출력
    # -------------------------------------------------------------------------

    print(
        "\n"
        + "=" * 100
    )

    print(
        "7-B. Cross Geometry Permutation Control"
    )

    print(
        "=" * 100
    )

    print(
        "\nPerturbed Interface node representation"
    )

    print(
        "-" * 100
    )

    print(
        "Original vs perturbed H_A^I "
        f"mean L2 diff : "
        f"{mean_l2_difference(h_a_i, h_a_perturbed):.6f}"
    )

    print(
        "Original vs perturbed H_B^I "
        f"mean L2 diff : "
        f"{mean_l2_difference(h_b_i, h_b_perturbed):.6f}"
    )

    print(
        "\n검증 결과"
    )

    print(
        "-" * 100
    )

    for result in [
        result_7b_scope,
        result_7b_sensitivity,
    ]:

        print(
            f"[{result.name}] PASS"
        )

        print(
            f"    {result.detail}"
        )

    # -------------------------------------------------------------------------
    # 최종 결과
    # -------------------------------------------------------------------------

    print(
        "\n"
        + "=" * 100
    )

    print(
        "Test7 최종 결과: PASS"
    )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()