"""
validate_graph_views.py

PAIR-3D v3 - Test5
Graph View 최종 검증
===============================================================================

목적
-------------------------------------------------------------------------------

현재까지 구현한 세 그래프

    G_A^C
    G_B^C
    G_AB^I

가 PAIR-3D에서 의도한 Chain View / Interface View 관계를 정확히
만족하는지 검증한다.


검증 항목
-------------------------------------------------------------------------------

1. Residue correspondence

    Chain View의 residue와 Interface View의 동일 residue가

        - stable residue key
        - residue identity
        - N / CA / C 좌표

    를 정확히 공유하는지 검증한다.


2. Intra topology identity

        E_A^C == E_A^I
        E_B^C == E_B^I

    즉 Interface View에 partner가 추가되어도 기존 intra topology 자체는
    변하지 않아야 한다.


3. Intra geometry identity

    동일한 directed intra edge에 대해

        g_ij^C == g_ij^I

    이어야 한다.

    이를 통해 향후 H^C와 H^I의 차이가 입력 residue 또는 intra geometry
    차이 때문이 아니라 cross-chain context의 존재 여부에서 발생하도록 한다.


4. Cross-edge isolation

    Chain View에는 cross edge가 없어야 하며,
    Interface View에만 cross edge가 존재해야 한다.


5. Directed pair consistency

    하나의 unique residue pair는 정확히 두 directed edge

        i -> j
        j -> i

    를 가져야 한다.

    두 방향의 geometry에 대해서

        distance_ij == distance_ji
        RBF_ij == RBF_ji
        R_ji == R_ij^T

    관계를 검증한다.


주의
-------------------------------------------------------------------------------

Chain View는 실제 unbound structure가 아니다.

PPIRef의 동일한 bound-state 구조에서 partner 정보를 숨긴 view이므로,
Chain View와 Interface View의 차이는 실제 결합 전후 conformational
change가 아니라 partner-visible context의 차이를 나타낸다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from pair3d_v3.data.geometry import (
    GEOMETRY_DIM,
)

from pair3d_v3.data.graph_builder import (
    EDGE_TYPE_CROSS,
    EDGE_TYPE_INTRA,
    GraphView,
    PPIGraphViews,
    build_graph_views,
    build_view_correspondence,
)

from pair3d_v3.data.ppiref_loader import (
    ResidueRecord,
    load_ppi,
)


# =============================================================================
# 검증 설정
# =============================================================================

# 동일한 입력으로부터 생성된 geometry는 사실상 machine precision 수준에서
# 동일해야 한다. 다만 향후 dtype 변경 가능성을 고려하여 지나치게 엄격한
# exact equality 대신 작은 tolerance를 사용한다.
ABS_TOL = 1e-10
REL_TOL = 1e-10


# =============================================================================
# 검증 결과 자료형
# =============================================================================

@dataclass(frozen=True)
class ValidationResult:
    """
    하나의 검증 항목 결과.
    """

    name: str
    passed: bool
    detail: str


# =============================================================================
# 공통 유틸리티
# =============================================================================

def _assert_close(
    actual: np.ndarray,
    expected: np.ndarray,
    message: str,
    atol: float = ABS_TOL,
    rtol: float = REL_TOL,
) -> None:
    """
    두 NumPy 배열이 tolerance 내에서 같은지 확인한다.
    """

    actual = np.asarray(actual)
    expected = np.asarray(expected)

    if actual.shape != expected.shape:
        raise AssertionError(
            f"{message}\n"
            f"shape 불일치: "
            f"{actual.shape} != {expected.shape}"
        )

    if not np.allclose(
        actual,
        expected,
        atol=atol,
        rtol=rtol,
    ):
        max_error = float(
            np.max(
                np.abs(
                    actual - expected
                )
            )
        )

        raise AssertionError(
            f"{message}\n"
            f"최대 절대 오차: {max_error:.8e}"
        )


def _edge_key(
    graph: GraphView,
    edge_idx: int,
) -> Tuple[
    Tuple[str, str, int, str],
    Tuple[str, str, int, str],
]:
    """
    directed edge를 tensor index가 아니라 stable residue key 기준으로 표현한다.

    반환값:

        (
            source residue key,
            target residue key,
        )
    """

    source = int(
        graph.edge_index[
            0,
            edge_idx,
        ]
    )

    target = int(
        graph.edge_index[
            1,
            edge_idx,
        ]
    )

    return (
        graph.node_keys[source],
        graph.node_keys[target],
    )


def _build_directed_edge_map(
    graph: GraphView,
    edge_type: int | None = None,
) -> Dict[
    Tuple[
        Tuple[str, str, int, str],
        Tuple[str, str, int, str],
    ],
    int,
]:
    """
    stable residue key를 이용하여

        (source_key, target_key) -> edge index

    mapping을 생성한다.

    edge_type을 지정하면 해당 relation만 선택한다.
    """

    mapping = {}

    for edge_idx in range(
        graph.num_edges
    ):

        if edge_type is not None:

            if int(
                graph.edge_type[
                    edge_idx
                ]
            ) != edge_type:
                continue

        key = _edge_key(
            graph,
            edge_idx,
        )

        if key in mapping:
            raise AssertionError(
                "동일한 directed residue pair가 중복으로 존재합니다.\n"
                f"Graph: {graph.name}\n"
                f"Edge: {key}"
            )

        mapping[key] = edge_idx

    return mapping


# =============================================================================
# Test 1
# Residue correspondence
# =============================================================================

def validate_residue_correspondence(
    views: PPIGraphViews,
) -> ValidationResult:
    """
    Chain View와 Interface View가 동일 residue를 정확히 공유하는지 검증한다.
    """

    chain_a = views.chain_a
    chain_b = views.chain_b
    interface = views.interface

    correspondence = (
        build_view_correspondence(
            views
        )
    )

    checked = 0

    # -------------------------------------------------------------------------
    # Partner A
    # -------------------------------------------------------------------------

    for chain_idx, interface_idx in enumerate(
        correspondence["A"]
    ):

        interface_idx = int(
            interface_idx
        )

        chain_residue = (
            chain_a.residues[
                chain_idx
            ]
        )

        interface_residue = (
            interface.residues[
                interface_idx
            ]
        )

        _validate_same_residue(
            chain_residue,
            interface_residue,
            label=(
                f"A[{chain_idx}] "
                f"<-> Interface[{interface_idx}]"
            ),
        )

        checked += 1

    # -------------------------------------------------------------------------
    # Partner B
    # -------------------------------------------------------------------------

    for chain_idx, interface_idx in enumerate(
        correspondence["B"]
    ):

        interface_idx = int(
            interface_idx
        )

        chain_residue = (
            chain_b.residues[
                chain_idx
            ]
        )

        interface_residue = (
            interface.residues[
                interface_idx
            ]
        )

        _validate_same_residue(
            chain_residue,
            interface_residue,
            label=(
                f"B[{chain_idx}] "
                f"<-> Interface[{interface_idx}]"
            ),
        )

        checked += 1

    return ValidationResult(
        name="Residue correspondence",
        passed=True,
        detail=(
            f"{checked}개 residue의 key / identity / "
            "N / CA / C 좌표 일치"
        ),
    )


def _validate_same_residue(
    residue_chain: ResidueRecord,
    residue_interface: ResidueRecord,
    label: str,
) -> None:
    """
    두 ResidueRecord가 동일한 생물학적 residue를 나타내는지 검증한다.
    """

    if residue_chain.key != residue_interface.key:
        raise AssertionError(
            f"{label}: residue key 불일치\n"
            f"{residue_chain.key}\n"
            f"{residue_interface.key}"
        )

    if (
        residue_chain.res_name
        !=
        residue_interface.res_name
    ):
        raise AssertionError(
            f"{label}: residue identity 불일치\n"
            f"{residue_chain.res_name} != "
            f"{residue_interface.res_name}"
        )

    _assert_close(
        residue_chain.n,
        residue_interface.n,
        f"{label}: N 좌표 불일치",
    )

    _assert_close(
        residue_chain.ca,
        residue_interface.ca,
        f"{label}: CA 좌표 불일치",
    )

    _assert_close(
        residue_chain.c,
        residue_interface.c,
        f"{label}: C 좌표 불일치",
    )


# =============================================================================
# Test 2
# Intra topology identity
# =============================================================================

def validate_intra_topology_identity(
    views: PPIGraphViews,
) -> ValidationResult:
    """
    Chain View와 Interface View의 directed intra topology가 동일한지 검증한다.

        E_A^C == E_A^I
        E_B^C == E_B^I

    stable residue key를 기준으로 비교하므로 Interface View에서 B node에
    offset이 적용되어 있어도 영향을 받지 않는다.
    """

    chain_a_edges = (
        _build_directed_edge_map(
            views.chain_a,
            edge_type=EDGE_TYPE_INTRA,
        )
    )

    chain_b_edges = (
        _build_directed_edge_map(
            views.chain_b,
            edge_type=EDGE_TYPE_INTRA,
        )
    )

    interface_intra = (
        _build_directed_edge_map(
            views.interface,
            edge_type=EDGE_TYPE_INTRA,
        )
    )

    # Interface intra edge를 partner별로 분리한다.
    interface_a_edges = {}
    interface_b_edges = {}

    for edge_key, edge_idx in (
        interface_intra.items()
    ):

        source_key, target_key = (
            edge_key
        )

        source_partner = (
            source_key[0]
        )

        target_partner = (
            target_key[0]
        )

        if (
            source_partner
            !=
            target_partner
        ):
            raise AssertionError(
                "Interface intra edge가 서로 다른 partner를 연결합니다.\n"
                f"{edge_key}"
            )

        if source_partner == "A":

            interface_a_edges[
                edge_key
            ] = edge_idx

        elif source_partner == "B":

            interface_b_edges[
                edge_key
            ] = edge_idx

        else:

            raise AssertionError(
                "알 수 없는 partner label입니다.\n"
                f"{source_partner}"
            )

    # -------------------------------------------------------------------------
    # A topology
    # -------------------------------------------------------------------------

    if (
        set(
            chain_a_edges.keys()
        )
        !=
        set(
            interface_a_edges.keys()
        )
    ):
        only_chain = (
            set(
                chain_a_edges.keys()
            )
            -
            set(
                interface_a_edges.keys()
            )
        )

        only_interface = (
            set(
                interface_a_edges.keys()
            )
            -
            set(
                chain_a_edges.keys()
            )
        )

        raise AssertionError(
            "Partner A intra topology가 일치하지 않습니다.\n"
            f"Chain View에만 존재: {list(only_chain)[:5]}\n"
            f"Interface View에만 존재: "
            f"{list(only_interface)[:5]}"
        )

    # -------------------------------------------------------------------------
    # B topology
    # -------------------------------------------------------------------------

    if (
        set(
            chain_b_edges.keys()
        )
        !=
        set(
            interface_b_edges.keys()
        )
    ):
        only_chain = (
            set(
                chain_b_edges.keys()
            )
            -
            set(
                interface_b_edges.keys()
            )
        )

        only_interface = (
            set(
                interface_b_edges.keys()
            )
            -
            set(
                chain_b_edges.keys()
            )
        )

        raise AssertionError(
            "Partner B intra topology가 일치하지 않습니다.\n"
            f"Chain View에만 존재: {list(only_chain)[:5]}\n"
            f"Interface View에만 존재: "
            f"{list(only_interface)[:5]}"
        )

    return ValidationResult(
        name="Intra topology identity",
        passed=True,
        detail=(
            f"A directed intra edges={len(chain_a_edges)}, "
            f"B directed intra edges={len(chain_b_edges)}"
        ),
    )


# =============================================================================
# Test 3
# Intra geometry identity
# =============================================================================

def validate_intra_geometry_identity(
    views: PPIGraphViews,
) -> ValidationResult:
    """
    동일 directed intra edge가 Chain View와 Interface View에서
    동일한 28D geometry를 갖는지 검증한다.
    """

    interface_edges = (
        _build_directed_edge_map(
            views.interface,
            edge_type=EDGE_TYPE_INTRA,
        )
    )

    checked = 0
    max_error = 0.0

    for chain_graph in (
        views.chain_a,
        views.chain_b,
    ):

        chain_edges = (
            _build_directed_edge_map(
                chain_graph,
                edge_type=EDGE_TYPE_INTRA,
            )
        )

        for edge_key, chain_edge_idx in (
            chain_edges.items()
        ):

            if edge_key not in interface_edges:
                raise AssertionError(
                    "Chain intra edge가 Interface View에 없습니다.\n"
                    f"{edge_key}"
                )

            interface_edge_idx = (
                interface_edges[
                    edge_key
                ]
            )

            chain_geometry = (
                chain_graph.edge_geometry[
                    chain_edge_idx
                ]
            )

            interface_geometry = (
                views.interface.edge_geometry[
                    interface_edge_idx
                ]
            )

            error = float(
                np.max(
                    np.abs(
                        chain_geometry
                        -
                        interface_geometry
                    )
                )
            )

            max_error = max(
                max_error,
                error,
            )

            _assert_close(
                chain_geometry,
                interface_geometry,
                (
                    "동일 intra edge의 geometry가 "
                    f"view 간 다릅니다: {edge_key}"
                ),
            )

            # raw distance도 동일해야 한다.
            chain_distance = float(
                chain_graph.edge_distance[
                    chain_edge_idx
                ]
            )

            interface_distance = float(
                views.interface.edge_distance[
                    interface_edge_idx
                ]
            )

            if not np.isclose(
                chain_distance,
                interface_distance,
                atol=ABS_TOL,
                rtol=REL_TOL,
            ):
                raise AssertionError(
                    "동일 intra edge의 distance가 "
                    f"view 간 다릅니다: {edge_key}"
                )

            checked += 1

    return ValidationResult(
        name="Intra geometry identity",
        passed=True,
        detail=(
            f"{checked}개 directed intra edge 검증, "
            f"최대 geometry 오차={max_error:.3e}"
        ),
    )


# =============================================================================
# Test 4
# Cross-edge isolation
# =============================================================================

def validate_cross_edge_isolation(
    views: PPIGraphViews,
) -> ValidationResult:
    """
    cross-chain edge가 Interface View에만 존재하는지 검증한다.
    """

    if (
        views.chain_a.num_cross_edges
        !=
        0
    ):
        raise AssertionError(
            "G_A^C에 cross edge가 존재합니다."
        )

    if (
        views.chain_b.num_cross_edges
        !=
        0
    ):
        raise AssertionError(
            "G_B^C에 cross edge가 존재합니다."
        )

    interface = (
        views.interface
    )

    cross_indices = np.where(
        interface.edge_type
        ==
        EDGE_TYPE_CROSS
    )[0]

    if len(
        cross_indices
    ) == 0:
        raise AssertionError(
            "Interface View에 cross edge가 없습니다."
        )

    # 모든 cross edge가 실제로 A-B 또는 B-A를 연결하는지 확인한다.
    ab_count = 0
    ba_count = 0

    for edge_idx in cross_indices:

        source = int(
            interface.edge_index[
                0,
                edge_idx,
            ]
        )

        target = int(
            interface.edge_index[
                1,
                edge_idx,
            ]
        )

        source_partner = int(
            interface.node_partners[
                source
            ]
        )

        target_partner = int(
            interface.node_partners[
                target
            ]
        )

        if (
            source_partner == 0
            and
            target_partner == 1
        ):
            ab_count += 1

        elif (
            source_partner == 1
            and
            target_partner == 0
        ):
            ba_count += 1

        else:
            raise AssertionError(
                "잘못된 cross edge가 발견되었습니다.\n"
                f"edge index={edge_idx}, "
                f"source partner={source_partner}, "
                f"target partner={target_partner}"
            )

    if ab_count != ba_count:
        raise AssertionError(
            "A->B와 B->A cross edge 수가 다릅니다.\n"
            f"A->B={ab_count}, B->A={ba_count}"
        )

    return ValidationResult(
        name="Cross-edge isolation",
        passed=True,
        detail=(
            f"Chain cross=0, "
            f"Interface A->B={ab_count}, "
            f"B->A={ba_count}"
        ),
    )


# =============================================================================
# Test 5
# Directed pair consistency
# =============================================================================

def validate_directed_pair_consistency(
    graph: GraphView,
) -> ValidationResult:
    """
    하나의 unique pair가 정확히 두 directed edge를 가지며,
    두 방향 geometry가 수학적으로 일관적인지 검증한다.

    geometry vector 구조:

        [0:16]   distance RBF
        [16:19]  local direction
        [19:28]  relative orientation
    """

    pair_to_edges: Dict[
        int,
        List[int],
    ] = {}

    for edge_idx, pair_id in enumerate(
        graph.edge_pair_id
    ):

        pair_id = int(
            pair_id
        )

        pair_to_edges.setdefault(
            pair_id,
            [],
        ).append(
            edge_idx
        )

    max_distance_error = 0.0
    max_rbf_error = 0.0
    max_orientation_error = 0.0

    checked_pairs = 0

    for pair_id, edge_indices in (
        pair_to_edges.items()
    ):

        if len(
            edge_indices
        ) != 2:
            raise AssertionError(
                f"pair_id={pair_id}가 "
                f"{len(edge_indices)}개의 directed edge를 가집니다."
            )

        edge_1, edge_2 = (
            edge_indices
        )

        source_1 = int(
            graph.edge_index[
                0,
                edge_1,
            ]
        )

        target_1 = int(
            graph.edge_index[
                1,
                edge_1,
            ]
        )

        source_2 = int(
            graph.edge_index[
                0,
                edge_2,
            ]
        )

        target_2 = int(
            graph.edge_index[
                1,
                edge_2,
            ]
        )

        # ---------------------------------------------------------------------
        # 두 edge가 정확히 반대 방향인지 확인
        # -------------------------------------------------------------------------

        if not (
            source_1 == target_2
            and
            target_1 == source_2
        ):
            raise AssertionError(
                "동일 pair_id의 두 edge가 reverse pair가 아닙니다.\n"
                f"pair_id={pair_id}\n"
                f"{source_1}->{target_1}\n"
                f"{source_2}->{target_2}"
            )

        # ---------------------------------------------------------------------
        # 거리 대칭성
        # -------------------------------------------------------------------------

        distance_1 = float(
            graph.edge_distance[
                edge_1
            ]
        )

        distance_2 = float(
            graph.edge_distance[
                edge_2
            ]
        )

        distance_error = abs(
            distance_1
            -
            distance_2
        )

        max_distance_error = max(
            max_distance_error,
            distance_error,
        )

        if not np.isclose(
            distance_1,
            distance_2,
            atol=ABS_TOL,
            rtol=REL_TOL,
        ):
            raise AssertionError(
                f"pair_id={pair_id}: "
                "reverse edge distance 불일치"
            )

        # ---------------------------------------------------------------------
        # RBF 대칭성
        # -------------------------------------------------------------------------

        rbf_1 = (
            graph.edge_geometry[
                edge_1,
                0:16,
            ]
        )

        rbf_2 = (
            graph.edge_geometry[
                edge_2,
                0:16,
            ]
        )

        rbf_error = float(
            np.max(
                np.abs(
                    rbf_1
                    -
                    rbf_2
                )
            )
        )

        max_rbf_error = max(
            max_rbf_error,
            rbf_error,
        )

        _assert_close(
            rbf_1,
            rbf_2,
            (
                f"pair_id={pair_id}: "
                "reverse edge RBF 불일치"
            ),
        )

        # ---------------------------------------------------------------------
        # Relative orientation 역관계
        #
        # R_ij = O_i^T O_j
        # R_ji = O_j^T O_i = R_ij^T
        # -------------------------------------------------------------------------

        orientation_1 = (
            graph.edge_geometry[
                edge_1,
                19:28,
            ].reshape(
                3,
                3,
            )
        )

        orientation_2 = (
            graph.edge_geometry[
                edge_2,
                19:28,
            ].reshape(
                3,
                3,
            )
        )

        orientation_error = float(
            np.max(
                np.abs(
                    orientation_2
                    -
                    orientation_1.T
                )
            )
        )

        max_orientation_error = max(
            max_orientation_error,
            orientation_error,
        )

        _assert_close(
            orientation_2,
            orientation_1.T,
            (
                f"pair_id={pair_id}: "
                "R_ji != R_ij^T"
            ),
        )

        # ---------------------------------------------------------------------
        # direction은 단순히 -q_ij가 아니다.
        #
        # q_ij는 O_i frame,
        # q_ji는 O_j frame에서 표현되기 때문이다.
        #
        # 따라서 여기서는 각각 unit vector인지 확인한다.
        # -------------------------------------------------------------------------

        direction_1 = (
            graph.edge_geometry[
                edge_1,
                16:19,
            ]
        )

        direction_2 = (
            graph.edge_geometry[
                edge_2,
                16:19,
            ]
        )

        if not np.isclose(
            np.linalg.norm(
                direction_1
            ),
            1.0,
            atol=ABS_TOL,
            rtol=REL_TOL,
        ):
            raise AssertionError(
                f"pair_id={pair_id}: "
                "첫 번째 direction이 unit vector가 아닙니다."
            )

        if not np.isclose(
            np.linalg.norm(
                direction_2
            ),
            1.0,
            atol=ABS_TOL,
            rtol=REL_TOL,
        ):
            raise AssertionError(
                f"pair_id={pair_id}: "
                "두 번째 direction이 unit vector가 아닙니다."
            )

        checked_pairs += 1

    return ValidationResult(
        name=(
            f"Directed pair consistency "
            f"({graph.name})"
        ),
        passed=True,
        detail=(
            f"{checked_pairs} pairs, "
            f"distance max err={max_distance_error:.3e}, "
            f"RBF max err={max_rbf_error:.3e}, "
            f"orientation max err="
            f"{max_orientation_error:.3e}"
        ),
    )


# =============================================================================
# 추가 구조 검증
# =============================================================================

def validate_graph_shapes(
    views: PPIGraphViews,
) -> ValidationResult:
    """
    encoder에 전달하기 전 기본 tensor shape를 확인한다.
    """

    graphs = [
        views.chain_a,
        views.chain_b,
        views.interface,
    ]

    for graph in graphs:

        if graph.edge_index.shape != (
            2,
            graph.num_edges,
        ):
            raise AssertionError(
                f"{graph.name}: edge_index shape 오류"
            )

        if graph.edge_geometry.shape != (
            graph.num_edges,
            GEOMETRY_DIM,
        ):
            raise AssertionError(
                f"{graph.name}: edge_geometry shape 오류"
            )

        if graph.edge_type.shape != (
            graph.num_edges,
        ):
            raise AssertionError(
                f"{graph.name}: edge_type shape 오류"
            )

        if graph.node_partners.shape != (
            graph.num_nodes,
        ):
            raise AssertionError(
                f"{graph.name}: node_partners shape 오류"
            )

        if not np.all(
            np.isfinite(
                graph.edge_geometry
            )
        ):
            raise AssertionError(
                f"{graph.name}: non-finite geometry 발견"
            )

    return ValidationResult(
        name="Graph tensor shapes",
        passed=True,
        detail=(
            "세 graph의 edge_index / geometry / "
            "edge_type / node_partners 정상"
        ),
    )


# =============================================================================
# 전체 Test5 실행
# =============================================================================

def run_validation(
    ppi_id: str = "3hch_A_B",
) -> Tuple[
    PPIGraphViews,
    List[ValidationResult],
]:
    """
    하나의 PPI에 대해 전체 Graph View validation을 실행한다.
    """

    ppi = load_ppi(
        ppi_id
    )

    views = build_graph_views(
        ppi
    )

    results: List[
        ValidationResult
    ] = []

    results.append(
        validate_residue_correspondence(
            views
        )
    )

    results.append(
        validate_intra_topology_identity(
            views
        )
    )

    results.append(
        validate_intra_geometry_identity(
            views
        )
    )

    results.append(
        validate_cross_edge_isolation(
            views
        )
    )

    results.append(
        validate_directed_pair_consistency(
            views.chain_a
        )
    )

    results.append(
        validate_directed_pair_consistency(
            views.chain_b
        )
    )

    results.append(
        validate_directed_pair_consistency(
            views.interface
        )
    )

    results.append(
        validate_graph_shapes(
            views
        )
    )

    return (
        views,
        results,
    )


# =============================================================================
# 출력
# =============================================================================

def print_validation_report(
    ppi_id: str,
    views: PPIGraphViews,
    results: List[
        ValidationResult
    ],
) -> None:
    """
    Test5 결과를 사람이 확인하기 쉬운 형태로 출력한다.
    """

    print(
        "=" * 100
    )

    print(
        "PAIR-3D Test5: Graph View Validation"
    )

    print(
        "=" * 100
    )

    print(
        f"\nPPI ID : {ppi_id}"
    )

    print(
        "\n그래프 구성"
    )

    print(
        "-" * 100
    )

    print(
        f"G_A^C  : "
        f"{views.chain_a.num_nodes} nodes, "
        f"{views.chain_a.num_edges} directed edges"
    )

    print(
        f"G_B^C  : "
        f"{views.chain_b.num_nodes} nodes, "
        f"{views.chain_b.num_edges} directed edges"
    )

    print(
        f"G_AB^I : "
        f"{views.interface.num_nodes} nodes, "
        f"{views.interface.num_edges} directed edges"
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

        status = (
            "PASS"
            if result.passed
            else "FAIL"
        )

        print(
            f"[{index}] "
            f"{result.name}"
        )

        print(
            f"    결과 : {status}"
        )

        print(
            f"    상세 : {result.detail}"
        )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "Test5 최종 결과: PASS"
    )

    print(
        "=" * 100
    )


# =============================================================================
# Main
# =============================================================================

def main():
    """
    3hch_A_B를 이용한 Test5 실행.
    """

    ppi_id = (
        "3hch_A_B"
    )

    views, results = (
        run_validation(
            ppi_id
        )
    )

    # 모든 validation 함수는 문제가 발견되면 즉시 예외를 발생시킨다.
    assert all(
        result.passed
        for result in results
    )

    # 기존 Test2/Test3 결과와도 마지막으로 일치하는지 확인한다.
    assert (
        views.chain_a.num_unique_intra_pairs
        ==
        54
    )

    assert (
        views.chain_b.num_unique_intra_pairs
        ==
        45
    )

    assert (
        views.interface.num_unique_cross_pairs
        ==
        78
    )

    assert (
        views.interface.num_edges
        ==
        354
    )

    print_validation_report(
        ppi_id=ppi_id,
        views=views,
        results=results,
    )


if __name__ == "__main__":
    main()