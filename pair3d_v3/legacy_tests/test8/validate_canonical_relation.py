"""
PAIR-3D Test8
Canonical Interaction Relation Validation

목적
===============================================================================

현재 Interface View에서는 하나의 physical cross-chain residue pair가
두 개의 directed message-passing edge로 표현된다.

예:

    A_i -> B_j
    B_j -> A_i

3hch_A_B에서는

    156 directed cross edges

가 존재하며, 이는

    78 physical cross residue pairs

에 대응한다.

Test8에서는 이를 하나의 canonical relation token으로 변환한다.

    156 directed edges
        ->
    78 physical pairs
        ->
    78 canonical relation tokens


검증 항목
===============================================================================

8-A. Physical Pair Correspondence

    - cross directed edge 수 확인
    - physical pair 수 확인
    - 각 physical pair가 정확히 2개의 directed edge를 갖는지 확인
    - 하나는 A -> B, 하나는 B -> A인지 확인
    - physical residue pair 중복이 없는지 확인


8-B. Canonical Relation Construction

    - physical pair 하나당 relation token 하나 생성
    - relation token shape = [P, 128]
    - finite output 확인


8-C. Pair-order Symmetry

동일 physical pair에 대해 입력 순서를

    A_i, B_j

에서

    B_j, A_i

로 뒤집는다.

동시에

    e_A->B <-> e_B->A
    h_A^I <-> h_B^I
    h_A^C <-> h_B^C

를 swap한다.

Canonical relation 정의가 symmetric하므로

    z_ij = z_ji
    r_ij = r_ji

가 성립해야 한다.


주의
===============================================================================

이번 Test8-C는 canonical relation module 자체의 symmetry를 검증한다.

전체 graph를

    A-B -> B-A

로 재생성하고 shared encoder부터 다시 실행하는
end-to-end partner swap equivariance 검증은 포함하지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from pair3d_v3.data.graph_builder import (
    EDGE_TYPE_CROSS,
    build_graph_views,
)

from pair3d_v3.data.ppiref_loader import (
    load_ppi,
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


# =============================================================================
# Configuration
# =============================================================================

PPI_ID = "3hch_A_B"

SEED = 42

EXPECTED_DIRECTED_CROSS_EDGES = 156
EXPECTED_PHYSICAL_CROSS_PAIRS = 78

NODE_DIM = 128
EDGE_DIM = 128
RELATION_DIM = 128

ABS_TOL = 1e-6
REL_TOL = 1e-6


# =============================================================================
# Result dataclasses
# =============================================================================

@dataclass(frozen=True)
class ValidationResult:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class PhysicalCrossPair:
    """
    하나의 physical A-B residue pair.

    pair_id:
        GraphView.edge_pair_id의 physical-pair ID.

    node_a:
        Interface View에서 Partner A node index.

    node_b:
        Interface View에서 Partner B node index.

    edge_ab:
        directed A -> B edge index.

    edge_ba:
        directed B -> A edge index.
    """

    pair_id: int
    node_a: int
    node_b: int
    edge_ab: int
    edge_ba: int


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


def max_abs_difference(
    x: torch.Tensor,
    y: torch.Tensor,
) -> float:

    if x.shape != y.shape:
        raise AssertionError(
            f"Shape mismatch: "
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


# =============================================================================
# Physical pair extraction
# =============================================================================

def extract_physical_cross_pairs(
    graph,
    len_a: int,
):
    """
    GraphView에서 cross physical residue pair를 추출한다.

    Interface indexing:

        A : [0, len_a)
        B : [len_a, N)

    node_partners 내부 encoding에는 의존하지 않는다.
    """

    edge_type = np.asarray(
        graph.edge_type
    )

    edge_pair_id = np.asarray(
        graph.edge_pair_id
    )

    cross_edge_indices = np.flatnonzero(
        edge_type
        ==
        EDGE_TYPE_CROSS
    )

    cross_pair_ids = np.unique(
        edge_pair_id[
            cross_edge_indices
        ]
    )

    physical_pairs = []

    observed_node_pairs = set()

    for pair_id in cross_pair_ids:

        pair_id = int(
            pair_id
        )

        directed_indices = np.flatnonzero(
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

        if len(
            directed_indices
        ) != 2:
            raise AssertionError(
                f"Physical pair {pair_id}: "
                f"directed edge 수가 "
                f"{len(directed_indices)}개입니다. "
                f"기대값은 2입니다."
            )

        edge_ab = None
        edge_ba = None

        node_a = None
        node_b = None

        for edge_idx in directed_indices:

            edge_idx = int(
                edge_idx
            )

            source = int(
                graph.edge_index[
                    0,
                    edge_idx
                ]
            )

            target = int(
                graph.edge_index[
                    1,
                    edge_idx
                ]
            )

            source_is_a = (
                source < len_a
            )

            target_is_a = (
                target < len_a
            )

            # -------------------------------------------------------------
            # A -> B
            # -------------------------------------------------------------

            if (
                source_is_a
                and
                not target_is_a
            ):

                if edge_ab is not None:
                    raise AssertionError(
                        f"Pair {pair_id}: "
                        "A->B edge가 중복되었습니다."
                    )

                edge_ab = edge_idx

                current_a = source
                current_b = target

            # -------------------------------------------------------------
            # B -> A
            # -------------------------------------------------------------

            elif (
                not source_is_a
                and
                target_is_a
            ):

                if edge_ba is not None:
                    raise AssertionError(
                        f"Pair {pair_id}: "
                        "B->A edge가 중복되었습니다."
                    )

                edge_ba = edge_idx

                current_a = target
                current_b = source

            else:
                raise AssertionError(
                    f"Pair {pair_id}: "
                    "cross edge가 아닌 edge가 포함되었습니다.\n"
                    f"{source} -> {target}"
                )

            # -------------------------------------------------------------
            # 두 directed edge가 동일 physical endpoint를 가리키는지 확인
            # -------------------------------------------------------------

            if node_a is None:
                node_a = current_a
                node_b = current_b

            else:

                if (
                    node_a != current_a
                    or
                    node_b != current_b
                ):
                    raise AssertionError(
                        f"Pair {pair_id}: "
                        "두 directed edge가 서로 다른 "
                        "physical endpoint를 가리킵니다."
                    )

        if (
            edge_ab is None
            or
            edge_ba is None
        ):
            raise AssertionError(
                f"Pair {pair_id}: "
                f"A->B={edge_ab}, "
                f"B->A={edge_ba}"
            )

        node_pair = (
            int(node_a),
            int(node_b),
        )

        if node_pair in observed_node_pairs:
            raise AssertionError(
                "동일 physical residue pair가 "
                "두 개 이상의 pair_id로 존재합니다.\n"
                f"node pair={node_pair}"
            )

        observed_node_pairs.add(
            node_pair
        )

        physical_pairs.append(
            PhysicalCrossPair(
                pair_id=pair_id,
                node_a=int(node_a),
                node_b=int(node_b),
                edge_ab=int(edge_ab),
                edge_ba=int(edge_ba),
            )
        )

    physical_pairs.sort(
        key=lambda x: x.pair_id
    )

    return physical_pairs


# =============================================================================
# Validation 8-A
# =============================================================================

def validate_correspondence(
    graph,
    physical_pairs,
):
    """
    156 directed cross edges
        ->
    78 physical pairs

    correspondence를 검증한다.
    """

    directed_cross_count = int(
        np.sum(
            np.asarray(
                graph.edge_type
            )
            ==
            EDGE_TYPE_CROSS
        )
    )

    physical_pair_count = len(
        physical_pairs
    )

    if directed_cross_count != (
        2 * physical_pair_count
    ):
        raise AssertionError(
            "Directed cross edge 수와 "
            "physical pair 수가 2:1이 아닙니다.\n"
            f"directed={directed_cross_count}, "
            f"physical={physical_pair_count}"
        )

    if directed_cross_count != (
        EXPECTED_DIRECTED_CROSS_EDGES
    ):
        raise AssertionError(
            f"3hch expected directed cross edges="
            f"{EXPECTED_DIRECTED_CROSS_EDGES}, "
            f"observed={directed_cross_count}"
        )

    if physical_pair_count != (
        EXPECTED_PHYSICAL_CROSS_PAIRS
    ):
        raise AssertionError(
            f"3hch expected physical pairs="
            f"{EXPECTED_PHYSICAL_CROSS_PAIRS}, "
            f"observed={physical_pair_count}"
        )

    return ValidationResult(
        name="8-A Physical pair correspondence",
        passed=True,
        detail=(
            f"{directed_cross_count} directed edges "
            f"-> {physical_pair_count} physical pairs"
        ),
    )


# =============================================================================
# Pair feature gathering
# =============================================================================

def gather_pair_inputs(
    physical_pairs,
    len_a: int,
    output_a,
    output_b,
    output_i,
):
    """
    각 physical pair에 필요한 encoder state를 모은다.

    반환 shape:

        edge_ab          [P, 128]
        edge_ba          [P, 128]

        h_a_interface    [P, 128]
        h_b_interface    [P, 128]

        h_a_chain        [P, 128]
        h_b_chain        [P, 128]
    """

    device = (
        output_i.node_states.device
    )

    node_a_indices = torch.tensor(
        [
            pair.node_a
            for pair in physical_pairs
        ],
        dtype=torch.long,
        device=device,
    )

    node_b_global_indices = torch.tensor(
        [
            pair.node_b
            for pair in physical_pairs
        ],
        dtype=torch.long,
        device=device,
    )

    node_b_local_indices = (
        node_b_global_indices
        -
        len_a
    )

    edge_ab_indices = torch.tensor(
        [
            pair.edge_ab
            for pair in physical_pairs
        ],
        dtype=torch.long,
        device=device,
    )

    edge_ba_indices = torch.tensor(
        [
            pair.edge_ba
            for pair in physical_pairs
        ],
        dtype=torch.long,
        device=device,
    )

    # -------------------------------------------------------------------------
    # Directed edge states
    # -------------------------------------------------------------------------

    edge_ab = (
        output_i.edge_states[
            edge_ab_indices
        ]
    )

    edge_ba = (
        output_i.edge_states[
            edge_ba_indices
        ]
    )

    # -------------------------------------------------------------------------
    # Interface node states
    # -------------------------------------------------------------------------

    h_a_interface = (
        output_i.node_states[
            node_a_indices
        ]
    )

    h_b_interface = (
        output_i.node_states[
            node_b_global_indices
        ]
    )

    # -------------------------------------------------------------------------
    # Chain node states
    # -------------------------------------------------------------------------

    h_a_chain = (
        output_a.node_states[
            node_a_indices
        ]
    )

    h_b_chain = (
        output_b.node_states[
            node_b_local_indices
        ]
    )

    return (
        edge_ab,
        edge_ba,
        h_a_interface,
        h_b_interface,
        h_a_chain,
        h_b_chain,
    )


# =============================================================================
# Validation 8-B
# =============================================================================

def validate_relation_construction(
    physical_pairs,
    relation_output,
):

    expected_pairs = len(
        physical_pairs
    )

    relation_tokens = (
        relation_output.relation_tokens
    )

    symmetric_features = (
        relation_output.symmetric_features
    )

    if relation_tokens.shape != (
        expected_pairs,
        RELATION_DIM,
    ):
        raise AssertionError(
            "Canonical relation token shape mismatch.\n"
            f"expected="
            f"{(expected_pairs, RELATION_DIM)}, "
            f"observed="
            f"{tuple(relation_tokens.shape)}"
        )

    if symmetric_features.shape != (
        expected_pairs,
        768,
    ):
        raise AssertionError(
            "Symmetric feature shape mismatch.\n"
            f"expected={(expected_pairs, 768)}, "
            f"observed="
            f"{tuple(symmetric_features.shape)}"
        )

    if not torch.isfinite(
        relation_tokens
    ).all():
        raise AssertionError(
            "Canonical relation token에 "
            "non-finite value가 존재합니다."
        )

    if not torch.isfinite(
        symmetric_features
    ).all():
        raise AssertionError(
            "Canonical symmetric feature에 "
            "non-finite value가 존재합니다."
        )

    return ValidationResult(
        name="8-B Canonical relation construction",
        passed=True,
        detail=(
            f"{expected_pairs} physical pairs "
            f"-> relation tensor "
            f"{tuple(relation_tokens.shape)}"
        ),
    )


# =============================================================================
# Validation 8-C
# =============================================================================

def validate_pair_order_symmetry(
    relation_encoder,
    normal_output,
    edge_ab,
    edge_ba,
    h_a_interface,
    h_b_interface,
    h_a_chain,
    h_b_chain,
):
    """
    동일 physical pair의 endpoint order를 뒤집는다.

    Normal:

        A_i, B_j
        e_A->B, e_B->A

    Swapped:

        B_j, A_i
        e_B->A, e_A->B

    canonical definition이 symmetric하므로

        z_ij = z_ji
        r_ij = r_ji

    이어야 한다.
    """

    swapped_output = (
        relation_encoder(
            edge_ab=edge_ba,
            edge_ba=edge_ab,
            node_a_interface=h_b_interface,
            node_b_interface=h_a_interface,
            node_a_chain=h_b_chain,
            node_b_chain=h_a_chain,
        )
    )

    feature_diff = (
        max_abs_difference(
            normal_output.symmetric_features,
            swapped_output.symmetric_features,
        )
    )

    relation_diff = (
        max_abs_difference(
            normal_output.relation_tokens,
            swapped_output.relation_tokens,
        )
    )

    if not torch.allclose(
        normal_output.symmetric_features,
        swapped_output.symmetric_features,
        atol=ABS_TOL,
        rtol=REL_TOL,
    ):
        raise AssertionError(
            "Canonical symmetric input feature가 "
            "pair swap에 invariant하지 않습니다.\n"
            f"max diff={feature_diff:.6e}"
        )

    if not torch.allclose(
        normal_output.relation_tokens,
        swapped_output.relation_tokens,
        atol=ABS_TOL,
        rtol=REL_TOL,
    ):
        raise AssertionError(
            "Canonical relation token이 "
            "pair swap에 invariant하지 않습니다.\n"
            f"max diff={relation_diff:.6e}"
        )

    return ValidationResult(
        name="8-C Pair-order symmetry",
        passed=True,
        detail=(
            f"symmetric feature max diff="
            f"{feature_diff:.3e}, "
            f"relation token max diff="
            f"{relation_diff:.3e}"
        ),
    )


# =============================================================================
# Main
# =============================================================================

def main():

    torch.manual_seed(
        SEED
    )

    np.random.seed(
        SEED
    )

    # -------------------------------------------------------------------------
    # PPI / Graph
    # -------------------------------------------------------------------------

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

    # -------------------------------------------------------------------------
    # Tensorization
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
    # Shared Geometric Encoder
    # -------------------------------------------------------------------------

    encoder = (
        SharedGeometricEncoder()
    )

    encoder.eval()

    with torch.no_grad():

        output_a = encode(
            encoder,
            batch_a,
        )

        output_b = encode(
            encoder,
            batch_b,
        )

        output_i = encode(
            encoder,
            batch_i,
        )

    # =========================================================================
    # 8-A
    # physical pair extraction
    # =========================================================================

    physical_pairs = (
        extract_physical_cross_pairs(
            graph=views.interface,
            len_a=len_a,
        )
    )

    result_8a = (
        validate_correspondence(
            graph=views.interface,
            physical_pairs=physical_pairs,
        )
    )

    # -------------------------------------------------------------------------
    # Pair input gathering
    # -------------------------------------------------------------------------

    (
        edge_ab,
        edge_ba,
        h_a_interface,
        h_b_interface,
        h_a_chain,
        h_b_chain,
    ) = gather_pair_inputs(
        physical_pairs=physical_pairs,
        len_a=len_a,
        output_a=output_a,
        output_b=output_b,
        output_i=output_i,
    )

    # =========================================================================
    # Canonical Relation Encoder
    # =========================================================================

    relation_encoder = (
        CanonicalRelationEncoder(
            node_dim=NODE_DIM,
            edge_dim=EDGE_DIM,
            relation_dim=RELATION_DIM,
        )
    )

    relation_encoder.eval()

    with torch.no_grad():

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

    # =========================================================================
    # 8-B
    # =========================================================================

    result_8b = (
        validate_relation_construction(
            physical_pairs=physical_pairs,
            relation_output=relation_output,
        )
    )

    # =========================================================================
    # 8-C
    # =========================================================================

    with torch.no_grad():

        result_8c = (
            validate_pair_order_symmetry(
                relation_encoder=relation_encoder,
                normal_output=relation_output,
                edge_ab=edge_ab,
                edge_ba=edge_ba,
                h_a_interface=h_a_interface,
                h_b_interface=h_b_interface,
                h_a_chain=h_a_chain,
                h_b_chain=h_b_chain,
            )
        )

    # =========================================================================
    # 출력
    # =========================================================================

    print(
        "=" * 100
    )

    print(
        "PAIR-3D Test8: Canonical Interaction Relation Validation"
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
        "\nCross relation structure"
    )

    print(
        "-" * 100
    )

    print(
        f"Directed cross edges : "
        f"{int((batch_i.edge_type == EDGE_TYPE_CROSS).sum().item())}"
    )

    print(
        f"Physical cross pairs : "
        f"{len(physical_pairs)}"
    )

    print(
        f"Canonical tokens     : "
        f"{relation_output.relation_tokens.shape[0]}"
    )

    print(
        f"Relation dimension   : "
        f"{relation_output.relation_tokens.shape[1]}"
    )

    # -------------------------------------------------------------------------
    # 첫 몇 pair 출력
    # -------------------------------------------------------------------------

    print(
        "\nExample physical pair mapping"
    )

    print(
        "-" * 100
    )

    for pair in physical_pairs[:5]:

        b_local = (
            pair.node_b
            -
            len_a
        )

        print(
            f"pair_id={pair.pair_id:4d} | "
            f"A[{pair.node_a}] "
            f"<-> "
            f"B[{b_local}] | "
            f"edges "
            f"{pair.edge_ab} / {pair.edge_ba}"
        )

    print(
        "\nValidation results"
    )

    print(
        "-" * 100
    )

    for result in [
        result_8a,
        result_8b,
        result_8c,
    ]:

        print(
            f"[{result.name}] PASS"
        )

        print(
            f"    {result.detail}"
        )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "Test8 최종 결과: PASS"
    )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()