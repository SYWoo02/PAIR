"""
inspect_pair3d_graph.py

PAIR-3D Graph Construction Prototype
------------------------------------

목적:
    PPIRef의 단일 PPI 파일(예: 3hch_A_B.pdb)을 residue-level로 읽고,
    PAIR-3D에서 사용할 intra-chain edge와 cross-chain edge를
    명시적으로 분리하여 생성하고 비교한다.

현재 단계에서 생성하는 구조:

    PPI: A-B
        │
        ├── Chain View A
        │     ├── residue nodes
        │     ├── sequential edges
        │     └── intra-chain kNN edges
        │
        ├── Chain View B
        │     ├── residue nodes
        │     ├── sequential edges
        │     └── intra-chain kNN edges
        │
        └── Interface View A-B
              ├── A intra edges
              ├── B intra edges
              └── A-B cross edges

주의:
    - PPIRef의 "6A" extraction criterion과
      PAIR-3D의 cross-edge cutoff는 서로 다른 개념이다.
    - 현재 cross cutoff 값들은 최종 hyperparameter가 아니다.
    - geometry encoder 구현 전 graph topology를 검사하기 위한 코드이다.

필요 패키지:
    pip install biopython numpy

실행:
    python inspect_pair3d_graph.py
"""

from pathlib import Path
from collections import defaultdict

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa


# ============================================================
# 1. 설정
# ============================================================


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# "3hch_A_B.pdb"의 PDB 파일 위치
PDB_PATH = (
    PROJECT_ROOT
    / "PPIRef"
    / "ppiref"
    / "data"
    / "ppiref"
    / "ppi_6A"
    / "hc"
    / "3hch_A_B.pdb"
)

# 분석할 두 protein chain
CHAIN_A = "A"
CHAIN_B = "B"

# intra-chain spatial kNN의 k
INTRA_K = 8

# 비교할 cross-chain Cα radius cutoff
CROSS_CUTOFFS = [
    6.0,
    8.0,
    10.0,
    12.0,
    15.0,
]

# cross-chain kNN 비교용 k
CROSS_K = 4

# 실제 cross edge 예시를 몇 개 출력할지
NUM_EXAMPLE_EDGES = 20


# ============================================================
# 2. PDB residue parsing
# ============================================================

def load_residues(
    pdb_path: Path,
    chain_ids=("A", "B"),
):
    """
    PDB 파일에서 지정된 chain의 amino-acid residue를 읽는다.

    각 residue에서 현재 보존하는 정보:
        - chain ID
        - PDB residue number
        - insertion code
        - residue name
        - Cα 좌표

    현재 graph construction에서는 Cα를 대표 좌표로 사용한다.

    반환:
        {
            "A": [residue, residue, ...],
            "B": [residue, residue, ...],
        }
    """

    if not pdb_path.exists():
        raise FileNotFoundError(
            f"PDB 파일을 찾을 수 없습니다: {pdb_path.resolve()}"
        )

    parser = PDBParser(QUIET=True)

    structure = parser.get_structure(
        "ppi",
        str(pdb_path),
    )

    # 첫 번째 model만 사용
    model = structure[0]

    output = {}

    available_chains = {
        chain.id
        for chain in model
    }

    for chain_id in chain_ids:

        if chain_id not in available_chains:
            raise ValueError(
                f"Chain '{chain_id}'가 PDB에 없습니다. "
                f"사용 가능한 chain: {sorted(available_chains)}"
            )

        chain = model[chain_id]

        residues = []

        for residue in chain:

            # 표준/수정 amino acid인지 확인
            # standard=False로 두면 MSE와 같은 수정 residue도
            # amino acid로 인식할 수 있다.
            if not is_aa(residue, standard=False):
                continue

            # Cα가 없는 residue는 현재 graph에서 제외
            if "CA" not in residue:
                continue

            ca = residue["CA"].coord.astype(
                np.float32
            )

            residues.append(
                {
                    "chain_id": chain_id,

                    # PDB residue identifier
                    "hetero_flag": residue.id[0],
                    "res_seq": int(residue.id[1]),
                    "ins_code": residue.id[2].strip(),

                    "res_name": residue.resname,

                    # Cα 좌표
                    "ca": ca,
                }
            )

        output[chain_id] = residues

    return output


# ============================================================
# 3. Global / Local node index 생성
# ============================================================

def assign_global_indices(
    residue_dict,
    chain_order=("A", "B"),
):
    """
    각 residue에 global node index와
    chain 내부 local index를 부여한다.

    예:
        Chain A
            local=0 -> global=0
            local=1 -> global=1
            ...

        Chain B
            local=0 -> global=N_A
            local=1 -> global=N_A+1
            ...

    Interface Graph에서 A/B를 하나의 graph로 합칠 때
    global index를 사용한다.
    """

    nodes = []

    global_idx = 0

    for chain_id in chain_order:

        residues = residue_dict[chain_id]

        for local_idx, residue in enumerate(residues):

            node = dict(residue)

            node["global_idx"] = global_idx
            node["local_idx"] = local_idx

            nodes.append(node)

            global_idx += 1

    return nodes


# ============================================================
# 4. Node 표시 함수
# ============================================================

def describe_node(node):
    """
    사람이 읽기 쉬운 residue 이름을 만든다.

    예:
        A:TYR123
        B:GLY45A
    """

    insertion = node["ins_code"]

    if insertion:
        residue_number = (
            f'{node["res_seq"]}{insertion}'
        )
    else:
        residue_number = str(
            node["res_seq"]
        )

    return (
        f'{node["chain_id"]}:'
        f'{node["res_name"]}'
        f'{residue_number}'
    )


# ============================================================
# 5. Pairwise distance 계산
# ============================================================

def pairwise_distance(coords_a, coords_b):
    """
    두 coordinate 집합 사이의 pairwise Euclidean distance를 계산한다.

    coords_a:
        [N, 3]

    coords_b:
        [M, 3]

    반환:
        [N, M]
    """

    diff = (
        coords_a[:, None, :]
        -
        coords_b[None, :, :]
    )

    distance = np.linalg.norm(
        diff,
        axis=-1,
    )

    return distance


# ============================================================
# 6. Sequential intra-chain edge 생성
# ============================================================

def build_sequential_edges(nodes):
    """
    동일 chain에서 PDB residue number가 연속된 residue를 연결한다.

    예:
        A:10 <-> A:11

    directed message passing을 고려하여
    양방향 edge를 생성한다.

    주의:
        단순히 list index가 연속이라고 연결하지 않고
        PDB residue number도 확인한다.

        insertion code가 존재하는 복잡한 경우는 향후
        peptide bond / backbone connectivity를 직접 검사하는
        방식으로 확장할 수 있다.
    """

    edges = []

    chains = defaultdict(list)

    for node in nodes:
        chains[node["chain_id"]].append(
            node
        )

    for chain_id, chain_nodes in chains.items():

        for i in range(
            len(chain_nodes) - 1
        ):

            node_i = chain_nodes[i]
            node_j = chain_nodes[i + 1]

            # 현재 prototype에서는 residue 번호 차이가
            # 정확히 1인 경우만 sequential edge로 처리
            residue_difference = (
                node_j["res_seq"]
                -
                node_i["res_seq"]
            )

            if residue_difference != 1:
                continue

            # i -> j
            edges.append(
                {
                    "src": node_i["global_idx"],
                    "dst": node_j["global_idx"],
                    "type": "seq",
                    "chain": chain_id,
                    "distance": float(
                        np.linalg.norm(
                            node_i["ca"]
                            -
                            node_j["ca"]
                        )
                    ),
                }
            )

            # j -> i
            edges.append(
                {
                    "src": node_j["global_idx"],
                    "dst": node_i["global_idx"],
                    "type": "seq",
                    "chain": chain_id,
                    "distance": float(
                        np.linalg.norm(
                            node_i["ca"]
                            -
                            node_j["ca"]
                        )
                    ),
                }
            )

    return edges


# ============================================================
# 7. Intra-chain spatial kNN edge 생성
# ============================================================

def build_intra_knn_edges(
    nodes,
    k=8,
):
    """
    각 chain 내부에서 독립적으로 Cα 기반 kNN graph를 생성한다.

    중요한 점:
        A residue는 A residue하고만 연결된다.
        B residue는 B residue하고만 연결된다.

        따라서 이 함수에서는 cross-chain edge가
        절대로 생성되지 않는다.

    반환:
        directed edge list
    """

    edges = []

    chain_ids = sorted(
        set(
            node["chain_id"]
            for node in nodes
        )
    )

    for chain_id in chain_ids:

        chain_nodes = [
            node
            for node in nodes
            if node["chain_id"] == chain_id
        ]

        num_nodes = len(chain_nodes)

        if num_nodes <= 1:
            continue

        coords = np.stack(
            [
                node["ca"]
                for node in chain_nodes
            ]
        )

        distance_matrix = pairwise_distance(
            coords,
            coords,
        )

        # residue 수가 k보다 작은 경우 방어
        effective_k = min(
            k,
            num_nodes - 1,
        )

        for i, node_i in enumerate(
            chain_nodes
        ):

            # 거리 오름차순 정렬
            order = np.argsort(
                distance_matrix[i]
            )

            # 자기 자신 제외
            neighbors = [
                j
                for j in order
                if j != i
            ][:effective_k]

            for j in neighbors:

                node_j = chain_nodes[j]

                edges.append(
                    {
                        "src": node_i["global_idx"],
                        "dst": node_j["global_idx"],
                        "type": "intra_spatial",
                        "chain": chain_id,
                        "distance": float(
                            distance_matrix[i, j]
                        ),
                    }
                )

    return edges


# ============================================================
# 8. Cross-chain radius edge 생성
# ============================================================

def build_cross_radius_edges(
    nodes,
    chain_a="A",
    chain_b="B",
    cutoff=12.0,
):
    """
    Chain A와 Chain B 사이에서만
    Cα distance cutoff를 이용해 cross edge를 생성한다.

    조건:
        d(Cα_i, Cα_j) <= cutoff

        i ∈ A
        j ∈ B

    directed message passing을 위해
        A -> B
        B -> A
    두 방향을 모두 생성한다.

    주의:
        이 cutoff는 PPIRef extraction radius와 별개의
        PAIR-3D graph construction hyperparameter이다.
    """

    nodes_a = [
        node
        for node in nodes
        if node["chain_id"] == chain_a
    ]

    nodes_b = [
        node
        for node in nodes
        if node["chain_id"] == chain_b
    ]

    if not nodes_a or not nodes_b:
        return []

    coords_a = np.stack(
        [
            node["ca"]
            for node in nodes_a
        ]
    )

    coords_b = np.stack(
        [
            node["ca"]
            for node in nodes_b
        ]
    )

    distance_matrix = pairwise_distance(
        coords_a,
        coords_b,
    )

    # cutoff 이하인 A-B residue pair 검색
    rows, cols = np.where(
        distance_matrix <= cutoff
    )

    edges = []

    for i, j in zip(rows, cols):

        node_a = nodes_a[i]
        node_b = nodes_b[j]

        distance = float(
            distance_matrix[i, j]
        )

        # A -> B
        edges.append(
            {
                "src": node_a["global_idx"],
                "dst": node_b["global_idx"],
                "type": "cross",
                "distance": distance,
            }
        )

        # B -> A
        edges.append(
            {
                "src": node_b["global_idx"],
                "dst": node_a["global_idx"],
                "type": "cross",
                "distance": distance,
            }
        )

    return edges


# ============================================================
# 9. Cross-chain kNN edge 생성
# ============================================================

def build_cross_knn_edges(
    nodes,
    chain_a="A",
    chain_b="B",
    k=4,
):
    """
    Cross-chain kNN graph를 생성한다.

    A residue마다 가장 가까운 B residue k개를 찾고,
    B residue마다 가장 가까운 A residue k개도 찾는다.

    두 결과의 union을 사용한다.

    목적:
        radius graph와 cross-kNN graph가
        어떤 topology 차이를 만드는지 비교하기 위함이다.

    주의:
        cross-kNN은 interface에서 매우 멀리 떨어진 residue도
        반드시 partner residue와 연결할 수 있다.
    """

    nodes_a = [
        node
        for node in nodes
        if node["chain_id"] == chain_a
    ]

    nodes_b = [
        node
        for node in nodes
        if node["chain_id"] == chain_b
    ]

    if not nodes_a or not nodes_b:
        return []

    coords_a = np.stack(
        [
            node["ca"]
            for node in nodes_a
        ]
    )

    coords_b = np.stack(
        [
            node["ca"]
            for node in nodes_b
        ]
    )

    distance_matrix = pairwise_distance(
        coords_a,
        coords_b,
    )

    # 중복 edge 방지
    # key:
    #   (global_src, global_dst)
    edge_dict = {}

    effective_k_a = min(
        k,
        len(nodes_b),
    )

    effective_k_b = min(
        k,
        len(nodes_a),
    )

    # --------------------------------------------------------
    # A residue 기준 nearest B
    # --------------------------------------------------------

    for i, node_a in enumerate(nodes_a):

        nearest_b = np.argsort(
            distance_matrix[i]
        )[:effective_k_a]

        for j in nearest_b:

            node_b = nodes_b[j]

            distance = float(
                distance_matrix[i, j]
            )

            a_idx = node_a["global_idx"]
            b_idx = node_b["global_idx"]

            edge_dict[(a_idx, b_idx)] = {
                "src": a_idx,
                "dst": b_idx,
                "type": "cross",
                "distance": distance,
            }

            edge_dict[(b_idx, a_idx)] = {
                "src": b_idx,
                "dst": a_idx,
                "type": "cross",
                "distance": distance,
            }

    # --------------------------------------------------------
    # B residue 기준 nearest A
    # --------------------------------------------------------

    for j, node_b in enumerate(nodes_b):

        nearest_a = np.argsort(
            distance_matrix[:, j]
        )[:effective_k_b]

        for i in nearest_a:

            node_a = nodes_a[i]

            distance = float(
                distance_matrix[i, j]
            )

            a_idx = node_a["global_idx"]
            b_idx = node_b["global_idx"]

            edge_dict[(a_idx, b_idx)] = {
                "src": a_idx,
                "dst": b_idx,
                "type": "cross",
                "distance": distance,
            }

            edge_dict[(b_idx, a_idx)] = {
                "src": b_idx,
                "dst": a_idx,
                "type": "cross",
                "distance": distance,
            }

    return list(
        edge_dict.values()
    )


# ============================================================
# 10. Edge statistics
# ============================================================

def edge_statistics(
    nodes,
    edges,
    chain_a="A",
    chain_b="B",
):
    """
    edge에 실제로 참여하는 residue 수를 계산한다.

    특히 cross edge에서:
        A residue 중 몇 개가 partner와 연결되는지
        B residue 중 몇 개가 partner와 연결되는지

    확인하기 위한 함수이다.
    """

    involved_nodes = set()

    for edge in edges:
        involved_nodes.add(
            edge["src"]
        )
        involved_nodes.add(
            edge["dst"]
        )

    chain_a_nodes = {
        node["global_idx"]
        for node in nodes
        if node["chain_id"] == chain_a
    }

    chain_b_nodes = {
        node["global_idx"]
        for node in nodes
        if node["chain_id"] == chain_b
    }

    involved_a = (
        involved_nodes
        &
        chain_a_nodes
    )

    involved_b = (
        involved_nodes
        &
        chain_b_nodes
    )

    return {
        "num_directed_edges": len(edges),

        # 현재 cross edge는 양방향으로 만들기 때문에
        # unique undirected pair는 일반적으로 directed / 2
        "num_pairs": len(edges) // 2,

        "A_involved": len(involved_a),
        "A_total": len(chain_a_nodes),

        "B_involved": len(involved_b),
        "B_total": len(chain_b_nodes),

        "A_fraction": (
            len(involved_a)
            /
            len(chain_a_nodes)
            if chain_a_nodes
            else 0.0
        ),

        "B_fraction": (
            len(involved_b)
            /
            len(chain_b_nodes)
            if chain_b_nodes
            else 0.0
        ),
    }


# ============================================================
# 11. Edge type sanity check
# ============================================================

def validate_edges(
    nodes,
    seq_edges,
    intra_edges,
    cross_edges,
):
    """
    edge construction이 의도대로 되었는지 검사한다.

    검사 조건:
        1. sequential edge는 반드시 같은 chain
        2. intra spatial edge는 반드시 같은 chain
        3. cross edge는 반드시 서로 다른 chain
        4. self-loop가 없어야 함
    """

    # --------------------------------------------------------
    # Sequential edge 검사
    # --------------------------------------------------------

    for edge in seq_edges:

        src = nodes[edge["src"]]
        dst = nodes[edge["dst"]]

        assert (
            src["chain_id"]
            ==
            dst["chain_id"]
        ), (
            "Sequential edge에서 "
            "cross-chain 연결 발견"
        )

        assert (
            edge["src"]
            !=
            edge["dst"]
        ), (
            "Sequential edge에서 "
            "self-loop 발견"
        )

    # --------------------------------------------------------
    # Intra spatial edge 검사
    # --------------------------------------------------------

    for edge in intra_edges:

        src = nodes[edge["src"]]
        dst = nodes[edge["dst"]]

        assert (
            src["chain_id"]
            ==
            dst["chain_id"]
        ), (
            "Intra spatial edge에서 "
            "cross-chain 연결 발견"
        )

        assert (
            edge["src"]
            !=
            edge["dst"]
        ), (
            "Intra spatial edge에서 "
            "self-loop 발견"
        )

    # --------------------------------------------------------
    # Cross edge 검사
    # --------------------------------------------------------

    for edge in cross_edges:

        src = nodes[edge["src"]]
        dst = nodes[edge["dst"]]

        assert (
            src["chain_id"]
            !=
            dst["chain_id"]
        ), (
            "Cross edge에서 "
            "same-chain 연결 발견"
        )

        assert (
            edge["src"]
            !=
            edge["dst"]
        ), (
            "Cross edge에서 "
            "self-loop 발견"
        )


# ============================================================
# 12. Node 정보 출력
# ============================================================

def print_node_summary(
    residue_dict,
    nodes,
):
    """
    parsing된 residue/node 정보를 출력한다.
    """

    print("\n" + "=" * 72)
    print("1. Residue / Node Summary")
    print("=" * 72)

    for chain_id, residues in residue_dict.items():

        print(
            f"Chain {chain_id}: "
            f"{len(residues)} residues"
        )

    print(
        f"Total nodes: {len(nodes)}"
    )

    print("\n처음 10개 node:")

    for node in nodes[:10]:

        x, y, z = node["ca"]

        print(
            f'  global={node["global_idx"]:4d} | '
            f'local={node["local_idx"]:4d} | '
            f'{describe_node(node):12s} | '
            f'CA=({x:8.3f}, {y:8.3f}, {z:8.3f})'
        )


# ============================================================
# 13. Intra-edge 정보 출력
# ============================================================

def print_intra_summary(
    nodes,
    seq_edges,
    intra_edges,
):
    """
    intra-chain edge 통계를 출력한다.
    """

    print("\n" + "=" * 72)
    print("2. Intra-chain Edge Summary")
    print("=" * 72)

    print(
        f"Sequential directed edges : "
        f"{len(seq_edges)}"
    )

    print(
        f"Spatial kNN directed edges: "
        f"{len(intra_edges)} "
        f"(k={INTRA_K})"
    )

    # chain별 spatial edge 수
    for chain_id in [CHAIN_A, CHAIN_B]:

        count = sum(
            1
            for edge in intra_edges
            if edge["chain"] == chain_id
        )

        print(
            f"  Chain {chain_id} spatial edges: "
            f"{count}"
        )

    print("\nSpatial intra-edge 예시:")

    for edge in intra_edges[
        :NUM_EXAMPLE_EDGES
    ]:

        src = nodes[edge["src"]]
        dst = nodes[edge["dst"]]

        print(
            f"  {describe_node(src):12s}"
            f" -> "
            f"{describe_node(dst):12s}"
            f" | d={edge['distance']:6.2f} Å"
        )


# ============================================================
# 14. Cross-radius 비교 출력
# ============================================================

def print_cross_radius_comparison(
    nodes,
):
    """
    여러 Cα cutoff에 대해 cross graph가 어떻게 달라지는지
    비교하여 출력한다.
    """

    print("\n" + "=" * 92)
    print("3. Cross-chain Radius Graph Comparison")
    print("=" * 92)

    header = (
        f"{'Cutoff':>8s} | "
        f"{'Pairs':>8s} | "
        f"{'A involved':>15s} | "
        f"{'B involved':>15s} | "
        f"{'A %':>8s} | "
        f"{'B %':>8s}"
    )

    print(header)
    print("-" * len(header))

    all_results = {}

    for cutoff in CROSS_CUTOFFS:

        edges = build_cross_radius_edges(
            nodes,
            chain_a=CHAIN_A,
            chain_b=CHAIN_B,
            cutoff=cutoff,
        )

        stats = edge_statistics(
            nodes,
            edges,
            chain_a=CHAIN_A,
            chain_b=CHAIN_B,
        )

        all_results[cutoff] = (
            edges,
            stats,
        )

        print(
            f"{cutoff:7.1f}Å | "
            f"{stats['num_pairs']:8d} | "
            f"{stats['A_involved']:5d}"
            f"/{stats['A_total']:<9d} | "
            f"{stats['B_involved']:5d}"
            f"/{stats['B_total']:<9d} | "
            f"{stats['A_fraction'] * 100:7.2f}% | "
            f"{stats['B_fraction'] * 100:7.2f}%"
        )

    return all_results


# ============================================================
# 15. Cross-kNN 비교 출력
# ============================================================

def print_cross_knn_summary(
    nodes,
):
    """
    cross kNN graph 통계를 출력한다.
    """

    print("\n" + "=" * 92)
    print("4. Cross-chain kNN Graph")
    print("=" * 92)

    edges = build_cross_knn_edges(
        nodes,
        chain_a=CHAIN_A,
        chain_b=CHAIN_B,
        k=CROSS_K,
    )

    stats = edge_statistics(
        nodes,
        edges,
        chain_a=CHAIN_A,
        chain_b=CHAIN_B,
    )

    print(
        f"k = {CROSS_K}"
    )

    print(
        f"Unique cross pairs : "
        f"{stats['num_pairs']}"
    )

    print(
        f"Chain A involved   : "
        f"{stats['A_involved']}/"
        f"{stats['A_total']} "
        f"({stats['A_fraction'] * 100:.2f}%)"
    )

    print(
        f"Chain B involved   : "
        f"{stats['B_involved']}/"
        f"{stats['B_total']} "
        f"({stats['B_fraction'] * 100:.2f}%)"
    )

    return edges, stats


# ============================================================
# 16. Cross edge 예시 출력
# ============================================================

def print_cross_edge_examples(
    nodes,
    edges,
    title,
    num_examples=20,
):
    """
    실제 어떤 residue pair가 cross edge로 연결되는지 출력한다.

    양방향 edge 중 A -> B 방향만 출력하여
    동일 residue pair의 중복 출력을 방지한다.
    """

    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)

    examples = []

    for edge in edges:

        src = nodes[edge["src"]]
        dst = nodes[edge["dst"]]

        if (
            src["chain_id"] == CHAIN_A
            and
            dst["chain_id"] == CHAIN_B
        ):
            examples.append(
                (
                    edge["distance"],
                    src,
                    dst,
                )
            )

    # 가까운 residue pair부터 출력
    examples.sort(
        key=lambda x: x[0]
    )

    for distance, src, dst in examples[
        :num_examples
    ]:

        print(
            f"  {describe_node(src):12s}"
            f" <-> "
            f"{describe_node(dst):12s}"
            f" | d={distance:6.2f} Å"
        )


# ============================================================
# 17. Main
# ============================================================

def main():

    print("=" * 92)
    print("PAIR-3D Graph Construction Inspection")
    print("=" * 92)

    print(
        f"\nPDB file: "
        f"{PDB_PATH.resolve()}"
    )

    # --------------------------------------------------------
    # Step 1.
    # PDB에서 Chain A/B residue parsing
    # --------------------------------------------------------

    residue_dict = load_residues(
        PDB_PATH,
        chain_ids=(
            CHAIN_A,
            CHAIN_B,
        ),
    )

    # --------------------------------------------------------
    # Step 2.
    # residue에 global/local node index 부여
    # --------------------------------------------------------

    nodes = assign_global_indices(
        residue_dict,
        chain_order=(
            CHAIN_A,
            CHAIN_B,
        ),
    )

    print_node_summary(
        residue_dict,
        nodes,
    )

    # --------------------------------------------------------
    # Step 3.
    # Sequential intra-chain edge
    # --------------------------------------------------------

    seq_edges = build_sequential_edges(
        nodes
    )

    # --------------------------------------------------------
    # Step 4.
    # Spatial intra-chain kNN edge
    # --------------------------------------------------------

    intra_edges = build_intra_knn_edges(
        nodes,
        k=INTRA_K,
    )

    print_intra_summary(
        nodes,
        seq_edges,
        intra_edges,
    )

    # --------------------------------------------------------
    # Step 5.
    # Cross radius graph 비교
    # --------------------------------------------------------

    radius_results = (
        print_cross_radius_comparison(
            nodes
        )
    )

    # --------------------------------------------------------
    # Step 6.
    # Cross kNN graph 비교
    # --------------------------------------------------------

    cross_knn_edges, cross_knn_stats = (
        print_cross_knn_summary(
            nodes
        )
    )

    # --------------------------------------------------------
    # Step 7.
    # Sanity check용으로 12 Å radius graph 선택
    # --------------------------------------------------------

    inspection_cutoff = 12.0

    if inspection_cutoff in radius_results:

        inspection_edges = (
            radius_results[
                inspection_cutoff
            ][0]
        )

    else:

        inspection_edges = (
            build_cross_radius_edges(
                nodes,
                chain_a=CHAIN_A,
                chain_b=CHAIN_B,
                cutoff=inspection_cutoff,
            )
        )

    # --------------------------------------------------------
    # Step 8.
    # Edge topology sanity check
    # --------------------------------------------------------

    validate_edges(
        nodes,
        seq_edges,
        intra_edges,
        inspection_edges,
    )

    # --------------------------------------------------------
    # Step 9.
    # 실제 cross residue pair 확인
    # --------------------------------------------------------

    print_cross_edge_examples(
        nodes,
        inspection_edges,
        title=(
            f"5. Example Cross Edges "
            f"(Cα radius <= {inspection_cutoff:.1f} Å)"
        ),
        num_examples=NUM_EXAMPLE_EDGES,
    )

    # --------------------------------------------------------
    # Step 10.
    # 최종 graph 구성 개념 출력
    # --------------------------------------------------------

    print("\n" + "=" * 92)
    print("6. PAIR-3D Graph View")
    print("=" * 92)

    num_a = len(
        residue_dict[CHAIN_A]
    )

    num_b = len(
        residue_dict[CHAIN_B]
    )

    print(
        f"""
Chain View A
------------
Nodes:
    V_A = {num_a}

Edges:
    E_A^intra
      ├─ sequential
      └─ spatial kNN (k={INTRA_K})


Chain View B
------------
Nodes:
    V_B = {num_b}

Edges:
    E_B^intra
      ├─ sequential
      └─ spatial kNN (k={INTRA_K})


Interface View A-B
------------------
Nodes:
    V_A ∪ V_B = {num_a + num_b}

Edges:
    E_A^intra
      ∪
    E_B^intra
      ∪
    E_AB^cross


현재 cross-edge rule 비교:
    - Cα radius graph:
      {", ".join(f"{x:.0f} Å" for x in CROSS_CUTOFFS)}

    - cross kNN:
      k = {CROSS_K}
"""
    )

    print("=" * 92)
    print("모든 edge sanity check를 통과했습니다.")
    print("=" * 92)


# ============================================================
# 실행
# ============================================================

if __name__ == "__main__":
    main()