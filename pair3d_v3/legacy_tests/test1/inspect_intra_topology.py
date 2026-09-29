"""
inspect_intra_topology.py

PAIR-3D Intra-chain Graph Topology Inspection
----------------------------------------------

목적:
    3hch_A_B.pdb를 이용하여 residue-level intra-chain graph에서
    kNN 방식과 radius 방식을 비교한다.

비교 대상:
    1. kNN
       k = 4, 8, 12

    2. Radius
       r = 6, 8, 10, 12 Å

분석 항목:
    - directed edge 수
    - unique residue pair 수
    - 평균 degree
    - 최소 / 최대 degree
    - 평균 edge distance
    - 최대 edge distance
    - connected component 수

주의:
    현재 코드는 encoder 구현을 위한 코드가 아니라
    PAIR-3D graph topology를 결정하기 위한 inspection 코드이다.
"""

from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa


# ============================================================
# 1. PDB 경로
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

pdb_path = (
    PROJECT_ROOT
    / "PPIRef"
    / "ppiref"
    / "data"
    / "ppiref"
    / "ppi_6A"
    / "hc"
    / "3hch_A_B.pdb"
)


CHAIN_IDS = ("A", "B")

KNN_VALUES = [4, 8, 12]

RADIUS_VALUES = [
    6.0,
    8.0,
    10.0,
    12.0,
]


# ============================================================
# 2. Residue parsing
# ============================================================

def load_residues(pdb_path, chain_ids=("A", "B")):

    if not pdb_path.exists():
        raise FileNotFoundError(
            f"PDB 파일을 찾을 수 없습니다: {pdb_path}"
        )

    parser = PDBParser(QUIET=True)

    structure = parser.get_structure(
        "ppi",
        str(pdb_path),
    )

    model = structure[0]

    output = {}

    for chain_id in chain_ids:

        if chain_id not in model:
            raise ValueError(
                f"Chain {chain_id}가 존재하지 않습니다."
            )

        residues = []

        for residue in model[chain_id]:

            if not is_aa(
                residue,
                standard=False,
            ):
                continue

            if "CA" not in residue:
                continue

            residues.append(
                {
                    "chain_id": chain_id,
                    "res_seq": int(
                        residue.id[1]
                    ),
                    "ins_code": (
                        residue.id[2].strip()
                    ),
                    "res_name": (
                        residue.resname
                    ),
                    "ca": (
                        residue["CA"]
                        .coord
                        .astype(np.float32)
                    ),
                }
            )

        output[chain_id] = residues

    return output


# ============================================================
# 3. Pairwise distance
# ============================================================

def pairwise_distance(coords):

    diff = (
        coords[:, None, :]
        -
        coords[None, :, :]
    )

    return np.linalg.norm(
        diff,
        axis=-1,
    )


# ============================================================
# 4. kNN graph
# ============================================================

def build_knn_graph(
    residues,
    k,
):

    n = len(residues)

    if n <= 1:
        return []

    coords = np.stack(
        [
            residue["ca"]
            for residue in residues
        ]
    )

    distance_matrix = (
        pairwise_distance(coords)
    )

    effective_k = min(
        k,
        n - 1,
    )

    edges = []

    for i in range(n):

        order = np.argsort(
            distance_matrix[i]
        )

        neighbors = [
            j
            for j in order
            if j != i
        ][:effective_k]

        for j in neighbors:

            edges.append(
                (
                    i,
                    j,
                    float(
                        distance_matrix[i, j]
                    ),
                )
            )

    return edges


# ============================================================
# 5. Radius graph
# ============================================================

def build_radius_graph(
    residues,
    radius,
):

    n = len(residues)

    if n <= 1:
        return []

    coords = np.stack(
        [
            residue["ca"]
            for residue in residues
        ]
    )

    distance_matrix = (
        pairwise_distance(coords)
    )

    edges = []

    for i in range(n):

        for j in range(n):

            if i == j:
                continue

            distance = (
                distance_matrix[i, j]
            )

            if distance <= radius:

                edges.append(
                    (
                        i,
                        j,
                        float(distance),
                    )
                )

    return edges


# ============================================================
# 6. Undirected adjacency 생성
# ============================================================

def build_undirected_adjacency(
    num_nodes,
    edges,
):

    adjacency = [
        set()
        for _ in range(num_nodes)
    ]

    for src, dst, _ in edges:

        adjacency[src].add(dst)
        adjacency[dst].add(src)

    return adjacency


# ============================================================
# 7. Connected component 계산
# ============================================================

def count_connected_components(
    num_nodes,
    edges,
):

    adjacency = (
        build_undirected_adjacency(
            num_nodes,
            edges,
        )
    )

    visited = set()

    components = []

    for start in range(num_nodes):

        if start in visited:
            continue

        stack = [start]

        component = []

        visited.add(start)

        while stack:

            node = stack.pop()

            component.append(node)

            for neighbor in adjacency[node]:

                if neighbor not in visited:

                    visited.add(neighbor)

                    stack.append(
                        neighbor
                    )

        components.append(
            component
        )

    return components


# ============================================================
# 8. Unique undirected pair 계산
# ============================================================

def get_unique_pairs(edges):

    pairs = set()

    for src, dst, distance in edges:

        pair = tuple(
            sorted(
                (src, dst)
            )
        )

        pairs.add(pair)

    return pairs


# ============================================================
# 9. Graph statistics
# ============================================================

def calculate_statistics(
    residues,
    edges,
):

    num_nodes = len(residues)

    unique_pairs = (
        get_unique_pairs(edges)
    )

    adjacency = (
        build_undirected_adjacency(
            num_nodes,
            edges,
        )
    )

    degrees = np.array(
        [
            len(neighbors)
            for neighbors in adjacency
        ],
        dtype=float,
    )

    # unique pair 기준 distance
    pair_distances = {}

    for src, dst, distance in edges:

        pair = tuple(
            sorted(
                (src, dst)
            )
        )

        pair_distances[pair] = (
            distance
        )

    distances = np.array(
        list(
            pair_distances.values()
        ),
        dtype=float,
    )

    components = (
        count_connected_components(
            num_nodes,
            edges,
        )
    )

    isolated_nodes = sum(
        degree == 0
        for degree in degrees
    )

    if len(distances) > 0:

        mean_distance = float(
            distances.mean()
        )

        max_distance = float(
            distances.max()
        )

    else:

        mean_distance = 0.0
        max_distance = 0.0

    return {
        "nodes": num_nodes,

        "directed_edges": len(edges),

        "pairs": len(
            unique_pairs
        ),

        "mean_degree": float(
            degrees.mean()
        ),

        "min_degree": int(
            degrees.min()
        ),

        "max_degree": int(
            degrees.max()
        ),

        "mean_distance": (
            mean_distance
        ),

        "max_distance": (
            max_distance
        ),

        "components": len(
            components
        ),

        "isolated": int(
            isolated_nodes
        ),

        "component_sizes": sorted(
            [
                len(component)
                for component
                in components
            ],
            reverse=True,
        ),
    }


# ============================================================
# 10. 결과 출력
# ============================================================

def print_result(
    chain_id,
    method,
    parameter,
    stats,
):

    print(
        f"{chain_id:^7} | "
        f"{method:^8} | "
        f"{parameter:^8} | "
        f"{stats['pairs']:>6} | "
        f"{stats['mean_degree']:>8.2f} | "
        f"{stats['min_degree']:>3} | "
        f"{stats['max_degree']:>3} | "
        f"{stats['mean_distance']:>8.2f} | "
        f"{stats['max_distance']:>8.2f} | "
        f"{stats['components']:>4} | "
        f"{stats['isolated']:>4}"
    )


# ============================================================
# 11. Main
# ============================================================

def main():

    print("=" * 110)
    print(
        "PAIR-3D Intra-chain "
        "Topology Inspection"
    )
    print("=" * 110)

    print(
        f"\nPDB file: {pdb_path}"
    )

    residue_dict = (
        load_residues(
            pdb_path,
            chain_ids=CHAIN_IDS,
        )
    )

    print("\nResidue counts")

    for chain_id in CHAIN_IDS:

        print(
            f"  Chain {chain_id}: "
            f"{len(residue_dict[chain_id])}"
        )

    print("\n" + "=" * 110)
    print("Intra-chain Graph Comparison")
    print("=" * 110)

    print(
        f"{'Chain':^7} | "
        f"{'Method':^8} | "
        f"{'Param':^8} | "
        f"{'Pairs':>6} | "
        f"{'Avg Deg':>8} | "
        f"{'Min':>3} | "
        f"{'Max':>3} | "
        f"{'Mean Å':>8} | "
        f"{'Max Å':>8} | "
        f"{'Comp':>4} | "
        f"{'Iso':>4}"
    )

    print("-" * 110)

    # --------------------------------------------------------
    # Chain별 분석
    # --------------------------------------------------------

    for chain_id in CHAIN_IDS:

        residues = (
            residue_dict[chain_id]
        )

        # ----------------------------------------------------
        # kNN 비교
        # ----------------------------------------------------

        for k in KNN_VALUES:

            edges = (
                build_knn_graph(
                    residues,
                    k=k,
                )
            )

            stats = (
                calculate_statistics(
                    residues,
                    edges,
                )
            )

            print_result(
                chain_id,
                "kNN",
                f"k={k}",
                stats,
            )

        # ----------------------------------------------------
        # Radius 비교
        # ----------------------------------------------------

        for radius in RADIUS_VALUES:

            edges = (
                build_radius_graph(
                    residues,
                    radius=radius,
                )
            )

            stats = (
                calculate_statistics(
                    residues,
                    edges,
                )
            )

            print_result(
                chain_id,
                "Radius",
                f"{radius:.0f}A",
                stats,
            )

        print("-" * 110)

    # --------------------------------------------------------
    # 상세 component 정보
    # --------------------------------------------------------

    print("\n" + "=" * 110)
    print(
        "Connected Component Detail "
        "(Radius Graph)"
    )
    print("=" * 110)

    for chain_id in CHAIN_IDS:

        residues = (
            residue_dict[chain_id]
        )

        print(
            f"\nChain {chain_id}"
        )

        for radius in RADIUS_VALUES:

            edges = (
                build_radius_graph(
                    residues,
                    radius,
                )
            )

            stats = (
                calculate_statistics(
                    residues,
                    edges,
                )
            )

            print(
                f"  radius={radius:4.1f} Å"
                f" | components="
                f"{stats['components']}"
                f" | sizes="
                f"{stats['component_sizes']}"
                f" | isolated="
                f"{stats['isolated']}"
            )

    print("\n" + "=" * 110)
    print(
        "Topology inspection 완료"
    )
    print("=" * 110)


if __name__ == "__main__":
    main()