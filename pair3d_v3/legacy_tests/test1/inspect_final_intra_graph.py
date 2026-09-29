"""
inspect_final_intra_graph.py

PAIR-3D Final Intra-edge Candidate Inspection
----------------------------------------------

목적:
    3hch_A_B.pdb에서 PAIR-3D의 최종 intra-chain graph 후보를 비교한다.

최종적으로 고려하는 형태:

    E_intra = E_seq ∪ E_spatial

비교 대상:
    1. Spatial Radius only
    2. Sequence + Radius
    3. Sequence + kNN

분석 항목:
    - 전체 unique pair 수
    - sequence pair 수
    - spatial pair 수
    - sequence/spatial 중복 pair 수
    - 평균 degree
    - 최소 / 최대 degree
    - connected component 수
    - isolated node 수
    - spatial edge의 평균 / 최대 거리

주의:
    PPIRef extracted structure에서는 residue 번호가
    불연속적일 수 있으므로 sequence edge가 모든 residue를
    연결한다고 가정하지 않는다.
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

RADIUS_VALUES = [
    6.0,
    8.0,
    10.0,
]

KNN_VALUES = [
    4,
    8,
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
                    "res_name": residue.resname,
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
# 3. 거리 행렬
# ============================================================

def pairwise_distance(residues):

    coords = np.stack(
        [
            residue["ca"]
            for residue in residues
        ]
    )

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
# 4. Sequence edge
# ============================================================

def build_sequence_pairs(residues):
    """
    PDB residue number가 연속되는 residue를
    sequence neighbor로 정의한다.

    반환:
        undirected pair set

        예:
            {(0, 1), (1, 2), ...}
    """

    pairs = set()

    for i in range(
        len(residues) - 1
    ):

        residue_i = residues[i]
        residue_j = residues[i + 1]

        difference = (
            residue_j["res_seq"]
            -
            residue_i["res_seq"]
        )

        if difference != 1:
            continue

        pair = (
            min(i, i + 1),
            max(i, i + 1),
        )

        pairs.add(pair)

    return pairs


# ============================================================
# 5. Radius spatial edge
# ============================================================

def build_radius_pairs(
    residues,
    radius,
):

    distances = pairwise_distance(
        residues
    )

    pairs = set()

    pair_distance = {}

    n = len(residues)

    for i in range(n):

        for j in range(
            i + 1,
            n,
        ):

            distance = float(
                distances[i, j]
            )

            if distance <= radius:

                pair = (i, j)

                pairs.add(pair)

                pair_distance[pair] = (
                    distance
                )

    return pairs, pair_distance


# ============================================================
# 6. kNN spatial edge
# ============================================================

def build_knn_pairs(
    residues,
    k,
):

    distances = pairwise_distance(
        residues
    )

    pairs = set()

    pair_distance = {}

    n = len(residues)

    effective_k = min(
        k,
        n - 1,
    )

    for i in range(n):

        order = np.argsort(
            distances[i]
        )

        neighbors = [
            j
            for j in order
            if j != i
        ][:effective_k]

        for j in neighbors:

            pair = tuple(
                sorted(
                    (i, j)
                )
            )

            pairs.add(pair)

            pair_distance[pair] = float(
                distances[i, j]
            )

    return pairs, pair_distance


# ============================================================
# 7. Adjacency
# ============================================================

def build_adjacency(
    num_nodes,
    pairs,
):

    adjacency = [
        set()
        for _ in range(num_nodes)
    ]

    for i, j in pairs:

        adjacency[i].add(j)
        adjacency[j].add(i)

    return adjacency


# ============================================================
# 8. Connected Components
# ============================================================

def connected_components(
    num_nodes,
    pairs,
):

    adjacency = build_adjacency(
        num_nodes,
        pairs,
    )

    visited = set()

    components = []

    for start in range(num_nodes):

        if start in visited:
            continue

        stack = [start]

        visited.add(start)

        component = []

        while stack:

            node = stack.pop()

            component.append(node)

            for neighbor in adjacency[node]:

                if neighbor not in visited:

                    visited.add(
                        neighbor
                    )

                    stack.append(
                        neighbor
                    )

        components.append(
            component
        )

    return components


# ============================================================
# 9. Graph statistics
# ============================================================

def calculate_statistics(
    residues,
    sequence_pairs,
    spatial_pairs,
    pair_distance,
):

    num_nodes = len(residues)

    # 최종 intra graph
    final_pairs = (
        sequence_pairs
        |
        spatial_pairs
    )

    overlap = (
        sequence_pairs
        &
        spatial_pairs
    )

    adjacency = build_adjacency(
        num_nodes,
        final_pairs,
    )

    degrees = np.array(
        [
            len(neighbors)
            for neighbors in adjacency
        ],
        dtype=float,
    )

    components = connected_components(
        num_nodes,
        final_pairs,
    )

    isolated = int(
        np.sum(
            degrees == 0
        )
    )

    # spatial edge 거리만 계산
    spatial_distances = np.array(
        [
            pair_distance[pair]
            for pair in spatial_pairs
        ],
        dtype=float,
    )

    if len(spatial_distances) > 0:

        mean_distance = float(
            spatial_distances.mean()
        )

        max_distance = float(
            spatial_distances.max()
        )

    else:

        mean_distance = 0.0
        max_distance = 0.0

    return {
        "nodes": num_nodes,

        "sequence_pairs": len(
            sequence_pairs
        ),

        "spatial_pairs": len(
            spatial_pairs
        ),

        "overlap_pairs": len(
            overlap
        ),

        "final_pairs": len(
            final_pairs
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

        "components": len(
            components
        ),

        "component_sizes": sorted(
            [
                len(component)
                for component in components
            ],
            reverse=True,
        ),

        "isolated": isolated,

        "mean_spatial_distance": (
            mean_distance
        ),

        "max_spatial_distance": (
            max_distance
        ),
    }


# ============================================================
# 10. 출력 함수
# ============================================================

def print_stats(
    chain_id,
    method,
    parameter,
    stats,
):

    print(
        f"{chain_id:^5} | "
        f"{method:^12} | "
        f"{parameter:^7} | "
        f"{stats['sequence_pairs']:>4} | "
        f"{stats['spatial_pairs']:>5} | "
        f"{stats['overlap_pairs']:>4} | "
        f"{stats['final_pairs']:>5} | "
        f"{stats['mean_degree']:>6.2f} | "
        f"{stats['min_degree']:>3} | "
        f"{stats['max_degree']:>3} | "
        f"{stats['components']:>4} | "
        f"{stats['mean_spatial_distance']:>7.2f} | "
        f"{stats['max_spatial_distance']:>7.2f}"
    )


# ============================================================
# 11. 상세 residue 출력
# ============================================================

def describe_residue(residue):

    insertion = (
        residue["ins_code"]
    )

    residue_number = (
        f'{residue["res_seq"]}{insertion}'
        if insertion
        else str(residue["res_seq"])
    )

    return (
        f'{residue["chain_id"]}:'
        f'{residue["res_name"]}'
        f'{residue_number}'
    )


# ============================================================
# 12. Sequence gap 출력
# ============================================================

def print_sequence_gaps(
    residues,
):

    print("  PPIRef extraction으로 끊긴 residue 구간:")

    gap_found = False

    for i in range(
        len(residues) - 1
    ):

        current = residues[i]
        next_residue = residues[i + 1]

        difference = (
            next_residue["res_seq"]
            -
            current["res_seq"]
        )

        if difference > 1:

            gap_found = True

            print(
                f"    "
                f"{describe_residue(current)}"
                f" -> "
                f"{describe_residue(next_residue)}"
                f" | residue number gap = "
                f"{difference}"
            )

    if not gap_found:

        print(
            "    없음"
        )


# ============================================================
# 13. Main
# ============================================================

def main():

    print("=" * 120)
    print(
        "PAIR-3D Final Intra-edge "
        "Candidate Inspection"
    )
    print("=" * 120)

    print(
        f"\nPDB file: {pdb_path}"
    )

    residue_dict = load_residues(
        pdb_path,
        chain_ids=CHAIN_IDS,
    )

    # --------------------------------------------------------
    # PPIRef residue 구성 확인
    # --------------------------------------------------------

    print("\n" + "=" * 120)
    print("1. Residue / Sequence Gap Inspection")
    print("=" * 120)

    for chain_id in CHAIN_IDS:

        residues = (
            residue_dict[chain_id]
        )

        print(
            f"\nChain {chain_id}: "
            f"{len(residues)} residues"
        )

        print_sequence_gaps(
            residues
        )

    # --------------------------------------------------------
    # 최종 graph 비교
    # --------------------------------------------------------

    print("\n" + "=" * 120)
    print("2. Final Intra-edge Candidate Comparison")
    print("=" * 120)

    header = (
        f"{'Chain':^5} | "
        f"{'Method':^12} | "
        f"{'Param':^7} | "
        f"{'Seq':>4} | "
        f"{'Spa':>5} | "
        f"{'Ovl':>4} | "
        f"{'Final':>5} | "
        f"{'Deg':>6} | "
        f"{'Min':>3} | "
        f"{'Max':>3} | "
        f"{'Comp':>4} | "
        f"{'Mean Å':>7} | "
        f"{'Max Å':>7}"
    )

    print(header)
    print("-" * len(header))

    for chain_id in CHAIN_IDS:

        residues = (
            residue_dict[chain_id]
        )

        sequence_pairs = (
            build_sequence_pairs(
                residues
            )
        )

        # ----------------------------------------------------
        # Sequence + Radius
        # ----------------------------------------------------

        for radius in RADIUS_VALUES:

            spatial_pairs, pair_distance = (
                build_radius_pairs(
                    residues,
                    radius=radius,
                )
            )

            stats = calculate_statistics(
                residues,
                sequence_pairs,
                spatial_pairs,
                pair_distance,
            )

            print_stats(
                chain_id,
                "Seq+Radius",
                f"{radius:.0f}A",
                stats,
            )

        # ----------------------------------------------------
        # Sequence + kNN
        # ----------------------------------------------------

        for k in KNN_VALUES:

            spatial_pairs, pair_distance = (
                build_knn_pairs(
                    residues,
                    k=k,
                )
            )

            stats = calculate_statistics(
                residues,
                sequence_pairs,
                spatial_pairs,
                pair_distance,
            )

            print_stats(
                chain_id,
                "Seq+kNN",
                f"k={k}",
                stats,
            )

        print("-" * len(header))

    # --------------------------------------------------------
    # Component detail
    # --------------------------------------------------------

    print("\n" + "=" * 120)
    print("3. Component Detail")
    print("=" * 120)

    for chain_id in CHAIN_IDS:

        residues = (
            residue_dict[chain_id]
        )

        sequence_pairs = (
            build_sequence_pairs(
                residues
            )
        )

        print(
            f"\nChain {chain_id}"
        )

        for radius in RADIUS_VALUES:

            spatial_pairs, pair_distance = (
                build_radius_pairs(
                    residues,
                    radius,
                )
            )

            stats = calculate_statistics(
                residues,
                sequence_pairs,
                spatial_pairs,
                pair_distance,
            )

            print(
                f"  Seq + Radius {radius:4.1f} Å"
                f" | components="
                f"{stats['components']}"
                f" | sizes="
                f"{stats['component_sizes']}"
                f" | final pairs="
                f"{stats['final_pairs']}"
            )

    print("\n" + "=" * 120)
    print(
        "Final intra-edge candidate inspection 완료"
    )
    print("=" * 120)


if __name__ == "__main__":
    main()