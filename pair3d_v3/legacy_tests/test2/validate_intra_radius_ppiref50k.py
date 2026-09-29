"""
validate_intra_radius_ppiref50k.py

PAIR-3D test2
PPIRef50K Intra-chain Radius Validation
======================================================================

실험 목적
----------------------------------------------------------------------

PAIR-3D의 intra-chain graph construction에서 사용할
Cα radius를 검증한다.

이전 preliminary test에서는 ppi_6A 아래의 raw PPI pool에서
500개를 sampling하여 6 / 8 / 10 Å를 비교하였다.

이번 실험에서는 실제 PAIR-3D 학습 population으로 사용할

    ppiref_6A_filtered_clustered_04

subset만 대상으로 동일한 검증을 수행한다.


데이터셋
----------------------------------------------------------------------

공식 PPIRef split:

    /root/PAIR-3D/PPIRef/ppiref/data/splits/
    ppiref_6A_filtered_clustered_04.json

JSON 구조:

    {
        "source": "data/ppiref/ppi_6A",
        "folds": {
            "whole": [...]
        }
    }

현재 확인된 whole subset 크기:

    51,755 PPIs


핵심 질문
----------------------------------------------------------------------

    Cα radius = 8 Å가 실제 PPIRef50K에서도
    local structural neighborhood와 적절한 graph connectivity
    사이의 합리적인 trade-off를 제공하는가?


비교 조건
----------------------------------------------------------------------

    Radius 6 Å
    Radius 8 Å
    Radius 10 Å


분석 단위
----------------------------------------------------------------------

PPIRef PPI 하나:

    3hch_A_B

라면

    Chain A intra graph
    Chain B intra graph

를 각각 분석한다.

파일명에 명시된 두 partner chain만 분석한다.


주요 지표
----------------------------------------------------------------------

각 chain / radius에 대해:

    - residue 수
    - unique intra-edge pair 수
    - 평균 / 최소 / 최대 degree
    - isolated residue 수 및 비율
    - connected component 수
    - largest connected component 크기 및 비율
    - graph density
    - 평균 / 최대 edge distance


주의
----------------------------------------------------------------------

connected component = 1을 절대적인 정답으로 사용하지 않는다.

PPIRef는 interface-centered extraction이므로
하나의 extracted chain residue set이 여러 spatial patch를
포함할 수 있다.

따라서 다음을 함께 평가한다.

    connectivity
    + degree
    + graph density
    + isolated residue
    + largest component coverage
"""

from pathlib import Path
import csv
import json
import statistics

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa


# ======================================================================
# 1. 프로젝트 경로
# ======================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent


# ======================================================================
# 2. PPIRef 경로
# ======================================================================

PPIREF_ROOT = (
    PROJECT_ROOT
    / "PPIRef"
)

PPIREF_PDB_DIR = (
    PPIREF_ROOT
    / "ppiref"
    / "data"
    / "ppiref"
    / "ppi_6A"
)

PPIREF_SPLIT_PATH = (
    PPIREF_ROOT
    / "ppiref"
    / "data"
    / "splits"
    / "ppiref_6A_filtered_clustered_04.json"
)


# ======================================================================
# 3. 결과 저장 경로
# ======================================================================

RESULT_DIR = (
    SCRIPT_DIR
    / "results"
    / "ppiref50k"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ======================================================================
# 4. 실험 설정
# ======================================================================

RADIUS_VALUES = [
    6.0,
    8.0,
    10.0,
]

NUM_PPI_SAMPLES = 500

MIN_RESIDUES_PER_CHAIN = 3


# ======================================================================
# 5. PPIRef50K split 읽기
# ======================================================================

def load_ppiref50k_ids(split_path):
    """
    PPIRef 공식 split JSON을 직접 읽는다.

    ppiref.split.read_fold()는 현재 Python 3.12 환경에서
    PPIPath와 pathlib의 호환성 문제가 있으므로 사용하지 않는다.

    반환:
        source
        ppi_ids
    """

    if not split_path.exists():

        raise FileNotFoundError(
            f"PPIRef split 파일을 찾을 수 없습니다:\n"
            f"{split_path}"
        )

    with split_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    if "source" not in data:

        raise KeyError(
            "split JSON에 'source' key가 없습니다."
        )

    if "folds" not in data:

        raise KeyError(
            "split JSON에 'folds' key가 없습니다."
        )

    if "whole" not in data["folds"]:

        raise KeyError(
            "split JSON의 folds에 'whole'이 없습니다."
        )

    source = data["source"]

    ppi_ids = data["folds"]["whole"]

    if not isinstance(ppi_ids, list):

        raise TypeError(
            "folds['whole']이 list가 아닙니다."
        )

    return source, ppi_ids


# ======================================================================
# 6. PPI ID → nested PDB path
# ======================================================================

def ppi_id_to_pdb_path(
    ppi_id,
    pdb_root,
):
    """
    PPIRef PPI ID를 실제 PDB 파일로 변환한다.

    주의:
    split JSON의 chain ID case와 실제 PDB filename의 case가
    일부 entry에서 일치하지 않는다.

    따라서:
        1. exact filename을 먼저 확인하고
        2. 없으면 해당 nested directory에서
           case-insensitive filename matching을 수행한다.
    """

    pdb_id = ppi_id.split("_")[0]

    if len(pdb_id) < 4:
        raise ValueError(
            f"잘못된 PDB ID 형식: {ppi_id}"
        )

    nested_dir = pdb_id[1:3]

    directory = (
        pdb_root
        / nested_dir
    )

    # --------------------------------------------------------------
    # 1. Exact match
    # --------------------------------------------------------------

    exact_path = (
        directory
        / f"{ppi_id}.pdb"
    )

    if exact_path.exists():
        return exact_path

    # --------------------------------------------------------------
    # 2. Case-insensitive fallback
    # --------------------------------------------------------------

    target_name = (
        f"{ppi_id}.pdb".lower()
    )

    if directory.exists():

        matches = [
            path
            for path in directory.glob("*.pdb")
            if path.name.lower() == target_name
        ]

        if len(matches) == 1:
            return matches[0]

        if len(matches) > 1:
            raise RuntimeError(
                f"Case-insensitive PDB match가 여러 개입니다: "
                f"{ppi_id} -> {matches}"
            )

    # --------------------------------------------------------------
    # 발견하지 못하면 원래 예상 path 반환
    # main()에서 exists() 검사
    # --------------------------------------------------------------

    return exact_path


# ======================================================================
# 7. PPI ID에서 partner chain ID 추출
# ======================================================================

def parse_ppi_id(ppi_id):
    """
    예:

        3hch_A_B

    반환:

        pdb_id = 3hch
        chain_a = A
        chain_b = B
    """

    parts = ppi_id.split("_")

    if len(parts) < 3:

        raise ValueError(
            f"예상하지 못한 PPI ID 형식: {ppi_id}"
        )

    pdb_id = parts[0]

    chain_a = parts[-2]
    chain_b = parts[-1]

    return (
        pdb_id,
        chain_a,
        chain_b,
    )


# ======================================================================
# 8. 재현 가능한 균등 sampling
# ======================================================================

def select_evenly_spaced_ids(
    ppi_ids,
    num_samples,
):
    """
    정렬된 PPIRef50K ID 목록 전체에 걸쳐
    균등 간격으로 sample을 선택한다.

    random seed에 의존하지 않으므로
    동일한 split에서는 항상 같은 sample이 선택된다.
    """

    sorted_ids = sorted(
        ppi_ids
    )

    total = len(sorted_ids)

    if num_samples >= total:

        return sorted_ids

    indices = np.linspace(
        0,
        total - 1,
        num=num_samples,
        dtype=int,
    )

    indices = sorted(
        set(
            int(index)
            for index in indices
        )
    )

    return [
        sorted_ids[index]
        for index in indices
    ]


# ======================================================================
# 9. 특정 partner chain의 residue 읽기
# ======================================================================

def load_partner_chain_residues(
    pdb_path,
    target_chain_ids,
):
    """
    파일명/split의 chain ID와 PDB 내부 chain ID 사이에
    case 차이가 있을 수 있으므로 case-insensitive하게 매칭한다.

    실제 PDB의 chain ID 자체는 변경하지 않는다.
    """

    parser = PDBParser(
        QUIET=True
    )

    structure = parser.get_structure(
        pdb_path.stem,
        str(pdb_path),
    )

    model = structure[0]

    # lower-case key -> split에서 요청한 원래 chain ID
    target_lookup = {
        chain_id.lower(): chain_id
        for chain_id in target_chain_ids
    }

    chains = {}

    for chain in model:

        chain_key = chain.id.lower()

        if chain_key not in target_lookup:
            continue

        # 결과 dictionary에서는 split JSON의 chain ID를 사용한다.
        target_chain_id = target_lookup[
            chain_key
        ]

        residues = []

        for residue in chain:

            if not is_aa(
                residue,
                standard=False,
            ):
                continue

            if "CA" not in residue:
                continue

            residues.append(
                {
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

                    # 실제 PDB chain ID도 보존
                    "pdb_chain_id": (
                        chain.id
                    ),
                }
            )

        if residues:
            chains[
                target_chain_id
            ] = residues

    return chains


# ======================================================================
# 10. Cα distance matrix
# ======================================================================

def calculate_distance_matrix(residues):
    """
    하나의 chain에 대한 Cα pairwise distance matrix 계산.

    shape:

        [N, N]
    """

    coords = np.stack(
        [
            residue["ca"]
            for residue in residues
        ]
    )

    differences = (
        coords[:, None, :]
        -
        coords[None, :, :]
    )

    distances = np.linalg.norm(
        differences,
        axis=-1,
    )

    return distances


# ======================================================================
# 11. Radius graph 생성
# ======================================================================

def build_radius_pairs(
    distance_matrix,
    radius,
):
    """
    같은 chain 내부에서

        d(Cα_i, Cα_j) <= radius

    를 만족하는 unique undirected pair를 생성한다.
    """

    num_nodes = (
        distance_matrix.shape[0]
    )

    pairs = []

    for i in range(num_nodes):

        for j in range(
            i + 1,
            num_nodes,
        ):

            distance = float(
                distance_matrix[i, j]
            )

            if distance <= radius:

                pairs.append(
                    (
                        i,
                        j,
                        distance,
                    )
                )

    return pairs


# ======================================================================
# 12. Adjacency
# ======================================================================

def build_adjacency(
    num_nodes,
    pairs,
):
    """
    unique undirected pair로부터 adjacency list 생성.
    """

    adjacency = [
        set()
        for _ in range(num_nodes)
    ]

    for i, j, _ in pairs:

        adjacency[i].add(j)
        adjacency[j].add(i)

    return adjacency


# ======================================================================
# 13. Connected components
# ======================================================================

def find_connected_components(
    adjacency,
):
    """
    DFS를 이용해 connected component를 계산한다.
    """

    visited = set()

    components = []

    for start_node in range(
        len(adjacency)
    ):

        if start_node in visited:
            continue

        stack = [
            start_node
        ]

        visited.add(
            start_node
        )

        component = []

        while stack:

            node = stack.pop()

            component.append(
                node
            )

            for neighbor in adjacency[node]:

                if neighbor in visited:
                    continue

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


# ======================================================================
# 14. Graph statistics
# ======================================================================

def calculate_graph_statistics(
    residues,
    radius,
):
    """
    하나의 chain / radius에 대한 graph statistics 계산.
    """

    num_nodes = len(
        residues
    )

    distance_matrix = (
        calculate_distance_matrix(
            residues
        )
    )

    pairs = build_radius_pairs(
        distance_matrix,
        radius,
    )

    adjacency = build_adjacency(
        num_nodes,
        pairs,
    )

    degrees = np.asarray(
        [
            len(neighbors)
            for neighbors in adjacency
        ],
        dtype=float,
    )

    components = (
        find_connected_components(
            adjacency
        )
    )

    component_sizes = sorted(
        [
            len(component)
            for component in components
        ],
        reverse=True,
    )

    num_pairs = len(
        pairs
    )

    # --------------------------------------------------------------
    # Graph density
    # --------------------------------------------------------------

    possible_pairs = (
        num_nodes
        *
        (num_nodes - 1)
        /
        2
    )

    if possible_pairs > 0:

        edge_density = (
            num_pairs
            /
            possible_pairs
        )

    else:

        edge_density = 0.0

    # --------------------------------------------------------------
    # Isolated residue
    # --------------------------------------------------------------

    isolated_nodes = int(
        np.sum(
            degrees == 0
        )
    )

    isolated_fraction = (
        isolated_nodes
        /
        num_nodes
        if num_nodes > 0
        else 0.0
    )

    # --------------------------------------------------------------
    # Largest connected component
    # --------------------------------------------------------------

    if component_sizes:

        largest_component = (
            component_sizes[0]
        )

    else:

        largest_component = 0

    largest_component_fraction = (
        largest_component
        /
        num_nodes
        if num_nodes > 0
        else 0.0
    )

    # --------------------------------------------------------------
    # Edge distance
    # --------------------------------------------------------------

    edge_distances = [
        distance
        for _, _, distance in pairs
    ]

    if edge_distances:

        mean_edge_distance = float(
            np.mean(
                edge_distances
            )
        )

        max_edge_distance = float(
            np.max(
                edge_distances
            )
        )

    else:

        mean_edge_distance = 0.0
        max_edge_distance = 0.0

    return {
        "num_residues": (
            num_nodes
        ),

        "num_pairs": (
            num_pairs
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

        "isolated_nodes": (
            isolated_nodes
        ),

        "isolated_fraction": (
            isolated_fraction
        ),

        "num_components": len(
            components
        ),

        "largest_component": (
            largest_component
        ),

        "largest_component_fraction": (
            largest_component_fraction
        ),

        "edge_density": (
            edge_density
        ),

        "mean_edge_distance": (
            mean_edge_distance
        ),

        "max_edge_distance": (
            max_edge_distance
        ),
    }


# ======================================================================
# 15. 안전한 통계 함수
# ======================================================================

def safe_mean(values):

    if not values:
        return 0.0

    return float(
        statistics.mean(
            values
        )
    )


def safe_median(values):

    if not values:
        return 0.0

    return float(
        statistics.median(
            values
        )
    )


def safe_percentile(
    values,
    percentile,
):

    if not values:
        return 0.0

    return float(
        np.percentile(
            np.asarray(
                values,
                dtype=float,
            ),
            percentile,
        )
    )


# ======================================================================
# 16. 상세 결과 CSV 저장
# ======================================================================

def save_per_chain_results(
    rows,
    output_path,
):

    fieldnames = [
        "ppi_id",
        "pdb_id",
        "chain_id",
        "radius",

        "num_residues",
        "num_pairs",

        "mean_degree",
        "min_degree",
        "max_degree",

        "isolated_nodes",
        "isolated_fraction",

        "num_components",

        "largest_component",
        "largest_component_fraction",

        "edge_density",

        "mean_edge_distance",
        "max_edge_distance",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


# ======================================================================
# 17. Radius별 summary
# ======================================================================

def summarize_results(rows):

    summary_rows = []

    for radius in RADIUS_VALUES:

        radius_rows = [
            row
            for row in rows
            if float(
                row["radius"]
            ) == radius
        ]

        if not radius_rows:
            continue

        num_graphs = len(
            radius_rows
        )

        connected_count = sum(
            1
            for row in radius_rows
            if row["num_components"] == 1
        )

        no_isolated_count = sum(
            1
            for row in radius_rows
            if row["isolated_nodes"] == 0
        )

        num_residues = [
            row["num_residues"]
            for row in radius_rows
        ]

        num_pairs = [
            row["num_pairs"]
            for row in radius_rows
        ]

        mean_degrees = [
            row["mean_degree"]
            for row in radius_rows
        ]

        num_components = [
            row["num_components"]
            for row in radius_rows
        ]

        densities = [
            row["edge_density"]
            for row in radius_rows
        ]

        lcc_fractions = [
            row[
                "largest_component_fraction"
            ]
            for row in radius_rows
        ]

        isolated_fractions = [
            row["isolated_fraction"]
            for row in radius_rows
        ]

        summary_rows.append(
            {
                "radius": (
                    radius
                ),

                "num_chain_graphs": (
                    num_graphs
                ),

                "mean_num_residues": (
                    safe_mean(
                        num_residues
                    )
                ),

                "median_num_residues": (
                    safe_median(
                        num_residues
                    )
                ),

                "mean_num_pairs": (
                    safe_mean(
                        num_pairs
                    )
                ),

                "median_num_pairs": (
                    safe_median(
                        num_pairs
                    )
                ),

                "connected_fraction": (
                    connected_count
                    /
                    num_graphs
                ),

                "no_isolated_fraction": (
                    no_isolated_count
                    /
                    num_graphs
                ),

                "mean_components": (
                    safe_mean(
                        num_components
                    )
                ),

                "median_components": (
                    safe_median(
                        num_components
                    )
                ),

                "mean_degree": (
                    safe_mean(
                        mean_degrees
                    )
                ),

                "median_degree": (
                    safe_median(
                        mean_degrees
                    )
                ),

                "degree_p90": (
                    safe_percentile(
                        mean_degrees,
                        90,
                    )
                ),

                "mean_edge_density": (
                    safe_mean(
                        densities
                    )
                ),

                "median_edge_density": (
                    safe_median(
                        densities
                    )
                ),

                "mean_largest_component_fraction": (
                    safe_mean(
                        lcc_fractions
                    )
                ),

                "median_largest_component_fraction": (
                    safe_median(
                        lcc_fractions
                    )
                ),

                "largest_component_fraction_p10": (
                    safe_percentile(
                        lcc_fractions,
                        10,
                    )
                ),

                "mean_isolated_fraction": (
                    safe_mean(
                        isolated_fractions
                    )
                ),
            }
        )

    return summary_rows


# ======================================================================
# 18. Summary 저장
# ======================================================================

def save_summary(
    summary_rows,
    output_path,
):

    if not summary_rows:
        return

    fieldnames = list(
        summary_rows[0].keys()
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            summary_rows
        )


# ======================================================================
# 19. Sampling 목록 저장
# ======================================================================

def save_sampled_ppis(
    ppi_ids,
    output_path,
):

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for ppi_id in ppi_ids:

            file.write(
                f"{ppi_id}\n"
            )


# ======================================================================
# 20. Terminal summary
# ======================================================================

def print_summary(
    summary_rows,
):

    print(
        "\n"
        + "=" * 120
    )

    print(
        "PPIRef50K Radius별 전체 결과 요약"
    )

    print(
        "=" * 120
    )

    header = (
        f"{'Radius':>8} | "
        f"{'Graphs':>7} | "
        f"{'Connected':>10} | "
        f"{'No Iso':>10} | "
        f"{'Avg Deg':>8} | "
        f"{'Med Deg':>8} | "
        f"{'Avg LCC':>8} | "
        f"{'P10 LCC':>8} | "
        f"{'Avg Density':>11}"
    )

    print(
        header
    )

    print(
        "-" * len(header)
    )

    for row in summary_rows:

        print(
            f"{row['radius']:7.1f}Å | "
            f"{row['num_chain_graphs']:7d} | "
            f"{row['connected_fraction'] * 100:9.2f}% | "
            f"{row['no_isolated_fraction'] * 100:9.2f}% | "
            f"{row['mean_degree']:8.2f} | "
            f"{row['median_degree']:8.2f} | "
            f"{row['mean_largest_component_fraction'] * 100:7.2f}% | "
            f"{row['largest_component_fraction_p10'] * 100:7.2f}% | "
            f"{row['mean_edge_density']:11.4f}"
        )


# ======================================================================
# 21. Main
# ======================================================================

def main():

    print(
        "=" * 120
    )

    print(
        "PAIR-3D test2: "
        "PPIRef50K Intra-chain Radius Validation"
    )

    print(
        "=" * 120
    )

    print(
        f"\nSplit file:\n"
        f"{PPIREF_SPLIT_PATH}"
    )

    print(
        f"\nPDB directory:\n"
        f"{PPIREF_PDB_DIR}"
    )

    print(
        f"\n비교 radius: "
        f"{RADIUS_VALUES}"
    )

    print(
        f"목표 PPI sample 수: "
        f"{NUM_PPI_SAMPLES}"
    )

    # ------------------------------------------------------------------
    # Step 1.
    # 공식 PPIRef50K split 읽기
    # ------------------------------------------------------------------

    source, all_ppi_ids = (
        load_ppiref50k_ids(
            PPIREF_SPLIT_PATH
        )
    )

    print(
        f"\nSplit source: "
        f"{source}"
    )

    print(
        f"PPIRef50K whole PPI 수: "
        f"{len(all_ppi_ids)}"
    )

    # ------------------------------------------------------------------
    # Step 2.
    # 500 PPI sampling
    # ------------------------------------------------------------------

    sampled_ppi_ids = (
        select_evenly_spaced_ids(
            all_ppi_ids,
            NUM_PPI_SAMPLES,
        )
    )

    print(
        f"선택된 PPI 수: "
        f"{len(sampled_ppi_ids)}"
    )

    save_sampled_ppis(
        sampled_ppi_ids,
        RESULT_DIR
        / "sampled_ppis.txt",
    )

    # ------------------------------------------------------------------
    # Step 3.
    # PPI별 분석
    # ------------------------------------------------------------------

    rows = []

    missing_files = []

    failed_files = []

    missing_partner_chains = []

    skipped_chains = 0

    for index, ppi_id in enumerate(
        sampled_ppi_ids,
        start=1,
    ):

        if (
            index == 1
            or
            index % 50 == 0
            or
            index == len(sampled_ppi_ids)
        ):

            print(
                f"[{index:4d}/"
                f"{len(sampled_ppi_ids):4d}] "
                f"{ppi_id}"
            )

        try:

            (
                pdb_id,
                chain_a,
                chain_b,
            ) = parse_ppi_id(
                ppi_id
            )

        except Exception as error:

            failed_files.append(
                (
                    ppi_id,
                    str(error),
                )
            )

            continue

        pdb_path = (
            ppi_id_to_pdb_path(
                ppi_id,
                PPIREF_PDB_DIR,
            )
        )

        if not pdb_path.exists():

            missing_files.append(
                (
                    ppi_id,
                    str(pdb_path),
                )
            )

            continue

        try:

            chains = (
                load_partner_chain_residues(
                    pdb_path,
                    [
                        chain_a,
                        chain_b,
                    ],
                )
            )

        except Exception as error:

            failed_files.append(
                (
                    ppi_id,
                    str(error),
                )
            )

            continue

        # --------------------------------------------------------------
        # 두 partner chain이 실제로 모두 읽혔는지 확인
        # --------------------------------------------------------------

        for chain_id in [
            chain_a,
            chain_b,
        ]:

            if chain_id not in chains:

                missing_partner_chains.append(
                    (
                        ppi_id,
                        chain_id,
                    )
                )

                continue

            residues = (
                chains[chain_id]
            )

            if (
                len(residues)
                <
                MIN_RESIDUES_PER_CHAIN
            ):

                skipped_chains += 1
                continue

            for radius in RADIUS_VALUES:

                stats = (
                    calculate_graph_statistics(
                        residues,
                        radius,
                    )
                )

                rows.append(
                    {
                        "ppi_id": (
                            ppi_id
                        ),

                        "pdb_id": (
                            pdb_id
                        ),

                        "chain_id": (
                            chain_id
                        ),

                        "radius": (
                            radius
                        ),

                        **stats,
                    }
                )

    # ------------------------------------------------------------------
    # Step 4.
    # 상세 결과 저장
    # ------------------------------------------------------------------

    per_chain_output = (
        RESULT_DIR
        / "intra_radius_per_chain.csv"
    )

    save_per_chain_results(
        rows,
        per_chain_output,
    )

    # ------------------------------------------------------------------
    # Step 5.
    # Summary
    # ------------------------------------------------------------------

    summary_rows = (
        summarize_results(
            rows
        )
    )

    summary_output = (
        RESULT_DIR
        / "intra_radius_summary.csv"
    )

    save_summary(
        summary_rows,
        summary_output,
    )

    # ------------------------------------------------------------------
    # Step 6.
    # Terminal 출력
    # ------------------------------------------------------------------

    print_summary(
        summary_rows
    )

    # ------------------------------------------------------------------
    # Step 7.
    # Sanity check
    # ------------------------------------------------------------------

    print(
        "\n"
        + "=" * 120
    )

    print(
        "Dataset / Path Sanity Check"
    )

    print(
        "=" * 120
    )

    print(
        f"\nPPIRef50K 전체 PPI:"
        f" {len(all_ppi_ids)}"
    )

    print(
        f"Sampling PPI:"
        f" {len(sampled_ppi_ids)}"
    )

    print(
        f"Missing PDB file:"
        f" {len(missing_files)}"
    )

    print(
        f"Parsing failure:"
        f" {len(failed_files)}"
    )

    print(
        f"Missing partner chain:"
        f" {len(missing_partner_chains)}"
    )

    print(
        f"Too-small chain:"
        f" {skipped_chains}"
    )

    # ------------------------------------------------------------------
    # Step 8.
    # 오류가 있다면 일부 출력
    # ------------------------------------------------------------------

    if missing_files:

        print(
            "\nMissing PDB 예시:"
        )

        for ppi_id, path in missing_files[:10]:

            print(
                f"  {ppi_id}"
            )

            print(
                f"    {path}"
            )

    if failed_files:

        print(
            "\nParsing failure 예시:"
        )

        for ppi_id, error in failed_files[:10]:

            print(
                f"  {ppi_id}: {error}"
            )

    if missing_partner_chains:

        print(
            "\nMissing partner chain 예시:"
        )

        for ppi_id, chain_id in (
            missing_partner_chains[:10]
        ):

            print(
                f"  {ppi_id}: "
                f"chain {chain_id}"
            )

    # ------------------------------------------------------------------
    # Step 9.
    # 결과 파일
    # ------------------------------------------------------------------

    print(
        "\n"
        + "=" * 120
    )

    print(
        "실험 완료"
    )

    print(
        "=" * 120
    )

    print(
        "\n출력 파일:"
    )

    print(
        f"  {per_chain_output}"
    )

    print(
        f"  {summary_output}"
    )

    print(
        f"  "
        f"{RESULT_DIR / 'sampled_ppis.txt'}"
    )


# ======================================================================
# 실행
# ======================================================================

if __name__ == "__main__":
    main()