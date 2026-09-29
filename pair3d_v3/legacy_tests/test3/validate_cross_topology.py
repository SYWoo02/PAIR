"""
validate_cross_topology.py

PAIR-3D Test3
Cross-chain Topology Validation on PPIRef50K
===============================================================================

목적
-------------------------------------------------------------------------------

PAIR-3D Interface View에서 사용할 cross-chain edge set

    E_AB^cross

의 construction rule을 결정하기 위한 topology validation이다.

Test2에서 intra-chain spatial topology는 provisional하게

    Cα radius = 8 Å

로 결정하였다.

Test3에서는 모델 학습 없이 cross-chain topology 자체의

    1. locality
    2. partner residue coverage
    3. graph complexity
    4. long-range edge 강제 여부

를 비교한다.


데이터
-------------------------------------------------------------------------------

PPIRef split:

    ppiref_6A_filtered_clustered_04

전체:

    51,755 PPIs

가능하면 Test2에서 사용한 동일한 500개 PPI를 그대로 사용한다:

    pair3d_v3/test2/results/ppiref50k/sampled_ppis.txt


비교 topology
-------------------------------------------------------------------------------

Radius:

    6 Å
    8 Å
    10 Å
    12 Å

Cross-kNN:

    k = 2
    k = 4


Radius 정의
-------------------------------------------------------------------------------

A residue i와 B residue j에 대해

    d(Cα_i, Cα_j) <= radius

이면 하나의 cross-chain pair를 생성한다.


Cross-kNN 정의
-------------------------------------------------------------------------------

1. 각 A residue에서 가장 가까운 B residue k개 선택
2. 각 B residue에서 가장 가까운 A residue k개 선택
3. 두 directed selection의 union을 취함
4. 최종적으로 unique A-B pair로 변환

따라서 모든 residue가 적어도 하나의 partner candidate를
가질 가능성이 높지만, 멀리 떨어진 residue에도 edge가 강제로
생성될 수 있다.

이 효과를 distance distribution으로 측정한다.


중요
-------------------------------------------------------------------------------

이 실험에서 6 Å는 contact label이 아니다.

6 Å / 8 Å / 10 Å / 12 Å는 오직 graph construction candidate의
topological behavior를 비교하기 위한 조건이다.

또한 coverage = 100%가 반드시 좋은 topology를 의미하지 않는다.
Cross-kNN은 구조적으로 높은 coverage를 강제할 수 있기 때문이다.


주요 출력
-------------------------------------------------------------------------------

각 PPI / topology에 대해:

    - num_A
    - num_B
    - num_cross_pairs
    - cross_density

    - A_cross_coverage
    - B_cross_coverage

    - num_A_without_cross_edge
    - num_B_without_cross_edge

    - mean_degree_A
    - mean_degree_B
    - max_degree_A
    - max_degree_B

    - mean_distance
    - median_distance
    - p90_distance
    - p95_distance
    - max_distance

추가적으로 long-edge fraction을 계산한다:

    fraction(distance > 8 Å)
    fraction(distance > 10 Å)
    fraction(distance > 12 Å)
    fraction(distance > 15 Å)

특히 kNN이 얼마나 비국소적인 edge를 강제하는지 확인하는 데 사용한다.
"""

from pathlib import Path
import csv
import json
import statistics

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa


# =============================================================================
# 1. 프로젝트 경로
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent


# =============================================================================
# 2. PPIRef 경로
# =============================================================================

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


# =============================================================================
# 3. Test2 sample 목록
# =============================================================================

TEST2_SAMPLE_PATH = (
    PROJECT_ROOT
    / "pair3d_v3"
    / "test2"
    / "results"
    / "ppiref50k"
    / "sampled_ppis.txt"
)


# =============================================================================
# 4. 결과 경로
# =============================================================================

RESULT_DIR = (
    SCRIPT_DIR
    / "results"
    / "ppiref50k"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# 5. 실험 설정
# =============================================================================

NUM_PPI_SAMPLES = 500

MIN_RESIDUES_PER_CHAIN = 3

RADIUS_VALUES = [
    6.0,
    8.0,
    10.0,
    12.0,
]

KNN_VALUES = [
    2,
    4,
]

LONG_EDGE_THRESHOLDS = [
    8.0,
    10.0,
    12.0,
    15.0,
]


# =============================================================================
# 6. PPIRef50K split 읽기
# =============================================================================

def load_ppiref50k_ids(split_path):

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
            "split JSON에 'source'가 없습니다."
        )

    if "folds" not in data:
        raise KeyError(
            "split JSON에 'folds'가 없습니다."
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


# =============================================================================
# 7. PPI ID parsing
# =============================================================================

def parse_ppi_id(ppi_id):
    """
    예:
        3hch_A_B

    반환:
        pdb_id
        chain_a
        chain_b

    chain ID의 대소문자는 보존한다.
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


# =============================================================================
# 8. PPI ID -> 실제 PDB path
# =============================================================================

def ppi_id_to_pdb_path(
    ppi_id,
    pdb_root,
):
    """
    PPIRef nested directory에서 PDB 파일을 찾는다.

    우선순위:

        1. exact filename
        2. case-insensitive unique filename

    예:
        split: 5xnl_B_M
        file : 5xnl_b_m.pdb

    와 같은 case mismatch를 처리한다.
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

    exact_path = (
        directory
        / f"{ppi_id}.pdb"
    )

    # -------------------------------------------------------------------------
    # 1. Exact match
    # -------------------------------------------------------------------------

    if exact_path.exists():
        return exact_path

    # -------------------------------------------------------------------------
    # 2. Case-insensitive fallback
    # -------------------------------------------------------------------------

    if not directory.exists():
        return exact_path

    target_name = (
        f"{ppi_id}.pdb".lower()
    )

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

    return exact_path


# =============================================================================
# 9. Chain ID resolver
# =============================================================================

def resolve_chain_id(
    model,
    target_chain_id,
):
    """
    split JSON의 chain ID를 실제 PDB chain ID에 대응시킨다.

    중요:
        Q와 q가 동시에 존재할 수 있으므로
        무조건 lowercase dictionary로 변환하면 안 된다.

    우선순위:

        1. exact chain ID
        2. exact가 없을 때 case-insensitive unique match
        3. 없거나 ambiguous하면 None
    """

    available_chain_ids = [
        chain.id
        for chain in model
    ]

    # -------------------------------------------------------------------------
    # 1. Exact
    # -------------------------------------------------------------------------

    if target_chain_id in available_chain_ids:
        return target_chain_id

    # -------------------------------------------------------------------------
    # 2. Case-insensitive unique fallback
    # -------------------------------------------------------------------------

    matches = [
        chain_id
        for chain_id in available_chain_ids
        if chain_id.lower()
        == target_chain_id.lower()
    ]

    if len(matches) == 1:
        return matches[0]

    return None


# =============================================================================
# 10. Partner chain residue extraction
# =============================================================================

def load_partner_chain_residues(
    pdb_path,
    target_chain_ids,
):
    """
    지정된 두 partner chain의 amino-acid residue를 읽는다.

    현재 Test3 topology에는 Cα 좌표만 필요하다.

    반환:
        chains[target_chain_id] = {
            "resolved_chain_id": 실제 PDB chain ID,
            "residues": [...]
        }
    """

    parser = PDBParser(
        QUIET=True
    )

    structure = parser.get_structure(
        pdb_path.stem,
        str(pdb_path),
    )

    model = structure[0]

    chains = {}

    for target_chain_id in target_chain_ids:

        resolved_chain_id = resolve_chain_id(
            model,
            target_chain_id,
        )

        if resolved_chain_id is None:
            continue

        chain = model[
            resolved_chain_id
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
                }
            )

        if residues:
            chains[target_chain_id] = {
                "resolved_chain_id": (
                    resolved_chain_id
                ),
                "residues": residues,
            }

    return chains


# =============================================================================
# 11. Test2 sample 읽기
# =============================================================================

def load_test2_samples(
    sample_path,
):
    """
    Test2와 정확히 동일한 PPI population을 사용하기 위해
    sampled_ppis.txt를 읽는다.
    """

    if not sample_path.exists():
        return None

    with sample_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        ids = [
            line.strip()
            for line in file
            if line.strip()
        ]

    return ids


# =============================================================================
# 12. Test2 sample이 없을 경우 deterministic fallback
# =============================================================================

def select_evenly_spaced_ids(
    ppi_ids,
    num_samples,
):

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


# =============================================================================
# 13. Cross-chain Cα distance matrix
# =============================================================================

def calculate_cross_distance_matrix(
    residues_a,
    residues_b,
):
    """
    A-B Cα pairwise distance matrix.

    shape:
        [N_A, N_B]
    """

    coords_a = np.stack(
        [
            residue["ca"]
            for residue in residues_a
        ],
        axis=0,
    )

    coords_b = np.stack(
        [
            residue["ca"]
            for residue in residues_b
        ],
        axis=0,
    )

    differences = (
        coords_a[:, None, :]
        -
        coords_b[None, :, :]
    )

    distances = np.linalg.norm(
        differences,
        axis=-1,
    )

    return distances


# =============================================================================
# 14. Radius cross pairs
# =============================================================================

def build_cross_radius_pairs(
    distance_matrix,
    radius,
):
    """
    d(Cα_Ai, Cα_Bj) <= radius인 모든 unique A-B pair 생성.

    반환:
        [(i, j, distance), ...]
    """

    indices = np.argwhere(
        distance_matrix <= radius
    )

    pairs = [
        (
            int(i),
            int(j),
            float(
                distance_matrix[i, j]
            ),
        )
        for i, j in indices
    ]

    return pairs


# =============================================================================
# 15. Symmetric cross-kNN pair construction
# =============================================================================

def build_cross_knn_pairs(
    distance_matrix,
    k,
):
    """
    Symmetric cross-kNN.

    1. A -> B nearest k
    2. B -> A nearest k
    3. union
    4. unique A-B pair

    이 graph는 directed message edge가 아니라
    topology 분석용 unique residue pair set이다.
    """

    num_a, num_b = (
        distance_matrix.shape
    )

    pair_indices = set()

    # -------------------------------------------------------------------------
    # A -> B
    # -------------------------------------------------------------------------

    effective_k_b = min(
        k,
        num_b,
    )

    for i in range(num_a):

        nearest_b = np.argsort(
            distance_matrix[i]
        )[:effective_k_b]

        for j in nearest_b:
            pair_indices.add(
                (
                    int(i),
                    int(j),
                )
            )

    # -------------------------------------------------------------------------
    # B -> A
    # -------------------------------------------------------------------------

    effective_k_a = min(
        k,
        num_a,
    )

    for j in range(num_b):

        nearest_a = np.argsort(
            distance_matrix[:, j]
        )[:effective_k_a]

        for i in nearest_a:
            pair_indices.add(
                (
                    int(i),
                    int(j),
                )
            )

    # -------------------------------------------------------------------------
    # deterministic ordering
    # -------------------------------------------------------------------------

    sorted_pairs = sorted(
        pair_indices
    )

    pairs = [
        (
            i,
            j,
            float(
                distance_matrix[i, j]
            ),
        )
        for i, j in sorted_pairs
    ]

    return pairs


# =============================================================================
# 16. 안전한 통계 함수
# =============================================================================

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


# =============================================================================
# 17. Cross topology statistics
# =============================================================================

def calculate_cross_statistics(
    num_a,
    num_b,
    pairs,
):
    """
    하나의 PPI / 하나의 cross topology에 대한 통계 계산.
    """

    num_pairs = len(
        pairs
    )

    # -------------------------------------------------------------------------
    # degree
    # -------------------------------------------------------------------------

    degree_a = np.zeros(
        num_a,
        dtype=int,
    )

    degree_b = np.zeros(
        num_b,
        dtype=int,
    )

    distances = []

    for i, j, distance in pairs:

        degree_a[i] += 1
        degree_b[j] += 1

        distances.append(
            float(distance)
        )

    # -------------------------------------------------------------------------
    # coverage
    # -------------------------------------------------------------------------

    covered_a = int(
        np.sum(
            degree_a > 0
        )
    )

    covered_b = int(
        np.sum(
            degree_b > 0
        )
    )

    num_a_without = (
        num_a
        -
        covered_a
    )

    num_b_without = (
        num_b
        -
        covered_b
    )

    coverage_a = (
        covered_a / num_a
        if num_a > 0
        else 0.0
    )

    coverage_b = (
        covered_b / num_b
        if num_b > 0
        else 0.0
    )

    # -------------------------------------------------------------------------
    # Cross density
    #
    # 가능한 모든 A-B pair = N_A * N_B
    # -------------------------------------------------------------------------

    possible_pairs = (
        num_a
        *
        num_b
    )

    cross_density = (
        num_pairs
        /
        possible_pairs
        if possible_pairs > 0
        else 0.0
    )

    # -------------------------------------------------------------------------
    # Distance statistics
    # -------------------------------------------------------------------------

    mean_distance = (
        safe_mean(
            distances
        )
    )

    median_distance = (
        safe_median(
            distances
        )
    )

    p90_distance = (
        safe_percentile(
            distances,
            90,
        )
    )

    p95_distance = (
        safe_percentile(
            distances,
            95,
        )
    )

    max_distance = (
        max(distances)
        if distances
        else 0.0
    )

    # -------------------------------------------------------------------------
    # Long-edge fraction
    # -------------------------------------------------------------------------

    long_edge_fractions = {}

    for threshold in LONG_EDGE_THRESHOLDS:

        if distances:

            fraction = (
                sum(
                    distance > threshold
                    for distance in distances
                )
                /
                len(distances)
            )

        else:
            fraction = 0.0

        long_edge_fractions[
            threshold
        ] = float(
            fraction
        )

    return {
        "num_A": (
            num_a
        ),

        "num_B": (
            num_b
        ),

        "num_cross_pairs": (
            num_pairs
        ),

        "cross_density": (
            cross_density
        ),

        "A_cross_coverage": (
            coverage_a
        ),

        "B_cross_coverage": (
            coverage_b
        ),

        "num_A_without_cross_edge": (
            num_a_without
        ),

        "num_B_without_cross_edge": (
            num_b_without
        ),

        "mean_degree_A": float(
            np.mean(
                degree_a
            )
        ),

        "mean_degree_B": float(
            np.mean(
                degree_b
            )
        ),

        "max_degree_A": int(
            np.max(
                degree_a
            )
        ),

        "max_degree_B": int(
            np.max(
                degree_b
            )
        ),

        "mean_distance": (
            mean_distance
        ),

        "median_distance": (
            median_distance
        ),

        "p90_distance": (
            p90_distance
        ),

        "p95_distance": (
            p95_distance
        ),

        "max_distance": (
            max_distance
        ),

        "fraction_distance_gt_8": (
            long_edge_fractions[8.0]
        ),

        "fraction_distance_gt_10": (
            long_edge_fractions[10.0]
        ),

        "fraction_distance_gt_12": (
            long_edge_fractions[12.0]
        ),

        "fraction_distance_gt_15": (
            long_edge_fractions[15.0]
        ),
    }


# =============================================================================
# 18. Per-PPI CSV 저장
# =============================================================================

def save_per_ppi_results(
    rows,
    output_path,
):

    fieldnames = [
        "ppi_id",
        "pdb_id",
        "chain_A",
        "chain_B",
        "resolved_chain_A",
        "resolved_chain_B",

        "topology",
        "parameter",

        "num_A",
        "num_B",

        "num_cross_pairs",
        "cross_density",

        "A_cross_coverage",
        "B_cross_coverage",

        "num_A_without_cross_edge",
        "num_B_without_cross_edge",

        "mean_degree_A",
        "mean_degree_B",

        "max_degree_A",
        "max_degree_B",

        "mean_distance",
        "median_distance",
        "p90_distance",
        "p95_distance",
        "max_distance",

        "fraction_distance_gt_8",
        "fraction_distance_gt_10",
        "fraction_distance_gt_12",
        "fraction_distance_gt_15",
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


# =============================================================================
# 19. Summary 계산
# =============================================================================

def summarize_results(
    rows,
):

    conditions = []

    for radius in RADIUS_VALUES:
        conditions.append(
            (
                "radius",
                radius,
            )
        )

    for k in KNN_VALUES:
        conditions.append(
            (
                "knn",
                float(k),
            )
        )

    summary_rows = []

    for topology, parameter in conditions:

        selected = [
            row
            for row in rows
            if (
                row["topology"] == topology
                and
                float(
                    row["parameter"]
                ) == float(parameter)
            )
        ]

        if not selected:
            continue

        num_ppis = len(
            selected
        )

        # ---------------------------------------------------------------------
        # 기본 graph complexity
        # ---------------------------------------------------------------------

        num_pairs = [
            row["num_cross_pairs"]
            for row in selected
        ]

        densities = [
            row["cross_density"]
            for row in selected
        ]

        # ---------------------------------------------------------------------
        # coverage
        # ---------------------------------------------------------------------

        coverage_a = [
            row["A_cross_coverage"]
            for row in selected
        ]

        coverage_b = [
            row["B_cross_coverage"]
            for row in selected
        ]

        mean_partner_coverage = [
            (
                row["A_cross_coverage"]
                +
                row["B_cross_coverage"]
            )
            / 2.0
            for row in selected
        ]

        full_coverage_ppis = sum(
            1
            for row in selected
            if (
                row["A_cross_coverage"] == 1.0
                and
                row["B_cross_coverage"] == 1.0
            )
        )

        # ---------------------------------------------------------------------
        # degree
        # ---------------------------------------------------------------------

        mean_degree_a = [
            row["mean_degree_A"]
            for row in selected
        ]

        mean_degree_b = [
            row["mean_degree_B"]
            for row in selected
        ]

        # ---------------------------------------------------------------------
        # distance
        # ---------------------------------------------------------------------

        mean_distances = [
            row["mean_distance"]
            for row in selected
            if row["num_cross_pairs"] > 0
        ]

        p95_distances = [
            row["p95_distance"]
            for row in selected
            if row["num_cross_pairs"] > 0
        ]

        max_distances = [
            row["max_distance"]
            for row in selected
            if row["num_cross_pairs"] > 0
        ]

        # ---------------------------------------------------------------------
        # long edge
        # ---------------------------------------------------------------------

        gt8 = [
            row["fraction_distance_gt_8"]
            for row in selected
        ]

        gt10 = [
            row["fraction_distance_gt_10"]
            for row in selected
        ]

        gt12 = [
            row["fraction_distance_gt_12"]
            for row in selected
        ]

        gt15 = [
            row["fraction_distance_gt_15"]
            for row in selected
        ]

        # ---------------------------------------------------------------------
        # zero-edge PPI
        # ---------------------------------------------------------------------

        zero_edge_ppis = sum(
            1
            for row in selected
            if row["num_cross_pairs"] == 0
        )

        summary_rows.append(
            {
                "topology": (
                    topology
                ),

                "parameter": (
                    parameter
                ),

                "num_ppis": (
                    num_ppis
                ),

                "zero_edge_fraction": (
                    zero_edge_ppis
                    /
                    num_ppis
                ),

                "mean_num_cross_pairs": (
                    safe_mean(
                        num_pairs
                    )
                ),

                "median_num_cross_pairs": (
                    safe_median(
                        num_pairs
                    )
                ),

                "mean_cross_density": (
                    safe_mean(
                        densities
                    )
                ),

                "mean_A_coverage": (
                    safe_mean(
                        coverage_a
                    )
                ),

                "mean_B_coverage": (
                    safe_mean(
                        coverage_b
                    )
                ),

                "mean_partner_coverage": (
                    safe_mean(
                        mean_partner_coverage
                    )
                ),

                "partner_coverage_p10": (
                    safe_percentile(
                        mean_partner_coverage,
                        10,
                    )
                ),

                "full_coverage_fraction": (
                    full_coverage_ppis
                    /
                    num_ppis
                ),

                "mean_degree_A": (
                    safe_mean(
                        mean_degree_a
                    )
                ),

                "mean_degree_B": (
                    safe_mean(
                        mean_degree_b
                    )
                ),

                "mean_edge_distance": (
                    safe_mean(
                        mean_distances
                    )
                ),

                "mean_PPI_p95_distance": (
                    safe_mean(
                        p95_distances
                    )
                ),

                "p95_of_PPI_max_distance": (
                    safe_percentile(
                        max_distances,
                        95,
                    )
                ),

                "mean_fraction_gt_8": (
                    safe_mean(
                        gt8
                    )
                ),

                "mean_fraction_gt_10": (
                    safe_mean(
                        gt10
                    )
                ),

                "mean_fraction_gt_12": (
                    safe_mean(
                        gt12
                    )
                ),

                "mean_fraction_gt_15": (
                    safe_mean(
                        gt15
                    )
                ),
            }
        )

    return summary_rows


# =============================================================================
# 20. Summary CSV 저장
# =============================================================================

def save_summary(
    rows,
    output_path,
):

    if not rows:
        return

    fieldnames = list(
        rows[0].keys()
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
            rows
        )


# =============================================================================
# 21. Sample 목록 저장
# =============================================================================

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


# =============================================================================
# 22. Terminal summary
# =============================================================================

def print_summary(
    summary_rows,
):

    print(
        "\n"
        + "=" * 150
    )

    print(
        "PPIRef50K Cross-chain Topology 결과 요약"
    )

    print(
        "=" * 150
    )

    header = (
        f"{'Topology':>10} | "
        f"{'Param':>7} | "
        f"{'PPIs':>5} | "
        f"{'Pairs':>9} | "
        f"{'Coverage':>9} | "
        f"{'P10 Cov':>8} | "
        f"{'Full Cov':>8} | "
        f"{'Mean Dist':>9} | "
        f"{'PPI P95':>8} | "
        f"{'>10Å':>7} | "
        f"{'>12Å':>7} | "
        f"{'>15Å':>7}"
    )

    print(
        header
    )

    print(
        "-" * len(header)
    )

    for row in summary_rows:

        parameter = row[
            "parameter"
        ]

        if row["topology"] == "radius":
            parameter_text = (
                f"{parameter:.1f}Å"
            )
        else:
            parameter_text = (
                f"k={int(parameter)}"
            )

        print(
            f"{row['topology']:>10} | "
            f"{parameter_text:>7} | "
            f"{row['num_ppis']:5d} | "
            f"{row['mean_num_cross_pairs']:9.2f} | "
            f"{row['mean_partner_coverage'] * 100:8.2f}% | "
            f"{row['partner_coverage_p10'] * 100:7.2f}% | "
            f"{row['full_coverage_fraction'] * 100:7.2f}% | "
            f"{row['mean_edge_distance']:8.2f}Å | "
            f"{row['mean_PPI_p95_distance']:7.2f}Å | "
            f"{row['mean_fraction_gt_10'] * 100:6.2f}% | "
            f"{row['mean_fraction_gt_12'] * 100:6.2f}% | "
            f"{row['mean_fraction_gt_15'] * 100:6.2f}%"
        )


# =============================================================================
# 23. Main
# =============================================================================

def main():

    print(
        "=" * 150
    )

    print(
        "PAIR-3D Test3: "
        "PPIRef50K Cross-chain Topology Validation"
    )

    print(
        "=" * 150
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
        f"\nRadius conditions: "
        f"{RADIUS_VALUES}"
    )

    print(
        f"kNN conditions: "
        f"{KNN_VALUES}"
    )

    # -------------------------------------------------------------------------
    # Step 1. PPIRef50K
    # -------------------------------------------------------------------------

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

    # -------------------------------------------------------------------------
    # Step 2. Test2와 동일한 sample 사용
    # -------------------------------------------------------------------------

    sampled_ppi_ids = (
        load_test2_samples(
            TEST2_SAMPLE_PATH
        )
    )

    if sampled_ppi_ids is not None:

        print(
            "\nTest2 sampled_ppis.txt를 사용합니다."
        )

        print(
            f"Sample file:\n"
            f"{TEST2_SAMPLE_PATH}"
        )

    else:

        print(
            "\n[WARNING] Test2 sample 파일이 없습니다."
        )

        print(
            "동일한 deterministic sampling rule을 사용합니다."
        )

        sampled_ppi_ids = (
            select_evenly_spaced_ids(
                all_ppi_ids,
                NUM_PPI_SAMPLES,
            )
        )

    print(
        f"\n선택된 PPI 수: "
        f"{len(sampled_ppi_ids)}"
    )

    # -------------------------------------------------------------------------
    # Split membership 검증
    # -------------------------------------------------------------------------

    split_id_set = set(
        all_ppi_ids
    )

    invalid_sample_ids = [
        ppi_id
        for ppi_id in sampled_ppi_ids
        if ppi_id not in split_id_set
    ]

    if invalid_sample_ids:

        raise RuntimeError(
            "sampled_ppis.txt에 현재 PPIRef50K split에 없는 "
            f"ID가 있습니다:\n{invalid_sample_ids[:10]}"
        )

    save_sampled_ppis(
        sampled_ppi_ids,
        RESULT_DIR
        / "sampled_ppis.txt",
    )

    # -------------------------------------------------------------------------
    # Step 3. 분석
    # -------------------------------------------------------------------------

    rows = []

    missing_files = []
    failed_files = []
    missing_partner_chains = []
    too_small_ppis = []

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

        # ---------------------------------------------------------------------
        # PPI ID
        # ---------------------------------------------------------------------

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
                    f"PPI ID parse: {error}",
                )
            )

            continue

        # ---------------------------------------------------------------------
        # PDB path
        # ---------------------------------------------------------------------

        try:

            pdb_path = (
                ppi_id_to_pdb_path(
                    ppi_id,
                    PPIREF_PDB_DIR,
                )
            )

        except Exception as error:

            failed_files.append(
                (
                    ppi_id,
                    f"PDB path resolution: {error}",
                )
            )

            continue

        if not pdb_path.exists():

            missing_files.append(
                (
                    ppi_id,
                    str(pdb_path),
                )
            )

            continue

        # ---------------------------------------------------------------------
        # partner chain
        # ---------------------------------------------------------------------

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
                    f"PDB parse: {error}",
                )
            )

            continue

        missing = [
            chain_id
            for chain_id in [
                chain_a,
                chain_b,
            ]
            if chain_id not in chains
        ]

        if missing:

            for chain_id in missing:

                missing_partner_chains.append(
                    (
                        ppi_id,
                        chain_id,
                    )
                )

            # Cross graph는 두 partner가 모두 필요하므로
            # PPI 전체를 제외한다.
            continue

        residues_a = (
            chains[
                chain_a
            ]["residues"]
        )

        residues_b = (
            chains[
                chain_b
            ]["residues"]
        )

        # ---------------------------------------------------------------------
        # 너무 작은 chain
        # ---------------------------------------------------------------------

        if (
            len(residues_a)
            <
            MIN_RESIDUES_PER_CHAIN
            or
            len(residues_b)
            <
            MIN_RESIDUES_PER_CHAIN
        ):

            too_small_ppis.append(
                (
                    ppi_id,
                    len(residues_a),
                    len(residues_b),
                )
            )

            continue

        # ---------------------------------------------------------------------
        # Cross distance matrix는 PPI당 한 번만 계산
        # ---------------------------------------------------------------------

        distance_matrix = (
            calculate_cross_distance_matrix(
                residues_a,
                residues_b,
            )
        )

        common_metadata = {
            "ppi_id": (
                ppi_id
            ),

            "pdb_id": (
                pdb_id
            ),

            "chain_A": (
                chain_a
            ),

            "chain_B": (
                chain_b
            ),

            "resolved_chain_A": (
                chains[
                    chain_a
                ][
                    "resolved_chain_id"
                ]
            ),

            "resolved_chain_B": (
                chains[
                    chain_b
                ][
                    "resolved_chain_id"
                ]
            ),
        }

        # ---------------------------------------------------------------------
        # Radius
        # ---------------------------------------------------------------------

        for radius in RADIUS_VALUES:

            pairs = (
                build_cross_radius_pairs(
                    distance_matrix,
                    radius,
                )
            )

            stats = (
                calculate_cross_statistics(
                    len(residues_a),
                    len(residues_b),
                    pairs,
                )
            )

            rows.append(
                {
                    **common_metadata,

                    "topology": (
                        "radius"
                    ),

                    "parameter": (
                        radius
                    ),

                    **stats,
                }
            )

        # ---------------------------------------------------------------------
        # Cross-kNN
        # ---------------------------------------------------------------------

        for k in KNN_VALUES:

            pairs = (
                build_cross_knn_pairs(
                    distance_matrix,
                    k,
                )
            )

            stats = (
                calculate_cross_statistics(
                    len(residues_a),
                    len(residues_b),
                    pairs,
                )
            )

            rows.append(
                {
                    **common_metadata,

                    "topology": (
                        "knn"
                    ),

                    "parameter": (
                        float(k)
                    ),

                    **stats,
                }
            )

    # -------------------------------------------------------------------------
    # Step 4. Per-PPI 결과
    # -------------------------------------------------------------------------

    per_ppi_output = (
        RESULT_DIR
        / "cross_topology_per_ppi.csv"
    )

    save_per_ppi_results(
        rows,
        per_ppi_output,
    )

    # -------------------------------------------------------------------------
    # Step 5. Summary
    # -------------------------------------------------------------------------

    summary_rows = (
        summarize_results(
            rows
        )
    )

    summary_output = (
        RESULT_DIR
        / "cross_topology_summary.csv"
    )

    save_summary(
        summary_rows,
        summary_output,
    )

    # -------------------------------------------------------------------------
    # Step 6. Terminal summary
    # -------------------------------------------------------------------------

    print_summary(
        summary_rows
    )

    # -------------------------------------------------------------------------
    # Step 7. Sanity check
    # -------------------------------------------------------------------------

    analyzed_ppis = len(
        {
            row["ppi_id"]
            for row in rows
        }
    )

    expected_rows = (
        analyzed_ppis
        *
        (
            len(RADIUS_VALUES)
            +
            len(KNN_VALUES)
        )
    )

    print(
        "\n"
        + "=" * 150
    )

    print(
        "Dataset / Path Sanity Check"
    )

    print(
        "=" * 150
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
        f"Analyzed PPI:"
        f" {analyzed_ppis}"
    )

    print(
        f"Result rows:"
        f" {len(rows)}"
    )

    print(
        f"Expected rows:"
        f" {expected_rows}"
    )

    print(
        f"Missing PDB file:"
        f" {len(missing_files)}"
    )

    print(
        f"Parsing/path failure:"
        f" {len(failed_files)}"
    )

    print(
        f"Missing partner chain:"
        f" {len(missing_partner_chains)}"
    )

    print(
        f"Too-small PPI:"
        f" {len(too_small_ppis)}"
    )

    # -------------------------------------------------------------------------
    # 오류 예시
    # -------------------------------------------------------------------------

    if missing_files:

        print(
            "\nMissing PDB 예시:"
        )

        for ppi_id, path in (
            missing_files[:10]
        ):

            print(
                f"  {ppi_id}"
            )

            print(
                f"    {path}"
            )

    if failed_files:

        print(
            "\nFailure 예시:"
        )

        for ppi_id, error in (
            failed_files[:10]
        ):

            print(
                f"  {ppi_id}: "
                f"{error}"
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

    if too_small_ppis:

        print(
            "\nToo-small PPI 예시:"
        )

        for (
            ppi_id,
            num_a,
            num_b,
        ) in too_small_ppis[:10]:

            print(
                f"  {ppi_id}: "
                f"A={num_a}, B={num_b}"
            )

    # -------------------------------------------------------------------------
    # Step 8. 결과
    # -------------------------------------------------------------------------

    print(
        "\n"
        + "=" * 150
    )

    print(
        "Test3 완료"
    )

    print(
        "=" * 150
    )

    print(
        "\n출력 파일:"
    )

    print(
        f"  {per_ppi_output}"
    )

    print(
        f"  {summary_output}"
    )

    print(
        f"  "
        f"{RESULT_DIR / 'sampled_ppis.txt'}"
    )


# =============================================================================
# 실행
# =============================================================================

if __name__ == "__main__":
    main()