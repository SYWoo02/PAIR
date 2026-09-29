"""
validate_geometry_dataset.py

PAIR-3D Test4-B
PPIRef50K Dataset-wide Geometry Feature Validation
===============================================================================

목적
-------------------------------------------------------------------------------

Test4-A에서 검증한 PAIR-3D geometry specification을
PPIRef50K의 동일한 500 PPI sample에 대해 dataset-wide로 검증한다.

현재 graph specification:

    Node:
        residue

    Intra topology:
        same-chain Cα distance <= 8 Å

    Cross topology:
        inter-chain Cα distance <= 10 Å

    Local frame:
        backbone N / CA / C

    Edge geometry:
        RBF(distance)       16 dims
        local direction     3 dims
        relative rotation   9 dims

        total               28 dims


검증 항목
-------------------------------------------------------------------------------

1. Backbone completeness

    CA-bearing residue 중 N/CA/C가 모두 존재하는 residue 비율

        residue_retention
        = N_(N,CA,C) / N_CA


2. Topology retention

    Test2/Test3와 동일한 CA-only topology를 기준으로,
    N/CA/C geometry를 계산할 수 있는 residue만 남겼을 때
    edge가 얼마나 보존되는지 측정한다.

        intra_edge_retention
        cross_edge_retention


3. Local-frame validity

        O_i^T O_i ≈ I
        det(O_i) ≈ +1

    degenerate frame 개수도 기록한다.


4. Geometry numerical validity

        NaN / Inf
        direction norm ≈ 1
        R_ij^T R_ij ≈ I
        det(R_ij) ≈ +1


5. Global rigid-transform invariance

    모든 backbone coordinate에 동일한

        x' = Qx + t

    적용.

    topology는 rebuild하지 않고 fixed edge index를 사용한다.

    기대:

        max |g'_ij - g_ij| < 1e-4


중요
-------------------------------------------------------------------------------

PPIRef split/file/chain resolver는 Test2/Test3와 동일하게

    exact match first
    unique case-insensitive fallback second

원칙을 사용한다.

Q와 q처럼 case-sensitive chain ID가 동시에 존재할 수 있으므로
lowercase dictionary로 chain을 collapse하지 않는다.
"""

from pathlib import Path
import csv
import json
import math

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa


# =============================================================================
# 1. Paths
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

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

# Test2/3와 동일한 sample population
TEST3_SAMPLE_PATH = (
    PROJECT_ROOT
    / "pair3d_v3"
    / "test3"
    / "results"
    / "ppiref50k"
    / "sampled_ppis.txt"
)

TEST2_SAMPLE_PATH = (
    PROJECT_ROOT
    / "pair3d_v3"
    / "test2"
    / "results"
    / "ppiref50k"
    / "sampled_ppis.txt"
)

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
# 2. Configuration
# =============================================================================

NUM_PPI_SAMPLES = 500

MIN_CA_RESIDUES_PER_CHAIN = 3

INTRA_RADIUS = 8.0
CROSS_RADIUS = 10.0

NUM_RBF = 16
RBF_MIN = 0.0
RBF_MAX = 20.0

EPS = 1e-8

INVARIANCE_TOLERANCE = 1e-4


# =============================================================================
# 3. Deterministic global rigid transformation
# =============================================================================

def normalize(vector):

    vector = np.asarray(
        vector,
        dtype=np.float64,
    )

    norm = np.linalg.norm(
        vector
    )

    if norm < EPS:
        raise ValueError(
            "Cannot normalize near-zero vector."
        )

    return (
        vector
        /
        norm
    )


def rotation_matrix_from_axis_angle(
    axis,
    angle_degrees,
):

    axis = normalize(
        axis
    )

    angle = math.radians(
        angle_degrees
    )

    x, y, z = axis

    c = math.cos(
        angle
    )

    s = math.sin(
        angle
    )

    one_minus_c = (
        1.0
        -
        c
    )

    return np.array(
        [
            [
                c + x*x*one_minus_c,
                x*y*one_minus_c - z*s,
                x*z*one_minus_c + y*s,
            ],
            [
                y*x*one_minus_c + z*s,
                c + y*y*one_minus_c,
                y*z*one_minus_c - x*s,
            ],
            [
                z*x*one_minus_c - y*s,
                z*y*one_minus_c + x*s,
                c + z*z*one_minus_c,
            ],
        ],
        dtype=np.float64,
    )


GLOBAL_ROTATION = (
    rotation_matrix_from_axis_angle(
        axis=[
            1.0,
            2.0,
            3.0,
        ],
        angle_degrees=57.0,
    )
)

GLOBAL_TRANSLATION = np.array(
    [
        13.0,
        -7.0,
        5.0,
    ],
    dtype=np.float64,
)


# =============================================================================
# 4. Split
# =============================================================================

def load_ppiref50k_ids(
    split_path,
):

    with split_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(
            file
        )

    source = data[
        "source"
    ]

    ppi_ids = data[
        "folds"
    ][
        "whole"
    ]

    return (
        source,
        ppi_ids,
    )


# =============================================================================
# 5. Sample population
# =============================================================================

def load_sampled_ppis():

    candidate_paths = [
        TEST3_SAMPLE_PATH,
        TEST2_SAMPLE_PATH,
    ]

    for sample_path in candidate_paths:

        if not sample_path.exists():
            continue

        with sample_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            ids = [
                line.strip()
                for line in file
                if line.strip()
            ]

        return (
            ids,
            sample_path,
        )

    return (
        None,
        None,
    )


def select_evenly_spaced_ids(
    ppi_ids,
    num_samples,
):

    sorted_ids = sorted(
        ppi_ids
    )

    if num_samples >= len(
        sorted_ids
    ):
        return sorted_ids

    indices = np.linspace(
        0,
        len(sorted_ids) - 1,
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
# 6. PPI ID
# =============================================================================

def parse_ppi_id(
    ppi_id,
):

    parts = ppi_id.split(
        "_"
    )

    if len(parts) < 3:

        raise ValueError(
            f"Unexpected PPI ID: {ppi_id}"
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
# 7. PDB path resolver
# =============================================================================

def ppi_id_to_pdb_path(
    ppi_id,
):

    pdb_id = ppi_id.split(
        "_"
    )[0]

    nested_dir = (
        PPIREF_PDB_DIR
        /
        pdb_id[1:3]
    )

    exact_path = (
        nested_dir
        /
        f"{ppi_id}.pdb"
    )

    if exact_path.exists():
        return exact_path

    if not nested_dir.exists():
        return exact_path

    target = (
        f"{ppi_id}.pdb"
        .lower()
    )

    matches = [
        path
        for path in nested_dir.glob(
            "*.pdb"
        )
        if path.name.lower()
        ==
        target
    ]

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:

        raise RuntimeError(
            "Ambiguous case-insensitive "
            f"PDB match: {ppi_id}"
        )

    return exact_path


# =============================================================================
# 8. Chain resolver
# =============================================================================

def resolve_chain_id(
    model,
    target_chain_id,
):

    available = [
        chain.id
        for chain in model
    ]

    # Exact first
    if target_chain_id in available:
        return target_chain_id

    # Unique case-insensitive fallback
    matches = [
        chain_id
        for chain_id in available
        if chain_id.lower()
        ==
        target_chain_id.lower()
    ]

    if len(matches) == 1:
        return matches[0]

    return None


# =============================================================================
# 9. Residue extraction
# =============================================================================

def extract_chain_residues(
    chain,
):
    """
    CA-bearing residue를 baseline population으로 사용한다.

    각 residue에 대해 N / CA / C availability를 함께 저장한다.
    """

    residues = []

    for residue in chain:

        if not is_aa(
            residue,
            standard=False,
        ):
            continue

        # Test2/Test3와 같은 CA-bearing population
        if "CA" not in residue:
            continue

        atom_n = (
            residue["N"]
            .coord
            .astype(np.float64)
            if "N" in residue
            else None
        )

        atom_ca = (
            residue["CA"]
            .coord
            .astype(np.float64)
        )

        atom_c = (
            residue["C"]
            .coord
            .astype(np.float64)
            if "C" in residue
            else None
        )

        has_frame_atoms = (
            atom_n is not None
            and
            atom_c is not None
        )

        residues.append(
            {
                "res_name": (
                    residue.resname
                ),

                "res_seq": int(
                    residue.id[1]
                ),

                "ins_code": (
                    residue.id[2].strip()
                ),

                "N": atom_n,
                "CA": atom_ca,
                "C": atom_c,

                "has_frame_atoms": (
                    has_frame_atoms
                ),
            }
        )

    return residues


def load_partner_chains(
    pdb_path,
    target_chain_ids,
):

    parser = PDBParser(
        QUIET=True
    )

    structure = parser.get_structure(
        pdb_path.stem,
        str(pdb_path),
    )

    model = structure[0]

    result = {}

    for target_chain_id in target_chain_ids:

        resolved = resolve_chain_id(
            model,
            target_chain_id,
        )

        if resolved is None:
            continue

        residues = (
            extract_chain_residues(
                model[resolved]
            )
        )

        result[
            target_chain_id
        ] = {
            "resolved_chain_id": (
                resolved
            ),

            "residues": (
                residues
            ),
        }

    return result


# =============================================================================
# 10. Local frame
# =============================================================================

def build_local_frame(
    residue,
):

    if not residue[
        "has_frame_atoms"
    ]:
        raise ValueError(
            "Residue does not contain N/CA/C."
        )

    n = residue["N"]
    ca = residue["CA"]
    c = residue["C"]

    e1 = normalize(
        c - ca
    )

    v = (
        n - ca
    )

    e2_raw = (
        v
        -
        np.dot(
            v,
            e1,
        )
        *
        e1
    )

    e2 = normalize(
        e2_raw
    )

    e3 = normalize(
        np.cross(
            e1,
            e2,
        )
    )

    # Numerical re-orthogonalization
    e2 = normalize(
        np.cross(
            e3,
            e1,
        )
    )

    frame = np.stack(
        [
            e1,
            e2,
            e3,
        ],
        axis=1,
    )

    return frame


# =============================================================================
# 11. Frame construction with failure tracking
# =============================================================================

def build_frames_with_status(
    residues,
):
    """
    반환:

        frames:
            original residue index -> frame

        valid_indices:
            geometry 계산 가능한 residue index set

        missing_backbone:
            N 또는 C가 없는 residue 수

        degenerate:
            N/CA/C는 있으나 frame 계산 실패한 residue 수
    """

    frames = {}

    valid_indices = set()

    missing_backbone = 0
    degenerate = 0

    for index, residue in enumerate(
        residues
    ):

        if not residue[
            "has_frame_atoms"
        ]:

            missing_backbone += 1
            continue

        try:

            frame = build_local_frame(
                residue
            )

        except Exception:

            degenerate += 1
            continue

        if not np.all(
            np.isfinite(
                frame
            )
        ):

            degenerate += 1
            continue

        frames[
            index
        ] = frame

        valid_indices.add(
            index
        )

    return {
        "frames": frames,
        "valid_indices": (
            valid_indices
        ),
        "missing_backbone": (
            missing_backbone
        ),
        "degenerate": (
            degenerate
        ),
    }


# =============================================================================
# 12. CA-only topology
# =============================================================================

def build_intra_edges(
    residues,
    radius,
):

    edges = []

    for i in range(
        len(residues)
    ):

        for j in range(
            i + 1,
            len(residues),
        ):

            distance = np.linalg.norm(
                residues[j]["CA"]
                -
                residues[i]["CA"]
            )

            if distance <= radius:

                edges.append(
                    (
                        i,
                        j,
                    )
                )

    return edges


def build_cross_edges(
    residues_a,
    residues_b,
    radius,
):

    edges = []

    for i in range(
        len(residues_a)
    ):

        for j in range(
            len(residues_b)
        ):

            distance = np.linalg.norm(
                residues_b[j]["CA"]
                -
                residues_a[i]["CA"]
            )

            if distance <= radius:

                edges.append(
                    (
                        i,
                        j,
                    )
                )

    return edges


# =============================================================================
# 13. Geometry-valid topology
# =============================================================================

def filter_intra_edges_by_frames(
    edges,
    valid_indices,
):

    return [
        (
            i,
            j,
        )
        for i, j in edges
        if (
            i in valid_indices
            and
            j in valid_indices
        )
    ]


def filter_cross_edges_by_frames(
    edges,
    valid_a,
    valid_b,
):

    return [
        (
            i,
            j,
        )
        for i, j in edges
        if (
            i in valid_a
            and
            j in valid_b
        )
    ]


# =============================================================================
# 14. RBF
# =============================================================================

RBF_CENTERS = np.linspace(
    RBF_MIN,
    RBF_MAX,
    NUM_RBF,
    dtype=np.float64,
)

if NUM_RBF > 1:

    RBF_SPACING = (
        RBF_CENTERS[1]
        -
        RBF_CENTERS[0]
    )

else:

    RBF_SPACING = 1.0

RBF_GAMMA = (
    1.0
    /
    (
        RBF_SPACING ** 2
    )
)


def rbf_encode(
    distance,
):

    return np.exp(
        -RBF_GAMMA
        *
        (
            distance
            -
            RBF_CENTERS
        ) ** 2
    )


# =============================================================================
# 15. Edge geometry
# =============================================================================

def compute_edge_geometry(
    residue_i,
    residue_j,
    frame_i,
    frame_j,
):

    displacement = (
        residue_j["CA"]
        -
        residue_i["CA"]
    )

    distance = np.linalg.norm(
        displacement
    )

    if distance < EPS:
        raise ValueError(
            "Near-zero CA edge distance."
        )

    global_direction = (
        displacement
        /
        distance
    )

    local_direction = (
        frame_i.T
        @
        global_direction
    )

    relative_rotation = (
        frame_i.T
        @
        frame_j
    )

    rbf = rbf_encode(
        distance
    )

    full = np.concatenate(
        [
            rbf,
            local_direction,
            relative_rotation.reshape(
                -1
            ),
        ],
        axis=0,
    )

    return {
        "full": full,
        "direction": (
            local_direction
        ),
        "rotation": (
            relative_rotation
        ),
    }


# =============================================================================
# 16. Geometry collection
# =============================================================================

def compute_intra_geometry(
    residues,
    frames,
    edges,
):

    geometries = []

    for i, j in edges:

        geometries.append(
            compute_edge_geometry(
                residues[i],
                residues[j],
                frames[i],
                frames[j],
            )
        )

    return geometries


def compute_cross_geometry(
    residues_a,
    residues_b,
    frames_a,
    frames_b,
    edges,
):

    geometries = []

    for i, j in edges:

        geometries.append(
            compute_edge_geometry(
                residues_a[i],
                residues_b[j],
                frames_a[i],
                frames_b[j],
            )
        )

    return geometries


# =============================================================================
# 17. Frame numerical statistics
# =============================================================================

def frame_statistics(
    frames,
):

    identity = np.eye(
        3,
        dtype=np.float64,
    )

    max_orth_error = 0.0
    max_det_error = 0.0
    nonfinite = 0

    for frame in frames.values():

        if not np.all(
            np.isfinite(
                frame
            )
        ):

            nonfinite += 1
            continue

        orth_error = np.max(
            np.abs(
                frame.T
                @
                frame
                -
                identity
            )
        )

        det_error = abs(
            np.linalg.det(
                frame
            )
            -
            1.0
        )

        max_orth_error = max(
            max_orth_error,
            float(
                orth_error
            ),
        )

        max_det_error = max(
            max_det_error,
            float(
                det_error
            ),
        )

    return {
        "max_frame_orth_error": (
            max_orth_error
        ),

        "max_frame_det_error": (
            max_det_error
        ),

        "num_nonfinite_frames": (
            nonfinite
        ),
    }


# =============================================================================
# 18. Edge numerical statistics
# =============================================================================

def geometry_statistics(
    geometries,
):

    identity = np.eye(
        3,
        dtype=np.float64,
    )

    num_nonfinite = 0

    max_direction_error = 0.0
    max_rotation_orth_error = 0.0
    max_rotation_det_error = 0.0

    for geometry in geometries:

        full = geometry[
            "full"
        ]

        if not np.all(
            np.isfinite(
                full
            )
        ):

            num_nonfinite += 1
            continue

        direction_error = abs(
            np.linalg.norm(
                geometry[
                    "direction"
                ]
            )
            -
            1.0
        )

        rotation = geometry[
            "rotation"
        ]

        rotation_orth_error = np.max(
            np.abs(
                rotation.T
                @
                rotation
                -
                identity
            )
        )

        rotation_det_error = abs(
            np.linalg.det(
                rotation
            )
            -
            1.0
        )

        max_direction_error = max(
            max_direction_error,
            float(
                direction_error
            ),
        )

        max_rotation_orth_error = max(
            max_rotation_orth_error,
            float(
                rotation_orth_error
            ),
        )

        max_rotation_det_error = max(
            max_rotation_det_error,
            float(
                rotation_det_error
            ),
        )

    return {
        "num_nonfinite_geometry": (
            num_nonfinite
        ),

        "max_direction_norm_error": (
            max_direction_error
        ),

        "max_rotation_orth_error": (
            max_rotation_orth_error
        ),

        "max_rotation_det_error": (
            max_rotation_det_error
        ),
    }


# =============================================================================
# 19. Rigid transformation
# =============================================================================

def transform_residues(
    residues,
    rotation,
    translation,
):

    transformed = []

    for residue in residues:

        new_residue = {
            **residue
        }

        # CA always exists
        new_residue[
            "CA"
        ] = (
            rotation
            @
            residue["CA"]
            +
            translation
        )

        if residue[
            "N"
        ] is not None:

            new_residue[
                "N"
            ] = (
                rotation
                @
                residue["N"]
                +
                translation
            )

        if residue[
            "C"
        ] is not None:

            new_residue[
                "C"
            ] = (
                rotation
                @
                residue["C"]
                +
                translation
            )

        transformed.append(
            new_residue
        )

    return transformed


# =============================================================================
# 20. Geometry comparison
# =============================================================================

def max_geometry_difference(
    original,
    transformed,
):

    if len(original) != len(
        transformed
    ):

        raise ValueError(
            "Geometry list length mismatch."
        )

    max_difference = 0.0

    for geometry_a, geometry_b in zip(
        original,
        transformed,
    ):

        difference = np.max(
            np.abs(
                geometry_a[
                    "full"
                ]
                -
                geometry_b[
                    "full"
                ]
            )
        )

        max_difference = max(
            max_difference,
            float(
                difference
            ),
        )

    return (
        max_difference
    )


# =============================================================================
# 21. Safe statistics
# =============================================================================

def safe_mean(
    values,
):

    if not values:
        return 0.0

    return float(
        np.mean(
            np.asarray(
                values,
                dtype=np.float64,
            )
        )
    )


def safe_median(
    values,
):

    if not values:
        return 0.0

    return float(
        np.median(
            np.asarray(
                values,
                dtype=np.float64,
            )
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
                dtype=np.float64,
            ),
            percentile,
        )
    )


def safe_min(
    values,
):

    if not values:
        return 0.0

    return float(
        np.min(
            np.asarray(
                values,
                dtype=np.float64,
            )
        )
    )


# =============================================================================
# 22. CSV
# =============================================================================

def save_csv(
    rows,
    output_path,
):

    if not rows:
        return

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            rows
        )


# =============================================================================
# 23. Main
# =============================================================================

def main():

    print(
        "=" * 120
    )

    print(
        "PAIR-3D Test4-B: "
        "PPIRef50K Dataset-wide Geometry Validation"
    )

    print(
        "=" * 120
    )

    print(
        f"\nIntra radius : "
        f"{INTRA_RADIUS:.1f} Å"
    )

    print(
        f"Cross radius : "
        f"{CROSS_RADIUS:.1f} Å"
    )

    print(
        f"Geometry dim : "
        f"{NUM_RBF + 3 + 9}"
    )

    # =========================================================================
    # Dataset
    # =========================================================================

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

    sampled_ppis, sample_path = (
        load_sampled_ppis()
    )

    if sampled_ppis is None:

        print(
            "\n[WARNING] Test2/Test3 sample file을 "
            "찾지 못했습니다."
        )

        sampled_ppis = (
            select_evenly_spaced_ids(
                all_ppi_ids,
                NUM_PPI_SAMPLES,
            )
        )

    else:

        print(
            "\n기존 sampled_ppis.txt를 사용합니다."
        )

        print(
            f"{sample_path}"
        )

    print(
        f"\n선택된 PPI 수: "
        f"{len(sampled_ppis)}"
    )

    # =========================================================================
    # Tracking
    # =========================================================================

    rows = []

    missing_files = []
    parse_failures = []
    missing_partner_chains = []
    too_small_ppis = []
    geometry_failures = []

    total_ca_residues = 0
    total_geometry_residues = 0

    total_ca_intra_edges = 0
    total_geometry_intra_edges = 0

    total_ca_cross_edges = 0
    total_geometry_cross_edges = 0

    total_missing_backbone = 0
    total_degenerate_frames = 0

    global_num_nonfinite_geometry = 0

    # =========================================================================
    # Loop
    # =========================================================================

    for index, ppi_id in enumerate(
        sampled_ppis,
        start=1,
    ):

        if (
            index == 1
            or
            index % 50 == 0
            or
            index == len(
                sampled_ppis
            )
        ):

            print(
                f"[{index:4d}/"
                f"{len(sampled_ppis):4d}] "
                f"{ppi_id}"
            )

        # ---------------------------------------------------------------------
        # ID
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

            parse_failures.append(
                (
                    ppi_id,
                    str(error),
                )
            )

            continue

        # ---------------------------------------------------------------------
        # Path
        # ---------------------------------------------------------------------

        try:

            pdb_file = (
                ppi_id_to_pdb_path(
                    ppi_id
                )
            )

        except Exception as error:

            parse_failures.append(
                (
                    ppi_id,
                    f"path: {error}",
                )
            )

            continue

        if not pdb_file.exists():

            missing_files.append(
                ppi_id
            )

            continue

        # ---------------------------------------------------------------------
        # Chains
        # ---------------------------------------------------------------------

        try:

            chains = (
                load_partner_chains(
                    pdb_file,
                    [
                        chain_a,
                        chain_b,
                    ],
                )
            )

        except Exception as error:

            parse_failures.append(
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

            continue

        residues_a = (
            chains[
                chain_a
            ][
                "residues"
            ]
        )

        residues_b = (
            chains[
                chain_b
            ][
                "residues"
            ]
        )

        # Test3와 동일하게 너무 작은 CA chain 제외
        if (
            len(residues_a)
            <
            MIN_CA_RESIDUES_PER_CHAIN
            or
            len(residues_b)
            <
            MIN_CA_RESIDUES_PER_CHAIN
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
        # CA-only topology
        # ---------------------------------------------------------------------

        intra_a_ca = (
            build_intra_edges(
                residues_a,
                INTRA_RADIUS,
            )
        )

        intra_b_ca = (
            build_intra_edges(
                residues_b,
                INTRA_RADIUS,
            )
        )

        cross_ca = (
            build_cross_edges(
                residues_a,
                residues_b,
                CROSS_RADIUS,
            )
        )

        # ---------------------------------------------------------------------
        # Frames
        # ---------------------------------------------------------------------

        frame_result_a = (
            build_frames_with_status(
                residues_a
            )
        )

        frame_result_b = (
            build_frames_with_status(
                residues_b
            )
        )

        frames_a = (
            frame_result_a[
                "frames"
            ]
        )

        frames_b = (
            frame_result_b[
                "frames"
            ]
        )

        valid_a = (
            frame_result_a[
                "valid_indices"
            ]
        )

        valid_b = (
            frame_result_b[
                "valid_indices"
            ]
        )

        # ---------------------------------------------------------------------
        # Geometry-valid topology
        # ---------------------------------------------------------------------

        intra_a_geo = (
            filter_intra_edges_by_frames(
                intra_a_ca,
                valid_a,
            )
        )

        intra_b_geo = (
            filter_intra_edges_by_frames(
                intra_b_ca,
                valid_b,
            )
        )

        cross_geo = (
            filter_cross_edges_by_frames(
                cross_ca,
                valid_a,
                valid_b,
            )
        )

        # ---------------------------------------------------------------------
        # Retention
        # ---------------------------------------------------------------------

        num_ca_residues = (
            len(residues_a)
            +
            len(residues_b)
        )

        num_geo_residues = (
            len(valid_a)
            +
            len(valid_b)
        )

        residue_retention = (
            num_geo_residues
            /
            num_ca_residues
            if num_ca_residues > 0
            else 0.0
        )

        num_ca_intra = (
            len(intra_a_ca)
            +
            len(intra_b_ca)
        )

        num_geo_intra = (
            len(intra_a_geo)
            +
            len(intra_b_geo)
        )

        intra_edge_retention = (
            num_geo_intra
            /
            num_ca_intra
            if num_ca_intra > 0
            else 1.0
        )

        cross_edge_retention = (
            len(cross_geo)
            /
            len(cross_ca)
            if len(cross_ca) > 0
            else 1.0
        )

        # ---------------------------------------------------------------------
        # Original geometry
        # ---------------------------------------------------------------------

        try:

            geometry_intra_a = (
                compute_intra_geometry(
                    residues_a,
                    frames_a,
                    intra_a_geo,
                )
            )

            geometry_intra_b = (
                compute_intra_geometry(
                    residues_b,
                    frames_b,
                    intra_b_geo,
                )
            )

            geometry_cross = (
                compute_cross_geometry(
                    residues_a,
                    residues_b,
                    frames_a,
                    frames_b,
                    cross_geo,
                )
            )

        except Exception as error:

            geometry_failures.append(
                (
                    ppi_id,
                    f"original geometry: {error}",
                )
            )

            continue

        all_geometry = (
            geometry_intra_a
            +
            geometry_intra_b
            +
            geometry_cross
        )

        # ---------------------------------------------------------------------
        # Numerical validity
        # ---------------------------------------------------------------------

        frame_stats_a = (
            frame_statistics(
                frames_a
            )
        )

        frame_stats_b = (
            frame_statistics(
                frames_b
            )
        )

        geometry_stats = (
            geometry_statistics(
                all_geometry
            )
        )

        max_frame_orth_error = max(
            frame_stats_a[
                "max_frame_orth_error"
            ],
            frame_stats_b[
                "max_frame_orth_error"
            ],
        )

        max_frame_det_error = max(
            frame_stats_a[
                "max_frame_det_error"
            ],
            frame_stats_b[
                "max_frame_det_error"
            ],
        )

        # ---------------------------------------------------------------------
        # Global transform
        # ---------------------------------------------------------------------

        transformed_a = (
            transform_residues(
                residues_a,
                GLOBAL_ROTATION,
                GLOBAL_TRANSLATION,
            )
        )

        transformed_b = (
            transform_residues(
                residues_b,
                GLOBAL_ROTATION,
                GLOBAL_TRANSLATION,
            )
        )

        transformed_frame_result_a = (
            build_frames_with_status(
                transformed_a
            )
        )

        transformed_frame_result_b = (
            build_frames_with_status(
                transformed_b
            )
        )

        transformed_frames_a = (
            transformed_frame_result_a[
                "frames"
            ]
        )

        transformed_frames_b = (
            transformed_frame_result_b[
                "frames"
            ]
        )

        # IMPORTANT:
        # topology rebuild 금지.
        # original geometry-valid edge index 그대로 사용.
        try:

            transformed_geometry_intra_a = (
                compute_intra_geometry(
                    transformed_a,
                    transformed_frames_a,
                    intra_a_geo,
                )
            )

            transformed_geometry_intra_b = (
                compute_intra_geometry(
                    transformed_b,
                    transformed_frames_b,
                    intra_b_geo,
                )
            )

            transformed_geometry_cross = (
                compute_cross_geometry(
                    transformed_a,
                    transformed_b,
                    transformed_frames_a,
                    transformed_frames_b,
                    cross_geo,
                )
            )

        except Exception as error:

            geometry_failures.append(
                (
                    ppi_id,
                    f"transformed geometry: {error}",
                )
            )

            continue

        invariance_intra_a = (
            max_geometry_difference(
                geometry_intra_a,
                transformed_geometry_intra_a,
            )
        )

        invariance_intra_b = (
            max_geometry_difference(
                geometry_intra_b,
                transformed_geometry_intra_b,
            )
        )

        invariance_cross = (
            max_geometry_difference(
                geometry_cross,
                transformed_geometry_cross,
            )
        )

        max_invariance_error = max(
            invariance_intra_a,
            invariance_intra_b,
            invariance_cross,
        )

        invariance_pass = (
            max_invariance_error
            <
            INVARIANCE_TOLERANCE
        )

        # ---------------------------------------------------------------------
        # Per-PPI row
        # ---------------------------------------------------------------------

        missing_backbone = (
            frame_result_a[
                "missing_backbone"
            ]
            +
            frame_result_b[
                "missing_backbone"
            ]
        )

        degenerate_frames = (
            frame_result_a[
                "degenerate"
            ]
            +
            frame_result_b[
                "degenerate"
            ]
        )

        row = {
            "ppi_id": ppi_id,

            "pdb_id": pdb_id,

            "chain_A": chain_a,
            "chain_B": chain_b,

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

            "num_CA_A": (
                len(residues_a)
            ),

            "num_CA_B": (
                len(residues_b)
            ),

            "num_valid_frame_A": (
                len(valid_a)
            ),

            "num_valid_frame_B": (
                len(valid_b)
            ),

            "num_missing_backbone": (
                missing_backbone
            ),

            "num_degenerate_frames": (
                degenerate_frames
            ),

            "residue_retention": (
                residue_retention
            ),

            "num_CA_intra_edges": (
                num_ca_intra
            ),

            "num_geometry_intra_edges": (
                num_geo_intra
            ),

            "intra_edge_retention": (
                intra_edge_retention
            ),

            "num_CA_cross_edges": (
                len(cross_ca)
            ),

            "num_geometry_cross_edges": (
                len(cross_geo)
            ),

            "cross_edge_retention": (
                cross_edge_retention
            ),

            "max_frame_orth_error": (
                max_frame_orth_error
            ),

            "max_frame_det_error": (
                max_frame_det_error
            ),

            "num_nonfinite_geometry": (
                geometry_stats[
                    "num_nonfinite_geometry"
                ]
            ),

            "max_direction_norm_error": (
                geometry_stats[
                    "max_direction_norm_error"
                ]
            ),

            "max_rotation_orth_error": (
                geometry_stats[
                    "max_rotation_orth_error"
                ]
            ),

            "max_rotation_det_error": (
                geometry_stats[
                    "max_rotation_det_error"
                ]
            ),

            "invariance_error_intra_A": (
                invariance_intra_a
            ),

            "invariance_error_intra_B": (
                invariance_intra_b
            ),

            "invariance_error_cross": (
                invariance_cross
            ),

            "max_invariance_error": (
                max_invariance_error
            ),

            "invariance_pass": (
                int(
                    invariance_pass
                )
            ),
        }

        rows.append(
            row
        )

        # ---------------------------------------------------------------------
        # Global counters
        # ---------------------------------------------------------------------

        total_ca_residues += (
            num_ca_residues
        )

        total_geometry_residues += (
            num_geo_residues
        )

        total_ca_intra_edges += (
            num_ca_intra
        )

        total_geometry_intra_edges += (
            num_geo_intra
        )

        total_ca_cross_edges += (
            len(cross_ca)
        )

        total_geometry_cross_edges += (
            len(cross_geo)
        )

        total_missing_backbone += (
            missing_backbone
        )

        total_degenerate_frames += (
            degenerate_frames
        )

        global_num_nonfinite_geometry += (
            geometry_stats[
                "num_nonfinite_geometry"
            ]
        )

    # =========================================================================
    # Save per-PPI
    # =========================================================================

    per_ppi_path = (
        RESULT_DIR
        / "geometry_per_ppi.csv"
    )

    save_csv(
        rows,
        per_ppi_path,
    )

    # =========================================================================
    # Summary
    # =========================================================================

    residue_retentions = [
        row[
            "residue_retention"
        ]
        for row in rows
    ]

    intra_retentions = [
        row[
            "intra_edge_retention"
        ]
        for row in rows
    ]

    cross_retentions = [
        row[
            "cross_edge_retention"
        ]
        for row in rows
    ]

    invariance_errors = [
        row[
            "max_invariance_error"
        ]
        for row in rows
    ]

    frame_orth_errors = [
        row[
            "max_frame_orth_error"
        ]
        for row in rows
    ]

    frame_det_errors = [
        row[
            "max_frame_det_error"
        ]
        for row in rows
    ]

    direction_errors = [
        row[
            "max_direction_norm_error"
        ]
        for row in rows
    ]

    rotation_orth_errors = [
        row[
            "max_rotation_orth_error"
        ]
        for row in rows
    ]

    rotation_det_errors = [
        row[
            "max_rotation_det_error"
        ]
        for row in rows
    ]

    invariance_pass_count = sum(
        row[
            "invariance_pass"
        ]
        for row in rows
    )

    # Weighted dataset-wide retention
    weighted_residue_retention = (
        total_geometry_residues
        /
        total_ca_residues
        if total_ca_residues > 0
        else 0.0
    )

    weighted_intra_retention = (
        total_geometry_intra_edges
        /
        total_ca_intra_edges
        if total_ca_intra_edges > 0
        else 1.0
    )

    weighted_cross_retention = (
        total_geometry_cross_edges
        /
        total_ca_cross_edges
        if total_ca_cross_edges > 0
        else 1.0
    )

    summary_row = {
        "num_sampled_ppis": (
            len(sampled_ppis)
        ),

        "num_analyzed_ppis": (
            len(rows)
        ),

        "total_CA_residues": (
            total_ca_residues
        ),

        "total_geometry_residues": (
            total_geometry_residues
        ),

        "total_missing_backbone": (
            total_missing_backbone
        ),

        "total_degenerate_frames": (
            total_degenerate_frames
        ),

        "weighted_residue_retention": (
            weighted_residue_retention
        ),

        "mean_residue_retention": (
            safe_mean(
                residue_retentions
            )
        ),

        "p10_residue_retention": (
            safe_percentile(
                residue_retentions,
                10,
            )
        ),

        "min_residue_retention": (
            safe_min(
                residue_retentions
            )
        ),

        "weighted_intra_edge_retention": (
            weighted_intra_retention
        ),

        "mean_intra_edge_retention": (
            safe_mean(
                intra_retentions
            )
        ),

        "p10_intra_edge_retention": (
            safe_percentile(
                intra_retentions,
                10,
            )
        ),

        "min_intra_edge_retention": (
            safe_min(
                intra_retentions
            )
        ),

        "weighted_cross_edge_retention": (
            weighted_cross_retention
        ),

        "mean_cross_edge_retention": (
            safe_mean(
                cross_retentions
            )
        ),

        "p10_cross_edge_retention": (
            safe_percentile(
                cross_retentions,
                10,
            )
        ),

        "min_cross_edge_retention": (
            safe_min(
                cross_retentions
            )
        ),

        "total_nonfinite_geometry": (
            global_num_nonfinite_geometry
        ),

        "max_frame_orth_error": (
            max(
                frame_orth_errors,
                default=0.0,
            )
        ),

        "max_frame_det_error": (
            max(
                frame_det_errors,
                default=0.0,
            )
        ),

        "max_direction_norm_error": (
            max(
                direction_errors,
                default=0.0,
            )
        ),

        "max_rotation_orth_error": (
            max(
                rotation_orth_errors,
                default=0.0,
            )
        ),

        "max_rotation_det_error": (
            max(
                rotation_det_errors,
                default=0.0,
            )
        ),

        "max_global_invariance_error": (
            max(
                invariance_errors,
                default=0.0,
            )
        ),

        "p95_global_invariance_error": (
            safe_percentile(
                invariance_errors,
                95,
            )
        ),

        "invariance_pass_fraction": (
            invariance_pass_count
            /
            len(rows)
            if rows
            else 0.0
        ),
    }

    summary_path = (
        RESULT_DIR
        / "geometry_summary.csv"
    )

    save_csv(
        [
            summary_row
        ],
        summary_path,
    )

    # =========================================================================
    # Low-retention examples
    # =========================================================================

    lowest_residue = sorted(
        rows,
        key=lambda row: (
            row[
                "residue_retention"
            ]
        ),
    )[:10]

    lowest_cross = sorted(
        rows,
        key=lambda row: (
            row[
                "cross_edge_retention"
            ]
        ),
    )[:10]

    # =========================================================================
    # Terminal output
    # =========================================================================

    print(
        "\n"
        + "=" * 120
    )

    print(
        "Backbone / Topology Retention"
    )

    print(
        "=" * 120
    )

    print(
        f"\nCA residues              : "
        f"{total_ca_residues}"
    )

    print(
        f"Valid-frame residues     : "
        f"{total_geometry_residues}"
    )

    print(
        f"Missing backbone         : "
        f"{total_missing_backbone}"
    )

    print(
        f"Degenerate frames        : "
        f"{total_degenerate_frames}"
    )

    print(
        "\nResidue retention"
    )

    print(
        f"  weighted : "
        f"{weighted_residue_retention * 100:.4f}%"
    )

    print(
        f"  mean PPI : "
        f"{safe_mean(residue_retentions) * 100:.4f}%"
    )

    print(
        f"  P10      : "
        f"{safe_percentile(residue_retentions, 10) * 100:.4f}%"
    )

    print(
        f"  minimum  : "
        f"{safe_min(residue_retentions) * 100:.4f}%"
    )

    print(
        "\nIntra-edge retention"
    )

    print(
        f"  weighted : "
        f"{weighted_intra_retention * 100:.4f}%"
    )

    print(
        f"  mean PPI : "
        f"{safe_mean(intra_retentions) * 100:.4f}%"
    )

    print(
        f"  P10      : "
        f"{safe_percentile(intra_retentions, 10) * 100:.4f}%"
    )

    print(
        f"  minimum  : "
        f"{safe_min(intra_retentions) * 100:.4f}%"
    )

    print(
        "\nCross-edge retention"
    )

    print(
        f"  weighted : "
        f"{weighted_cross_retention * 100:.4f}%"
    )

    print(
        f"  mean PPI : "
        f"{safe_mean(cross_retentions) * 100:.4f}%"
    )

    print(
        f"  P10      : "
        f"{safe_percentile(cross_retentions, 10) * 100:.4f}%"
    )

    print(
        f"  minimum  : "
        f"{safe_min(cross_retentions) * 100:.4f}%"
    )

    # =========================================================================
    # Numerical
    # =========================================================================

    print(
        "\n"
        + "=" * 120
    )

    print(
        "Geometry Numerical Validity"
    )

    print(
        "=" * 120
    )

    print(
        f"\nNon-finite geometry          : "
        f"{global_num_nonfinite_geometry}"
    )

    print(
        f"Max frame orth error         : "
        f"{summary_row['max_frame_orth_error']:.8e}"
    )

    print(
        f"Max frame determinant error  : "
        f"{summary_row['max_frame_det_error']:.8e}"
    )

    print(
        f"Max direction norm error     : "
        f"{summary_row['max_direction_norm_error']:.8e}"
    )

    print(
        f"Max rotation orth error      : "
        f"{summary_row['max_rotation_orth_error']:.8e}"
    )

    print(
        f"Max rotation det error       : "
        f"{summary_row['max_rotation_det_error']:.8e}"
    )

    # =========================================================================
    # Invariance
    # =========================================================================

    print(
        "\n"
        + "=" * 120
    )

    print(
        "Global Rigid-Transform Invariance"
    )

    print(
        "=" * 120
    )

    print(
        f"\nTolerance              : "
        f"{INVARIANCE_TOLERANCE:.8e}"
    )

    print(
        f"Maximum error          : "
        f"{summary_row['max_global_invariance_error']:.8e}"
    )

    print(
        f"P95 error              : "
        f"{summary_row['p95_global_invariance_error']:.8e}"
    )

    print(
        f"PASS fraction          : "
        f"{summary_row['invariance_pass_fraction'] * 100:.4f}%"
    )

    # =========================================================================
    # Low-retention cases
    # =========================================================================

    print(
        "\n"
        + "=" * 120
    )

    print(
        "Lowest Residue Retention PPIs"
    )

    print(
        "=" * 120
    )

    for row in lowest_residue:

        print(
            f"{row['ppi_id']:20s} "
            f"residue={row['residue_retention'] * 100:7.2f}% "
            f"missing={row['num_missing_backbone']:3d} "
            f"degenerate={row['num_degenerate_frames']:3d}"
        )

    print(
        "\n"
        + "=" * 120
    )

    print(
        "Lowest Cross-edge Retention PPIs"
    )

    print(
        "=" * 120
    )

    for row in lowest_cross:

        print(
            f"{row['ppi_id']:20s} "
            f"cross={row['cross_edge_retention'] * 100:7.2f}% "
            f"CA_edges={row['num_CA_cross_edges']:4d} "
            f"geo_edges={row['num_geometry_cross_edges']:4d}"
        )

    # =========================================================================
    # Dataset/path sanity
    # =========================================================================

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
        f"\nPPIRef50K whole PPI     : "
        f"{len(all_ppi_ids)}"
    )

    print(
        f"Sampled PPI             : "
        f"{len(sampled_ppis)}"
    )

    print(
        f"Analyzed PPI            : "
        f"{len(rows)}"
    )

    print(
        f"Missing PDB             : "
        f"{len(missing_files)}"
    )

    print(
        f"Parse/path failure      : "
        f"{len(parse_failures)}"
    )

    print(
        f"Missing partner chain   : "
        f"{len(missing_partner_chains)}"
    )

    print(
        f"Too-small PPI           : "
        f"{len(too_small_ppis)}"
    )

    print(
        f"Geometry failure        : "
        f"{len(geometry_failures)}"
    )

    if too_small_ppis:

        print(
            "\nToo-small PPI examples:"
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

    if geometry_failures:

        print(
            "\nGeometry failure examples:"
        )

        for (
            ppi_id,
            error,
        ) in geometry_failures[:10]:

            print(
                f"  {ppi_id}: {error}"
            )

    # =========================================================================
    # Final verdict
    # =========================================================================

    numerical_pass = (
        global_num_nonfinite_geometry
        ==
        0
        and
        summary_row[
            "max_frame_orth_error"
        ]
        <
        INVARIANCE_TOLERANCE
        and
        summary_row[
            "max_frame_det_error"
        ]
        <
        INVARIANCE_TOLERANCE
        and
        summary_row[
            "max_direction_norm_error"
        ]
        <
        INVARIANCE_TOLERANCE
        and
        summary_row[
            "max_rotation_orth_error"
        ]
        <
        INVARIANCE_TOLERANCE
        and
        summary_row[
            "max_rotation_det_error"
        ]
        <
        INVARIANCE_TOLERANCE
    )

    invariance_pass = (
        summary_row[
            "invariance_pass_fraction"
        ]
        ==
        1.0
    )

    print(
        "\n"
        + "=" * 120
    )

    print(
        "TEST4-B FINAL VERDICT"
    )

    print(
        "=" * 120
    )

    print(
        f"\nNumerical validity      : "
        f"{'PASS' if numerical_pass else 'FAIL'}"
    )

    print(
        f"Global SE(3) invariance : "
        f"{'PASS' if invariance_pass else 'FAIL'}"
    )

    print(
        "\nData completeness:"
    )

    print(
        f"  residue retention     : "
        f"{weighted_residue_retention * 100:.4f}%"
    )

    print(
        f"  intra-edge retention  : "
        f"{weighted_intra_retention * 100:.4f}%"
    )

    print(
        f"  cross-edge retention  : "
        f"{weighted_cross_retention * 100:.4f}%"
    )

    print(
        "\n※ Data completeness는 이번 단계에서 "
        "임의의 PASS/FAIL threshold를 두지 않습니다."
    )

    print(
        "   실제 retention distribution을 보고 "
        "missing-backbone 처리 정책을 결정합니다."
    )

    print(
        "\nOutput:"
    )

    print(
        f"  {per_ppi_path}"
    )

    print(
        f"  {summary_path}"
    )


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    main()