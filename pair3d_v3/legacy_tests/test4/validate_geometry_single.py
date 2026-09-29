"""
validate_geometry_single.py

PAIR-3D Test4-A
Single-PPI Geometry Feature Validation
===============================================================================

목적
-------------------------------------------------------------------------------

PAIR-3D graph edge에 사용할 geometric feature를 실제 모델 학습 전에
검증한다.

현재 provisional topology:

    intra-chain:
        Cα distance <= 8 Å

    cross-chain:
        Cα distance <= 10 Å


Geometry feature:

    g_ij = [
        RBF(d_ij),          # 16
        local_direction,    # 3
        relative_rotation,  # 9
    ]

총 geometry dimension:

    16 + 3 + 9 = 28


Residue local frame
-------------------------------------------------------------------------------

각 residue의 backbone N, Cα, C를 이용한다.

    e1 = normalize(C - Cα)

    v  = N - Cα

    e2 = normalize(
        v - (v · e1)e1
    )

    e3 = e1 × e2

    O_i = [e1, e2, e3]

O_i는 3 x 3 right-handed orthonormal local frame이다.


Edge geometry
-------------------------------------------------------------------------------

Distance:

    d_ij = ||x_j - x_i||

Local relative direction:

    u_ij = (x_j - x_i) / d_ij

    q_ij = O_i^T u_ij

Relative orientation:

    R_ij = O_i^T O_j


Test 1: Numerical validity
-------------------------------------------------------------------------------

확인:

    - NaN / Inf 없음
    - local frame orthogonality
    - det(O_i) ≈ +1
    - direction norm ≈ 1
    - relative rotation orthogonality
    - det(R_ij) ≈ +1


Test 2: Global rigid-transform invariance
-------------------------------------------------------------------------------

모든 residue에 동일한

    x' = Qx + t

를 적용한다.

고정된 edge index에 대해:

    g'_ij ≈ g_ij

이어야 한다.


Test 3: Partner-only rigid-transform sensitivity
-------------------------------------------------------------------------------

Chain A는 고정하고 Chain B만

    x'_B = Q_B x_B + t_B

로 이동한다.

중요:

    topology는 rebuild하지 않는다.
    원래 edge index를 그대로 사용한다.

기대 결과:

    A intra geometry:
        unchanged

    B intra geometry:
        unchanged

    cross geometry:
        changed

Cross geometry에서는 다음을 따로 확인한다.

    - RBF difference
    - direction difference
    - orientation difference


입력
-------------------------------------------------------------------------------

3hch_A_B.pdb

반드시 project-relative path를 사용한다.
"""

from pathlib import Path
import math

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa


# =============================================================================
# 1. Project path
# =============================================================================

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


# =============================================================================
# 2. Configuration
# =============================================================================

CHAIN_A = "A"
CHAIN_B = "B"

INTRA_RADIUS = 8.0
CROSS_RADIUS = 10.0

NUM_RBF = 16

# Test3의 cross radius와 충분히 일관된 범위를 사용한다.
RBF_MIN = 0.0
RBF_MAX = 20.0

EPS = 1e-8

INVARIANCE_TOLERANCE = 1e-4


# =============================================================================
# 3. Basic geometry utilities
# =============================================================================

def normalize(vector):
    """
    3D vector normalization.
    """

    norm = np.linalg.norm(vector)

    if norm < EPS:
        raise ValueError(
            "Zero or near-zero vector cannot be normalized."
        )

    return vector / norm


def rotation_matrix_from_axis_angle(
    axis,
    angle_degrees,
):
    """
    Rodrigues formula를 사용해 3D rotation matrix 생성.
    """

    axis = normalize(
        np.asarray(
            axis,
            dtype=np.float64,
        )
    )

    angle = math.radians(
        angle_degrees
    )

    x, y, z = axis

    c = math.cos(angle)
    s = math.sin(angle)
    one_minus_c = 1.0 - c

    rotation = np.array(
        [
            [
                c + x * x * one_minus_c,
                x * y * one_minus_c - z * s,
                x * z * one_minus_c + y * s,
            ],
            [
                y * x * one_minus_c + z * s,
                c + y * y * one_minus_c,
                y * z * one_minus_c - x * s,
            ],
            [
                z * x * one_minus_c - y * s,
                z * y * one_minus_c + x * s,
                c + z * z * one_minus_c,
            ],
        ],
        dtype=np.float64,
    )

    return rotation


# =============================================================================
# 4. PDB residue loading
# =============================================================================

def load_chain_residues(
    pdb_file,
    target_chain_ids,
):
    """
    N, CA, C가 모두 존재하는 amino-acid residue만 사용한다.

    반환:
        dict[
            chain_id
        ] -> list of residue dictionaries
    """

    if not pdb_file.exists():
        raise FileNotFoundError(
            f"PDB file not found:\n{pdb_file}"
        )

    parser = PDBParser(
        QUIET=True
    )

    structure = parser.get_structure(
        pdb_file.stem,
        str(pdb_file),
    )

    model = structure[0]

    chains = {}

    for chain_id in target_chain_ids:

        if chain_id not in model:
            raise KeyError(
                f"Chain {chain_id} not found in "
                f"{pdb_file}"
            )

        chain = model[
            chain_id
        ]

        residues = []

        for residue in chain:

            if not is_aa(
                residue,
                standard=False,
            ):
                continue

            required_atoms = [
                "N",
                "CA",
                "C",
            ]

            if not all(
                atom_name in residue
                for atom_name in required_atoms
            ):
                continue

            residues.append(
                {
                    "chain_id": chain_id,

                    "res_name": (
                        residue.resname
                    ),

                    "res_seq": int(
                        residue.id[1]
                    ),

                    "ins_code": (
                        residue.id[2].strip()
                    ),

                    "N": (
                        residue["N"]
                        .coord
                        .astype(np.float64)
                    ),

                    "CA": (
                        residue["CA"]
                        .coord
                        .astype(np.float64)
                    ),

                    "C": (
                        residue["C"]
                        .coord
                        .astype(np.float64)
                    ),
                }
            )

        chains[
            chain_id
        ] = residues

    return chains


# =============================================================================
# 5. Residue local frame
# =============================================================================

def build_local_frame(
    residue,
):
    """
    Backbone N-CA-C 기반 right-handed local frame.

        e1 = normalize(C - CA)

        v = N - CA

        e2 = normalize(
            v - projection_on_e1
        )

        e3 = normalize(e1 x e2)

        O = [e1, e2, e3]

    각 basis vector가 column이다.
    """

    n = residue["N"]
    ca = residue["CA"]
    c = residue["C"]

    e1 = normalize(
        c - ca
    )

    v = (
        n - ca
    )

    projection = (
        np.dot(
            v,
            e1,
        )
        *
        e1
    )

    e2_raw = (
        v
        -
        projection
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

    # numerical cleanup:
    # e3 × e1을 사용하여 e2를 다시 정의하면
    # orthogonality가 더 안정적이다.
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


def build_all_frames(
    residues,
):
    """
    residue list에 대해 local frame 생성.
    """

    frames = []

    for residue in residues:

        frame = build_local_frame(
            residue
        )

        frames.append(
            frame
        )

    return np.stack(
        frames,
        axis=0,
    )


# =============================================================================
# 6. Topology construction
# =============================================================================

def build_intra_edges(
    residues,
    radius,
):
    """
    Unique undirected residue pair:

        i < j

    CA distance <= radius
    """

    coords = np.stack(
        [
            residue["CA"]
            for residue in residues
        ],
        axis=0,
    )

    num_residues = len(
        residues
    )

    edges = []

    for i in range(
        num_residues
    ):

        for j in range(
            i + 1,
            num_residues,
        ):

            distance = np.linalg.norm(
                coords[j]
                -
                coords[i]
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
    """
    Unique A-B residue pairs.
    """

    coords_a = np.stack(
        [
            residue["CA"]
            for residue in residues_a
        ],
        axis=0,
    )

    coords_b = np.stack(
        [
            residue["CA"]
            for residue in residues_b
        ],
        axis=0,
    )

    edges = []

    for i in range(
        len(residues_a)
    ):

        for j in range(
            len(residues_b)
        ):

            distance = np.linalg.norm(
                coords_b[j]
                -
                coords_a[i]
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
# 7. Distance RBF
# =============================================================================

def rbf_encode(
    distance,
):
    """
    Gaussian RBF distance encoding.

    NUM_RBF개의 center를
    [RBF_MIN, RBF_MAX] 구간에 균등 배치한다.

    gamma는 center spacing을 기준으로 설정한다.
    """

    centers = np.linspace(
        RBF_MIN,
        RBF_MAX,
        NUM_RBF,
        dtype=np.float64,
    )

    if NUM_RBF > 1:

        spacing = (
            centers[1]
            -
            centers[0]
        )

    else:

        spacing = 1.0

    gamma = (
        1.0
        /
        (
            spacing ** 2
        )
    )

    rbf = np.exp(
        -gamma
        *
        (
            distance
            -
            centers
        ) ** 2
    )

    return rbf


# =============================================================================
# 8. Edge geometry
# =============================================================================

def compute_edge_geometry(
    residue_i,
    residue_j,
    frame_i,
    frame_j,
):
    """
    Directed geometry i -> j.

    반환:
        distance
        rbf         [16]
        direction   [3]
        orientation [9]
        full        [28]
    """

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
            "Edge has near-zero CA distance."
        )

    global_direction = (
        displacement
        /
        distance
    )

    # -------------------------------------------------------------------------
    # Direction expressed in source residue i local frame
    # -------------------------------------------------------------------------

    local_direction = (
        frame_i.T
        @
        global_direction
    )

    # -------------------------------------------------------------------------
    # Relative orientation
    # -------------------------------------------------------------------------

    relative_rotation = (
        frame_i.T
        @
        frame_j
    )

    # -------------------------------------------------------------------------
    # RBF
    # -------------------------------------------------------------------------

    rbf = rbf_encode(
        distance
    )

    orientation_flat = (
        relative_rotation.reshape(
            -1
        )
    )

    full = np.concatenate(
        [
            rbf,
            local_direction,
            orientation_flat,
        ],
        axis=0,
    )

    return {
        "distance": float(
            distance
        ),

        "rbf": rbf,

        "direction": (
            local_direction
        ),

        "orientation": (
            orientation_flat
        ),

        "orientation_matrix": (
            relative_rotation
        ),

        "full": full,
    }


# =============================================================================
# 9. Edge set geometry
# =============================================================================

def compute_intra_geometry(
    residues,
    frames,
    edges,
):
    """
    topology는 고정된 edge list를 사용한다.
    """

    geometries = []

    for i, j in edges:

        geometry = (
            compute_edge_geometry(
                residues[i],
                residues[j],
                frames[i],
                frames[j],
            )
        )

        geometries.append(
            geometry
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

        geometry = (
            compute_edge_geometry(
                residues_a[i],
                residues_b[j],
                frames_a[i],
                frames_b[j],
            )
        )

        geometries.append(
            geometry
        )

    return geometries


# =============================================================================
# 10. Rigid transformation
# =============================================================================

def transform_residues(
    residues,
    rotation,
    translation,
):
    """
    모든 backbone atom에

        x' = Qx + t

    적용.

    원본 residue dictionary는 수정하지 않는다.
    """

    transformed = []

    for residue in residues:

        new_residue = {
            **residue
        }

        for atom_name in [
            "N",
            "CA",
            "C",
        ]:

            coordinate = (
                residue[
                    atom_name
                ]
            )

            new_residue[
                atom_name
            ] = (
                rotation
                @
                coordinate
                +
                translation
            )

        transformed.append(
            new_residue
        )

    return transformed


# =============================================================================
# 11. Numerical validation
# =============================================================================

def validate_frames(
    frames,
):
    """
    frame orthogonality / determinant 확인.
    """

    identity = np.eye(
        3,
        dtype=np.float64,
    )

    orthogonality_errors = []
    determinant_errors = []

    for frame in frames:

        gram = (
            frame.T
            @
            frame
        )

        orthogonality_errors.append(
            float(
                np.max(
                    np.abs(
                        gram
                        -
                        identity
                    )
                )
            )
        )

        determinant_errors.append(
            float(
                abs(
                    np.linalg.det(
                        frame
                    )
                    -
                    1.0
                )
            )
        )

    return {
        "max_orthogonality_error": (
            max(
                orthogonality_errors,
                default=0.0,
            )
        ),

        "max_determinant_error": (
            max(
                determinant_errors,
                default=0.0,
            )
        ),
    }


def validate_edge_geometries(
    geometries,
):
    """
    edge geometry의 numerical validity 확인.
    """

    identity = np.eye(
        3,
        dtype=np.float64,
    )

    direction_norm_errors = []
    rotation_orthogonality_errors = []
    rotation_determinant_errors = []

    num_nonfinite = 0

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

        direction = geometry[
            "direction"
        ]

        direction_norm_errors.append(
            abs(
                np.linalg.norm(
                    direction
                )
                -
                1.0
            )
        )

        rotation = geometry[
            "orientation_matrix"
        ]

        gram = (
            rotation.T
            @
            rotation
        )

        rotation_orthogonality_errors.append(
            float(
                np.max(
                    np.abs(
                        gram
                        -
                        identity
                    )
                )
            )
        )

        rotation_determinant_errors.append(
            float(
                abs(
                    np.linalg.det(
                        rotation
                    )
                    -
                    1.0
                )
            )
        )

    return {
        "num_edges": (
            len(
                geometries
            )
        ),

        "num_nonfinite": (
            num_nonfinite
        ),

        "max_direction_norm_error": (
            max(
                direction_norm_errors,
                default=0.0,
            )
        ),

        "max_rotation_orthogonality_error": (
            max(
                rotation_orthogonality_errors,
                default=0.0,
            )
        ),

        "max_rotation_determinant_error": (
            max(
                rotation_determinant_errors,
                default=0.0,
            )
        ),
    }


# =============================================================================
# 12. Geometry difference
# =============================================================================

def compare_geometry_sets(
    original,
    transformed,
):
    """
    동일한 fixed topology에 대해 geometry 차이를 계산한다.
    """

    if len(original) != len(
        transformed
    ):
        raise ValueError(
            "Geometry set sizes differ."
        )

    if len(original) == 0:

        return {
            "max_full_diff": 0.0,
            "mean_full_diff": 0.0,

            "max_rbf_diff": 0.0,
            "mean_rbf_diff": 0.0,

            "max_direction_diff": 0.0,
            "mean_direction_diff": 0.0,

            "max_orientation_diff": 0.0,
            "mean_orientation_diff": 0.0,
        }

    full_diffs = []
    rbf_diffs = []
    direction_diffs = []
    orientation_diffs = []

    for geometry_a, geometry_b in zip(
        original,
        transformed,
    ):

        full_diffs.append(
            np.max(
                np.abs(
                    geometry_a["full"]
                    -
                    geometry_b["full"]
                )
            )
        )

        rbf_diffs.append(
            np.max(
                np.abs(
                    geometry_a["rbf"]
                    -
                    geometry_b["rbf"]
                )
            )
        )

        direction_diffs.append(
            np.max(
                np.abs(
                    geometry_a["direction"]
                    -
                    geometry_b["direction"]
                )
            )
        )

        orientation_diffs.append(
            np.max(
                np.abs(
                    geometry_a["orientation"]
                    -
                    geometry_b["orientation"]
                )
            )
        )

    return {
        "max_full_diff": float(
            np.max(
                full_diffs
            )
        ),

        "mean_full_diff": float(
            np.mean(
                full_diffs
            )
        ),

        "max_rbf_diff": float(
            np.max(
                rbf_diffs
            )
        ),

        "mean_rbf_diff": float(
            np.mean(
                rbf_diffs
            )
        ),

        "max_direction_diff": float(
            np.max(
                direction_diffs
            )
        ),

        "mean_direction_diff": float(
            np.mean(
                direction_diffs
            )
        ),

        "max_orientation_diff": float(
            np.max(
                orientation_diffs
            )
        ),

        "mean_orientation_diff": float(
            np.mean(
                orientation_diffs
            )
        ),
    }


# =============================================================================
# 13. Pretty printing
# =============================================================================

def print_difference(
    title,
    result,
):

    print(
        f"\n{title}"
    )

    print(
        "-" * 80
    )

    print(
        f"Full geometry"
        f"       max={result['max_full_diff']:.8e}"
        f"  mean={result['mean_full_diff']:.8e}"
    )

    print(
        f"RBF"
        f"                 max={result['max_rbf_diff']:.8e}"
        f"  mean={result['mean_rbf_diff']:.8e}"
    )

    print(
        f"Direction"
        f"           max={result['max_direction_diff']:.8e}"
        f"  mean={result['mean_direction_diff']:.8e}"
    )

    print(
        f"Orientation"
        f"         max={result['max_orientation_diff']:.8e}"
        f"  mean={result['mean_orientation_diff']:.8e}"
    )


# =============================================================================
# 14. Main
# =============================================================================

def main():

    print(
        "=" * 100
    )

    print(
        "PAIR-3D Test4-A: "
        "Single-PPI Geometry Feature Validation"
    )

    print(
        "=" * 100
    )

    print(
        f"\nPDB:\n{pdb_path}"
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
    # Load
    # =========================================================================

    chains = (
        load_chain_residues(
            pdb_path,
            [
                CHAIN_A,
                CHAIN_B,
            ],
        )
    )

    residues_a = chains[
        CHAIN_A
    ]

    residues_b = chains[
        CHAIN_B
    ]

    print(
        "\nResidues"
    )

    print(
        "-" * 80
    )

    print(
        f"Chain A: "
        f"{len(residues_a)}"
    )

    print(
        f"Chain B: "
        f"{len(residues_b)}"
    )

    # =========================================================================
    # Local frames
    # =========================================================================

    frames_a = (
        build_all_frames(
            residues_a
        )
    )

    frames_b = (
        build_all_frames(
            residues_b
        )
    )

    # =========================================================================
    # Fixed topology
    # =========================================================================

    intra_edges_a = (
        build_intra_edges(
            residues_a,
            INTRA_RADIUS,
        )
    )

    intra_edges_b = (
        build_intra_edges(
            residues_b,
            INTRA_RADIUS,
        )
    )

    cross_edges = (
        build_cross_edges(
            residues_a,
            residues_b,
            CROSS_RADIUS,
        )
    )

    print(
        "\nFixed topology"
    )

    print(
        "-" * 80
    )

    print(
        f"A intra edges : "
        f"{len(intra_edges_a)}"
    )

    print(
        f"B intra edges : "
        f"{len(intra_edges_b)}"
    )

    print(
        f"Cross edges   : "
        f"{len(cross_edges)}"
    )

    # =========================================================================
    # Original geometry
    # =========================================================================

    geometry_a = (
        compute_intra_geometry(
            residues_a,
            frames_a,
            intra_edges_a,
        )
    )

    geometry_b = (
        compute_intra_geometry(
            residues_b,
            frames_b,
            intra_edges_b,
        )
    )

    geometry_cross = (
        compute_cross_geometry(
            residues_a,
            residues_b,
            frames_a,
            frames_b,
            cross_edges,
        )
    )

    # =========================================================================
    # Test 1: numerical validity
    # =========================================================================

    print(
        "\n"
        + "=" * 100
    )

    print(
        "TEST 1: Numerical Validity"
    )

    print(
        "=" * 100
    )

    frame_validation_a = (
        validate_frames(
            frames_a
        )
    )

    frame_validation_b = (
        validate_frames(
            frames_b
        )
    )

    print(
        "\nLocal frame validation"
    )

    print(
        "-" * 80
    )

    print(
        "Chain A "
        f"orthogonality error = "
        f"{frame_validation_a['max_orthogonality_error']:.8e}"
    )

    print(
        "Chain A "
        f"determinant error   = "
        f"{frame_validation_a['max_determinant_error']:.8e}"
    )

    print(
        "Chain B "
        f"orthogonality error = "
        f"{frame_validation_b['max_orthogonality_error']:.8e}"
    )

    print(
        "Chain B "
        f"determinant error   = "
        f"{frame_validation_b['max_determinant_error']:.8e}"
    )

    validation_a = (
        validate_edge_geometries(
            geometry_a
        )
    )

    validation_b = (
        validate_edge_geometries(
            geometry_b
        )
    )

    validation_cross = (
        validate_edge_geometries(
            geometry_cross
        )
    )

    for name, validation in [
        (
            "A intra",
            validation_a,
        ),
        (
            "B intra",
            validation_b,
        ),
        (
            "Cross",
            validation_cross,
        ),
    ]:

        print(
            f"\n{name}"
        )

        print(
            "-" * 80
        )

        print(
            f"Edges                         : "
            f"{validation['num_edges']}"
        )

        print(
            f"Non-finite                    : "
            f"{validation['num_nonfinite']}"
        )

        print(
            f"Direction norm error          : "
            f"{validation['max_direction_norm_error']:.8e}"
        )

        print(
            f"Rotation orthogonality error  : "
            f"{validation['max_rotation_orthogonality_error']:.8e}"
        )

        print(
            f"Rotation determinant error    : "
            f"{validation['max_rotation_determinant_error']:.8e}"
        )

    # =========================================================================
    # Test 2: global rigid transformation
    # =========================================================================

    print(
        "\n"
        + "=" * 100
    )

    print(
        "TEST 2: Global Rigid-Transform Invariance"
    )

    print(
        "=" * 100
    )

    global_rotation = (
        rotation_matrix_from_axis_angle(
            axis=[
                1.0,
                2.0,
                3.0,
            ],
            angle_degrees=57.0,
        )
    )

    global_translation = np.array(
        [
            13.0,
            -7.0,
            5.0,
        ],
        dtype=np.float64,
    )

    transformed_a = (
        transform_residues(
            residues_a,
            global_rotation,
            global_translation,
        )
    )

    transformed_b = (
        transform_residues(
            residues_b,
            global_rotation,
            global_translation,
        )
    )

    transformed_frames_a = (
        build_all_frames(
            transformed_a
        )
    )

    transformed_frames_b = (
        build_all_frames(
            transformed_b
        )
    )

    # topology rebuild 금지.
    # original edge indices 그대로 사용한다.

    transformed_geometry_a = (
        compute_intra_geometry(
            transformed_a,
            transformed_frames_a,
            intra_edges_a,
        )
    )

    transformed_geometry_b = (
        compute_intra_geometry(
            transformed_b,
            transformed_frames_b,
            intra_edges_b,
        )
    )

    transformed_geometry_cross = (
        compute_cross_geometry(
            transformed_a,
            transformed_b,
            transformed_frames_a,
            transformed_frames_b,
            cross_edges,
        )
    )

    global_diff_a = (
        compare_geometry_sets(
            geometry_a,
            transformed_geometry_a,
        )
    )

    global_diff_b = (
        compare_geometry_sets(
            geometry_b,
            transformed_geometry_b,
        )
    )

    global_diff_cross = (
        compare_geometry_sets(
            geometry_cross,
            transformed_geometry_cross,
        )
    )

    print_difference(
        "A intra",
        global_diff_a,
    )

    print_difference(
        "B intra",
        global_diff_b,
    )

    print_difference(
        "Cross",
        global_diff_cross,
    )

    global_max_difference = max(
        global_diff_a[
            "max_full_diff"
        ],
        global_diff_b[
            "max_full_diff"
        ],
        global_diff_cross[
            "max_full_diff"
        ],
    )

    global_invariance_pass = (
        global_max_difference
        <
        INVARIANCE_TOLERANCE
    )

    print(
        "\nGlobal invariance:"
    )

    print(
        f"  max difference = "
        f"{global_max_difference:.8e}"
    )

    print(
        f"  tolerance      = "
        f"{INVARIANCE_TOLERANCE:.8e}"
    )

    print(
        f"  result         = "
        f"{'PASS' if global_invariance_pass else 'FAIL'}"
    )

    # =========================================================================
    # Test 3: partner-only transformation
    # =========================================================================

    print(
        "\n"
        + "=" * 100
    )

    print(
        "TEST 3: Partner-only Rigid-Transform Sensitivity"
    )

    print(
        "=" * 100
    )

    partner_rotation = (
        rotation_matrix_from_axis_angle(
            axis=[
                0.5,
                1.0,
                -0.7,
            ],
            angle_degrees=60.0,
        )
    )

    partner_translation = np.array(
        [
            5.0,
            3.0,
            -4.0,
        ],
        dtype=np.float64,
    )

    # Chain A unchanged
    partner_a = residues_a

    # Chain B transformed
    partner_b = (
        transform_residues(
            residues_b,
            partner_rotation,
            partner_translation,
        )
    )

    partner_frames_a = frames_a

    partner_frames_b = (
        build_all_frames(
            partner_b
        )
    )

    # -------------------------------------------------------------------------
    # IMPORTANT:
    # topology는 절대 rebuild하지 않는다.
    # -------------------------------------------------------------------------

    partner_geometry_a = (
        compute_intra_geometry(
            partner_a,
            partner_frames_a,
            intra_edges_a,
        )
    )

    partner_geometry_b = (
        compute_intra_geometry(
            partner_b,
            partner_frames_b,
            intra_edges_b,
        )
    )

    partner_geometry_cross = (
        compute_cross_geometry(
            partner_a,
            partner_b,
            partner_frames_a,
            partner_frames_b,
            cross_edges,
        )
    )

    partner_diff_a = (
        compare_geometry_sets(
            geometry_a,
            partner_geometry_a,
        )
    )

    partner_diff_b = (
        compare_geometry_sets(
            geometry_b,
            partner_geometry_b,
        )
    )

    partner_diff_cross = (
        compare_geometry_sets(
            geometry_cross,
            partner_geometry_cross,
        )
    )

    print_difference(
        "A intra",
        partner_diff_a,
    )

    print_difference(
        "B intra",
        partner_diff_b,
    )

    print_difference(
        "Cross",
        partner_diff_cross,
    )

    intra_partner_max = max(
        partner_diff_a[
            "max_full_diff"
        ],
        partner_diff_b[
            "max_full_diff"
        ],
    )

    cross_partner_change = (
        partner_diff_cross[
            "max_full_diff"
        ]
    )

    intra_invariance_pass = (
        intra_partner_max
        <
        INVARIANCE_TOLERANCE
    )

    cross_sensitivity_pass = (
        cross_partner_change
        >
        INVARIANCE_TOLERANCE
    )

    print(
        "\nPartner-only transform:"
    )

    print(
        f"  intra max difference = "
        f"{intra_partner_max:.8e}"
    )

    print(
        f"  cross max difference = "
        f"{cross_partner_change:.8e}"
    )

    print(
        f"  intra invariance     = "
        f"{'PASS' if intra_invariance_pass else 'FAIL'}"
    )

    print(
        f"  cross sensitivity    = "
        f"{'PASS' if cross_sensitivity_pass else 'FAIL'}"
    )

    # =========================================================================
    # Final verdict
    # =========================================================================

    numerical_pass = (
        frame_validation_a[
            "max_orthogonality_error"
        ]
        <
        INVARIANCE_TOLERANCE

        and

        frame_validation_b[
            "max_orthogonality_error"
        ]
        <
        INVARIANCE_TOLERANCE

        and

        frame_validation_a[
            "max_determinant_error"
        ]
        <
        INVARIANCE_TOLERANCE

        and

        frame_validation_b[
            "max_determinant_error"
        ]
        <
        INVARIANCE_TOLERANCE

        and

        validation_a[
            "num_nonfinite"
        ]
        == 0

        and

        validation_b[
            "num_nonfinite"
        ]
        == 0

        and

        validation_cross[
            "num_nonfinite"
        ]
        == 0
    )

    overall_pass = (
        numerical_pass
        and
        global_invariance_pass
        and
        intra_invariance_pass
        and
        cross_sensitivity_pass
    )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "TEST4-A FINAL VERDICT"
    )

    print(
        "=" * 100
    )

    print(
        f"\nNumerical validity       : "
        f"{'PASS' if numerical_pass else 'FAIL'}"
    )

    print(
        f"Global SE(3) invariance  : "
        f"{'PASS' if global_invariance_pass else 'FAIL'}"
    )

    print(
        f"Intra rigid invariance   : "
        f"{'PASS' if intra_invariance_pass else 'FAIL'}"
    )

    print(
        f"Cross pose sensitivity   : "
        f"{'PASS' if cross_sensitivity_pass else 'FAIL'}"
    )

    print(
        "\nOverall:"
    )

    print(
        f"  {'PASS' if overall_pass else 'FAIL'}"
    )

    print(
        "\nGeometry specification:"
    )

    print(
        f"  Distance RBF       : "
        f"{NUM_RBF} dims"
    )

    print(
        "  Local direction    : "
        "3 dims"
    )

    print(
        "  Relative rotation  : "
        "9 dims"
    )

    print(
        f"  Total geometry     : "
        f"{NUM_RBF + 3 + 9} dims"
    )


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    main()