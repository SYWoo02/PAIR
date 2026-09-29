"""
geometry.py

PAIR-3D v3
Residue-level geometric feature module

Existing edge geometry
===============================================================================

For edge i -> j:

    RBF(CA distance)       : 16
    local direction       : 3
    relative orientation  : 9

Total:

    28D

Test18-B extension
===============================================================================

For residue i, let its side-chain heavy atoms be:

    S_i

Their centroid is:

                 1
    c_i^SC = --------- sum x_a
              |S_i|   a in S_i

The global CA -> side-chain centroid direction is:

                c_i^SC - CA_i
    u_i^SC = ---------------------
              ||c_i^SC - CA_i||

It is expressed in the existing local backbone frame:

    s_i^SC = O_i^T u_i^SC

Result:

    direction : [3]
    mask      : scalar

This is a NODE feature.

The 28D edge representation remains unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

from .ppiref_loader import (
    ResidueRecord,
)


# =============================================================================
# Configuration
# =============================================================================

NUM_RBF = 16

RBF_MIN = 0.0
RBF_MAX = 20.0

EPS = 1e-8

GEOMETRY_DIM = (
    NUM_RBF
    +
    3
    +
    9
)


# =============================================================================
# Exceptions
# =============================================================================

class GeometryError(RuntimeError):
    pass


class DegenerateGeometryError(
    GeometryError
):
    pass


# =============================================================================
# RBF configuration
# =============================================================================

RBF_CENTERS = np.linspace(
    RBF_MIN,
    RBF_MAX,
    NUM_RBF,
    dtype=np.float64,
)

if NUM_RBF > 1:

    RBF_SPACING = float(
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


# =============================================================================
# Data classes
# =============================================================================

@dataclass(frozen=True)
class LocalFrame:

    matrix: np.ndarray
    origin: np.ndarray

    @property
    def e1(
        self,
    ) -> np.ndarray:

        return self.matrix[
            :,
            0
        ]

    @property
    def e2(
        self,
    ) -> np.ndarray:

        return self.matrix[
            :,
            1
        ]

    @property
    def e3(
        self,
    ) -> np.ndarray:

        return self.matrix[
            :,
            2
        ]


@dataclass(frozen=True)
class EdgeGeometry:

    distance: float

    rbf: np.ndarray

    direction: np.ndarray

    orientation: np.ndarray

    vector: np.ndarray


@dataclass(frozen=True)
class SideChainGeometry:
    """
    Residue-level side-chain geometry.

    centroid:
        [3] global coordinate or None.

    direction:
        [3] CA -> centroid unit vector
        expressed in local backbone frame.

    mask:
        1.0 if valid side-chain geometry exists.
        0.0 otherwise.

    num_atoms:
        number of side-chain heavy atoms.
    """

    centroid: Optional[
        np.ndarray
    ]

    direction: np.ndarray

    mask: float

    num_atoms: int


# =============================================================================
# Basic numerical utilities
# =============================================================================

def normalize(
    vector: np.ndarray,
    eps: float = EPS,
) -> np.ndarray:

    vector = np.asarray(
        vector,
        dtype=np.float64,
    )

    if vector.shape != (
        3,
    ):

        raise ValueError(
            "Expected shape (3,), "
            f"got {vector.shape}"
        )

    norm = float(
        np.linalg.norm(
            vector
        )
    )

    if not np.isfinite(
        norm
    ):

        raise DegenerateGeometryError(
            "Vector norm is non-finite."
        )

    if norm < eps:

        raise DegenerateGeometryError(
            "Cannot normalize near-zero "
            f"vector. norm={norm:.8e}"
        )

    result = (
        vector
        /
        norm
    )

    if not np.all(
        np.isfinite(
            result
        )
    ):

        raise DegenerateGeometryError(
            "Normalized vector contains "
            "non-finite values."
        )

    return result


# =============================================================================
# Local residue frame
# =============================================================================

def build_local_frame(
    residue: ResidueRecord,
) -> LocalFrame:

    n = np.asarray(
        residue.n,
        dtype=np.float64,
    )

    ca = np.asarray(
        residue.ca,
        dtype=np.float64,
    )

    c = np.asarray(
        residue.c,
        dtype=np.float64,
    )

    for name, coordinate in (
        ("N", n),
        ("CA", ca),
        ("C", c),
    ):

        if coordinate.shape != (
            3,
        ):

            raise GeometryError(
                f"{name} coordinate must "
                f"have shape (3,), "
                f"got {coordinate.shape}. "
                f"Residue={residue.key}"
            )

        if not np.all(
            np.isfinite(
                coordinate
            )
        ):

            raise GeometryError(
                f"{name} coordinate contains "
                "non-finite values. "
                f"Residue={residue.key}"
            )

    try:

        e1 = normalize(
            c
            -
            ca
        )

        v = (
            n
            -
            ca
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

        e2 = normalize(
            np.cross(
                e3,
                e1,
            )
        )

    except DegenerateGeometryError as error:

        raise DegenerateGeometryError(
            "Failed to construct local frame "
            f"for residue {residue.key}: "
            f"{error}"
        ) from error

    frame = np.stack(
        [
            e1,
            e2,
            e3,
        ],
        axis=1,
    )

    if frame.shape != (
        3,
        3,
    ):

        raise GeometryError(
            "Unexpected local-frame shape: "
            f"{frame.shape}"
        )

    if not np.all(
        np.isfinite(
            frame
        )
    ):

        raise GeometryError(
            "Local frame contains "
            "non-finite values."
        )

    return LocalFrame(
        matrix=frame,
        origin=ca.copy(),
    )


def build_local_frames(
    residues: Sequence[
        ResidueRecord
    ],
) -> Tuple[
    LocalFrame,
    ...
]:

    return tuple(
        build_local_frame(
            residue
        )
        for residue
        in residues
    )


# =============================================================================
# Test18-B side-chain geometry
# =============================================================================

def compute_sidechain_centroid(
    residue: ResidueRecord,
) -> Optional[np.ndarray]:
    """
    Mean coordinate of all available side-chain heavy atoms.
    """

    if not residue.has_sidechain_atoms:

        return None

    coordinates = np.stack(
        [
            np.asarray(
                coordinate,
                dtype=np.float64,
            )
            for _, coordinate
            in residue.sidechain_atoms
        ],
        axis=0,
    )

    if (
        coordinates.ndim != 2
        or
        coordinates.shape[1] != 3
    ):

        raise GeometryError(
            "Unexpected side-chain coordinate "
            f"shape: {coordinates.shape}; "
            f"residue={residue.key}"
        )

    if not np.all(
        np.isfinite(
            coordinates
        )
    ):

        return None

    centroid = (
        coordinates.mean(
            axis=0
        )
    )

    centroid = np.asarray(
        centroid,
        dtype=np.float64,
    )

    if centroid.shape != (
        3,
    ):

        return None

    if not np.all(
        np.isfinite(
            centroid
        )
    ):

        return None

    return centroid


def compute_sidechain_geometry(
    residue: ResidueRecord,
    frame: LocalFrame,
) -> SideChainGeometry:
    """
    Compute local CA -> side-chain centroid direction.

    For Gly or missing side-chain atoms:

        direction = [0, 0, 0]
        mask = 0
    """

    zero = np.zeros(
        3,
        dtype=np.float64,
    )

    centroid = (
        compute_sidechain_centroid(
            residue
        )
    )

    if centroid is None:

        return SideChainGeometry(
            centroid=None,
            direction=zero,
            mask=0.0,
            num_atoms=0,
        )

    ca = np.asarray(
        residue.ca,
        dtype=np.float64,
    )

    displacement = (
        centroid
        -
        ca
    )

    try:

        global_direction = normalize(
            displacement
        )

    except DegenerateGeometryError:

        return SideChainGeometry(
            centroid=centroid,
            direction=zero,
            mask=0.0,
            num_atoms=(
                residue.num_sidechain_atoms
            ),
        )

    local_direction = (
        frame.matrix.T
        @
        global_direction
    )

    local_direction = np.asarray(
        local_direction,
        dtype=np.float64,
    )

    if local_direction.shape != (
        3,
    ):

        raise GeometryError(
            "Unexpected side-chain local "
            f"direction shape: "
            f"{local_direction.shape}"
        )

    if not np.all(
        np.isfinite(
            local_direction
        )
    ):

        return SideChainGeometry(
            centroid=centroid,
            direction=zero,
            mask=0.0,
            num_atoms=(
                residue.num_sidechain_atoms
            ),
        )

    return SideChainGeometry(
        centroid=centroid,
        direction=local_direction,
        mask=1.0,
        num_atoms=(
            residue.num_sidechain_atoms
        ),
    )


def compute_sidechain_geometries(
    residues: Sequence[
        ResidueRecord
    ],
    frames: Sequence[
        LocalFrame
    ],
) -> Tuple[
    SideChainGeometry,
    ...
]:

    if len(residues) != len(
        frames
    ):

        raise ValueError(
            "Residue/frame length mismatch."
        )

    return tuple(
        compute_sidechain_geometry(
            residue=residue,
            frame=frame,
        )
        for residue, frame
        in zip(
            residues,
            frames,
        )
    )


# =============================================================================
# Distance
# =============================================================================

def ca_distance(
    residue_i: ResidueRecord,
    residue_j: ResidueRecord,
) -> float:

    displacement = (
        np.asarray(
            residue_j.ca,
            dtype=np.float64,
        )
        -
        np.asarray(
            residue_i.ca,
            dtype=np.float64,
        )
    )

    distance = float(
        np.linalg.norm(
            displacement
        )
    )

    if not np.isfinite(
        distance
    ):

        raise GeometryError(
            "Non-finite Cα distance "
            f"between {residue_i.key} "
            f"and {residue_j.key}"
        )

    return distance


# =============================================================================
# RBF
# =============================================================================

def rbf_encode(
    distance: float,
) -> np.ndarray:

    distance = float(
        distance
    )

    if not np.isfinite(
        distance
    ):

        raise GeometryError(
            "Cannot RBF-encode "
            f"distance: {distance}"
        )

    if distance < 0.0:

        raise ValueError(
            f"Negative distance: {distance}"
        )

    rbf = np.exp(
        -RBF_GAMMA
        *
        (
            distance
            -
            RBF_CENTERS
        ) ** 2
    )

    rbf = np.asarray(
        rbf,
        dtype=np.float64,
    )

    if rbf.shape != (
        NUM_RBF,
    ):

        raise GeometryError(
            "Unexpected RBF shape: "
            f"{rbf.shape}"
        )

    if not np.all(
        np.isfinite(
            rbf
        )
    ):

        raise GeometryError(
            "Non-finite RBF."
        )

    return rbf


# =============================================================================
# Local direction
# =============================================================================

def compute_local_direction(
    residue_i: ResidueRecord,
    residue_j: ResidueRecord,
    frame_i: LocalFrame,
) -> np.ndarray:

    displacement = (
        np.asarray(
            residue_j.ca,
            dtype=np.float64,
        )
        -
        np.asarray(
            residue_i.ca,
            dtype=np.float64,
        )
    )

    try:

        global_direction = normalize(
            displacement
        )

    except DegenerateGeometryError as error:

        raise DegenerateGeometryError(
            "Cannot compute edge direction "
            f"{residue_i.key} -> "
            f"{residue_j.key}: {error}"
        ) from error

    local_direction = (
        frame_i.matrix.T
        @
        global_direction
    )

    local_direction = np.asarray(
        local_direction,
        dtype=np.float64,
    )

    if local_direction.shape != (
        3,
    ):

        raise GeometryError(
            "Unexpected local direction "
            f"shape: {local_direction.shape}"
        )

    if not np.all(
        np.isfinite(
            local_direction
        )
    ):

        raise GeometryError(
            "Local direction contains "
            "non-finite values."
        )

    return local_direction


# =============================================================================
# Relative orientation
# =============================================================================

def compute_relative_orientation(
    frame_i: LocalFrame,
    frame_j: LocalFrame,
) -> np.ndarray:

    orientation = (
        frame_i.matrix.T
        @
        frame_j.matrix
    )

    orientation = np.asarray(
        orientation,
        dtype=np.float64,
    )

    if orientation.shape != (
        3,
        3,
    ):

        raise GeometryError(
            "Unexpected relative orientation "
            f"shape: {orientation.shape}"
        )

    if not np.all(
        np.isfinite(
            orientation
        )
    ):

        raise GeometryError(
            "Relative orientation contains "
            "non-finite values."
        )

    return orientation


# =============================================================================
# Complete edge geometry
# =============================================================================

def compute_edge_geometry(
    residue_i: ResidueRecord,
    residue_j: ResidueRecord,
    frame_i: LocalFrame,
    frame_j: LocalFrame,
) -> EdgeGeometry:

    distance = (
        ca_distance(
            residue_i,
            residue_j,
        )
    )

    if distance < EPS:

        raise DegenerateGeometryError(
            "Near-zero Cα edge distance "
            f"{residue_i.key} -> "
            f"{residue_j.key}"
        )

    rbf = rbf_encode(
        distance
    )

    direction = (
        compute_local_direction(
            residue_i,
            residue_j,
            frame_i,
        )
    )

    orientation = (
        compute_relative_orientation(
            frame_i,
            frame_j,
        )
    )

    vector = np.concatenate(
        [
            rbf,
            direction,
            orientation.reshape(
                -1
            ),
        ],
        axis=0,
    )

    vector = np.asarray(
        vector,
        dtype=np.float64,
    )

    if vector.shape != (
        GEOMETRY_DIM,
    ):

        raise GeometryError(
            "Unexpected geometry vector "
            f"shape: {vector.shape}"
        )

    if not np.all(
        np.isfinite(
            vector
        )
    ):

        raise GeometryError(
            "Final edge geometry contains "
            "non-finite values."
        )

    return EdgeGeometry(
        distance=distance,
        rbf=rbf,
        direction=direction,
        orientation=orientation,
        vector=vector,
    )


# =============================================================================
# Batch edge geometry
# =============================================================================

def compute_edge_geometries(
    residues: Sequence[
        ResidueRecord
    ],
    frames: Sequence[
        LocalFrame
    ],
    edges: Iterable[
        Tuple[
            int,
            int,
        ]
    ],
) -> Tuple[
    EdgeGeometry,
    ...
]:

    if len(residues) != len(
        frames
    ):

        raise ValueError(
            "Residue/frame length mismatch."
        )

    geometries = []

    for source, target in edges:

        if (
            source < 0
            or
            source >= len(
                residues
            )
        ):

            raise IndexError(
                f"Invalid source: {source}"
            )

        if (
            target < 0
            or
            target >= len(
                residues
            )
        ):

            raise IndexError(
                f"Invalid target: {target}"
            )

        geometries.append(
            compute_edge_geometry(
                residue_i=residues[
                    source
                ],
                residue_j=residues[
                    target
                ],
                frame_i=frames[
                    source
                ],
                frame_j=frames[
                    target
                ],
            )
        )

    return tuple(
        geometries
    )


def compute_cross_edge_geometries(
    residues_a: Sequence[
        ResidueRecord
    ],
    residues_b: Sequence[
        ResidueRecord
    ],
    frames_a: Sequence[
        LocalFrame
    ],
    frames_b: Sequence[
        LocalFrame
    ],
    edges: Iterable[
        Tuple[
            int,
            int,
        ]
    ],
) -> Tuple[
    EdgeGeometry,
    ...
]:

    if len(residues_a) != len(
        frames_a
    ):

        raise ValueError(
            "A residue/frame mismatch."
        )

    if len(residues_b) != len(
        frames_b
    ):

        raise ValueError(
            "B residue/frame mismatch."
        )

    geometries = []

    for index_a, index_b in edges:

        geometries.append(
            compute_edge_geometry(
                residue_i=residues_a[
                    index_a
                ],
                residue_j=residues_b[
                    index_b
                ],
                frame_i=frames_a[
                    index_a
                ],
                frame_j=frames_b[
                    index_b
                ],
            )
        )

    return tuple(
        geometries
    )


# =============================================================================
# Dense array utilities
# =============================================================================

def geometry_vectors(
    geometries: Sequence[
        EdgeGeometry
    ],
) -> np.ndarray:

    if len(
        geometries
    ) == 0:

        return np.empty(
            (
                0,
                GEOMETRY_DIM,
            ),
            dtype=np.float64,
        )

    matrix = np.stack(
        [
            geometry.vector
            for geometry
            in geometries
        ],
        axis=0,
    )

    if matrix.shape != (
        len(
            geometries
        ),
        GEOMETRY_DIM,
    ):

        raise GeometryError(
            "Unexpected geometry matrix "
            f"shape: {matrix.shape}"
        )

    return matrix


def frame_matrices(
    frames: Sequence[
        LocalFrame
    ],
) -> np.ndarray:

    if len(
        frames
    ) == 0:

        return np.empty(
            (
                0,
                3,
                3,
            ),
            dtype=np.float64,
        )

    return np.stack(
        [
            frame.matrix
            for frame
            in frames
        ],
        axis=0,
    )


# =============================================================================
# Numerical helpers
# =============================================================================

def frame_orthogonality_error(
    frame: LocalFrame,
) -> float:

    identity = np.eye(
        3,
        dtype=np.float64,
    )

    return float(
        np.max(
            np.abs(
                frame.matrix.T
                @
                frame.matrix
                -
                identity
            )
        )
    )


def frame_determinant_error(
    frame: LocalFrame,
) -> float:

    return float(
        abs(
            np.linalg.det(
                frame.matrix
            )
            -
            1.0
        )
    )


def direction_norm_error(
    geometry: EdgeGeometry,
) -> float:

    return float(
        abs(
            np.linalg.norm(
                geometry.direction
            )
            -
            1.0
        )
    )


def orientation_orthogonality_error(
    geometry: EdgeGeometry,
) -> float:

    identity = np.eye(
        3,
        dtype=np.float64,
    )

    rotation = (
        geometry.orientation
    )

    return float(
        np.max(
            np.abs(
                rotation.T
                @
                rotation
                -
                identity
            )
        )
    )


def orientation_determinant_error(
    geometry: EdgeGeometry,
) -> float:

    return float(
        abs(
            np.linalg.det(
                geometry.orientation
            )
            -
            1.0
        )
    )


# =============================================================================
# Standalone smoke test
# =============================================================================

def main():

    from .ppiref_loader import (
        load_ppi,
    )

    print(
        "=" * 80
    )

    print(
        "PAIR-3D Geometry "
        "Test18-B Side-chain Centroid Smoke Test"
    )

    print(
        "=" * 80
    )

    ppi = load_ppi(
        "3hch_A_B"
    )

    residues = (
        ppi.residues_a
        +
        ppi.residues_b
    )

    frames = (
        build_local_frames(
            residues
        )
    )

    sidechains = (
        compute_sidechain_geometries(
            residues=residues,
            frames=frames,
        )
    )

    num_valid = sum(
        int(
            feature.mask
            >
            0.5
        )
        for feature
        in sidechains
    )

    print(
        f"\nResidues                  : "
        f"{len(residues)}"
    )

    print(
        f"Valid side-chain centroid : "
        f"{num_valid}"
    )

    print(
        "\nFirst side-chain centroid directions"
    )

    print(
        "-" * 80
    )

    for residue, feature in zip(
        residues[:15],
        sidechains[:15],
    ):

        centroid_text = (
            "None"
            if feature.centroid is None
            else str(
                np.round(
                    feature.centroid,
                    3,
                )
            )
        )

        print(
            f"{residue.partner} "
            f"{residue.res_name:>3s} "
            f"{residue.res_seq:4d} | "
            f"nSC={feature.num_atoms:2d} | "
            f"mask={feature.mask:.0f} | "
            f"dir="
            f"{np.round(feature.direction, 4)} | "
            f"centroid={centroid_text}"
        )

        if feature.mask > 0.5:

            assert (
                abs(
                    np.linalg.norm(
                        feature.direction
                    )
                    -
                    1.0
                )
                <
                1e-10
            )

    assert len(
        sidechains
    ) == len(
        residues
    )

    print(
        "\nSmoke test: PASS"
    )


if __name__ == "__main__":
    main()