"""
graph_builder.py

PAIR-3D v3
Residue-level PPI graph construction
===============================================================================

Responsibility
-------------------------------------------------------------------------------

This module combines:

    ppiref_loader.py
        -> canonical residue records

    geometry.py
        -> local frames
        -> 28D directed geometric features

to construct three graph views for one PPI:

    G_A^C
    G_B^C
    G_AB^I


Graph specification
-------------------------------------------------------------------------------

1. Partner-hidden Chain View A

    G_A^C = (V_A, E_A^intra)

2. Partner-hidden Chain View B

    G_B^C = (V_B, E_B^intra)

3. Partner-visible Interface View

    G_AB^I =
        (
            V_A union V_B,
            E_A^intra
            union E_B^intra
            union E_AB^cross
        )


Topology
-------------------------------------------------------------------------------

Intra-chain unique pair:

    d_CA(i, j) <= 8 Å

Cross-chain unique pair:

    d_CA(i, j) <= 10 Å

Topology discovery is performed once using unique unordered residue pairs.

For actual GNN message passing, every unique pair is expanded into
two directed edges:

    i -> j
    j -> i

Because the PAIR-3D geometric representation is directional.


Geometry
-------------------------------------------------------------------------------

Every directed edge receives:

    16D distance RBF
    3D local direction
    9D relative orientation

Total:

    28D


Edge type
-------------------------------------------------------------------------------

    EDGE_TYPE_INTRA = 0
    EDGE_TYPE_CROSS = 1

Edge type is intentionally stored separately from geometric features.


Interface node ordering
-------------------------------------------------------------------------------

Interface View always uses:

    [A_0, ..., A_(L_A-1), B_0, ..., B_(L_B-1)]

Therefore:

    interface_index(A_i) = i

    interface_index(B_j) = L_A + j

Stable residue keys from ppiref_loader.py are preserved independently
of tensor/node indices.


Important terminology
-------------------------------------------------------------------------------

The Chain Views are partner-hidden views of residues extracted from the
same observed bound PPI structure.

They must NOT be interpreted as experimentally observed unbound states
or true binding-induced conformational states.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from .geometry import (
    GEOMETRY_DIM,
    EdgeGeometry,
    LocalFrame,
    build_local_frames,
    ca_distance,
    compute_edge_geometry,
)

from .ppiref_loader import (
    PPIRecord,
    ResidueRecord,
    load_ppi,
)


# =============================================================================
# Configuration
# =============================================================================

INTRA_RADIUS = 8.0
CROSS_RADIUS = 10.0

EDGE_TYPE_INTRA = 0
EDGE_TYPE_CROSS = 1

EDGE_TYPE_NAMES = {
    EDGE_TYPE_INTRA: "intra",
    EDGE_TYPE_CROSS: "cross",
}


# =============================================================================
# Exceptions
# =============================================================================

class GraphBuilderError(RuntimeError):
    """
    Base exception for PAIR-3D graph construction.
    """


# =============================================================================
# Graph data classes
# =============================================================================

@dataclass(frozen=True)
class GraphView:
    """
    One PAIR-3D graph view.

    Attributes
    ----------
    name:
        Human-readable graph-view name.

    residues:
        Node-ordered canonical residue records.

    node_keys:
        Stable biological residue keys in exactly the same order as nodes.

    node_partners:
        Integer partner labels:

            0 = partner A
            1 = partner B

        shape:
            [N]

    frames:
        Local residue frames in node order.

    edge_index:
        Directed graph edges.

        shape:
            [2, E]

        edge_index[0]:
            source indices

        edge_index[1]:
            target indices

    edge_geometry:
        Directed 28D geometric features.

        shape:
            [E, 28]

    edge_distance:
        Raw Cα-Cα distance for each directed edge.

        shape:
            [E]

    edge_type:
        Relation type:

            0 = intra
            1 = cross

        shape:
            [E]

    edge_pair_id:
        Unique-pair identifier.

        The two directed edges originating from the same undirected
        residue pair receive the same pair ID.

        This is useful later for debugging and symmetry checks.

        shape:
            [E]
    """

    name: str

    residues: Tuple[
        ResidueRecord,
        ...
    ]

    node_keys: Tuple[
        Tuple[str, str, int, str],
        ...
    ]

    node_partners: np.ndarray

    frames: Tuple[
        LocalFrame,
        ...
    ]

    edge_index: np.ndarray

    edge_geometry: np.ndarray

    edge_distance: np.ndarray

    edge_type: np.ndarray

    edge_pair_id: np.ndarray

    # -------------------------------------------------------------------------
    # Basic graph properties
    # -------------------------------------------------------------------------

    @property
    def num_nodes(
        self,
    ) -> int:

        return len(
            self.residues
        )

    @property
    def num_edges(
        self,
    ) -> int:

        return int(
            self.edge_index.shape[1]
        )

    @property
    def num_intra_edges(
        self,
    ) -> int:

        return int(
            np.sum(
                self.edge_type
                ==
                EDGE_TYPE_INTRA
            )
        )

    @property
    def num_cross_edges(
        self,
    ) -> int:

        return int(
            np.sum(
                self.edge_type
                ==
                EDGE_TYPE_CROSS
            )
        )

    @property
    def num_unique_pairs(
        self,
    ) -> int:

        if self.num_edges == 0:
            return 0

        return int(
            len(
                np.unique(
                    self.edge_pair_id
                )
            )
        )

    @property
    def num_unique_intra_pairs(
        self,
    ) -> int:

        mask = (
            self.edge_type
            ==
            EDGE_TYPE_INTRA
        )

        if not np.any(
            mask
        ):
            return 0

        return int(
            len(
                np.unique(
                    self.edge_pair_id[
                        mask
                    ]
                )
            )
        )

    @property
    def num_unique_cross_pairs(
        self,
    ) -> int:

        mask = (
            self.edge_type
            ==
            EDGE_TYPE_CROSS
        )

        if not np.any(
            mask
        ):
            return 0

        return int(
            len(
                np.unique(
                    self.edge_pair_id[
                        mask
                    ]
                )
            )
        )

    # -------------------------------------------------------------------------
    # Node utilities
    # -------------------------------------------------------------------------

    def node_index_by_key(
        self,
    ) -> Dict[
        Tuple[str, str, int, str],
        int,
    ]:
        """
        Stable residue key -> graph node index.

        Duplicate residue keys are considered a graph-construction error.
        """

        mapping = {}

        for index, key in enumerate(
            self.node_keys
        ):

            if key in mapping:

                raise GraphBuilderError(
                    "Duplicate residue key in graph "
                    f"{self.name}: {key}"
                )

            mapping[
                key
            ] = index

        return mapping


@dataclass(frozen=True)
class PPIGraphViews:
    """
    Three graph views generated from one PPI.

        chain_a
        chain_b
        interface
    """

    ppi_id: str

    chain_a: GraphView
    chain_b: GraphView
    interface: GraphView

    # -------------------------------------------------------------------------
    # Convenience aliases
    # -------------------------------------------------------------------------

    @property
    def G_A_C(
        self,
    ) -> GraphView:
        return self.chain_a

    @property
    def G_B_C(
        self,
    ) -> GraphView:
        return self.chain_b

    @property
    def G_AB_I(
        self,
    ) -> GraphView:
        return self.interface


# =============================================================================
# Internal edge record
# =============================================================================

@dataclass(frozen=True)
class _DirectedEdge:
    """
    Internal representation before conversion to dense NumPy arrays.
    """

    source: int
    target: int

    edge_type: int
    pair_id: int

    geometry: EdgeGeometry


# =============================================================================
# Topology: unique intra-chain pairs
# =============================================================================

def build_unique_intra_pairs(
    residues: Sequence[
        ResidueRecord
    ],
    radius: float = INTRA_RADIUS,
) -> Tuple[
    Tuple[int, int],
    ...
]:
    """
    Build unique unordered same-chain residue pairs.

    Returns only:

        i < j

    satisfying:

        d_CA(i, j) <= radius

    This is the Test2 topology definition.

    No directionality is introduced here.
    """

    if radius <= 0.0:

        raise ValueError(
            f"Intra radius must be positive, "
            f"got {radius}"
        )

    pairs: List[
        Tuple[int, int]
    ] = []

    num_residues = len(
        residues
    )

    for i in range(
        num_residues
    ):

        for j in range(
            i + 1,
            num_residues,
        ):

            distance = ca_distance(
                residues[i],
                residues[j],
            )

            if distance <= radius:

                pairs.append(
                    (
                        i,
                        j,
                    )
                )

    return tuple(
        pairs
    )


# =============================================================================
# Topology: unique cross-chain pairs
# =============================================================================

def build_unique_cross_pairs(
    residues_a: Sequence[
        ResidueRecord
    ],
    residues_b: Sequence[
        ResidueRecord
    ],
    radius: float = CROSS_RADIUS,
) -> Tuple[
    Tuple[int, int],
    ...
]:
    """
    Build unique A-B residue pairs satisfying:

        d_CA(A_i, B_j) <= radius

    Returned pair:

        (i, j)

    means:

        A_i -- B_j

    This is the Test3 topology definition.

    No directionality is introduced here.
    """

    if radius <= 0.0:

        raise ValueError(
            f"Cross radius must be positive, "
            f"got {radius}"
        )

    pairs: List[
        Tuple[int, int]
    ] = []

    for index_a in range(
        len(residues_a)
    ):

        for index_b in range(
            len(residues_b)
        ):

            distance = ca_distance(
                residues_a[
                    index_a
                ],
                residues_b[
                    index_b
                ],
            )

            if distance <= radius:

                pairs.append(
                    (
                        index_a,
                        index_b,
                    )
                )

    return tuple(
        pairs
    )


# =============================================================================
# Directed edge expansion: chain graph
# =============================================================================

def _expand_intra_pairs_to_directed_edges(
    residues: Sequence[
        ResidueRecord
    ],
    frames: Sequence[
        LocalFrame
    ],
    unique_pairs: Iterable[
        Tuple[int, int]
    ],
    pair_id_start: int = 0,
) -> Tuple[
    Tuple[_DirectedEdge, ...],
    int,
]:
    """
    Convert unique intra pair:

        i -- j

    into:

        i -> j
        j -> i

    Geometry is recomputed independently for each direction.

    Returns
    -------
    edges
    next_pair_id
    """

    if len(residues) != len(
        frames
    ):

        raise GraphBuilderError(
            "Residue/frame length mismatch "
            "during intra-edge construction."
        )

    edges: List[
        _DirectedEdge
    ] = []

    pair_id = int(
        pair_id_start
    )

    for i, j in unique_pairs:

        # ---------------------------------------------------------------------
        # i -> j
        # ---------------------------------------------------------------------

        geometry_ij = (
            compute_edge_geometry(
                residue_i=residues[i],
                residue_j=residues[j],
                frame_i=frames[i],
                frame_j=frames[j],
            )
        )

        edges.append(
            _DirectedEdge(
                source=i,
                target=j,
                edge_type=(
                    EDGE_TYPE_INTRA
                ),
                pair_id=pair_id,
                geometry=geometry_ij,
            )
        )

        # ---------------------------------------------------------------------
        # j -> i
        # ---------------------------------------------------------------------

        geometry_ji = (
            compute_edge_geometry(
                residue_i=residues[j],
                residue_j=residues[i],
                frame_i=frames[j],
                frame_j=frames[i],
            )
        )

        edges.append(
            _DirectedEdge(
                source=j,
                target=i,
                edge_type=(
                    EDGE_TYPE_INTRA
                ),
                pair_id=pair_id,
                geometry=geometry_ji,
            )
        )

        pair_id += 1

    return (
        tuple(
            edges
        ),
        pair_id,
    )


# =============================================================================
# Directed edge expansion: cross graph
# =============================================================================

def _expand_cross_pairs_to_directed_edges(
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
    unique_pairs: Iterable[
        Tuple[int, int]
    ],
    interface_b_offset: int,
    pair_id_start: int,
) -> Tuple[
    Tuple[_DirectedEdge, ...],
    int,
]:
    """
    Convert one unique cross pair:

        A_i -- B_j

    into:

        A_i -> B_j
        B_j -> A_i

    Interface node indices:

        A_i = i
        B_j = interface_b_offset + j
    """

    if len(residues_a) != len(
        frames_a
    ):

        raise GraphBuilderError(
            "A residue/frame length mismatch "
            "during cross-edge construction."
        )

    if len(residues_b) != len(
        frames_b
    ):

        raise GraphBuilderError(
            "B residue/frame length mismatch "
            "during cross-edge construction."
        )

    edges: List[
        _DirectedEdge
    ] = []

    pair_id = int(
        pair_id_start
    )

    for index_a, index_b in unique_pairs:

        interface_a = (
            index_a
        )

        interface_b = (
            interface_b_offset
            +
            index_b
        )

        # ---------------------------------------------------------------------
        # A -> B
        # ---------------------------------------------------------------------

        geometry_ab = (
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

        edges.append(
            _DirectedEdge(
                source=interface_a,
                target=interface_b,
                edge_type=(
                    EDGE_TYPE_CROSS
                ),
                pair_id=pair_id,
                geometry=geometry_ab,
            )
        )

        # ---------------------------------------------------------------------
        # B -> A
        # ---------------------------------------------------------------------

        geometry_ba = (
            compute_edge_geometry(
                residue_i=residues_b[
                    index_b
                ],
                residue_j=residues_a[
                    index_a
                ],
                frame_i=frames_b[
                    index_b
                ],
                frame_j=frames_a[
                    index_a
                ],
            )
        )

        edges.append(
            _DirectedEdge(
                source=interface_b,
                target=interface_a,
                edge_type=(
                    EDGE_TYPE_CROSS
                ),
                pair_id=pair_id,
                geometry=geometry_ba,
            )
        )

        pair_id += 1

    return (
        tuple(
            edges
        ),
        pair_id,
    )


# =============================================================================
# Convert directed edge records to arrays
# =============================================================================

def _directed_edges_to_arrays(
    edges: Sequence[
        _DirectedEdge
    ],
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Convert internal edge records into graph arrays.

    Returns
    -------
    edge_index:
        [2, E]

    edge_geometry:
        [E, 28]

    edge_distance:
        [E]

    edge_type:
        [E]

    edge_pair_id:
        [E]
    """

    num_edges = len(
        edges
    )

    if num_edges == 0:

        return (
            np.empty(
                (
                    2,
                    0,
                ),
                dtype=np.int64,
            ),

            np.empty(
                (
                    0,
                    GEOMETRY_DIM,
                ),
                dtype=np.float64,
            ),

            np.empty(
                (
                    0,
                ),
                dtype=np.float64,
            ),

            np.empty(
                (
                    0,
                ),
                dtype=np.int64,
            ),

            np.empty(
                (
                    0,
                ),
                dtype=np.int64,
            ),
        )

    edge_index = np.asarray(
        [
            [
                edge.source
                for edge in edges
            ],
            [
                edge.target
                for edge in edges
            ],
        ],
        dtype=np.int64,
    )

    edge_geometry = np.stack(
        [
            edge.geometry.vector
            for edge in edges
        ],
        axis=0,
    ).astype(
        np.float64,
        copy=False,
    )

    edge_distance = np.asarray(
        [
            edge.geometry.distance
            for edge in edges
        ],
        dtype=np.float64,
    )

    edge_type = np.asarray(
        [
            edge.edge_type
            for edge in edges
        ],
        dtype=np.int64,
    )

    edge_pair_id = np.asarray(
        [
            edge.pair_id
            for edge in edges
        ],
        dtype=np.int64,
    )

    # -------------------------------------------------------------------------
    # Shape validation
    # -------------------------------------------------------------------------

    if edge_index.shape != (
        2,
        num_edges,
    ):

        raise GraphBuilderError(
            "Invalid edge_index shape: "
            f"{edge_index.shape}"
        )

    if edge_geometry.shape != (
        num_edges,
        GEOMETRY_DIM,
    ):

        raise GraphBuilderError(
            "Invalid edge_geometry shape: "
            f"{edge_geometry.shape}"
        )

    if edge_distance.shape != (
        num_edges,
    ):

        raise GraphBuilderError(
            "Invalid edge_distance shape."
        )

    if edge_type.shape != (
        num_edges,
    ):

        raise GraphBuilderError(
            "Invalid edge_type shape."
        )

    if edge_pair_id.shape != (
        num_edges,
    ):

        raise GraphBuilderError(
            "Invalid edge_pair_id shape."
        )

    if not np.all(
        np.isfinite(
            edge_geometry
        )
    ):

        raise GraphBuilderError(
            "Non-finite edge geometry detected."
        )

    if not np.all(
        np.isfinite(
            edge_distance
        )
    ):

        raise GraphBuilderError(
            "Non-finite edge distance detected."
        )

    return (
        edge_index,
        edge_geometry,
        edge_distance,
        edge_type,
        edge_pair_id,
    )


# =============================================================================
# Generic GraphView assembly
# =============================================================================

def _make_graph_view(
    name: str,
    residues: Sequence[
        ResidueRecord
    ],
    frames: Sequence[
        LocalFrame
    ],
    edges: Sequence[
        _DirectedEdge
    ],
) -> GraphView:
    """
    Assemble a GraphView from ordered nodes and directed edges.
    """

    residues = tuple(
        residues
    )

    frames = tuple(
        frames
    )

    if len(residues) != len(
        frames
    ):

        raise GraphBuilderError(
            f"Node/frame mismatch in graph {name}: "
            f"{len(residues)} vs {len(frames)}"
        )

    node_keys = tuple(
        residue.key
        for residue in residues
    )

    if len(
        set(
            node_keys
        )
    ) != len(
        node_keys
    ):

        raise GraphBuilderError(
            f"Duplicate node keys in graph {name}."
        )

    node_partners = np.asarray(
        [
            (
                0
                if residue.partner == "A"
                else 1
            )
            for residue in residues
        ],
        dtype=np.int64,
    )

    (
        edge_index,
        edge_geometry,
        edge_distance,
        edge_type,
        edge_pair_id,
    ) = _directed_edges_to_arrays(
        edges
    )

    graph = GraphView(
        name=name,

        residues=residues,
        node_keys=node_keys,
        node_partners=node_partners,

        frames=frames,

        edge_index=edge_index,
        edge_geometry=edge_geometry,
        edge_distance=edge_distance,
        edge_type=edge_type,
        edge_pair_id=edge_pair_id,
    )

    _validate_graph_view(
        graph
    )

    return graph


# =============================================================================
# Graph-level internal validation
# =============================================================================

def _validate_graph_view(
    graph: GraphView,
) -> None:
    """
    Structural sanity checks applied every time a graph is built.
    """

    num_nodes = (
        graph.num_nodes
    )

    num_edges = (
        graph.num_edges
    )

    # -------------------------------------------------------------------------
    # Node arrays
    # -------------------------------------------------------------------------

    if graph.node_partners.shape != (
        num_nodes,
    ):

        raise GraphBuilderError(
            f"{graph.name}: invalid node_partners shape."
        )

    if len(
        graph.node_keys
    ) != num_nodes:

        raise GraphBuilderError(
            f"{graph.name}: node key count mismatch."
        )

    if len(
        graph.frames
    ) != num_nodes:

        raise GraphBuilderError(
            f"{graph.name}: frame count mismatch."
        )

    # -------------------------------------------------------------------------
    # Edge arrays
    # -------------------------------------------------------------------------

    if graph.edge_index.shape != (
        2,
        num_edges,
    ):

        raise GraphBuilderError(
            f"{graph.name}: invalid edge_index shape."
        )

    if graph.edge_geometry.shape != (
        num_edges,
        GEOMETRY_DIM,
    ):

        raise GraphBuilderError(
            f"{graph.name}: invalid edge_geometry shape."
        )

    if graph.edge_type.shape != (
        num_edges,
    ):

        raise GraphBuilderError(
            f"{graph.name}: invalid edge_type shape."
        )

    # -------------------------------------------------------------------------
    # Edge indices
    # -------------------------------------------------------------------------

    if num_edges > 0:

        if np.min(
            graph.edge_index
        ) < 0:

            raise GraphBuilderError(
                f"{graph.name}: negative edge index."
            )

        if np.max(
            graph.edge_index
        ) >= num_nodes:

            raise GraphBuilderError(
                f"{graph.name}: edge index exceeds "
                f"node count."
            )

        # No self edges in current specification
        if np.any(
            graph.edge_index[0]
            ==
            graph.edge_index[1]
        ):

            raise GraphBuilderError(
                f"{graph.name}: self-edge detected."
            )

    # -------------------------------------------------------------------------
    # Relation types
    # -------------------------------------------------------------------------

    valid_types = np.isin(
        graph.edge_type,
        [
            EDGE_TYPE_INTRA,
            EDGE_TYPE_CROSS,
        ],
    )

    if not np.all(
        valid_types
    ):

        raise GraphBuilderError(
            f"{graph.name}: unknown edge type."
        )

    # -------------------------------------------------------------------------
    # Every unique pair should have exactly two directed edges.
    # -------------------------------------------------------------------------

    if num_edges > 0:

        unique_pair_ids, counts = (
            np.unique(
                graph.edge_pair_id,
                return_counts=True,
            )
        )

        if not np.all(
            counts == 2
        ):

            bad = [
                (
                    int(pair_id),
                    int(count),
                )
                for pair_id, count in zip(
                    unique_pair_ids,
                    counts,
                )
                if count != 2
            ]

            raise GraphBuilderError(
                f"{graph.name}: each unique pair must "
                f"produce exactly two directed edges. "
                f"Bad pairs={bad[:10]}"
            )

    # -------------------------------------------------------------------------
    # Finite geometry
    # -------------------------------------------------------------------------

    if not np.all(
        np.isfinite(
            graph.edge_geometry
        )
    ):

        raise GraphBuilderError(
            f"{graph.name}: non-finite geometry."
        )


# =============================================================================
# Build one Chain View
# =============================================================================

def build_chain_graph(
    residues: Sequence[
        ResidueRecord
    ],
    name: str,
    intra_radius: float = INTRA_RADIUS,
) -> GraphView:
    """
    Build one partner-hidden Chain View.

    Example:

        G_A^C = build_chain_graph(
            ppi.residues_a,
            name="G_A^C",
        )

    Chain View contains:

        intra edges only
        cross edges = 0
    """

    residues = tuple(
        residues
    )

    if len(
        residues
    ) == 0:

        raise GraphBuilderError(
            f"Cannot build empty chain graph: {name}"
        )

    # -------------------------------------------------------------------------
    # Ensure this graph contains only one partner.
    # -------------------------------------------------------------------------

    partners = {
        residue.partner
        for residue in residues
    }

    if len(
        partners
    ) != 1:

        raise GraphBuilderError(
            f"{name}: Chain View contains multiple "
            f"partners: {partners}"
        )

    # -------------------------------------------------------------------------
    # Geometry frames
    # -------------------------------------------------------------------------

    frames = (
        build_local_frames(
            residues
        )
    )

    # -------------------------------------------------------------------------
    # Unique topology
    # -------------------------------------------------------------------------

    unique_pairs = (
        build_unique_intra_pairs(
            residues=residues,
            radius=intra_radius,
        )
    )

    # -------------------------------------------------------------------------
    # Directed topology + directed geometry
    # -------------------------------------------------------------------------

    directed_edges, _ = (
        _expand_intra_pairs_to_directed_edges(
            residues=residues,
            frames=frames,
            unique_pairs=unique_pairs,
            pair_id_start=0,
        )
    )

    graph = (
        _make_graph_view(
            name=name,
            residues=residues,
            frames=frames,
            edges=directed_edges,
        )
    )

    if graph.num_cross_edges != 0:

        raise GraphBuilderError(
            f"{name}: Chain View unexpectedly "
            "contains cross edges."
        )

    return graph


# =============================================================================
# Build Interface View
# =============================================================================

def build_interface_graph(
    ppi: PPIRecord,
    intra_radius: float = INTRA_RADIUS,
    cross_radius: float = CROSS_RADIUS,
) -> GraphView:
    """
    Build partner-visible Interface View.

    Node ordering:

        A residues first
        B residues second

    Edge ordering:

        A intra directed edges
        B intra directed edges
        cross directed edges

    Pair IDs remain unique across all three groups.
    """

    residues_a = tuple(
        ppi.residues_a
    )

    residues_b = tuple(
        ppi.residues_b
    )

    num_a = len(
        residues_a
    )

    num_b = len(
        residues_b
    )

    if num_a == 0 or num_b == 0:

        raise GraphBuilderError(
            f"{ppi.ppi_id}: empty partner in "
            "Interface View."
        )

    # -------------------------------------------------------------------------
    # Local frames
    # -------------------------------------------------------------------------

    frames_a = (
        build_local_frames(
            residues_a
        )
    )

    frames_b = (
        build_local_frames(
            residues_b
        )
    )

    # -------------------------------------------------------------------------
    # Unique pair topology
    # -------------------------------------------------------------------------

    intra_pairs_a = (
        build_unique_intra_pairs(
            residues=residues_a,
            radius=intra_radius,
        )
    )

    intra_pairs_b = (
        build_unique_intra_pairs(
            residues=residues_b,
            radius=intra_radius,
        )
    )

    cross_pairs = (
        build_unique_cross_pairs(
            residues_a=residues_a,
            residues_b=residues_b,
            radius=cross_radius,
        )
    )

    # -------------------------------------------------------------------------
    # A intra edges
    #
    # Interface indices are identical to A local indices.
    # -------------------------------------------------------------------------

    directed_a, next_pair_id = (
        _expand_intra_pairs_to_directed_edges(
            residues=residues_a,
            frames=frames_a,
            unique_pairs=intra_pairs_a,
            pair_id_start=0,
        )
    )

    # -------------------------------------------------------------------------
    # B intra edges
    #
    # The helper returns B-local node indices.
    # These must be shifted by num_a for the Interface View.
    # -------------------------------------------------------------------------

    directed_b_local, next_pair_id = (
        _expand_intra_pairs_to_directed_edges(
            residues=residues_b,
            frames=frames_b,
            unique_pairs=intra_pairs_b,
            pair_id_start=next_pair_id,
        )
    )

    directed_b = tuple(
        _DirectedEdge(
            source=(
                edge.source
                +
                num_a
            ),
            target=(
                edge.target
                +
                num_a
            ),
            edge_type=edge.edge_type,
            pair_id=edge.pair_id,
            geometry=edge.geometry,
        )
        for edge in directed_b_local
    )

    # -------------------------------------------------------------------------
    # Cross edges
    # -------------------------------------------------------------------------

    directed_cross, next_pair_id = (
        _expand_cross_pairs_to_directed_edges(
            residues_a=residues_a,
            residues_b=residues_b,
            frames_a=frames_a,
            frames_b=frames_b,
            unique_pairs=cross_pairs,
            interface_b_offset=num_a,
            pair_id_start=next_pair_id,
        )
    )

    # -------------------------------------------------------------------------
    # Combine
    # -------------------------------------------------------------------------

    interface_residues = (
        residues_a
        +
        residues_b
    )

    interface_frames = (
        frames_a
        +
        frames_b
    )

    all_edges = (
        directed_a
        +
        directed_b
        +
        directed_cross
    )

    graph = (
        _make_graph_view(
            name="G_AB^I",
            residues=interface_residues,
            frames=interface_frames,
            edges=all_edges,
        )
    )

    # -------------------------------------------------------------------------
    # Interface-specific validation
    # -------------------------------------------------------------------------

    if graph.num_nodes != (
        num_a
        +
        num_b
    ):

        raise GraphBuilderError(
            f"{ppi.ppi_id}: incorrect Interface "
            "View node count."
        )

    # A first, B second
    if not np.all(
        graph.node_partners[
            :num_a
        ]
        ==
        0
    ):

        raise GraphBuilderError(
            f"{ppi.ppi_id}: invalid A node ordering."
        )

    if not np.all(
        graph.node_partners[
            num_a:
        ]
        ==
        1
    ):

        raise GraphBuilderError(
            f"{ppi.ppi_id}: invalid B node ordering."
        )

    # -------------------------------------------------------------------------
    # Verify relation semantics from node partners.
    # -------------------------------------------------------------------------

    for edge_idx in range(
        graph.num_edges
    ):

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

        source_partner = int(
            graph.node_partners[
                source
            ]
        )

        target_partner = int(
            graph.node_partners[
                target
            ]
        )

        edge_type = int(
            graph.edge_type[
                edge_idx
            ]
        )

        if edge_type == EDGE_TYPE_INTRA:

            if (
                source_partner
                !=
                target_partner
            ):

                raise GraphBuilderError(
                    f"{ppi.ppi_id}: intra edge connects "
                    "different partners."
                )

        elif edge_type == EDGE_TYPE_CROSS:

            if (
                source_partner
                ==
                target_partner
            ):

                raise GraphBuilderError(
                    f"{ppi.ppi_id}: cross edge connects "
                    "the same partner."
                )

    return graph


# =============================================================================
# Build all three graph views
# =============================================================================

def build_graph_views(
    ppi: PPIRecord,
    intra_radius: float = INTRA_RADIUS,
    cross_radius: float = CROSS_RADIUS,
) -> PPIGraphViews:
    """
    Main PAIR-3D graph-construction API.

    Input
    -----
    PPIRecord

    Output
    ------
    PPIGraphViews containing:

        G_A^C
        G_B^C
        G_AB^I
    """

    chain_a = (
        build_chain_graph(
            residues=ppi.residues_a,
            name="G_A^C",
            intra_radius=intra_radius,
        )
    )

    chain_b = (
        build_chain_graph(
            residues=ppi.residues_b,
            name="G_B^C",
            intra_radius=intra_radius,
        )
    )

    interface = (
        build_interface_graph(
            ppi=ppi,
            intra_radius=intra_radius,
            cross_radius=cross_radius,
        )
    )

    views = PPIGraphViews(
        ppi_id=ppi.ppi_id,
        chain_a=chain_a,
        chain_b=chain_b,
        interface=interface,
    )

    _validate_view_correspondence(
        views
    )

    return views


# =============================================================================
# Cross-view correspondence validation
# =============================================================================

def _validate_view_correspondence(
    views: PPIGraphViews,
) -> None:
    """
    Validate the core PAIR-3D view invariant:

        every Chain View residue must map exactly to the same residue
        in the Interface View.

    Expected ordering:

        Chain A node i
            <->
        Interface node i

        Chain B node j
            <->
        Interface node L_A + j
    """

    chain_a = (
        views.chain_a
    )

    chain_b = (
        views.chain_b
    )

    interface = (
        views.interface
    )

    num_a = (
        chain_a.num_nodes
    )

    num_b = (
        chain_b.num_nodes
    )

    # -------------------------------------------------------------------------
    # Counts
    # -------------------------------------------------------------------------

    if interface.num_nodes != (
        num_a
        +
        num_b
    ):

        raise GraphBuilderError(
            f"{views.ppi_id}: Interface node count "
            "does not match Chain Views."
        )

    # -------------------------------------------------------------------------
    # A correspondence
    # -------------------------------------------------------------------------

    for index_a in range(
        num_a
    ):

        chain_key = (
            chain_a.node_keys[
                index_a
            ]
        )

        interface_key = (
            interface.node_keys[
                index_a
            ]
        )

        if chain_key != interface_key:

            raise GraphBuilderError(
                f"{views.ppi_id}: A residue "
                "correspondence mismatch.\n"
                f"Chain index={index_a}\n"
                f"Chain key={chain_key}\n"
                f"Interface key={interface_key}"
            )

        # Same source coordinates
        chain_residue = (
            chain_a.residues[
                index_a
            ]
        )

        interface_residue = (
            interface.residues[
                index_a
            ]
        )

        if not np.array_equal(
            chain_residue.n,
            interface_residue.n,
        ):

            raise GraphBuilderError(
                f"{views.ppi_id}: A N coordinate "
                "mismatch across views."
            )

        if not np.array_equal(
            chain_residue.ca,
            interface_residue.ca,
        ):

            raise GraphBuilderError(
                f"{views.ppi_id}: A CA coordinate "
                "mismatch across views."
            )

        if not np.array_equal(
            chain_residue.c,
            interface_residue.c,
        ):

            raise GraphBuilderError(
                f"{views.ppi_id}: A C coordinate "
                "mismatch across views."
            )

    # -------------------------------------------------------------------------
    # B correspondence
    # -------------------------------------------------------------------------

    for index_b in range(
        num_b
    ):

        interface_index = (
            num_a
            +
            index_b
        )

        chain_key = (
            chain_b.node_keys[
                index_b
            ]
        )

        interface_key = (
            interface.node_keys[
                interface_index
            ]
        )

        if chain_key != interface_key:

            raise GraphBuilderError(
                f"{views.ppi_id}: B residue "
                "correspondence mismatch.\n"
                f"Chain index={index_b}\n"
                f"Interface index={interface_index}\n"
                f"Chain key={chain_key}\n"
                f"Interface key={interface_key}"
            )

        chain_residue = (
            chain_b.residues[
                index_b
            ]
        )

        interface_residue = (
            interface.residues[
                interface_index
            ]
        )

        if not np.array_equal(
            chain_residue.n,
            interface_residue.n,
        ):

            raise GraphBuilderError(
                f"{views.ppi_id}: B N coordinate "
                "mismatch across views."
            )

        if not np.array_equal(
            chain_residue.ca,
            interface_residue.ca,
        ):

            raise GraphBuilderError(
                f"{views.ppi_id}: B CA coordinate "
                "mismatch across views."
            )

        if not np.array_equal(
            chain_residue.c,
            interface_residue.c,
        ):

            raise GraphBuilderError(
                f"{views.ppi_id}: B C coordinate "
                "mismatch across views."
            )


# =============================================================================
# Public correspondence utility
# =============================================================================

def build_view_correspondence(
    views: PPIGraphViews,
) -> Dict[
    str,
    np.ndarray,
]:
    """
    Return explicit Chain -> Interface node mappings.

    Returns
    -------
    {
        "A": [0, 1, ..., L_A - 1],

        "B": [
            L_A,
            L_A + 1,
            ...
            L_A + L_B - 1
        ]
    }

    These arrays will later allow:

        H_A^I =
            H_interface[
                correspondence["A"]
            ]

        H_B^I =
            H_interface[
                correspondence["B"]
            ]
    """

    num_a = (
        views.chain_a.num_nodes
    )

    num_b = (
        views.chain_b.num_nodes
    )

    mapping_a = np.arange(
        0,
        num_a,
        dtype=np.int64,
    )

    mapping_b = np.arange(
        num_a,
        num_a + num_b,
        dtype=np.int64,
    )

    # Validate against stable keys rather than trusting arithmetic alone.
    for chain_index, interface_index in enumerate(
        mapping_a
    ):

        if (
            views.chain_a.node_keys[
                chain_index
            ]
            !=
            views.interface.node_keys[
                int(
                    interface_index
                )
            ]
        ):

            raise GraphBuilderError(
                "Invalid A correspondence mapping."
            )

    for chain_index, interface_index in enumerate(
        mapping_b
    ):

        if (
            views.chain_b.node_keys[
                chain_index
            ]
            !=
            views.interface.node_keys[
                int(
                    interface_index
                )
            ]
        ):

            raise GraphBuilderError(
                "Invalid B correspondence mapping."
            )

    return {
        "A": mapping_a,
        "B": mapping_b,
    }


# =============================================================================
# Graph summary
# =============================================================================

def summarize_graph(
    graph: GraphView,
) -> str:
    """
    Human-readable graph summary.
    """

    lines = [
        f"Graph                 : {graph.name}",
        f"Nodes                 : {graph.num_nodes}",
        f"Directed edges        : {graph.num_edges}",
        f"Unique pairs          : {graph.num_unique_pairs}",
        (
            "Directed intra edges  : "
            f"{graph.num_intra_edges}"
        ),
        (
            "Directed cross edges  : "
            f"{graph.num_cross_edges}"
        ),
        (
            "Unique intra pairs    : "
            f"{graph.num_unique_intra_pairs}"
        ),
        (
            "Unique cross pairs    : "
            f"{graph.num_unique_cross_pairs}"
        ),
        (
            "Edge geometry shape   : "
            f"{graph.edge_geometry.shape}"
        ),
        (
            "Edge index shape      : "
            f"{graph.edge_index.shape}"
        ),
    ]

    return "\n".join(
        lines
    )


# =============================================================================
# Standalone smoke test
# =============================================================================

def main():
    """
    Integration smoke test using 3hch_A_B.

    Expected Test2/Test3 unique-pair counts:

        A intra = 54
        B intra = 45
        Cross   = 78

    Because production graphs are directed:

        G_A^C:
            54 * 2 = 108 edges

        G_B^C:
            45 * 2 = 90 edges

        G_AB^I:
            (54 + 45 + 78) * 2
            = 354 edges
    """

    print(
        "=" * 100
    )

    print(
        "PAIR-3D Graph Builder Smoke Test"
    )

    print(
        "=" * 100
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
        f"{GEOMETRY_DIM}"
    )

    # -------------------------------------------------------------------------
    # Load PPI
    # -------------------------------------------------------------------------

    ppi = load_ppi(
        "3hch_A_B"
    )

    # -------------------------------------------------------------------------
    # Build all views
    # -------------------------------------------------------------------------

    views = (
        build_graph_views(
            ppi
        )
    )

    correspondence = (
        build_view_correspondence(
            views
        )
    )

    # -------------------------------------------------------------------------
    # Print
    # -------------------------------------------------------------------------

    print(
        "\n"
        + "=" * 100
    )

    print(
        "G_A^C"
    )

    print(
        "=" * 100
    )

    print(
        summarize_graph(
            views.chain_a
        )
    )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "G_B^C"
    )

    print(
        "=" * 100
    )

    print(
        summarize_graph(
            views.chain_b
        )
    )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "G_AB^I"
    )

    print(
        "=" * 100
    )

    print(
        summarize_graph(
            views.interface
        )
    )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "View Correspondence"
    )

    print(
        "=" * 100
    )

    print(
        "\nA Chain -> Interface:"
    )

    print(
        correspondence[
            "A"
        ]
    )

    print(
        "\nB Chain -> Interface:"
    )

    print(
        correspondence[
            "B"
        ]
    )

    # -------------------------------------------------------------------------
    # Expected counts from Test2/Test3
    # -------------------------------------------------------------------------

    assert (
        views.chain_a.num_nodes
        ==
        26
    )

    assert (
        views.chain_b.num_nodes
        ==
        24
    )

    assert (
        views.interface.num_nodes
        ==
        50
    )

    # A intra
    assert (
        views.chain_a.num_unique_intra_pairs
        ==
        54
    )

    assert (
        views.chain_a.num_edges
        ==
        108
    )

    assert (
        views.chain_a.num_cross_edges
        ==
        0
    )

    # B intra
    assert (
        views.chain_b.num_unique_intra_pairs
        ==
        45
    )

    assert (
        views.chain_b.num_edges
        ==
        90
    )

    assert (
        views.chain_b.num_cross_edges
        ==
        0
    )

    # Interface
    assert (
        views.interface.num_unique_intra_pairs
        ==
        99
    )

    assert (
        views.interface.num_unique_cross_pairs
        ==
        78
    )

    assert (
        views.interface.num_intra_edges
        ==
        198
    )

    assert (
        views.interface.num_cross_edges
        ==
        156
    )

    assert (
        views.interface.num_edges
        ==
        354
    )

    # Geometry
    assert (
        views.chain_a.edge_geometry.shape
        ==
        (
            108,
            28,
        )
    )

    assert (
        views.chain_b.edge_geometry.shape
        ==
        (
            90,
            28,
        )
    )

    assert (
        views.interface.edge_geometry.shape
        ==
        (
            354,
            28,
        )
    )

    # -------------------------------------------------------------------------
    # Node ordering
    # -------------------------------------------------------------------------

    assert np.all(
        views.interface.node_partners[
            :26
        ]
        ==
        0
    )

    assert np.all(
        views.interface.node_partners[
            26:
        ]
        ==
        1
    )

    # -------------------------------------------------------------------------
    # Correspondence
    # -------------------------------------------------------------------------

    assert np.array_equal(
        correspondence[
            "A"
        ],
        np.arange(
            0,
            26,
            dtype=np.int64,
        ),
    )

    assert np.array_equal(
        correspondence[
            "B"
        ],
        np.arange(
            26,
            50,
            dtype=np.int64,
        ),
    )

    # -------------------------------------------------------------------------
    # Relation semantics
    # -------------------------------------------------------------------------

    interface = (
        views.interface
    )

    for edge_idx in range(
        interface.num_edges
    ):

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

        relation = int(
            interface.edge_type[
                edge_idx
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

        if relation == EDGE_TYPE_INTRA:

            assert (
                source_partner
                ==
                target_partner
            )

        elif relation == EDGE_TYPE_CROSS:

            assert (
                source_partner
                !=
                target_partner
            )

        else:

            raise AssertionError(
                f"Unexpected relation type: "
                f"{relation}"
            )

    # -------------------------------------------------------------------------
    # Every pair is bidirectional
    # -------------------------------------------------------------------------

    unique_pair_ids, counts = (
        np.unique(
            interface.edge_pair_id,
            return_counts=True,
        )
    )

    assert np.all(
        counts
        ==
        2
    )

    # -------------------------------------------------------------------------
    # Geometry finite
    # -------------------------------------------------------------------------

    assert np.all(
        np.isfinite(
            views.chain_a.edge_geometry
        )
    )

    assert np.all(
        np.isfinite(
            views.chain_b.edge_geometry
        )
    )

    assert np.all(
        np.isfinite(
            views.interface.edge_geometry
        )
    )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "Smoke test: PASS"
    )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()