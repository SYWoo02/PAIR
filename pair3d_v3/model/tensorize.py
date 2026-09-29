"""
GraphView -> PyTorch Tensor conversion.

Test18-B
===============================================================================

Node-side additional features:

    sidechain_direction : [N, 3]

        local CA -> side-chain heavy-atom centroid direction

    sidechain_mask      : [N, 1]

        1 if usable side-chain centroid exists
        0 otherwise

Existing 28D edge geometry remains unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from pair3d_v3.data.graph_builder import (
    GraphView,
)

from pair3d_v3.data.geometry import (
    build_local_frames,
    compute_sidechain_geometries,
)


# =============================================================================
# Amino acids
# =============================================================================

AA_TO_INDEX = {
    "ALA": 0,
    "ARG": 1,
    "ASN": 2,
    "ASP": 3,
    "CYS": 4,
    "GLN": 5,
    "GLU": 6,
    "GLY": 7,
    "HIS": 8,
    "ILE": 9,
    "LEU": 10,
    "LYS": 11,
    "MET": 12,
    "PHE": 13,
    "PRO": 14,
    "SER": 15,
    "THR": 16,
    "TRP": 17,
    "TYR": 18,
    "VAL": 19,
}

UNKNOWN_AA_INDEX = 20


# =============================================================================
# Tensor batch
# =============================================================================

@dataclass
class GraphTensorBatch:

    amino_acid_index: torch.Tensor

    sidechain_direction: torch.Tensor
    sidechain_mask: torch.Tensor

    edge_index: torch.Tensor
    edge_geometry: torch.Tensor
    edge_type: torch.Tensor

    def to(
        self,
        device: torch.device | str,
    ) -> "GraphTensorBatch":

        return GraphTensorBatch(
            amino_acid_index=(
                self.amino_acid_index.to(
                    device
                )
            ),

            sidechain_direction=(
                self.sidechain_direction.to(
                    device
                )
            ),

            sidechain_mask=(
                self.sidechain_mask.to(
                    device
                )
            ),

            edge_index=(
                self.edge_index.to(
                    device
                )
            ),

            edge_geometry=(
                self.edge_geometry.to(
                    device
                )
            ),

            edge_type=(
                self.edge_type.to(
                    device
                )
            ),
        )


# =============================================================================
# Graph -> tensors
# =============================================================================

def graph_to_tensors(
    graph: GraphView,
) -> GraphTensorBatch:

    # -------------------------------------------------------------------------
    # Amino-acid identity
    # -------------------------------------------------------------------------

    amino_acid_index = torch.tensor(
        [
            AA_TO_INDEX.get(
                residue.res_name,
                UNKNOWN_AA_INDEX,
            )
            for residue
            in graph.residues
        ],
        dtype=torch.long,
    )

    # -------------------------------------------------------------------------
    # Side-chain centroid geometry
    # -------------------------------------------------------------------------

    frames = (
        build_local_frames(
            graph.residues
        )
    )

    sidechain_features = (
        compute_sidechain_geometries(
            residues=graph.residues,
            frames=frames,
        )
    )

    num_nodes = len(
        graph.residues
    )

    if num_nodes == 0:

        sidechain_direction = (
            torch.empty(
                (
                    0,
                    3,
                ),
                dtype=torch.float32,
            )
        )

        sidechain_mask = (
            torch.empty(
                (
                    0,
                    1,
                ),
                dtype=torch.float32,
            )
        )

    else:

        direction_array = np.stack(
            [
                feature.direction
                for feature
                in sidechain_features
            ],
            axis=0,
        ).astype(
            np.float32
        )

        mask_array = np.asarray(
            [
                feature.mask
                for feature
                in sidechain_features
            ],
            dtype=np.float32,
        ).reshape(
            -1,
            1,
        )

        sidechain_direction = (
            torch.from_numpy(
                direction_array
            )
        )

        sidechain_mask = (
            torch.from_numpy(
                mask_array
            )
        )

    # -------------------------------------------------------------------------
    # Existing graph tensors
    # -------------------------------------------------------------------------

    edge_index = torch.as_tensor(
        graph.edge_index,
        dtype=torch.long,
    )

    edge_geometry = torch.as_tensor(
        graph.edge_geometry,
        dtype=torch.float32,
    )

    edge_type = torch.as_tensor(
        graph.edge_type,
        dtype=torch.long,
    )

    # -------------------------------------------------------------------------
    # Sanity
    # -------------------------------------------------------------------------

    if sidechain_direction.shape != (
        num_nodes,
        3,
    ):

        raise RuntimeError(
            "Unexpected sidechain_direction "
            f"shape: {sidechain_direction.shape}"
        )

    if sidechain_mask.shape != (
        num_nodes,
        1,
    ):

        raise RuntimeError(
            "Unexpected sidechain_mask "
            f"shape: {sidechain_mask.shape}"
        )

    if not torch.isfinite(
        sidechain_direction
    ).all():

        raise RuntimeError(
            "Non-finite side-chain direction."
        )

    if not torch.isfinite(
        sidechain_mask
    ).all():

        raise RuntimeError(
            "Non-finite side-chain mask."
        )

    valid_mask_values = (
        (
            sidechain_mask
            ==
            0.0
        )
        |
        (
            sidechain_mask
            ==
            1.0
        )
    )

    if not torch.all(
        valid_mask_values
    ):

        raise RuntimeError(
            "sidechain_mask must contain "
            "only 0 or 1."
        )

    return GraphTensorBatch(
        amino_acid_index=(
            amino_acid_index
        ),

        sidechain_direction=(
            sidechain_direction
        ),

        sidechain_mask=(
            sidechain_mask
        ),

        edge_index=edge_index,

        edge_geometry=(
            edge_geometry
        ),

        edge_type=edge_type,
    )