"""
PAIR-3D Shared Geometric Encoder

Test18-B
===============================================================================

Original node initialization:

    h_i^(0) = Emb(AA_i)

Test18-B node initialization:

    x_i^SC =
        [
            local CA -> side-chain centroid direction [3],
            side-chain validity mask                 [1]
        ]

    h_i^(0)
        =
        Emb(AA_i)
        +
        W_SC x_i^SC

where:

    W_SC : Linear(4 -> NODE_DIM, bias=False)

Why bias=False?
-------------------------------------------------------------------------------

For Gly or unavailable side-chain geometry:

    x_i^SC = [0, 0, 0, 0]

therefore:

    W_SC x_i^SC = 0

and the original AA-only representation is preserved.

Existing edge geometry remains:

    16 RBF
    + 3 direction
    + 9 orientation
    = 28D
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from pair3d_v3.data.geometry import (
    GEOMETRY_DIM,
)


# =============================================================================
# Configuration
# =============================================================================

NUM_AMINO_ACIDS = 21

NODE_DIM = 128
EDGE_DIM = 128

EDGE_TYPE_DIM = 16

NUM_EDGE_TYPES = 2

NUM_HEADS = 4
NUM_LAYERS = 4

DROPOUT = 0.0

SIDECHAIN_INPUT_DIM = 4


# =============================================================================
# Encoder output
# =============================================================================

@dataclass
class EncoderOutput:

    node_states: torch.Tensor
    edge_states: torch.Tensor


# =============================================================================
# Relation initialization
# =============================================================================

class RelationInitializer(
    nn.Module
):

    def __init__(
        self,
        edge_dim: int = EDGE_DIM,
        edge_type_dim: int = EDGE_TYPE_DIM,
    ):

        super().__init__()

        self.edge_type_embedding = (
            nn.Embedding(
                NUM_EDGE_TYPES,
                edge_type_dim,
            )
        )

        input_dim = (
            GEOMETRY_DIM
            +
            edge_type_dim
        )

        self.mlp = nn.Sequential(
            nn.Linear(
                input_dim,
                edge_dim,
            ),

            nn.SiLU(),

            nn.Linear(
                edge_dim,
                edge_dim,
            ),
        )

        self.norm = (
            nn.LayerNorm(
                edge_dim
            )
        )

    def forward(
        self,
        geometry: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:

        type_embedding = (
            self.edge_type_embedding(
                edge_type
            )
        )

        x = torch.cat(
            [
                geometry,
                type_embedding,
            ],
            dim=-1,
        )

        edge_state = (
            self.mlp(
                x
            )
        )

        return self.norm(
            edge_state
        )


# =============================================================================
# Node-relation interaction
# =============================================================================

class NodeRelationBlock(
    nn.Module
):

    def __init__(
        self,
        node_dim: int = NODE_DIM,
        edge_dim: int = EDGE_DIM,
        num_heads: int = NUM_HEADS,
        dropout: float = DROPOUT,
    ):

        super().__init__()

        if (
            node_dim
            %
            num_heads
            !=
            0
        ):

            raise ValueError(
                "node_dim must be divisible "
                "by num_heads."
            )

        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.num_heads = num_heads

        self.head_dim = (
            node_dim
            //
            num_heads
        )

        # ---------------------------------------------------------------------
        # Relation update
        # ---------------------------------------------------------------------

        self.edge_update = (
            nn.Sequential(
                nn.Linear(
                    node_dim * 2
                    +
                    edge_dim,
                    edge_dim * 2,
                ),

                nn.SiLU(),

                nn.Linear(
                    edge_dim * 2,
                    edge_dim,
                ),
            )
        )

        self.edge_norm = (
            nn.LayerNorm(
                edge_dim
            )
        )

        # ---------------------------------------------------------------------
        # Relation-aware attention
        # ---------------------------------------------------------------------

        self.query_projection = (
            nn.Linear(
                node_dim,
                node_dim,
                bias=False,
            )
        )

        self.key_projection = (
            nn.Linear(
                node_dim
                +
                edge_dim,
                node_dim,
                bias=False,
            )
        )

        self.value_projection = (
            nn.Linear(
                node_dim
                +
                edge_dim,
                node_dim,
                bias=False,
            )
        )

        self.output_projection = (
            nn.Linear(
                node_dim,
                node_dim,
            )
        )

        self.node_norm_1 = (
            nn.LayerNorm(
                node_dim
            )
        )

        # ---------------------------------------------------------------------
        # Node FFN
        # ---------------------------------------------------------------------

        self.ffn = nn.Sequential(
            nn.Linear(
                node_dim,
                node_dim * 4,
            ),

            nn.SiLU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                node_dim * 4,
                node_dim,
            ),
        )

        self.node_norm_2 = (
            nn.LayerNorm(
                node_dim
            )
        )

        self.dropout = (
            nn.Dropout(
                dropout
            )
        )

    def forward(
        self,
        node_states: torch.Tensor,
        edge_states: torch.Tensor,
        edge_index: torch.Tensor,
    ):

        source = (
            edge_index[0]
        )

        target = (
            edge_index[1]
        )

        source_state = (
            node_states[
                source
            ]
        )

        target_state = (
            node_states[
                target
            ]
        )

        # =====================================================================
        # 1. Relation update
        # =====================================================================

        edge_input = torch.cat(
            [
                source_state,
                edge_states,
                target_state,
            ],
            dim=-1,
        )

        edge_delta = (
            self.edge_update(
                edge_input
            )
        )

        updated_edge_states = (
            self.edge_norm(
                edge_states
                +
                self.dropout(
                    edge_delta
                )
            )
        )

        # =====================================================================
        # 2. Relation-aware attention
        # =====================================================================

        q = (
            self.query_projection(
                node_states
            )
        )

        kv_input = torch.cat(
            [
                source_state,
                updated_edge_states,
            ],
            dim=-1,
        )

        k = (
            self.key_projection(
                kv_input
            )
        )

        v = (
            self.value_projection(
                kv_input
            )
        )

        q = q.view(
            q.shape[0],
            self.num_heads,
            self.head_dim,
        )

        k = k.view(
            k.shape[0],
            self.num_heads,
            self.head_dim,
        )

        v = v.view(
            v.shape[0],
            self.num_heads,
            self.head_dim,
        )

        attention_logits = (
            q[
                target
            ]
            *
            k
        ).sum(
            dim=-1
        )

        attention_logits = (
            attention_logits
            /
            (
                self.head_dim
                **
                0.5
            )
        )

        attention_weights = (
            self._segment_softmax(
                attention_logits,
                target,
                node_states.shape[0],
            )
        )

        messages = (
            attention_weights.unsqueeze(
                -1
            )
            *
            v
        )

        aggregated = torch.zeros(
            (
                node_states.shape[0],
                self.num_heads,
                self.head_dim,
            ),
            dtype=node_states.dtype,
            device=node_states.device,
        )

        aggregated.index_add_(
            0,
            target,
            messages,
        )

        aggregated = (
            aggregated.reshape(
                node_states.shape[0],
                self.node_dim,
            )
        )

        node_delta = (
            self.output_projection(
                aggregated
            )
        )

        updated_node_states = (
            self.node_norm_1(
                node_states
                +
                self.dropout(
                    node_delta
                )
            )
        )

        # =====================================================================
        # 3. Node FFN
        # =====================================================================

        ffn_delta = (
            self.ffn(
                updated_node_states
            )
        )

        updated_node_states = (
            self.node_norm_2(
                updated_node_states
                +
                self.dropout(
                    ffn_delta
                )
            )
        )

        return (
            updated_node_states,
            updated_edge_states,
        )

    @staticmethod
    def _segment_softmax(
        logits: torch.Tensor,
        target: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:

        weights = torch.zeros_like(
            logits
        )

        for node_idx in range(
            num_nodes
        ):

            mask = (
                target
                ==
                node_idx
            )

            if not torch.any(
                mask
            ):

                continue

            weights[
                mask
            ] = torch.softmax(
                logits[
                    mask
                ],
                dim=0,
            )

        return weights


# =============================================================================
# Shared Geometric Encoder
# =============================================================================

class SharedGeometricEncoder(
    nn.Module
):

    def __init__(
        self,
        node_dim: int = NODE_DIM,
        edge_dim: int = EDGE_DIM,
        edge_type_dim: int = EDGE_TYPE_DIM,
        num_heads: int = NUM_HEADS,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
    ):

        super().__init__()

        self.node_dim = node_dim
        self.edge_dim = edge_dim

        # ---------------------------------------------------------------------
        # AA identity
        # ---------------------------------------------------------------------

        self.amino_acid_embedding = (
            nn.Embedding(
                NUM_AMINO_ACIDS,
                node_dim,
            )
        )

        # ---------------------------------------------------------------------
        # Test18-B side-chain centroid direction
        #
        # input:
        #
        #   [dir_x, dir_y, dir_z, mask]
        #
        # bias=False means zero input contributes exactly zero.
        # ---------------------------------------------------------------------

        self.sidechain_projection = (
            nn.Linear(
                SIDECHAIN_INPUT_DIM,
                node_dim,
                bias=False,
            )
        )

        self.relation_initializer = (
            RelationInitializer(
                edge_dim=edge_dim,
                edge_type_dim=(
                    edge_type_dim
                ),
            )
        )

        self.layers = nn.ModuleList(
            [
                NodeRelationBlock(
                    node_dim=node_dim,
                    edge_dim=edge_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(
                    num_layers
                )
            ]
        )

    def forward(
        self,
        amino_acid_index: torch.Tensor,
        edge_index: torch.Tensor,
        edge_geometry: torch.Tensor,
        edge_type: torch.Tensor,
        sidechain_direction: torch.Tensor | None = None,
        sidechain_mask: torch.Tensor | None = None,
    ) -> EncoderOutput:
        """
        amino_acid_index:
            [N]

        sidechain_direction:
            [N, 3]

            local CA -> side-chain centroid direction

        sidechain_mask:
            [N, 1]

        edge_index:
            [2, E]

        edge_geometry:
            [E, 28]

        edge_type:
            [E]

        Backward compatibility
        -----------------------------------------------------------------------

        Older callers that do not provide sidechain_direction/mask
        remain valid.

        In that case:

            sidechain feature = 0

        and the model reduces to the original AA-only initialization.
        """

        # =====================================================================
        # AA representation
        # =====================================================================

        aa_state = (
            self.amino_acid_embedding(
                amino_acid_index
            )
        )

        num_nodes = int(
            amino_acid_index.shape[0]
        )

        # =====================================================================
        # Side-chain inputs
        # =====================================================================

        if sidechain_direction is None:

            sidechain_direction = (
                torch.zeros(
                    (
                        num_nodes,
                        3,
                    ),
                    dtype=aa_state.dtype,
                    device=aa_state.device,
                )
            )

        if sidechain_mask is None:

            sidechain_mask = (
                torch.zeros(
                    (
                        num_nodes,
                        1,
                    ),
                    dtype=aa_state.dtype,
                    device=aa_state.device,
                )
            )

        if sidechain_direction.shape != (
            num_nodes,
            3,
        ):

            raise ValueError(
                "sidechain_direction must "
                f"have shape ({num_nodes}, 3), "
                f"got "
                f"{tuple(sidechain_direction.shape)}"
            )

        if sidechain_mask.shape != (
            num_nodes,
            1,
        ):

            raise ValueError(
                "sidechain_mask must "
                f"have shape ({num_nodes}, 1), "
                f"got "
                f"{tuple(sidechain_mask.shape)}"
            )

        sidechain_direction = (
            sidechain_direction.to(
                dtype=aa_state.dtype,
                device=aa_state.device,
            )
        )

        sidechain_mask = (
            sidechain_mask.to(
                dtype=aa_state.dtype,
                device=aa_state.device,
            )
        )

        # Invalid side-chain directions are guaranteed zero.
        sidechain_direction = (
            sidechain_direction
            *
            sidechain_mask
        )

        sidechain_input = (
            torch.cat(
                [
                    sidechain_direction,
                    sidechain_mask,
                ],
                dim=-1,
            )
        )

        sidechain_state = (
            self.sidechain_projection(
                sidechain_input
            )
        )

        node_states = (
            aa_state
            +
            sidechain_state
        )

        # =====================================================================
        # Initial edge representation
        # =====================================================================

        edge_states = (
            self.relation_initializer(
                edge_geometry,
                edge_type,
            )
        )

        # =====================================================================
        # Message passing
        # =====================================================================

        for layer in self.layers:

            (
                node_states,
                edge_states,
            ) = layer(
                node_states,
                edge_states,
                edge_index,
            )

        return EncoderOutput(
            node_states=node_states,
            edge_states=edge_states,
        )