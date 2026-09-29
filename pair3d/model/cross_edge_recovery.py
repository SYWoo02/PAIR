import torch
import torch.nn as nn

class CrossEdgeExistenceHead(nn.Module):
    """
    Symmetric physical-pair classifier.

    For endpoint embeddings h_i, h_j:

        z_ij = [
            h_i + h_j,
            |h_i - h_j|
        ]

    Therefore:

        z_ij = z_ji

    Output:
        raw binary-classification logit
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        decoder_dim: int = 128,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                2 * hidden_dim,
                decoder_dim,
            ),
            nn.SiLU(),

            nn.Linear(
                decoder_dim,
                decoder_dim,
            ),
            nn.SiLU(),

            nn.Linear(
                decoder_dim,
                1,
            ),
        )

    def forward(
        self,
        h_i: torch.Tensor,
        h_j: torch.Tensor,
    ) -> torch.Tensor:

        pair_feature = torch.cat(
            [
                h_i + h_j,
                torch.abs(
                    h_i - h_j
                ),
            ],
            dim=-1,
        )

        return (
            self.network(
                pair_feature
            )
            .squeeze(-1)
        )


class CrossEdgeRecoveryModel(nn.Module):
    def __init__(self, geometric_encoder, hidden_dim: int = 128):
        super().__init__()
        self.geometric_encoder = geometric_encoder
        self.existence_head = CrossEdgeExistenceHead(hidden_dim=hidden_dim)

    def encode(self, batch):
        return self.geometric_encoder(
            amino_acid_index=batch.amino_acid_index,
            edge_index=batch.edge_index,
            edge_geometry=batch.edge_geometry,
            edge_type=batch.edge_type,
        )
