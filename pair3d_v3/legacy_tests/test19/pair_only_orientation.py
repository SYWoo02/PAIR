"""
PAIR-3D Test19
Pair-only Orientation Reconstruction Control

===============================================================================
Purpose
===============================================================================

Test17 Orientation:

    Global Mean           : 0.33062019
    PAIR-3D backbone best : 0.32820431

Test18-B Orientation + side-chain centroid:

    best                  : 0.32892319

Both remain very close to Global Mean.

Test19 asks:

    Can the masked orientation be predicted from only the local visible
    information of the same residue pair?

No graph message passing is used.

No Chain / Interface contextual encoder is used.

No canonical relation encoder is used.

===============================================================================
Pair-only inputs
===============================================================================

For ordered edge i -> j:

    visible geometry:

        RBF       [16]
        Direction [3]

    amino-acid identity:

        Emb(AA_i)
        Emb(AA_j)

Pair-only baseline:

    [
        RBF_ij
        Direction_ij
        AA_i
        AA_j
    ]

Pair-only + side-chain:

    [
        RBF_ij
        Direction_ij
        AA_i
        AA_j
        SC_i
        mask_i
        SC_j
        mask_j
    ]

Target:

    Orientation_ij [9]

The A->B and B->A directions are predicted independently using the same MLP.

===============================================================================
Experimental control
===============================================================================

Uses the same:

    - deterministic 20 / 5 dataset subset
    - MASK_RATIO = 0.15
    - validation mask seeds
    - training mask seeds
    - 3000 steps
    - AdamW
    - cosine LR schedule

as Test17 / Test18.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import torch
import torch.nn as nn

from pair3d_v3.model.tensorize import (
    AA_TO_INDEX,
)

from pair3d_v3.objective.masked_cross_geometry import (
    extract_cross_pair_edges,
)

from pair3d_v3.test12.train_small_multi_ppi import (
    select_small_dataset,
)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

MASK_RATIO = 0.15

NUM_STEPS = 3000

INITIAL_LR = 1e-3
MIN_LR = 1e-4
WEIGHT_DECAY = 0.0

PRINT_EVERY = 50
EVAL_EVERY = 200

TRAIN_WINDOW = 100

TRAIN_MASK_BASE_SEED = 700000
VAL_MASK_BASE_SEED = 800000

AA_EMBED_DIM = 32

HIDDEN_DIM = 256

ORIENTATION_SLICE = slice(
    19,
    28,
)

VISIBLE_GEOMETRY_SLICE = slice(
    0,
    19,
)

ORIENTATION_DIM = 9

NUM_AMINO_ACIDS = 21

UNKNOWN_AA_INDEX = 20


# =============================================================================
# Reference values
# =============================================================================

GLOBAL_MEAN_REFERENCE = 0.33062019

TEST17_BACKBONE_BEST = 0.32820431

TEST18_SIDECHAIN_BEST = 0.32892319


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(
    seed: int,
):

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# =============================================================================
# Pair selection
# =============================================================================

def select_masked_pairs(
    bundle,
    mask_ratio: float,
    seed: int,
):
    """
    Select physical cross-chain pairs.

    Same physical-pair selection rule as Test17 / Test18.
    """

    records = (
        extract_cross_pair_edges(
            graph=(
                bundle
                .views
                .interface
            ),

            len_a=(
                bundle.len_a
            ),
        )
    )

    num_pairs = len(
        records
    )

    if num_pairs == 0:

        raise ValueError(
            f"No cross pairs for "
            f"{bundle.ppi_id}"
        )

    num_masked = max(
        1,
        int(
            round(
                num_pairs
                *
                mask_ratio
            )
        ),
    )

    num_masked = min(
        num_masked,
        num_pairs,
    )

    rng = np.random.default_rng(
        seed
    )

    selected_indices = (
        rng.choice(
            num_pairs,
            size=num_masked,
            replace=False,
        )
    )

    selected_records = [
        records[
            int(
                index
            )
        ]
        for index
        in selected_indices
    ]

    return selected_records


# =============================================================================
# Pair-only model
# =============================================================================

class PairOnlyOrientationModel(
    nn.Module
):
    """
    Shared ordered pair predictor.

    Two modes:

        use_sidechain=False

        use_sidechain=True
    """

    def __init__(
        self,
        use_sidechain: bool,
    ):

        super().__init__()

        self.use_sidechain = (
            use_sidechain
        )

        self.aa_embedding = (
            nn.Embedding(
                NUM_AMINO_ACIDS,
                AA_EMBED_DIM,
            )
        )

        # --------------------------------------------------------------
        # visible geometry:
        #
        # RBF 16 + Direction 3 = 19
        #
        # AA_i + AA_j:
        #
        # 32 + 32
        # --------------------------------------------------------------

        input_dim = (
            19
            +
            AA_EMBED_DIM
            +
            AA_EMBED_DIM
        )

        # --------------------------------------------------------------
        # Side-chain:
        #
        # source:
        #     direction 3
        #     mask 1
        #
        # destination:
        #     direction 3
        #     mask 1
        #
        # total = 8
        # --------------------------------------------------------------

        if self.use_sidechain:

            input_dim += 8

        self.network = nn.Sequential(
            nn.Linear(
                input_dim,
                HIDDEN_DIM,
            ),

            nn.SiLU(),

            nn.Linear(
                HIDDEN_DIM,
                HIDDEN_DIM,
            ),

            nn.SiLU(),

            nn.Linear(
                HIDDEN_DIM,
                ORIENTATION_DIM,
            ),
        )

    def forward(
        self,
        visible_geometry,
        source_aa,
        destination_aa,
        source_sc_direction=None,
        source_sc_mask=None,
        destination_sc_direction=None,
        destination_sc_mask=None,
    ):

        source_aa_embedding = (
            self.aa_embedding(
                source_aa
            )
        )

        destination_aa_embedding = (
            self.aa_embedding(
                destination_aa
            )
        )

        parts = [
            visible_geometry,
            source_aa_embedding,
            destination_aa_embedding,
        ]

        if self.use_sidechain:

            required = (
                source_sc_direction,
                source_sc_mask,
                destination_sc_direction,
                destination_sc_mask,
            )

            if any(
                item is None
                for item
                in required
            ):

                raise ValueError(
                    "Side-chain model requires "
                    "all side-chain inputs."
                )

            parts.extend(
                [
                    source_sc_direction
                    *
                    source_sc_mask,

                    source_sc_mask,

                    destination_sc_direction
                    *
                    destination_sc_mask,

                    destination_sc_mask,
                ]
            )

        x = torch.cat(
            parts,
            dim=-1,
        )

        return self.network(
            x
        )


# =============================================================================
# Ordered-pair data extraction
# =============================================================================

def gather_ordered_pair_batch(
    bundle,
    selected_records,
):
    """
    Construct A->B and B->A ordered inputs from the same physical pairs.

    Interface node ordering:

        A:
            [0, len_a)

        B:
            [len_a, len_a + len_b)
    """

    device = (
        bundle
        .batch_i
        .edge_geometry
        .device
    )

    edge_ab_indices = torch.tensor(
        [
            int(
                record[
                    "edge_ab"
                ]
            )
            for record
            in selected_records
        ],
        dtype=torch.long,
        device=device,
    )

    edge_ba_indices = torch.tensor(
        [
            int(
                record[
                    "edge_ba"
                ]
            )
            for record
            in selected_records
        ],
        dtype=torch.long,
        device=device,
    )

    pair_ids = torch.tensor(
        [
            int(
                record[
                    "pair_id"
                ]
            )
            for record
            in selected_records
        ],
        dtype=torch.long,
        device=device,
    )

    # -------------------------------------------------------------------------
    # Recover endpoint indices from the directed edge topology.
    # -------------------------------------------------------------------------

    edge_index = (
        bundle
        .batch_i
        .edge_index
    )

    source_ab = (
        edge_index[
            0,
            edge_ab_indices,
        ]
    )

    destination_ab = (
        edge_index[
            1,
            edge_ab_indices,
        ]
    )

    source_ba = (
        edge_index[
            0,
            edge_ba_indices,
        ]
    )

    destination_ba = (
        edge_index[
            1,
            edge_ba_indices,
        ]
    )

    # -------------------------------------------------------------------------
    # Sanity:
    #
    # A->B:
    #     source < len_a
    #     destination >= len_a
    #
    # B->A is the reverse.
    # -------------------------------------------------------------------------

    if not torch.all(
        source_ab
        <
        bundle.len_a
    ):

        raise RuntimeError(
            "Unexpected A->B source indexing."
        )

    if not torch.all(
        destination_ab
        >=
        bundle.len_a
    ):

        raise RuntimeError(
            "Unexpected A->B destination indexing."
        )

    if not torch.all(
        source_ba
        >=
        bundle.len_a
    ):

        raise RuntimeError(
            "Unexpected B->A source indexing."
        )

    if not torch.all(
        destination_ba
        <
        bundle.len_a
    ):

        raise RuntimeError(
            "Unexpected B->A destination indexing."
        )

    geometry = (
        bundle
        .batch_i
        .edge_geometry
    )

    # -------------------------------------------------------------------------
    # Visible pair geometry
    #
    # 0:16  RBF
    # 16:19 Direction
    #
    # Orientation is NOT supplied.
    # -------------------------------------------------------------------------

    visible_ab = (
        geometry[
            edge_ab_indices,
            VISIBLE_GEOMETRY_SLICE,
        ]
    )

    visible_ba = (
        geometry[
            edge_ba_indices,
            VISIBLE_GEOMETRY_SLICE,
        ]
    )

    target_ab = (
        geometry[
            edge_ab_indices,
            ORIENTATION_SLICE,
        ]
    )

    target_ba = (
        geometry[
            edge_ba_indices,
            ORIENTATION_SLICE,
        ]
    )

    # -------------------------------------------------------------------------
    # AA identities
    # -------------------------------------------------------------------------

    amino_acid_index = (
        bundle
        .batch_i
        .amino_acid_index
    )

    source_aa_ab = (
        amino_acid_index[
            source_ab
        ]
    )

    destination_aa_ab = (
        amino_acid_index[
            destination_ab
        ]
    )

    source_aa_ba = (
        amino_acid_index[
            source_ba
        ]
    )

    destination_aa_ba = (
        amino_acid_index[
            destination_ba
        ]
    )

    # -------------------------------------------------------------------------
    # Side-chain node features
    # -------------------------------------------------------------------------

    sc_direction = (
        bundle
        .batch_i
        .sidechain_direction
    )

    sc_mask = (
        bundle
        .batch_i
        .sidechain_mask
    )

    return {
        "pair_ids":
            pair_ids,

        "visible_ab":
            visible_ab,

        "visible_ba":
            visible_ba,

        "target_ab":
            target_ab,

        "target_ba":
            target_ba,

        "source_aa_ab":
            source_aa_ab,

        "destination_aa_ab":
            destination_aa_ab,

        "source_aa_ba":
            source_aa_ba,

        "destination_aa_ba":
            destination_aa_ba,

        "source_sc_ab":
            sc_direction[
                source_ab
            ],

        "destination_sc_ab":
            sc_direction[
                destination_ab
            ],

        "source_sc_mask_ab":
            sc_mask[
                source_ab
            ],

        "destination_sc_mask_ab":
            sc_mask[
                destination_ab
            ],

        "source_sc_ba":
            sc_direction[
                source_ba
            ],

        "destination_sc_ba":
            sc_direction[
                destination_ba
            ],

        "source_sc_mask_ba":
            sc_mask[
                source_ba
            ],

        "destination_sc_mask_ba":
            sc_mask[
                destination_ba
            ],
    }


# =============================================================================
# Loss
# =============================================================================

def bidirectional_loss(
    pred_ab,
    target_ab,
    pred_ba,
    target_ba,
):

    loss_ab = torch.mean(
        (
            pred_ab
            -
            target_ab
        )
        **
        2
    )

    loss_ba = torch.mean(
        (
            pred_ba
            -
            target_ba
        )
        **
        2
    )

    total = (
        0.5
        *
        (
            loss_ab
            +
            loss_ba
        )
    )

    return {
        "total": total,
        "ab": loss_ab,
        "ba": loss_ba,
    }


# =============================================================================
# Model forward
# =============================================================================

def forward_pair_only(
    model,
    pair_batch,
):

    pred_ab = (
        model(
            visible_geometry=(
                pair_batch[
                    "visible_ab"
                ]
            ),

            source_aa=(
                pair_batch[
                    "source_aa_ab"
                ]
            ),

            destination_aa=(
                pair_batch[
                    "destination_aa_ab"
                ]
            ),

            source_sc_direction=(
                pair_batch[
                    "source_sc_ab"
                ]
            ),

            source_sc_mask=(
                pair_batch[
                    "source_sc_mask_ab"
                ]
            ),

            destination_sc_direction=(
                pair_batch[
                    "destination_sc_ab"
                ]
            ),

            destination_sc_mask=(
                pair_batch[
                    "destination_sc_mask_ab"
                ]
            ),
        )
    )

    pred_ba = (
        model(
            visible_geometry=(
                pair_batch[
                    "visible_ba"
                ]
            ),

            source_aa=(
                pair_batch[
                    "source_aa_ba"
                ]
            ),

            destination_aa=(
                pair_batch[
                    "destination_aa_ba"
                ]
            ),

            source_sc_direction=(
                pair_batch[
                    "source_sc_ba"
                ]
            ),

            source_sc_mask=(
                pair_batch[
                    "source_sc_mask_ba"
                ]
            ),

            destination_sc_direction=(
                pair_batch[
                    "destination_sc_ba"
                ]
            ),

            destination_sc_mask=(
                pair_batch[
                    "destination_sc_mask_ba"
                ]
            ),
        )
    )

    losses = (
        bidirectional_loss(
            pred_ab=(
                pred_ab
            ),

            target_ab=(
                pair_batch[
                    "target_ab"
                ]
            ),

            pred_ba=(
                pred_ba
            ),

            target_ba=(
                pair_batch[
                    "target_ba"
                ]
            ),
        )
    )

    return {
        "pred_ab":
            pred_ab,

        "pred_ba":
            pred_ba,

        "losses":
            losses,
    }


# =============================================================================
# Global mean
# =============================================================================

@torch.no_grad()
def compute_global_mean(
    train_bundles,
):

    values = []

    for bundle in train_bundles:

        records = (
            extract_cross_pair_edges(
                graph=(
                    bundle
                    .views
                    .interface
                ),

                len_a=(
                    bundle.len_a
                ),
            )
        )

        device = (
            bundle
            .batch_i
            .edge_geometry
            .device
        )

        edge_ab = torch.tensor(
            [
                int(
                    record[
                        "edge_ab"
                    ]
                )
                for record
                in records
            ],
            dtype=torch.long,
            device=device,
        )

        edge_ba = torch.tensor(
            [
                int(
                    record[
                        "edge_ba"
                    ]
                )
                for record
                in records
            ],
            dtype=torch.long,
            device=device,
        )

        geometry = (
            bundle
            .batch_i
            .edge_geometry
        )

        values.append(
            geometry[
                edge_ab,
                ORIENTATION_SLICE,
            ]
        )

        values.append(
            geometry[
                edge_ba,
                ORIENTATION_SLICE,
            ]
        )

    values = torch.cat(
        values,
        dim=0,
    )

    return (
        values.mean(
            dim=0
        ),

        int(
            values.shape[0]
        ),
    )


# =============================================================================
# Validation
# =============================================================================

@torch.no_grad()
def evaluate(
    model,
    global_mean,
    val_bundles,
    val_pair_batches,
):

    model.eval()

    per_ppi = []

    for bundle in val_bundles:

        pair_batch = (
            val_pair_batches[
                bundle.ppi_id
            ]
        )

        mean_ab = (
            global_mean
            .unsqueeze(
                0
            )
            .expand_as(
                pair_batch[
                    "target_ab"
                ]
            )
        )

        mean_ba = (
            global_mean
            .unsqueeze(
                0
            )
            .expand_as(
                pair_batch[
                    "target_ba"
                ]
            )
        )

        mean_losses = (
            bidirectional_loss(
                pred_ab=(
                    mean_ab
                ),

                target_ab=(
                    pair_batch[
                        "target_ab"
                    ]
                ),

                pred_ba=(
                    mean_ba
                ),

                target_ba=(
                    pair_batch[
                        "target_ba"
                    ]
                ),
            )
        )

        output = (
            forward_pair_only(
                model=(
                    model
                ),

                pair_batch=(
                    pair_batch
                ),
            )
        )

        losses = (
            output[
                "losses"
            ]
        )

        per_ppi.append(
            {
                "ppi_id":
                    bundle.ppi_id,

                "mean":
                    float(
                        mean_losses[
                            "total"
                        ].item()
                    ),

                "model":
                    float(
                        losses[
                            "total"
                        ].item()
                    ),

                "ab":
                    float(
                        losses[
                            "ab"
                        ].item()
                    ),

                "ba":
                    float(
                        losses[
                            "ba"
                        ].item()
                    ),
            }
        )

    return {
        "mean":
            float(
                np.mean(
                    [
                        x[
                            "mean"
                        ]
                        for x
                        in per_ppi
                    ]
                )
            ),

        "model":
            float(
                np.mean(
                    [
                        x[
                            "model"
                        ]
                        for x
                        in per_ppi
                    ]
                )
            ),

        "ab":
            float(
                np.mean(
                    [
                        x[
                            "ab"
                        ]
                        for x
                        in per_ppi
                    ]
                )
            ),

        "ba":
            float(
                np.mean(
                    [
                        x[
                            "ba"
                        ]
                        for x
                        in per_ppi
                    ]
                )
            ),

        "per_ppi":
            per_ppi,
    }


# =============================================================================
# One experiment
# =============================================================================

def run_one_experiment(
    use_sidechain: bool,
    train_bundles,
    val_bundles,
    global_mean,
    val_pair_batches,
    device,
):

    mode_name = (
        "PAIR-ONLY + SIDECHAIN"
        if use_sidechain
        else
        "PAIR-ONLY"
    )

    # -------------------------------------------------------------------------
    # Reset seed so both model variants start from reproducible states.
    # -------------------------------------------------------------------------

    set_seed(
        SEED
        +
        (
            100
            if use_sidechain
            else
            0
        )
    )

    model = (
        PairOnlyOrientationModel(
            use_sidechain=(
                use_sidechain
            )
        )
        .to(
            device
        )
    )

    optimizer = (
        torch.optim.AdamW(
            model.parameters(),
            lr=(
                INITIAL_LR
            ),
            weight_decay=(
                WEIGHT_DECAY
            ),
        )
    )

    scheduler = (
        torch.optim
        .lr_scheduler
        .CosineAnnealingLR(
            optimizer,
            T_max=(
                NUM_STEPS
            ),
            eta_min=(
                MIN_LR
            ),
        )
    )

    initial_val = (
        evaluate(
            model=(
                model
            ),

            global_mean=(
                global_mean
            ),

            val_bundles=(
                val_bundles
            ),

            val_pair_batches=(
                val_pair_batches
            ),
        )
    )

    best_loss = (
        initial_val[
            "model"
        ]
    )

    best_step = 0

    best_state = copy.deepcopy(
        model.state_dict()
    )

    rng = np.random.default_rng(
        SEED
        +
        777
    )

    train_history = []

    ppi_counts = {
        bundle.ppi_id: 0
        for bundle
        in train_bundles
    }

    print(
        "\n"
        +
        "=" * 100
    )

    print(
        f"Test19 training: {mode_name}"
    )

    print(
        "=" * 100
    )

    print(
        f"\nInitial validation"
        f" | Mean={initial_val['mean']:.8f}"
        f" | Model={initial_val['model']:.8f}"
    )

    for step in range(
        1,
        NUM_STEPS
        +
        1,
    ):

        model.train()

        bundle_index = int(
            rng.integers(
                0,
                len(
                    train_bundles
                ),
            )
        )

        bundle = (
            train_bundles[
                bundle_index
            ]
        )

        ppi_counts[
            bundle.ppi_id
        ] += 1

        records = (
            select_masked_pairs(
                bundle=(
                    bundle
                ),

                mask_ratio=(
                    MASK_RATIO
                ),

                seed=(
                    TRAIN_MASK_BASE_SEED
                    +
                    step
                ),
            )
        )

        pair_batch = (
            gather_ordered_pair_batch(
                bundle=(
                    bundle
                ),

                selected_records=(
                    records
                ),
            )
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        output = (
            forward_pair_only(
                model=(
                    model
                ),

                pair_batch=(
                    pair_batch
                ),
            )
        )

        loss = (
            output[
                "losses"
            ][
                "total"
            ]
        )

        if not torch.isfinite(
            loss
        ):

            raise RuntimeError(
                f"Non-finite loss at "
                f"step {step}"
            )

        loss.backward()

        for name, parameter in (
            model.named_parameters()
        ):

            if (
                parameter.grad
                is not None
                and
                not torch.isfinite(
                    parameter.grad
                ).all()
            ):

                raise RuntimeError(
                    "Non-finite gradient "
                    f"at {name}"
                )

        optimizer.step()
        scheduler.step()

        train_history.append(
            float(
                loss.item()
            )
        )

        if (
            step == 1
            or
            step
            %
            PRINT_EVERY
            ==
            0
        ):

            window = min(
                TRAIN_WINDOW,
                len(
                    train_history
                ),
            )

            train_ma = float(
                np.mean(
                    train_history[
                        -window:
                    ]
                )
            )

            print(
                f"Step {step:4d}"
                f" | PPI={bundle.ppi_id:18s}"
                f" | train={float(loss.item()):.6f}"
                f" | MA{TRAIN_WINDOW}={train_ma:.6f}"
                f" | A->B={float(output['losses']['ab'].item()):.6f}"
                f" | B->A={float(output['losses']['ba'].item()):.6f}"
                f" | lr={optimizer.param_groups[0]['lr']:.2e}"
            )

        if (
            step
            %
            EVAL_EVERY
            ==
            0
            or
            step
            ==
            NUM_STEPS
        ):

            metrics = (
                evaluate(
                    model=(
                        model
                    ),

                    global_mean=(
                        global_mean
                    ),

                    val_bundles=(
                        val_bundles
                    ),

                    val_pair_batches=(
                        val_pair_batches
                    ),
                )
            )

            if (
                metrics[
                    "model"
                ]
                <
                best_loss
            ):

                best_loss = (
                    metrics[
                        "model"
                    ]
                )

                best_step = (
                    step
                )

                best_state = (
                    copy.deepcopy(
                        model.state_dict()
                    )
                )

            print(
                "          VAL"
                f" | Mean={metrics['mean']:.6f}"
                f" | Model={metrics['model']:.6f}"
                f" | Model/Mean={metrics['model']/metrics['mean']:.4f}"
                f" | A->B={metrics['ab']:.6f}"
                f" | B->A={metrics['ba']:.6f}"
            )

    final_val = (
        evaluate(
            model=(
                model
            ),

            global_mean=(
                global_mean
            ),

            val_bundles=(
                val_bundles
            ),

            val_pair_batches=(
                val_pair_batches
            ),
        )
    )

    model.load_state_dict(
        best_state
    )

    best_val = (
        evaluate(
            model=(
                model
            ),

            global_mean=(
                global_mean
            ),

            val_bundles=(
                val_bundles
            ),

            val_pair_batches=(
                val_pair_batches
            ),
        )
    )

    initial_ma = float(
        np.mean(
            train_history[
                :min(
                    TRAIN_WINDOW,
                    len(
                        train_history
                    ),
                )
            ]
        )
    )

    final_ma = float(
        np.mean(
            train_history[
                -min(
                    TRAIN_WINDOW,
                    len(
                        train_history
                    ),
                ):
            ]
        )
    )

    wins = sum(
        item[
            "model"
        ]
        <
        item[
            "mean"
        ]
        for item
        in best_val[
            "per_ppi"
        ]
    )

    return {
        "name":
            mode_name,

        "initial_val":
            initial_val,

        "final_val":
            final_val,

        "best_val":
            best_val,

        "best_step":
            best_step,

        "initial_train_ma":
            initial_ma,

        "final_train_ma":
            final_ma,

        "wins":
            wins,

        "coverage":
            all(
                value > 0
                for value
                in ppi_counts.values()
            ),
    }


# =============================================================================
# Main
# =============================================================================

def main():

    set_seed(
        SEED
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else
        "cpu"
    )

    print(
        "=" * 100
    )

    print(
        "PAIR-3D Test19: "
        "Pair-only Orientation Control"
    )

    print(
        "=" * 100
    )

    print(
        f"\nDevice: {device}"
    )

    # =========================================================================
    # Same dataset subset
    # =========================================================================

    (
        train_bundles,
        val_bundles,
        skipped,
    ) = select_small_dataset(
        device=device
    )

    train_ids = {
        bundle.ppi_id
        for bundle
        in train_bundles
    }

    val_ids = {
        bundle.ppi_id
        for bundle
        in val_bundles
    }

    if not train_ids.isdisjoint(
        val_ids
    ):

        raise AssertionError(
            "Train/validation overlap."
        )

    print(
        f"Train PPIs      : "
        f"{len(train_bundles)}"
    )

    print(
        f"Validation PPIs : "
        f"{len(val_bundles)}"
    )

    print(
        f"Skipped         : "
        f"{len(skipped)}"
    )

    # =========================================================================
    # Fixed validation pair selections
    # =========================================================================

    val_pair_batches = {}

    for index, bundle in enumerate(
        val_bundles
    ):

        records = (
            select_masked_pairs(
                bundle=(
                    bundle
                ),

                mask_ratio=(
                    MASK_RATIO
                ),

                seed=(
                    VAL_MASK_BASE_SEED
                    +
                    index
                ),
            )
        )

        val_pair_batches[
            bundle.ppi_id
        ] = (
            gather_ordered_pair_batch(
                bundle=(
                    bundle
                ),

                selected_records=(
                    records
                ),
            )
        )

    # =========================================================================
    # Training-set Global Mean
    # =========================================================================

    (
        global_mean,
        num_mean_edges,
    ) = compute_global_mean(
        train_bundles
    )

    # =========================================================================
    # Validate baseline consistency
    # =========================================================================

    baseline_values = []

    for bundle in val_bundles:

        pair_batch = (
            val_pair_batches[
                bundle.ppi_id
            ]
        )

        mean_ab = (
            global_mean
            .unsqueeze(
                0
            )
            .expand_as(
                pair_batch[
                    "target_ab"
                ]
            )
        )

        mean_ba = (
            global_mean
            .unsqueeze(
                0
            )
            .expand_as(
                pair_batch[
                    "target_ba"
                ]
            )
        )

        loss = (
            bidirectional_loss(
                pred_ab=(
                    mean_ab
                ),

                target_ab=(
                    pair_batch[
                        "target_ab"
                    ]
                ),

                pred_ba=(
                    mean_ba
                ),

                target_ba=(
                    pair_batch[
                        "target_ba"
                    ]
                ),
            )[
                "total"
            ]
        )

        baseline_values.append(
            float(
                loss.item()
            )
        )

    baseline = float(
        np.mean(
            baseline_values
        )
    )

    print(
        f"Global mean edges : "
        f"{num_mean_edges}"
    )

    print(
        f"Global Mean val   : "
        f"{baseline:.8f}"
    )

    print(
        f"Expected Test17   : "
        f"{GLOBAL_MEAN_REFERENCE:.8f}"
    )

    baseline_delta = abs(
        baseline
        -
        GLOBAL_MEAN_REFERENCE
    )

    if baseline_delta > 1e-6:

        raise RuntimeError(
            "Global Mean baseline does not "
            "match Test17/Test18 validation. "
            f"Observed={baseline:.8f}, "
            f"Expected={GLOBAL_MEAN_REFERENCE:.8f}"
        )

    # =========================================================================
    # Run both controls
    # =========================================================================

    result_pair_only = (
        run_one_experiment(
            use_sidechain=False,

            train_bundles=(
                train_bundles
            ),

            val_bundles=(
                val_bundles
            ),

            global_mean=(
                global_mean
            ),

            val_pair_batches=(
                val_pair_batches
            ),

            device=(
                device
            ),
        )
    )

    result_pair_sc = (
        run_one_experiment(
            use_sidechain=True,

            train_bundles=(
                train_bundles
            ),

            val_bundles=(
                val_bundles
            ),

            global_mean=(
                global_mean
            ),

            val_pair_batches=(
                val_pair_batches
            ),

            device=(
                device
            ),
        )
    )

    # =========================================================================
    # Final comparison
    # =========================================================================

    pair_loss = (
        result_pair_only[
            "best_val"
        ][
            "model"
        ]
    )

    pair_sc_loss = (
        result_pair_sc[
            "best_val"
        ][
            "model"
        ]
    )

    print(
        "\n"
        +
        "=" * 100
    )

    print(
        "Test19 Final Comparison"
    )

    print(
        "=" * 100
    )

    print(
        f"\nGlobal Mean                 : "
        f"{baseline:.8f}"
    )

    print(
        f"Pair-only Best              : "
        f"{pair_loss:.8f} "
        f"(step {result_pair_only['best_step']})"
    )

    print(
        f"Pair-only + SC Best         : "
        f"{pair_sc_loss:.8f} "
        f"(step {result_pair_sc['best_step']})"
    )

    print(
        f"PAIR-3D Test17 Backbone     : "
        f"{TEST17_BACKBONE_BEST:.8f}"
    )

    print(
        f"PAIR-3D Test18 + SC         : "
        f"{TEST18_SIDECHAIN_BEST:.8f}"
    )

    print(
        "\nRelative improvement vs Mean"
    )

    print(
        "-" * 100
    )

    print(
        f"Pair-only           : "
        f"{100.0 * (baseline - pair_loss) / baseline:.2f}%"
    )

    print(
        f"Pair-only + SC      : "
        f"{100.0 * (baseline - pair_sc_loss) / baseline:.2f}%"
    )

    print(
        f"PAIR-3D backbone    : "
        f"{100.0 * (baseline - TEST17_BACKBONE_BEST) / baseline:.2f}%"
    )

    print(
        f"PAIR-3D + SC        : "
        f"{100.0 * (baseline - TEST18_SIDECHAIN_BEST) / baseline:.2f}%"
    )

    print(
        "\nGraph-context advantage"
    )

    print(
        "-" * 100
    )

    graph_advantage = (
        (
            pair_loss
            -
            TEST17_BACKBONE_BEST
        )
        /
        pair_loss
    )

    graph_sc_advantage = (
        (
            pair_sc_loss
            -
            TEST18_SIDECHAIN_BEST
        )
        /
        pair_sc_loss
    )

    print(
        f"Backbone graph vs pair-only : "
        f"{100.0 * graph_advantage:.2f}%"
    )

    print(
        f"SC graph vs pair-only+SC    : "
        f"{100.0 * graph_sc_advantage:.2f}%"
    )

    print(
        "\nPer-PPI Pair-only"
    )

    print(
        "-" * 100
    )

    for item in (
        result_pair_only[
            "best_val"
        ][
            "per_ppi"
        ]
    ):

        improvement = (
            (
                item[
                    "mean"
                ]
                -
                item[
                    "model"
                ]
            )
            /
            item[
                "mean"
            ]
        )

        print(
            f"{item['ppi_id']:20s} | "
            f"Mean={item['mean']:.6f} | "
            f"Pair={item['model']:.6f} | "
            f"improvement="
            f"{100.0 * improvement:7.2f}%"
        )

    print(
        "\nPer-PPI Pair-only + Side-chain"
    )

    print(
        "-" * 100
    )

    for item in (
        result_pair_sc[
            "best_val"
        ][
            "per_ppi"
        ]
    ):

        improvement = (
            (
                item[
                    "mean"
                ]
                -
                item[
                    "model"
                ]
            )
            /
            item[
                "mean"
            ]
        )

        print(
            f"{item['ppi_id']:20s} | "
            f"Mean={item['mean']:.6f} | "
            f"Pair+SC={item['model']:.6f} | "
            f"improvement="
            f"{100.0 * improvement:7.2f}%"
        )

    print(
        "\n"
        +
        "=" * 100
    )

    print(
        "Interpretation guide"
    )

    print(
        "=" * 100
    )

    print(
        """
1. Pair-only ~= PAIR-3D
   -> Most usable signal comes from the visible target-pair geometry itself.
      Graph context adds little for Orientation.

2. Pair-only clearly worse than PAIR-3D
   -> Graph/interface context contains useful extra Orientation information.

3. Pair-only + SC improves strongly over Pair-only
   -> Side-chain geometry is locally informative even without graph context.

4. Neither Pair-only nor PAIR-3D beats Mean meaningfully
   -> The current Orientation target / loss is likely the main bottleneck,
      rather than missing graph context alone.
"""
    )


if __name__ == "__main__":
    main()