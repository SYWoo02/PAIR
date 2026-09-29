"""
PAIR-3D v4
V4-Test3: Does Interaction-Patch Context Help Direction Reconstruction?
===============================================================================

Scientific question
-------------------------------------------------------------------------------

Does an explicit local interaction-patch representation provide additional
held-out information for masked cross-chain Direction reconstruction beyond
the existing graph encoder + canonical relation representation?

Controlled comparison
-------------------------------------------------------------------------------

NO-PATCH:

    decoder(
        target relation,
        target endpoint states,
        zero patch context
    )

PATCH:

    decoder(
        target relation,
        target endpoint states,
        patch context
    )

Both models:

    - same 20 train / 5 validation PPIs
    - same initialization for shared-shaped components
    - same target physical pairs
    - same Direction masking
    - same optimizer
    - same LR schedule
    - same 768D decoder input shape
    - same cosine Direction loss

Critical leakage control
-------------------------------------------------------------------------------

For target pair t:

    patch_context(t)
        =
    pool(
        relation tokens in owner patch EXCLUDING t
    )

The target relation itself is never pooled into its own patch context.

Additional validation control
-------------------------------------------------------------------------------

PATCH-CORRECT:
    target receives its correct patch context.

PATCH-SHUFFLED:
    patch contexts are cyclically shuffled among target pairs in the same PPI.

If PATCH-CORRECT improves but PATCH-SHUFFLED does not, this supports the
interpretation that local context alignment is useful rather than merely the
presence of an additional learned vector.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from pair3d_v3.model.encoder import (
    SharedGeometricEncoder,
)

from pair3d_v3.model.canonical_relation import (
    CanonicalRelationEncoder,
)

from pair3d_v3.objective.masked_cross_geometry import (
    extract_cross_pair_edges,
)

from pair3d_v3.objective.relation_gather import (
    gather_masked_relation_inputs,
)

from pair3d_v4.patch.interaction_patch import (
    construct_interaction_patches,
)

from pair3d_v4.model.patch_encoder import (
    InteractionPatchEncoder,
    build_cross_pair_lookup,
)

from pair3d_v4.model.direction_decoder import (
    PatchConditionedDirectionDecoder,
)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

NUM_STEPS = 1200

MASK_RATIO = 0.15

INITIAL_LR = 1e-3
MIN_LR = 1e-4
WEIGHT_DECAY = 0.0

PRINT_EVERY = 50
EVAL_EVERY = 100

TRAIN_WINDOW = 100

TRAIN_MASK_BASE_SEED = 1100000
VAL_MASK_BASE_SEED = 1200000

JACCARD_THRESHOLD = 0.30
PATCH_HOPS = 1
PATCH_MIN_PAIRS = 2

# After excluding target pair, require at least this many
# context relations in the owner patch.
MIN_CONTEXT_RELATIONS = 2


# =============================================================================
# Dataset
# =============================================================================

def load_small_dataset(
    device,
):

    try:

        from pair3d_v3.legacy_tests.test12.train_small_multi_ppi import (
            select_small_dataset,
        )

    except ModuleNotFoundError:

        from pair3d_v3.test12.train_small_multi_ppi import (
            select_small_dataset,
        )

    return select_small_dataset(
        device=device
    )


# =============================================================================
# Seed
# =============================================================================

def set_seed(
    seed,
):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# =============================================================================
# Small structures
# =============================================================================

@dataclass
class DirectionMask:

    corrupted_batch: object

    pair_ids: torch.Tensor

    edge_ab_indices: torch.Tensor

    edge_ba_indices: torch.Tensor

    target_ab: torch.Tensor

    target_ba: torch.Tensor


@dataclass
class RelationSubset:

    masked_pair_ids: torch.Tensor

    edge_ab_indices: torch.Tensor

    edge_ba_indices: torch.Tensor


# =============================================================================
# Backbone encoder
# =============================================================================

def encode(
    encoder,
    batch,
):

    return encoder(
        amino_acid_index=(
            batch.amino_acid_index
        ),

        edge_index=(
            batch.edge_index
        ),

        edge_geometry=(
            batch.edge_geometry
        ),

        edge_type=(
            batch.edge_type
        ),
    )


# =============================================================================
# Patch ownership
# =============================================================================

def build_owner_patch_map(
    bundle,
):
    """
    Construct selected patches using the frozen v4 definition.

    Every physical pair is assigned at most one "owner patch".

    Selection rule:
        among patches containing the pair and having at least
        MIN_CONTEXT_RELATIONS after target removal,
        choose the SMALLEST patch.

    Motivation:
        use the most local sufficient context available.

    Tie-break:
        smallest anchor_pair_id.
    """

    result = construct_interaction_patches(
        bundle=bundle,
        hops=PATCH_HOPS,
        min_pairs=PATCH_MIN_PAIRS,
        jaccard_threshold=JACCARD_THRESHOLD,
    )

    patches = result[
        "selected"
    ]

    candidate_map = {}

    for patch in patches:

        if (
            len(
                patch.pair_ids
            )
            -
            1
            <
            MIN_CONTEXT_RELATIONS
        ):

            continue

        for pair_id in patch.pair_ids:

            candidate_map.setdefault(
                int(pair_id),
                [],
            ).append(
                patch
            )

    owner = {}

    for pair_id, candidates in candidate_map.items():

        candidates = sorted(
            candidates,
            key=lambda patch: (
                len(
                    patch.pair_ids
                ),
                patch.anchor_pair_id,
            ),
        )

        owner[
            pair_id
        ] = candidates[
            0
        ]

    return {
        "patches":
            patches,

        "owner":
            owner,
    }


# =============================================================================
# Eligible target pairs
# =============================================================================

def eligible_cross_records(
    bundle,
    owner_map,
):

    records = extract_cross_pair_edges(
        graph=bundle.views.interface,
        len_a=bundle.len_a,
    )

    eligible = []

    for record in records:

        pair_id = int(
            record[
                "pair_id"
            ]
        )

        if pair_id in owner_map:

            eligible.append(
                record
            )

    return eligible


# =============================================================================
# Direction masking
# =============================================================================

def make_direction_mask(
    bundle,
    owner_map,
    mask_ratio,
    seed,
):
    """
    Select target physical cross pairs and zero only Direction[16:19]
    in BOTH directed edges.

    Ground-truth Direction is saved before masking.
    """

    records = eligible_cross_records(
        bundle,
        owner_map,
    )

    if len(records) == 0:

        raise ValueError(
            f"{bundle.ppi_id}: no eligible target pairs."
        )

    num_selected = max(
        1,
        int(
            round(
                len(records)
                *
                mask_ratio
            )
        ),
    )

    num_selected = min(
        num_selected,
        len(records),
    )

    rng = np.random.default_rng(
        seed
    )

    chosen = rng.choice(
        len(records),
        size=num_selected,
        replace=False,
    )

    selected = [
        records[
            int(index)
        ]
        for index in chosen
    ]

    device = (
        bundle
        .batch_i
        .edge_geometry
        .device
    )

    pair_ids = torch.tensor(
        [
            int(record["pair_id"])
            for record in selected
        ],
        dtype=torch.long,
        device=device,
    )

    edge_ab = torch.tensor(
        [
            int(record["edge_ab"])
            for record in selected
        ],
        dtype=torch.long,
        device=device,
    )

    edge_ba = torch.tensor(
        [
            int(record["edge_ba"])
            for record in selected
        ],
        dtype=torch.long,
        device=device,
    )

    clean_geometry = (
        bundle
        .batch_i
        .edge_geometry
    )

    target_ab = (
        clean_geometry[
            edge_ab,
            16:19,
        ]
        .clone()
    )

    target_ba = (
        clean_geometry[
            edge_ba,
            16:19,
        ]
        .clone()
    )

    corrupted_batch = copy.copy(
        bundle.batch_i
    )

    corrupted_geometry = (
        clean_geometry
        .clone()
    )

    corrupted_geometry[
        edge_ab,
        16:19,
    ] = 0.0

    corrupted_geometry[
        edge_ba,
        16:19,
    ] = 0.0

    corrupted_batch.edge_geometry = (
        corrupted_geometry
    )

    return DirectionMask(
        corrupted_batch=(
            corrupted_batch
        ),

        pair_ids=(
            pair_ids
        ),

        edge_ab_indices=(
            edge_ab
        ),

        edge_ba_indices=(
            edge_ba
        ),

        target_ab=(
            target_ab
        ),

        target_ba=(
            target_ba
        ),
    )


# =============================================================================
# Gather target relation inputs
# =============================================================================

def gather_target_inputs(
    bundle,
    mask,
    output_a,
    output_b,
    output_i,
    relation_encoder,
):

    (
        edge_ab,
        edge_ba,
        h_a_interface,
        h_b_interface,
        h_a_chain,
        h_b_chain,
    ) = gather_masked_relation_inputs(
        graph=bundle.views.interface,

        masked_pair_ids=(
            mask.pair_ids
        ),

        edge_ab_indices=(
            mask.edge_ab_indices
        ),

        edge_ba_indices=(
            mask.edge_ba_indices
        ),

        len_a=bundle.len_a,

        output_a=output_a,

        output_b=output_b,

        output_i=output_i,
    )

    relation_output = relation_encoder(
        edge_ab=edge_ab,
        edge_ba=edge_ba,

        node_a_interface=(
            h_a_interface
        ),

        node_b_interface=(
            h_b_interface
        ),

        node_a_chain=(
            h_a_chain
        ),

        node_b_chain=(
            h_b_chain
        ),
    )

    return {
        "relation":
            relation_output
            .relation_tokens,

        "h_a_interface":
            h_a_interface,

        "h_b_interface":
            h_b_interface,

        "h_a_chain":
            h_a_chain,

        "h_b_chain":
            h_b_chain,
    }


# =============================================================================
# Generic relation subset encoding from PRECOMPUTED graph outputs
# =============================================================================

def encode_relation_subset(
    *,
    bundle,
    pair_ids,
    pair_lookup,
    output_a,
    output_b,
    output_i,
    relation_encoder,
):
    """
    Build relation tokens for arbitrary physical-pair IDs without
    recomputing geometric encoder outputs.
    """

    device = (
        output_i
        .node_states
        .device
    )

    edge_ab = []

    edge_ba = []

    for pair_id in pair_ids:

        record = (
            pair_lookup[
                int(pair_id)
            ]
        )

        edge_ab.append(
            int(
                record[
                    "edge_ab"
                ]
            )
        )

        edge_ba.append(
            int(
                record[
                    "edge_ba"
                ]
            )
        )

    subset = RelationSubset(
        masked_pair_ids=torch.tensor(
            list(
                pair_ids
            ),
            dtype=torch.long,
            device=device,
        ),

        edge_ab_indices=torch.tensor(
            edge_ab,
            dtype=torch.long,
            device=device,
        ),

        edge_ba_indices=torch.tensor(
            edge_ba,
            dtype=torch.long,
            device=device,
        ),
    )

    (
        relation_edge_ab,
        relation_edge_ba,
        h_a_interface,
        h_b_interface,
        h_a_chain,
        h_b_chain,
    ) = gather_masked_relation_inputs(
        graph=bundle.views.interface,

        masked_pair_ids=(
            subset.masked_pair_ids
        ),

        edge_ab_indices=(
            subset.edge_ab_indices
        ),

        edge_ba_indices=(
            subset.edge_ba_indices
        ),

        len_a=bundle.len_a,

        output_a=output_a,

        output_b=output_b,

        output_i=output_i,
    )

    relation_output = relation_encoder(
        edge_ab=relation_edge_ab,
        edge_ba=relation_edge_ba,

        node_a_interface=(
            h_a_interface
        ),

        node_b_interface=(
            h_b_interface
        ),

        node_a_chain=(
            h_a_chain
        ),

        node_b_chain=(
            h_b_chain
        ),
    )

    return (
        relation_output
        .relation_tokens
    )


# =============================================================================
# Context patch embeddings
# =============================================================================

def build_patch_contexts(
    *,
    bundle,
    target_pair_ids,
    owner_map,
    pair_lookup,
    output_a,
    output_b,
    output_i,
    relation_encoder,
    patch_encoder,
):
    """
    One context vector per target pair.

    CRITICAL:
        target pair is explicitly excluded from its own context patch.
    """

    contexts = []

    context_sizes = []

    for pair_id_tensor in target_pair_ids:

        pair_id = int(
            pair_id_tensor.item()
        )

        patch = (
            owner_map[
                pair_id
            ]
        )

        context_pair_ids = [
            int(member)
            for member in patch.pair_ids
            if int(member) != pair_id
        ]

        if (
            len(
                context_pair_ids
            )
            <
            MIN_CONTEXT_RELATIONS
        ):

            raise AssertionError(
                "Owner patch does not contain "
                "enough context relations."
            )

        relation_tokens = (
            encode_relation_subset(
                bundle=bundle,

                pair_ids=(
                    context_pair_ids
                ),

                pair_lookup=(
                    pair_lookup
                ),

                output_a=output_a,

                output_b=output_b,

                output_i=output_i,

                relation_encoder=(
                    relation_encoder
                ),
            )
        )

        pooled = (
            patch_encoder
            .pooler(
                relation_tokens
            )
        )

        contexts.append(
            pooled[
                "patch_embedding"
            ]
        )

        context_sizes.append(
            len(
                context_pair_ids
            )
        )

    return (
        torch.stack(
            contexts,
            dim=0,
        ),
        context_sizes,
    )


# =============================================================================
# Direction loss / metrics
# =============================================================================

def direction_cosine_loss(
    prediction,
    target,
):

    target = F.normalize(
        target,
        p=2,
        dim=-1,
        eps=1e-8,
    )

    prediction = F.normalize(
        prediction,
        p=2,
        dim=-1,
        eps=1e-8,
    )

    cosine = torch.sum(
        prediction
        *
        target,
        dim=-1,
    )

    return (
        1.0
        -
        cosine
    ).mean()


def angular_errors_degrees(
    prediction,
    target,
):

    target = F.normalize(
        target,
        p=2,
        dim=-1,
        eps=1e-8,
    )

    prediction = F.normalize(
        prediction,
        p=2,
        dim=-1,
        eps=1e-8,
    )

    cosine = torch.sum(
        prediction
        *
        target,
        dim=-1,
    )

    cosine = torch.clamp(
        cosine,
        -1.0,
        1.0,
    )

    radians = torch.acos(
        cosine
    )

    return (
        radians
        *
        (
            180.0
            /
            math.pi
        )
    )


# =============================================================================
# One model system
# =============================================================================

class DirectionSystem(
    torch.nn.Module
):
    def __init__(
        self,
        use_patch_context: bool,
    ):
        super().__init__()

        self.use_patch_context = (
            use_patch_context
        )

        self.geometric_encoder = (
            SharedGeometricEncoder()
        )

        self.relation_encoder = (
            CanonicalRelationEncoder()
        )

        self.patch_encoder = (
            InteractionPatchEncoder(
                relation_dim=128
            )
        )

        self.decoder = (
            PatchConditionedDirectionDecoder(
                hidden_dim=128,
                decoder_dim=256,
            )
        )

    def forward(
        self,
        bundle,
        mask,
        owner_map,
        shuffle_context=False,
    ):

        output_a = encode(
            self.geometric_encoder,
            bundle.batch_a,
        )

        output_b = encode(
            self.geometric_encoder,
            bundle.batch_b,
        )

        output_i = encode(
            self.geometric_encoder,
            mask.corrupted_batch,
        )

        target_inputs = gather_target_inputs(
            bundle=bundle,
            mask=mask,
            output_a=output_a,
            output_b=output_b,
            output_i=output_i,
            relation_encoder=(
                self.relation_encoder
            ),
        )

        num_targets = int(
            mask.pair_ids.numel()
        )

        if (
            self.use_patch_context
        ):

            pair_lookup = (
                build_cross_pair_lookup(
                    bundle
                )
            )

            (
                patch_context,
                context_sizes,
            ) = build_patch_contexts(
                bundle=bundle,

                target_pair_ids=(
                    mask.pair_ids
                ),

                owner_map=(
                    owner_map
                ),

                pair_lookup=(
                    pair_lookup
                ),

                output_a=output_a,

                output_b=output_b,

                output_i=output_i,

                relation_encoder=(
                    self.relation_encoder
                ),

                patch_encoder=(
                    self.patch_encoder
                ),
            )

            if (
                shuffle_context
                and
                num_targets > 1
            ):

                # Deterministic cyclic mismatch.
                patch_context = torch.roll(
                    patch_context,
                    shifts=1,
                    dims=0,
                )

        else:

            patch_context = torch.zeros(
                (
                    num_targets,
                    128,
                ),
                dtype=(
                    target_inputs[
                        "relation"
                    ]
                    .dtype
                ),
                device=(
                    target_inputs[
                        "relation"
                    ]
                    .device
                ),
            )

            context_sizes = [
                0
                for _ in range(
                    num_targets
                )
            ]

        relation = (
            target_inputs[
                "relation"
            ]
        )

        # A -> B
        pred_ab = self.decoder(
            relation_token=relation,

            source_interface=(
                target_inputs[
                    "h_a_interface"
                ]
            ),

            destination_interface=(
                target_inputs[
                    "h_b_interface"
                ]
            ),

            source_chain=(
                target_inputs[
                    "h_a_chain"
                ]
            ),

            destination_chain=(
                target_inputs[
                    "h_b_chain"
                ]
            ),

            patch_context=(
                patch_context
            ),
        )

        # B -> A
        pred_ba = self.decoder(
            relation_token=relation,

            source_interface=(
                target_inputs[
                    "h_b_interface"
                ]
            ),

            destination_interface=(
                target_inputs[
                    "h_a_interface"
                ]
            ),

            source_chain=(
                target_inputs[
                    "h_b_chain"
                ]
            ),

            destination_chain=(
                target_inputs[
                    "h_a_chain"
                ]
            ),

            patch_context=(
                patch_context
            ),
        )

        loss_ab = direction_cosine_loss(
            pred_ab,
            mask.target_ab,
        )

        loss_ba = direction_cosine_loss(
            pred_ba,
            mask.target_ba,
        )

        total_loss = (
            0.5
            *
            (
                loss_ab
                +
                loss_ba
            )
        )

        return {
            "loss":
                total_loss,

            "loss_ab":
                loss_ab,

            "loss_ba":
                loss_ba,

            "pred_ab":
                pred_ab,

            "pred_ba":
                pred_ba,

            "context_sizes":
                context_sizes,
        }


# =============================================================================
# Identical initialization where shapes permit
# =============================================================================

def initialize_system_pair(
    device,
):

    set_seed(
        SEED
    )

    no_patch = (
        DirectionSystem(
            use_patch_context=False
        )
        .to(device)
    )

    patch = (
        DirectionSystem(
            use_patch_context=True
        )
        .to(device)
    )

    # -------------------------------------------------------------------------
    # Force identical starting weights for modules shared in shape/function.
    # -------------------------------------------------------------------------

    patch.geometric_encoder.load_state_dict(
        copy.deepcopy(
            no_patch
            .geometric_encoder
            .state_dict()
        )
    )

    patch.relation_encoder.load_state_dict(
        copy.deepcopy(
            no_patch
            .relation_encoder
            .state_dict()
        )
    )

    patch.decoder.load_state_dict(
        copy.deepcopy(
            no_patch
            .decoder
            .state_dict()
        )
    )

    return (
        no_patch,
        patch,
    )


# =============================================================================
# Precompute patch ownership
# =============================================================================

def build_owner_maps(
    bundles,
):

    result = {}

    for bundle in bundles:

        patch_info = (
            build_owner_patch_map(
                bundle
            )
        )

        result[
            bundle.ppi_id
        ] = (
            patch_info[
                "owner"
            ]
        )

    return result


# =============================================================================
# Fixed validation masks
# =============================================================================

def build_validation_masks(
    val_bundles,
    owner_maps,
):

    result = {}

    for index, bundle in enumerate(
        val_bundles
    ):

        result[
            bundle.ppi_id
        ] = make_direction_mask(
            bundle=bundle,

            owner_map=(
                owner_maps[
                    bundle.ppi_id
                ]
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

    return result


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate(
    system,
    val_bundles,
    owner_maps,
    val_masks,
    shuffle_context=False,
):

    system.eval()

    per_ppi = []

    for bundle in val_bundles:

        mask = (
            val_masks[
                bundle.ppi_id
            ]
        )

        output = system(
            bundle=bundle,

            mask=mask,

            owner_map=(
                owner_maps[
                    bundle.ppi_id
                ]
            ),

            shuffle_context=(
                shuffle_context
            ),
        )

        angles_ab = angular_errors_degrees(
            output[
                "pred_ab"
            ],
            mask.target_ab,
        )

        angles_ba = angular_errors_degrees(
            output[
                "pred_ba"
            ],
            mask.target_ba,
        )

        all_angles = torch.cat(
            [
                angles_ab,
                angles_ba,
            ],
            dim=0,
        )

        per_ppi.append(
            {
                "ppi_id":
                    bundle.ppi_id,

                "loss":
                    float(
                        output[
                            "loss"
                        ]
                        .item()
                    ),

                "angle":
                    float(
                        all_angles
                        .mean()
                        .item()
                    ),

                "num_targets":
                    int(
                        mask
                        .pair_ids
                        .numel()
                    ),
            }
        )

    mean_loss = float(
        np.mean(
            [
                item[
                    "loss"
                ]
                for item in per_ppi
            ]
        )
    )

    mean_angle = float(
        np.mean(
            [
                item[
                    "angle"
                ]
                for item in per_ppi
            ]
        )
    )

    return {
        "loss":
            mean_loss,

        "angle":
            mean_angle,

        "per_ppi":
            per_ppi,
    }


# =============================================================================
# Gradient sanity
# =============================================================================

def gradients_finite(
    model,
):

    for parameter in model.parameters():

        if parameter.grad is None:
            continue

        if not torch.isfinite(
            parameter.grad
        ).all():

            return False

    return True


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
        "=" * 110
    )

    print(
        "PAIR-3D v4 — V4-Test3: "
        "Patch-conditioned Direction Reconstruction"
    )

    print(
        "=" * 110
    )

    print(
        f"\nDevice: {device}"
    )

    (
        train_bundles,
        val_bundles,
        skipped,
    ) = load_small_dataset(
        device=device
    )

    all_bundles = (
        train_bundles
        +
        val_bundles
    )

    print(
        f"Train PPIs : {len(train_bundles)}"
    )

    print(
        f"Val PPIs   : {len(val_bundles)}"
    )

    print(
        f"Skipped    : {len(skipped)}"
    )

    # =========================================================================
    # Patch ownership
    # =========================================================================

    print(
        "\nBuilding patch ownership maps..."
    )

    owner_maps = build_owner_maps(
        all_bundles
    )

    print(
        "\nEligible target-pair coverage"
    )

    print(
        "-" * 110
    )

    for bundle in all_bundles:

        records = extract_cross_pair_edges(
            graph=bundle.views.interface,
            len_a=bundle.len_a,
        )

        eligible = len(
            owner_maps[
                bundle.ppi_id
            ]
        )

        total = len(
            records
        )

        print(
            f"{bundle.ppi_id:18s} | "
            f"eligible={eligible:4d}/{total:4d} "
            f"({100.0 * eligible / max(1,total):6.2f}%)"
        )

    # =========================================================================
    # Validation masks
    # =========================================================================

    val_masks = build_validation_masks(
        val_bundles=val_bundles,
        owner_maps=owner_maps,
    )

    # =========================================================================
    # Models
    # =========================================================================

    (
        no_patch_system,
        patch_system,
    ) = initialize_system_pair(
        device=device
    )

    no_patch_optimizer = torch.optim.AdamW(
        no_patch_system.parameters(),
        lr=INITIAL_LR,
        weight_decay=WEIGHT_DECAY,
    )

    patch_optimizer = torch.optim.AdamW(
        patch_system.parameters(),
        lr=INITIAL_LR,
        weight_decay=WEIGHT_DECAY,
    )

    no_patch_scheduler = (
        torch.optim
        .lr_scheduler
        .CosineAnnealingLR(
            no_patch_optimizer,
            T_max=NUM_STEPS,
            eta_min=MIN_LR,
        )
    )

    patch_scheduler = (
        torch.optim
        .lr_scheduler
        .CosineAnnealingLR(
            patch_optimizer,
            T_max=NUM_STEPS,
            eta_min=MIN_LR,
        )
    )

    # =========================================================================
    # Initial validation
    # =========================================================================

    initial_no_patch = evaluate(
        system=no_patch_system,
        val_bundles=val_bundles,
        owner_maps=owner_maps,
        val_masks=val_masks,
    )

    initial_patch = evaluate(
        system=patch_system,
        val_bundles=val_bundles,
        owner_maps=owner_maps,
        val_masks=val_masks,
    )

    print(
        "\nInitial held-out validation"
    )

    print(
        "-" * 110
    )

    print(
        f"No-Patch | "
        f"loss={initial_no_patch['loss']:.6f} | "
        f"angle={initial_no_patch['angle']:.3f}°"
    )

    print(
        f"Patch    | "
        f"loss={initial_patch['loss']:.6f} | "
        f"angle={initial_patch['angle']:.3f}°"
    )

    # =========================================================================
    # Best checkpoints
    # =========================================================================

    best_no_patch_angle = (
        initial_no_patch[
            "angle"
        ]
    )

    best_patch_angle = (
        initial_patch[
            "angle"
        ]
    )

    best_no_patch_step = 0
    best_patch_step = 0

    best_no_patch_state = copy.deepcopy(
        no_patch_system.state_dict()
    )

    best_patch_state = copy.deepcopy(
        patch_system.state_dict()
    )

    # =========================================================================
    # Training
    # =========================================================================

    rng = np.random.default_rng(
        SEED
        +
        777
    )

    no_patch_history = []
    patch_history = []

    print(
        "\nTraining"
    )

    print(
        "-" * 110
    )

    for step in range(
        1,
        NUM_STEPS
        +
        1,
    ):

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

        owner_map = (
            owner_maps[
                bundle.ppi_id
            ]
        )

        mask = make_direction_mask(
            bundle=bundle,
            owner_map=owner_map,
            mask_ratio=MASK_RATIO,
            seed=(
                TRAIN_MASK_BASE_SEED
                +
                step
            ),
        )

        # =====================================================================
        # No-Patch
        # =====================================================================

        no_patch_system.train()

        no_patch_optimizer.zero_grad(
            set_to_none=True
        )

        output_no_patch = (
            no_patch_system(
                bundle=bundle,
                mask=mask,
                owner_map=owner_map,
            )
        )

        loss_no_patch = (
            output_no_patch[
                "loss"
            ]
        )

        loss_no_patch.backward()

        if not gradients_finite(
            no_patch_system
        ):

            raise RuntimeError(
                "Non-finite No-Patch gradient."
            )

        no_patch_optimizer.step()
        no_patch_scheduler.step()

        no_patch_history.append(
            float(
                loss_no_patch
                .item()
            )
        )

        # =====================================================================
        # Patch-conditioned
        # =====================================================================

        patch_system.train()

        patch_optimizer.zero_grad(
            set_to_none=True
        )

        output_patch = (
            patch_system(
                bundle=bundle,
                mask=mask,
                owner_map=owner_map,
            )
        )

        loss_patch = (
            output_patch[
                "loss"
            ]
        )

        loss_patch.backward()

        if not gradients_finite(
            patch_system
        ):

            raise RuntimeError(
                "Non-finite Patch gradient."
            )

        patch_optimizer.step()
        patch_scheduler.step()

        patch_history.append(
            float(
                loss_patch
                .item()
            )
        )

        # =====================================================================
        # Logging
        # =====================================================================

        if (
            step == 1
            or
            step % PRINT_EVERY == 0
        ):

            window = min(
                TRAIN_WINDOW,
                len(
                    patch_history
                ),
            )

            no_patch_ma = float(
                np.mean(
                    no_patch_history[
                        -window:
                    ]
                )
            )

            patch_ma = float(
                np.mean(
                    patch_history[
                        -window:
                    ]
                )
            )

            print(
                f"Step {step:4d} | "
                f"PPI={bundle.ppi_id:18s} | "
                f"NoPatch={float(loss_no_patch.item()):.4f} "
                f"(MA={no_patch_ma:.4f}) | "
                f"Patch={float(loss_patch.item()):.4f} "
                f"(MA={patch_ma:.4f})"
            )

        # =====================================================================
        # Held-out validation
        # =====================================================================

        if (
            step % EVAL_EVERY == 0
            or
            step == NUM_STEPS
        ):

            no_patch_val = evaluate(
                system=no_patch_system,
                val_bundles=val_bundles,
                owner_maps=owner_maps,
                val_masks=val_masks,
            )

            patch_val = evaluate(
                system=patch_system,
                val_bundles=val_bundles,
                owner_maps=owner_maps,
                val_masks=val_masks,
            )

            patch_shuffle_val = evaluate(
                system=patch_system,
                val_bundles=val_bundles,
                owner_maps=owner_maps,
                val_masks=val_masks,
                shuffle_context=True,
            )

            if (
                no_patch_val[
                    "angle"
                ]
                <
                best_no_patch_angle
            ):

                best_no_patch_angle = (
                    no_patch_val[
                        "angle"
                    ]
                )

                best_no_patch_step = step

                best_no_patch_state = (
                    copy.deepcopy(
                        no_patch_system
                        .state_dict()
                    )
                )

            if (
                patch_val[
                    "angle"
                ]
                <
                best_patch_angle
            ):

                best_patch_angle = (
                    patch_val[
                        "angle"
                    ]
                )

                best_patch_step = step

                best_patch_state = (
                    copy.deepcopy(
                        patch_system
                        .state_dict()
                    )
                )

            print(
                "          VAL | "
                f"NoPatch={no_patch_val['angle']:.3f}° | "
                f"Patch={patch_val['angle']:.3f}° | "
                f"Shuffle={patch_shuffle_val['angle']:.3f}°"
            )

    # =========================================================================
    # Restore best
    # =========================================================================

    no_patch_system.load_state_dict(
        best_no_patch_state
    )

    patch_system.load_state_dict(
        best_patch_state
    )

    best_no_patch = evaluate(
        system=no_patch_system,
        val_bundles=val_bundles,
        owner_maps=owner_maps,
        val_masks=val_masks,
    )

    best_patch = evaluate(
        system=patch_system,
        val_bundles=val_bundles,
        owner_maps=owner_maps,
        val_masks=val_masks,
    )

    best_patch_shuffle = evaluate(
        system=patch_system,
        val_bundles=val_bundles,
        owner_maps=owner_maps,
        val_masks=val_masks,
        shuffle_context=True,
    )

    # =========================================================================
    # Final comparison
    # =========================================================================

    patch_gain = (
        best_no_patch[
            "angle"
        ]
        -
        best_patch[
            "angle"
        ]
    )

    patch_relative_gain = (
        patch_gain
        /
        best_no_patch[
            "angle"
        ]
    )

    shuffle_penalty = (
        best_patch_shuffle[
            "angle"
        ]
        -
        best_patch[
            "angle"
        ]
    )

    patch_wins = 0

    shuffle_wins = 0

    print(
        "\n"
        +
        "=" * 110
    )

    print(
        "V4-Test3 Final Comparison"
    )

    print(
        "=" * 110
    )

    print(
        f"No-Patch best : "
        f"{best_no_patch['angle']:.4f}° "
        f"(step {best_no_patch_step})"
    )

    print(
        f"Patch best    : "
        f"{best_patch['angle']:.4f}° "
        f"(step {best_patch_step})"
    )

    print(
        f"Patch shuffled: "
        f"{best_patch_shuffle['angle']:.4f}°"
    )

    print(
        f"\nPatch gain vs No-Patch : "
        f"{patch_gain:+.4f}° "
        f"({100.0 * patch_relative_gain:+.2f}%)"
    )

    print(
        f"Shuffle penalty        : "
        f"{shuffle_penalty:+.4f}°"
    )

    print(
        "\nPer-PPI comparison"
    )

    print(
        "-" * 110
    )

    no_patch_by_id = {
        item[
            "ppi_id"
        ]:
        item
        for item in best_no_patch[
            "per_ppi"
        ]
    }

    patch_by_id = {
        item[
            "ppi_id"
        ]:
        item
        for item in best_patch[
            "per_ppi"
        ]
    }

    shuffle_by_id = {
        item[
            "ppi_id"
        ]:
        item
        for item in best_patch_shuffle[
            "per_ppi"
        ]
    }

    for bundle in val_bundles:

        ppi_id = (
            bundle.ppi_id
        )

        no_angle = (
            no_patch_by_id[
                ppi_id
            ][
                "angle"
            ]
        )

        patch_angle = (
            patch_by_id[
                ppi_id
            ][
                "angle"
            ]
        )

        shuffle_angle = (
            shuffle_by_id[
                ppi_id
            ][
                "angle"
            ]
        )

        if patch_angle < no_angle:

            patch_wins += 1

        if patch_angle < shuffle_angle:

            shuffle_wins += 1

        print(
            f"{ppi_id:18s} | "
            f"NoPatch={no_angle:8.3f}° | "
            f"Patch={patch_angle:8.3f}° | "
            f"Shuffle={shuffle_angle:8.3f}°"
        )

    print(
        "\nChecks"
    )

    print(
        "-" * 110
    )

    improvement_pass = (
        best_patch[
            "angle"
        ]
        <
        best_no_patch[
            "angle"
        ]
    )

    meaningful_pass = (
        patch_relative_gain
        >=
        0.05
    )

    majority_pass = (
        patch_wins
        >=
        3
    )

    context_alignment_pass = (
        best_patch[
            "angle"
        ]
        <
        best_patch_shuffle[
            "angle"
        ]
    )

    context_majority_pass = (
        shuffle_wins
        >=
        3
    )

    checks = [
        (
            "V4-3A Patch improves held-out Direction",
            improvement_pass,
        ),

        (
            "V4-3B >=5% relative angular improvement",
            meaningful_pass,
        ),

        (
            "V4-3C Patch wins >=3/5 PPIs",
            majority_pass,
        ),

        (
            "V4-3D Correct context beats shuffled context",
            context_alignment_pass,
        ),

        (
            "V4-3E Correct context beats shuffle >=3/5 PPIs",
            context_majority_pass,
        ),
    ]

    for label, passed in checks:

        print(
            f"[{label}] "
            +
            (
                "PASS"
                if passed
                else
                "FAIL"
            )
        )

    print(
        "\nInterpretation"
    )

    print(
        "-" * 110
    )

    if (
        meaningful_pass
        and
        context_alignment_pass
        and
        context_majority_pass
    ):

        print(
            "Strong evidence that explicit local interaction-patch "
            "context contributes useful Direction information."
        )

    elif (
        improvement_pass
        and
        context_alignment_pass
    ):

        print(
            "Patch context shows a positive signal, but the effect "
            "is still modest."
        )

    else:

        print(
            "Current patch abstraction does not yet show convincing "
            "incremental value beyond the existing graph/relation model."
        )


if __name__ == "__main__":
    main()