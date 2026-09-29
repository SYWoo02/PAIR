"""
PAIR-3D v4.1
V4.1-Test1 / Repository Test04
Physical Cross-edge Deletion Sanity
===============================================================================

NO TRAINING.

Questions
-------------------------------------------------------------------------------

1. Are selected physical cross pairs deleted in BOTH directions?

2. Are exactly 2 * number_of_selected_pairs directed edges removed?

3. Are all non-target edges preserved exactly?

4. Are edge_index / edge_geometry / edge_type still aligned?

5. Are saved Direction targets identical to clean-graph Direction?

6. Can SharedGeometricEncoder process the corrupted graph?

7. Does edge deletion actually change encoder states?

Passing this test establishes only that the new corruption mechanism is
implemented correctly.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from pair3d_v3.model.encoder import (
    SharedGeometricEncoder,
)

from pair3d_v3.objective.masked_cross_geometry import (
    extract_cross_pair_edges,
)

from pair3d_v4.objective.cross_edge_denoising import (
    delete_physical_cross_edges,
    directed_edge_set,
)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

MASK_RATIO = 0.15

STATE_CHANGE_TOLERANCE = 1e-7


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
# Reproducibility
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
# Encoder helper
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
        "PAIR-3D v4.1 — V4.1-Test1: "
        "Physical Cross-edge Deletion Sanity"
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

    print(
        f"Train PPIs : {len(train_bundles)}"
    )

    print(
        f"Val PPIs   : {len(val_bundles)}"
    )

    print(
        f"Skipped    : {len(skipped)}"
    )

    # -------------------------------------------------------------------------
    # First train PPI only.
    # -------------------------------------------------------------------------

    bundle = (
        train_bundles[
            0
        ]
    )

    print(
        f"\nTest PPI: {bundle.ppi_id}"
    )

    physical_records = (
        extract_cross_pair_edges(
            graph=bundle.views.interface,
            len_a=bundle.len_a,
        )
    )

    clean_edge_index = (
        bundle
        .batch_i
        .edge_index
    )

    clean_geometry = (
        bundle
        .batch_i
        .edge_geometry
    )

    clean_edge_type = (
        bundle
        .batch_i
        .edge_type
    )

    num_clean_edges = int(
        clean_edge_index.shape[
            1
        ]
    )

    num_physical_pairs = len(
        physical_records
    )

    print(
        f"Physical cross pairs : "
        f"{num_physical_pairs}"
    )

    print(
        f"Directed graph edges : "
        f"{num_clean_edges}"
    )

    # =========================================================================
    # Corruption
    # =========================================================================

    deletion = (
        delete_physical_cross_edges(
            bundle=bundle,
            mask_ratio=MASK_RATIO,
            seed=SEED,
        )
    )

    corrupted = (
        deletion
        .corrupted_batch
    )

    num_selected = int(
        deletion
        .selected_pair_ids
        .numel()
    )

    num_corrupted_edges = int(
        corrupted
        .edge_index
        .shape[
            1
        ]
    )

    num_removed = (
        num_clean_edges
        -
        num_corrupted_edges
    )

    print(
        "\nDeletion summary"
    )

    print(
        "-" * 110
    )

    print(
        f"Mask ratio              : "
        f"{MASK_RATIO:.2f}"
    )

    print(
        f"Selected physical pairs : "
        f"{num_selected}"
    )

    print(
        f"Expected removed edges  : "
        f"{2 * num_selected}"
    )

    print(
        f"Actually removed edges  : "
        f"{num_removed}"
    )

    print(
        f"Clean directed edges    : "
        f"{num_clean_edges}"
    )

    print(
        f"Corrupted directed edges: "
        f"{num_corrupted_edges}"
    )

    print(
        "\nSelected pair IDs:"
    )

    print(
        deletion
        .selected_pair_ids
        .detach()
        .cpu()
        .tolist()
    )

    # =========================================================================
    # A. Exactly two directed edges removed / physical pair
    # =========================================================================

    exact_count_pass = (
        num_removed
        ==
        2
        *
        num_selected
    )

    # =========================================================================
    # B. Selected directed edges truly absent
    # =========================================================================

    clean_edge_set = (
        directed_edge_set(
            clean_edge_index
        )
    )

    corrupted_edge_set = (
        directed_edge_set(
            corrupted
            .edge_index
        )
    )

    selected_directed_edges = []

    for edge_id_tensor in (
        deletion
        .removed_edge_indices
    ):

        edge_id = int(
            edge_id_tensor.item()
        )

        source = int(
            clean_edge_index[
                0,
                edge_id,
            ].item()
        )

        destination = int(
            clean_edge_index[
                1,
                edge_id,
            ].item()
        )

        selected_directed_edges.append(
            (
                source,
                destination,
            )
        )

    removed_absent_pass = all(
        edge
        not in corrupted_edge_set
        for edge
        in selected_directed_edges
    )

    # =========================================================================
    # C. Every non-target edge preserved
    # =========================================================================

    removed_edge_tuple_set = set(
        selected_directed_edges
    )

    expected_remaining_edges = (
        clean_edge_set
        -
        removed_edge_tuple_set
    )

    non_target_preserved_pass = (
        expected_remaining_edges
        ==
        corrupted_edge_set
    )

    # =========================================================================
    # D. Tensor alignment
    # =========================================================================

    edge_alignment_pass = (
        corrupted
        .edge_index
        .shape[1]
        ==
        corrupted
        .edge_geometry
        .shape[0]
        ==
        corrupted
        .edge_type
        .shape[0]
    )

    # =========================================================================
    # E. old -> new mapping
    # =========================================================================

    removed_mapping_pass = bool(
        (
            deletion
            .old_to_new_edge_index[
                deletion
                .removed_edge_indices
            ]
            ==
            -1
        )
        .all()
        .item()
    )

    kept_old_indices = torch.nonzero(
        deletion.keep_mask,
        as_tuple=False,
    ).flatten()

    kept_mapping = (
        deletion
        .old_to_new_edge_index[
            kept_old_indices
        ]
    )

    mapping_contiguous_pass = torch.equal(
        kept_mapping,
        torch.arange(
            kept_old_indices.numel(),
            device=device,
            dtype=torch.long,
        ),
    )

    # =========================================================================
    # F. Non-target feature preservation
    # =========================================================================

    geometry_preserved_pass = torch.equal(
        corrupted
        .edge_geometry,
        clean_geometry[
            deletion.keep_mask
        ],
    )

    edge_type_preserved_pass = torch.equal(
        corrupted
        .edge_type,
        clean_edge_type[
            deletion.keep_mask
        ],
    )

    edge_index_preserved_pass = torch.equal(
        corrupted
        .edge_index,
        clean_edge_index[
            :,
            deletion.keep_mask
        ],
    )

    features_preserved_pass = (
        geometry_preserved_pass
        and
        edge_type_preserved_pass
        and
        edge_index_preserved_pass
    )

    # =========================================================================
    # G. Saved Direction targets
    # =========================================================================

    clean_target_ab = (
        clean_geometry[
            deletion
            .edge_ab_indices,
            16:19,
        ]
    )

    clean_target_ba = (
        clean_geometry[
            deletion
            .edge_ba_indices,
            16:19,
        ]
    )

    target_ab_error = float(
        (
            clean_target_ab
            -
            deletion
            .target_direction_ab
        )
        .abs()
        .max()
        .item()
    )

    target_ba_error = float(
        (
            clean_target_ba
            -
            deletion
            .target_direction_ba
        )
        .abs()
        .max()
        .item()
    )

    targets_preserved_pass = (
        target_ab_error
        ==
        0.0
        and
        target_ba_error
        ==
        0.0
    )

    # =========================================================================
    # H. Reverse-direction consistency
    # =========================================================================

    reverse_pair_pass = True

    for ab_tensor, ba_tensor in zip(
        deletion.edge_ab_indices,
        deletion.edge_ba_indices,
    ):

        edge_ab = int(
            ab_tensor.item()
        )

        edge_ba = int(
            ba_tensor.item()
        )

        source_ab = int(
            clean_edge_index[
                0,
                edge_ab,
            ].item()
        )

        destination_ab = int(
            clean_edge_index[
                1,
                edge_ab,
            ].item()
        )

        source_ba = int(
            clean_edge_index[
                0,
                edge_ba,
            ].item()
        )

        destination_ba = int(
            clean_edge_index[
                1,
                edge_ba,
            ].item()
        )

        if not (
            source_ab
            ==
            destination_ba
            and
            destination_ab
            ==
            source_ba
        ):

            reverse_pair_pass = False

            break

    # =========================================================================
    # I. Encoder compatibility
    # =========================================================================

    encoder = (
        SharedGeometricEncoder()
        .to(device)
    )

    encoder.eval()

    with torch.no_grad():

        clean_output = encode(
            encoder,
            bundle.batch_i,
        )

        corrupted_output = encode(
            encoder,
            corrupted,
        )

    clean_states = (
        clean_output
        .node_states
    )

    corrupted_states = (
        corrupted_output
        .node_states
    )

    encoder_shape_pass = (
        clean_states.shape
        ==
        corrupted_states.shape
    )

    encoder_finite_pass = bool(
        torch.isfinite(
            corrupted_states
        )
        .all()
        .item()
    )

    # -------------------------------------------------------------------------
    # Removing cross edges SHOULD change at least some node states.
    # -------------------------------------------------------------------------

    state_difference = (
        clean_states
        -
        corrupted_states
    )

    max_state_change = float(
        state_difference
        .abs()
        .max()
        .item()
    )

    mean_state_change = float(
        state_difference
        .abs()
        .mean()
        .item()
    )

    encoder_responds_pass = (
        max_state_change
        >
        STATE_CHANGE_TOLERANCE
    )

    print(
        "\nEncoder response"
    )

    print(
        "-" * 110
    )

    print(
        f"Clean node states       : "
        f"{tuple(clean_states.shape)}"
    )

    print(
        f"Corrupted node states   : "
        f"{tuple(corrupted_states.shape)}"
    )

    print(
        f"Mean |state change|     : "
        f"{mean_state_change:.8e}"
    )

    print(
        f"Max  |state change|     : "
        f"{max_state_change:.8e}"
    )

    print(
        f"Target AB copy error    : "
        f"{target_ab_error:.8e}"
    )

    print(
        f"Target BA copy error    : "
        f"{target_ba_error:.8e}"
    )

    # =========================================================================
    # Final checks
    # =========================================================================

    print(
        "\n"
        +
        "=" * 110
    )

    print(
        "V4.1-Test1 Checks"
    )

    print(
        "=" * 110
    )

    checks = [
        (
            "V4.1-1A Exactly two directed edges removed per physical pair",
            exact_count_pass,
        ),

        (
            "V4.1-1B Selected directed edges absent",
            removed_absent_pass,
        ),

        (
            "V4.1-1C All non-target directed edges preserved",
            non_target_preserved_pass,
        ),

        (
            "V4.1-1D Edge tensors remain aligned",
            edge_alignment_pass,
        ),

        (
            "V4.1-1E Removed edges map to -1",
            removed_mapping_pass,
        ),

        (
            "V4.1-1F Kept-edge mapping is contiguous",
            mapping_contiguous_pass,
        ),

        (
            "V4.1-1G Non-target edge features unchanged",
            features_preserved_pass,
        ),

        (
            "V4.1-1H Direction targets preserved exactly",
            targets_preserved_pass,
        ),

        (
            "V4.1-1I AB/BA edges are true reverses",
            reverse_pair_pass,
        ),

        (
            "V4.1-1J Encoder accepts corrupted graph",
            (
                encoder_shape_pass
                and
                encoder_finite_pass
            ),
        ),

        (
            "V4.1-1K Encoder states respond to edge deletion",
            encoder_responds_pass,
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

    overall_pass = all(
        passed
        for _, passed
        in checks
    )

    print(
        "\n"
        +
        (
            "V4.1-Test1 OVERALL: PASS"
            if overall_pass
            else
            "V4.1-Test1 OVERALL: FAIL"
        )
    )

    print(
        "\nInterpretation:"
    )

    print(
        "PASS means the selected physical cross interactions are genuinely "
        "absent from the message-passing graph rather than merely having "
        "one geometry component masked."
    )

    print(
        "This is an implementation sanity test only; it does not yet establish "
        "that the denoising objective learns useful representations."
    )


if __name__ == "__main__":
    main()