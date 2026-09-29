"""
PAIR-3D v4
V4-Test1: Interaction Patch Construction Sanity
===============================================================================

No learning.

Questions:
    1. Can local interaction patches be constructed deterministically?
    2. How many physical cross pairs belong to each patch?
    3. How much of an interface is covered?
    4. Are patches excessively redundant?
    5. Does one-hop spatial neighborhood produce a reasonable scale?

The output is diagnostic.

We intentionally do NOT define success based on arbitrary patch-size
thresholds yet.
"""

from __future__ import annotations

import statistics

from pair3d_v3.objective.masked_cross_geometry import (
    extract_cross_pair_edges,
)

from pair3d_v4.patch.interaction_patch import (
    construct_interaction_patches,
    patch_jaccard,
)


# =============================================================================
# Dataset helper compatibility
# =============================================================================

def load_small_dataset(
    device,
):
    """
    Support either:

        original v3 test folders

    or

        archived legacy_tests folders.
    """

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
# Patch statistics
# =============================================================================

def summarize_ppi(
    bundle,
):

    physical_pairs = (
        extract_cross_pair_edges(
            graph=(
                bundle.views.interface
            ),

            len_a=(
                bundle.len_a
            ),
        )
    )

    result = (
        construct_interaction_patches(
            bundle=(
                bundle
            ),

            hops=1,

            min_pairs=2,

            jaccard_threshold=0.80,
        )
    )

    candidate = (
        result[
            "candidate"
        ]
    )

    unique = (
        result[
            "unique"
        ]
    )

    selected = (
        result[
            "selected"
        ]
    )

    all_pair_ids = {
        int(
            record[
                "pair_id"
            ]
        )
        for record
        in physical_pairs
    }

    covered_pair_ids = set()

    patch_sizes = []

    residue_a_sizes = []

    residue_b_sizes = []

    for patch in selected:

        covered_pair_ids.update(
            patch.pair_ids
        )

        patch_sizes.append(
            len(
                patch.pair_ids
            )
        )

        residue_a_sizes.append(
            len(
                patch.chain_a_nodes
            )
        )

        residue_b_sizes.append(
            len(
                patch.chain_b_nodes
            )
        )

    coverage = (
        len(
            covered_pair_ids
        )
        /
        max(
            1,
            len(
                all_pair_ids
            ),
        )
    )

    # -------------------------------------------------------------------------
    # Pairwise selected-patch overlap
    # -------------------------------------------------------------------------

    overlaps = []

    for i in range(
        len(
            selected
        )
    ):

        for j in range(
            i + 1,
            len(
                selected
            )
        ):

            overlaps.append(
                patch_jaccard(
                    selected[i],
                    selected[j],
                )
            )

    if overlaps:

        mean_overlap = (
            statistics.mean(
                overlaps
            )
        )

        max_overlap = max(
            overlaps
        )

    else:

        mean_overlap = 0.0
        max_overlap = 0.0

    return {
        "ppi_id":
            bundle.ppi_id,

        "physical_pairs":
            len(
                physical_pairs
            ),

        "candidate_patches":
            len(
                candidate
            ),

        "unique_patches":
            len(
                unique
            ),

        "selected_patches":
            len(
                selected
            ),

        "coverage":
            coverage,

        "patch_sizes":
            patch_sizes,

        "residue_a_sizes":
            residue_a_sizes,

        "residue_b_sizes":
            residue_b_sizes,

        "mean_overlap":
            mean_overlap,

        "max_overlap":
            max_overlap,

        "patches":
            selected,
    }


# =============================================================================
# Main
# =============================================================================

def main():

    import torch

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
        "PAIR-3D v4 — V4-Test1: "
        "Interaction Patch Construction Sanity"
    )

    print(
        "=" * 100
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

    bundles = (
        train_bundles
        +
        val_bundles
    )

    print(
        f"PPIs    : {len(bundles)}"
    )

    print(
        f"Skipped : {len(skipped)}"
    )

    all_patch_sizes = []

    all_coverages = []

    all_patch_counts = []

    all_overlaps = []

    print(
        "\nPer-PPI summary"
    )

    print(
        "-" * 100
    )

    summaries = []

    for bundle in bundles:

        summary = (
            summarize_ppi(
                bundle
            )
        )

        summaries.append(
            summary
        )

        all_patch_sizes.extend(
            summary[
                "patch_sizes"
            ]
        )

        all_coverages.append(
            summary[
                "coverage"
            ]
        )

        all_patch_counts.append(
            summary[
                "selected_patches"
            ]
        )

        all_overlaps.append(
            summary[
                "mean_overlap"
            ]
        )

        if (
            summary[
                "patch_sizes"
            ]
        ):

            median_size = (
                statistics.median(
                    summary[
                        "patch_sizes"
                    ]
                )
            )

            min_size = min(
                summary[
                    "patch_sizes"
                ]
            )

            max_size = max(
                summary[
                    "patch_sizes"
                ]
            )

        else:

            median_size = 0
            min_size = 0
            max_size = 0

        print(
            f"{summary['ppi_id']:18s} | "
            f"pairs={summary['physical_pairs']:4d} | "
            f"cand={summary['candidate_patches']:4d} | "
            f"unique={summary['unique_patches']:4d} | "
            f"selected={summary['selected_patches']:4d} | "
            f"coverage={100.0 * summary['coverage']:6.2f}% | "
            f"patch size="
            f"{min_size:2d}/"
            f"{median_size:4.1f}/"
            f"{max_size:2d} | "
            f"overlap="
            f"{summary['mean_overlap']:.3f}"
        )

    # =========================================================================
    # Dataset-level summary
    # =========================================================================

    print(
        "\n"
        +
        "=" * 100
    )

    print(
        "Aggregate statistics"
    )

    print(
        "=" * 100
    )

    if all_patch_sizes:

        print(
            f"Total selected patches : "
            f"{len(all_patch_sizes)}"
        )

        print(
            f"Patch size min          : "
            f"{min(all_patch_sizes)}"
        )

        print(
            f"Patch size median       : "
            f"{statistics.median(all_patch_sizes):.2f}"
        )

        print(
            f"Patch size mean         : "
            f"{statistics.mean(all_patch_sizes):.2f}"
        )

        print(
            f"Patch size max          : "
            f"{max(all_patch_sizes)}"
        )

    print(
        f"Mean patches / PPI      : "
        f"{statistics.mean(all_patch_counts):.2f}"
    )

    print(
        f"Median patches / PPI    : "
        f"{statistics.median(all_patch_counts):.2f}"
    )

    print(
        f"Mean cross-pair coverage: "
        f"{100.0 * statistics.mean(all_coverages):.2f}%"
    )

    print(
        f"Mean patch overlap      : "
        f"{statistics.mean(all_overlaps):.4f}"
    )

    # =========================================================================
    # Structural checks only
    # =========================================================================

    print(
        "\nStructural checks"
    )

    print(
        "-" * 100
    )

    nonempty_pass = all(
        summary[
            "selected_patches"
        ]
        >
        0
        for summary
        in summaries
    )

    anchors_pass = all(
        patch.anchor_pair_id
        in
        patch.pair_ids
        for summary
        in summaries
        for patch
        in summary[
            "patches"
        ]
    )

    min_pair_pass = all(
        len(
            patch.pair_ids
        )
        >=
        2
        for summary
        in summaries
        for patch
        in summary[
            "patches"
        ]
    )

    print(
        "[V4-1A Patches constructed] "
        +
        (
            "PASS"
            if nonempty_pass
            else
            "FAIL"
        )
    )

    print(
        "[V4-1B Anchor contained] "
        +
        (
            "PASS"
            if anchors_pass
            else
            "FAIL"
        )
    )

    print(
        "[V4-1C Minimum patch size] "
        +
        (
            "PASS"
            if min_pair_pass
            else
            "FAIL"
        )
    )

    print(
        "\nNOTE:"
    )

    print(
        "Coverage, size and overlap are diagnostic outputs, "
        "not pass/fail criteria yet."
    )

    print(
        "We will use these statistics to decide whether "
        "1-hop patch construction is appropriate before implementing "
        "a learned patch encoder."
    )


if __name__ == "__main__":
    main()