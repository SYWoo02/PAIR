from __future__ import annotations

import statistics

import torch

from pair3d_v3.objective.masked_cross_geometry import (
    extract_cross_pair_edges,
)

from pair3d_v4.patch.interaction_patch import (
    build_candidate_patches,
    remove_exact_duplicate_patches,
    suppress_redundant_patches,
    patch_jaccard,
)


THRESHOLDS = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
]


def load_small_dataset(device):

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


def physical_pair_ids(bundle):

    records = extract_cross_pair_edges(
        graph=bundle.views.interface,
        len_a=bundle.len_a,
    )

    return {
        int(record["pair_id"])
        for record in records
    }


def analyze_selected_patches(
    bundle,
    selected,
):

    all_pairs = (
        physical_pair_ids(
            bundle
        )
    )

    membership = {
        pair_id: 0
        for pair_id in all_pairs
    }

    covered = set()

    patch_sizes = []

    for patch in selected:

        patch_sizes.append(
            len(
                patch.pair_ids
            )
        )

        for pair_id in patch.pair_ids:

            covered.add(
                pair_id
            )

            if pair_id in membership:

                membership[
                    pair_id
                ] += 1

    coverage = (
        len(
            covered
        )
        /
        max(
            1,
            len(
                all_pairs
            ),
        )
    )

    membership_values = list(
        membership.values()
    )

    # -------------------------------------------------------------------------
    # For every selected patch:
    #
    # find the Jaccard similarity to its MOST similar other patch.
    #
    # This is more informative than averaging over all patch-patch combinations.
    # -------------------------------------------------------------------------

    nearest_overlap = []

    for i, patch_i in enumerate(
        selected
    ):

        best = 0.0

        for j, patch_j in enumerate(
            selected
        ):

            if i == j:
                continue

            similarity = patch_jaccard(
                patch_i,
                patch_j,
            )

            best = max(
                best,
                similarity,
            )

        nearest_overlap.append(
            best
        )

    return {
        "num_pairs":
            len(
                all_pairs
            ),

        "num_patches":
            len(
                selected
            ),

        "coverage":
            coverage,

        "patch_sizes":
            patch_sizes,

        "membership":
            membership_values,

        "nearest_overlap":
            nearest_overlap,
    }


def safe_mean(values):

    if not values:
        return 0.0

    return statistics.mean(
        values
    )


def safe_median(values):

    if not values:
        return 0.0

    return statistics.median(
        values
    )


def summarize_threshold(
    bundles,
    threshold,
):

    all_patch_counts = []

    all_coverages = []

    all_patch_sizes = []

    all_memberships = []

    all_nearest_overlaps = []

    per_ppi = []

    for bundle in bundles:

        candidates = (
            build_candidate_patches(
                bundle=bundle,
                hops=1,
                min_pairs=2,
            )
        )

        unique = (
            remove_exact_duplicate_patches(
                candidates
            )
        )

        selected = (
            suppress_redundant_patches(
                patches=unique,
                jaccard_threshold=threshold,
            )
        )

        stats = (
            analyze_selected_patches(
                bundle=bundle,
                selected=selected,
            )
        )

        all_patch_counts.append(
            stats[
                "num_patches"
            ]
        )

        all_coverages.append(
            stats[
                "coverage"
            ]
        )

        all_patch_sizes.extend(
            stats[
                "patch_sizes"
            ]
        )

        all_memberships.extend(
            stats[
                "membership"
            ]
        )

        all_nearest_overlaps.extend(
            stats[
                "nearest_overlap"
            ]
        )

        per_ppi.append(
            {
                "ppi_id":
                    bundle.ppi_id,

                **stats,
            }
        )

    return {
        "threshold":
            threshold,

        "mean_patches_per_ppi":
            safe_mean(
                all_patch_counts
            ),

        "median_patches_per_ppi":
            safe_median(
                all_patch_counts
            ),

        "mean_coverage":
            safe_mean(
                all_coverages
            ),

        "patch_size_mean":
            safe_mean(
                all_patch_sizes
            ),

        "patch_size_median":
            safe_median(
                all_patch_sizes
            ),

        "membership_mean":
            safe_mean(
                all_memberships
            ),

        "membership_median":
            safe_median(
                all_memberships
            ),

        "membership_max":
            max(
                all_memberships
            )
            if all_memberships
            else 0,

        "nearest_overlap_mean":
            safe_mean(
                all_nearest_overlaps
            ),

        "nearest_overlap_median":
            safe_median(
                all_nearest_overlaps
            ),

        "nearest_overlap_max":
            max(
                all_nearest_overlaps
            )
            if all_nearest_overlaps
            else 0.0,

        "per_ppi":
            per_ppi,
    }


def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else
        "cpu"
    )

    print(
        "=" * 120
    )

    print(
        "PAIR-3D v4 — V4-Test1B: "
        "Patch Redundancy / Jaccard Threshold Sweep"
    )

    print(
        "=" * 120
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

    print(
        "\nThreshold sweep"
    )

    print(
        "-" * 120
    )

    header = (
        "thr   "
        "| patches/PPI "
        "| coverage "
        "| patch size med "
        "| memberships mean/med/max "
        "| nearest-overlap mean/med/max"
    )

    print(
        header
    )

    print(
        "-" * 120
    )

    results = []

    for threshold in THRESHOLDS:

        result = (
            summarize_threshold(
                bundles=bundles,
                threshold=threshold,
            )
        )

        results.append(
            result
        )

        print(
            f"{threshold:0.2f}  "
            f"| "
            f"{result['mean_patches_per_ppi']:6.2f} "
            f"| "
            f"{100.0 * result['mean_coverage']:7.2f}% "
            f"| "
            f"{result['patch_size_median']:14.2f} "
            f"| "
            f"{result['membership_mean']:6.2f}/"
            f"{result['membership_median']:4.1f}/"
            f"{result['membership_max']:3d} "
            f"| "
            f"{result['nearest_overlap_mean']:6.3f}/"
            f"{result['nearest_overlap_median']:6.3f}/"
            f"{result['nearest_overlap_max']:6.3f}"
        )

    print(
        "\n"
        +
        "=" * 120
    )

    print(
        "Detailed per-PPI counts"
    )

    print(
        "=" * 120
    )

    for result in results:

        threshold = (
            result[
                "threshold"
            ]
        )

        print(
            f"\nThreshold = "
            f"{threshold:.2f}"
        )

        print(
            "-" * 120
        )

        for item in (
            result[
                "per_ppi"
            ]
        ):

            memberships = (
                item[
                    "membership"
                ]
            )

            nearest = (
                item[
                    "nearest_overlap"
                ]
            )

            print(
                f"{item['ppi_id']:18s} | "
                f"pairs={item['num_pairs']:4d} | "
                f"patches={item['num_patches']:4d} | "
                f"coverage={100.0 * item['coverage']:6.2f}% | "
                f"membership="
                f"{safe_mean(memberships):5.2f}/"
                f"{safe_median(memberships):4.1f}/"
                f"{max(memberships) if memberships else 0:3d} | "
                f"nearest="
                f"{safe_mean(nearest):5.3f}/"
                f"{safe_median(nearest):5.3f}/"
                f"{max(nearest) if nearest else 0.0:5.3f}"
            )

    print(
        "\n"
        +
        "=" * 120
    )

    print(
        "Interpretation guide"
    )

    print(
        "=" * 120
    )

    print(
        "\nWe are NOT choosing the threshold by one metric alone."
    )

    print(
        "Prefer a threshold that:"
    )

    print(
        "  1. keeps median patch size in roughly the same local scale,"
    )

    print(
        "  2. retains high cross-pair coverage,"
    )

    print(
        "  3. substantially reduces patches per PPI,"
    )

    print(
        "  4. reduces average pair membership multiplicity,"
    )

    print(
        "  5. avoids very high nearest-patch Jaccard overlap."
    )


if __name__ == "__main__":
    main()