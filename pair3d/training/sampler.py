from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from pair3d.training import model_helpers as t6
from pair3d.data import distance as t7
from pair3d.objective.cross_edge_denoising import delete_physical_cross_edges
MASK_RATIO = 0.15
MIN_DISTANCE = 10.0
DISTANCE_SHELLS = (14.0, 16.0, 18.0)
MIN_PAIRS = 2

@dataclass
class StructuralCache:

    distances: np.ndarray

    true_pairs: set


def build_structural_cache(
    bundles,
):

    cache = {}

    for bundle in bundles:

        distances = (
            t7.cross_chain_distance_matrix(
                bundle
            )
        )

        true_pairs = (
            t6.build_physical_cross_pair_set(
                bundle
            )
        )

        cache[
            bundle.ppi_id
        ] = StructuralCache(
            distances=distances,
            true_pairs=true_pairs,
        )

    return cache


@dataclass
class ShortcutAuditExample:

    deletion: object

    positive_nodes_a: list
    positive_nodes_b: list

    negative_pairs: list

    shell_max_used: float

    original_num_positive: int
    retained_num_positive: int

    endpoint_overlap_a: float
    endpoint_overlap_b: float


def make_shortcut_audit_example(
    *,
    bundle,
    structure,
    mask_seed,
    negative_seed,
):

    deletion = (
        delete_physical_cross_edges(
            bundle=bundle,
            mask_ratio=MASK_RATIO,
            seed=mask_seed,
        )
    )

    (
        all_positive_a,
        all_positive_b,
    ) = (
        t6.extract_positive_endpoints(
            bundle,
            deletion,
        )
    )

    original_num_positive = len(
        all_positive_a
    )

    if original_num_positive < MIN_PAIRS:

        raise RuntimeError(
            f"{bundle.ppi_id}: too few deleted positive pairs."
        )

    # =========================================================================
    # Deleted endpoint pools
    # =========================================================================

    deleted_a = sorted(
        set(
            int(x)
            for x in all_positive_a
        )
    )

    deleted_b = sorted(
        set(
            int(x)
            for x in all_positive_b
        )
    )

    distances = (
        structure.distances
    )

    true_pairs = (
        structure.true_pairs
    )

    rng = np.random.default_rng(
        negative_seed
    )

    chosen_candidates = None
    shell_max_used = None

    # =========================================================================
    # Strong negative:
    #
    #     A endpoint ∈ deleted A endpoint pool
    #     B endpoint ∈ deleted B endpoint pool
    #
    # and candidate itself must be a non-edge.
    #
    # Therefore both negative endpoints also carry the "deletion endpoint"
    # status that positives carry.
    # =========================================================================

    for shell_max in DISTANCE_SHELLS:

        candidates = []

        for node_a in deleted_a:

            local_a = (
                node_a
            )

            for node_b in deleted_b:

                local_b = (
                    node_b
                    -
                    bundle.len_a
                )

                if (
                    local_b < 0
                    or
                    local_b
                    >=
                    distances.shape[1]
                ):

                    raise AssertionError(
                        f"{bundle.ppi_id}: invalid Chain-B index."
                    )

                pair = (
                    node_a,
                    node_b,
                )

                if pair in true_pairs:
                    continue

                distance = float(
                    distances[
                        local_a,
                        local_b,
                    ]
                )

                if not (
                    MIN_DISTANCE
                    <
                    distance
                    <=
                    shell_max
                ):
                    continue

                candidates.append(
                    (
                        distance,
                        node_a,
                        node_b,
                    )
                )

        # Unique candidate pairs.
        unique = {}

        for (
            distance,
            node_a,
            node_b,
        ) in candidates:

            key = (
                node_a,
                node_b,
            )

            if (
                key not in unique
                or
                distance
                <
                unique[key][0]
            ):

                unique[key] = (
                    distance,
                    node_a,
                    node_b,
                )

        candidates = list(
            unique.values()
        )

        if len(candidates) >= MIN_PAIRS:

            chosen_candidates = (
                candidates
            )

            shell_max_used = (
                shell_max
            )

            break

    if chosen_candidates is None:

        raise RuntimeError(
            f"{bundle.ppi_id}: fewer than {MIN_PAIRS} "
            f"endpoint-matched near-contact negatives "
            f"even within {DISTANCE_SHELLS[-1]:.1f} A."
        )

    # =========================================================================
    # Balanced evaluation.
    #
    # If there are fewer valid negatives than deleted positives, keep a
    # deterministic subset of positives so that:
    #
    #     N_positive == N_negative
    #
    # We never introduce an easier fallback negative.
    # =========================================================================

    num_pairs = min(
        original_num_positive,
        len(
            chosen_candidates
        ),
    )

    if num_pairs < MIN_PAIRS:

        raise RuntimeError(
            f"{bundle.ppi_id}: insufficient balanced pairs."
        )

    positive_indices = np.arange(
        original_num_positive
    )

    rng.shuffle(
        positive_indices
    )

    positive_indices = (
        positive_indices[
            :num_pairs
        ]
    )

    # Randomize equal-distance candidate ordering deterministically,
    # then prefer smaller spatial distances.
    tie_noise = rng.random(
        len(
            chosen_candidates
        )
    )

    candidate_order = sorted(
        range(
            len(
                chosen_candidates
            )
        ),
        key=lambda idx: (
            chosen_candidates[idx][0],
            tie_noise[idx],
        ),
    )

    chosen_candidates = [
        chosen_candidates[idx]
        for idx
        in candidate_order[
            :num_pairs
        ]
    ]

    positive_nodes_a = [
        int(
            all_positive_a[idx]
        )
        for idx
        in positive_indices
    ]

    positive_nodes_b = [
        int(
            all_positive_b[idx]
        )
        for idx
        in positive_indices
    ]

    negative_pairs = [
        (
            int(node_a),
            int(node_b),
        )
        for (
            distance,
            node_a,
            node_b,
        )
        in chosen_candidates
    ]

    # =========================================================================
    # Endpoint coverage diagnostic
    # =========================================================================

    positive_a_pool = set(
        positive_nodes_a
    )

    positive_b_pool = set(
        positive_nodes_b
    )

    negative_a_pool = {
        pair[0]
        for pair
        in negative_pairs
    }

    negative_b_pool = {
        pair[1]
        for pair
        in negative_pairs
    }

    # Note:
    # negatives were generated from ALL deleted endpoints, so these metrics
    # measure overlap with the retained positive subset specifically.
    endpoint_overlap_a = (
        len(
            positive_a_pool
            &
            negative_a_pool
        )
        /
        max(
            1,
            len(
                negative_a_pool
            ),
        )
    )

    endpoint_overlap_b = (
        len(
            positive_b_pool
            &
            negative_b_pool
        )
        /
        max(
            1,
            len(
                negative_b_pool
            ),
        )
    )

    # =========================================================================
    # Assertions
    # =========================================================================

    assert (
        len(
            positive_nodes_a
        )
        ==
        len(
            negative_pairs
        )
    )

    for pair in negative_pairs:

        if pair in true_pairs:

            raise AssertionError(
                f"{bundle.ppi_id}: negative is actually a true edge."
            )

        if pair[0] not in deleted_a:

            raise AssertionError(
                "Negative Chain-A endpoint was not deleted-endpoint matched."
            )

        if pair[1] not in deleted_b:

            raise AssertionError(
                "Negative Chain-B endpoint was not deleted-endpoint matched."
            )

        local_b = (
            pair[1]
            -
            bundle.len_a
        )

        distance = float(
            distances[
                pair[0],
                local_b,
            ]
        )

        if not (
            MIN_DISTANCE
            <
            distance
            <=
            shell_max_used
        ):

            raise AssertionError(
                "Negative outside distance shell."
            )

    return ShortcutAuditExample(
        deletion=deletion,

        positive_nodes_a=(
            positive_nodes_a
        ),

        positive_nodes_b=(
            positive_nodes_b
        ),

        negative_pairs=(
            negative_pairs
        ),

        shell_max_used=(
            shell_max_used
        ),

        original_num_positive=(
            original_num_positive
        ),

        retained_num_positive=(
            num_pairs
        ),

        endpoint_overlap_a=(
            endpoint_overlap_a
        ),

        endpoint_overlap_b=(
            endpoint_overlap_b
        ),
    )


def candidate_tensors(
    *,
    example,
    device,
):

    positive_a = torch.tensor(
        example.positive_nodes_a,
        dtype=torch.long,
        device=device,
    )

    positive_b = torch.tensor(
        example.positive_nodes_b,
        dtype=torch.long,
        device=device,
    )

    negative_a = torch.tensor(
        [
            pair[0]
            for pair
            in example.negative_pairs
        ],
        dtype=torch.long,
        device=device,
    )

    negative_b = torch.tensor(
        [
            pair[1]
            for pair
            in example.negative_pairs
        ],
        dtype=torch.long,
        device=device,
    )

    return (
        positive_a,
        positive_b,
        negative_a,
        negative_b,
    )

