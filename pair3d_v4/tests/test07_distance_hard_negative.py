"""
PAIR-3D v4.1
V4.1-Test4 / Repository Test07
Near-contact Hard-negative Cross-context Ablation
===============================================================================

Question
-------------------------------------------------------------------------------

Does remaining cross-chain 3D context help recover deleted cross-chain
contacts when negatives are themselves spatially close to the interface?

Positive:
    existing physical cross edge
    approximately C-alpha <= 10 A by graph construction

Negative:
    non-edge A-B pair with

        10 A < C-alpha distance <= 14 A

    Prefer nearest non-edges first.

Comparison:
    INTRA:
        A and B encoded separately

    FULL:
        only target cross edges deleted;
        all remaining cross-chain context retained

Primary metric:
    held-out AUPRC

Secondary:
    AUROC
    Direction angular error

IMPORTANT
-------------------------------------------------------------------------------

This is a geometric contact-completion experiment.

Because graph edges themselves are defined by a distance cutoff, successful
performance demonstrates learning of cross-chain geometric/topological
context. It does NOT by itself establish biochemical interaction semantics
beyond geometry.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# Reuse the already validated Test06 training/evaluation implementation.
from pair3d_v4.tests import test06_multi_ppi_edge_recovery as t6

from pair3d_v4.objective.cross_edge_denoising import (
    delete_physical_cross_edges,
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

TRAIN_MASK_BASE_SEED = 4_000_000
VAL_MASK_BASE_SEED = 5_000_000

# -------------------------------------------------------------------------
# Primary hard-negative shell.
# -------------------------------------------------------------------------

NEGATIVE_MIN_DISTANCE = 10.0
NEGATIVE_MAX_DISTANCE = 14.0

# If a very small interface does not contain enough 10-14 A negatives,
# progressively allow a slightly larger shell rather than skipping the PPI.
#
# Every selected negative remains a non-edge.
# -------------------------------------------------------------------------

FALLBACK_MAX_DISTANCES = [
    14.0,
    16.0,
    18.0,
]


# =============================================================================
# PPIRef paths
# =============================================================================

PROJECT_ROOT = Path(
    "/root/PAIR-3D"
)

PPIREF_ROOT = (
    PROJECT_ROOT
    / "PPIRef"
    / "ppiref"
    / "data"
    / "ppiref"
    / "ppi_6A"
)


# =============================================================================
# Structures
# =============================================================================

@dataclass
class DistanceRecoveryExample:

    deletion: object

    positive_nodes_a: list

    positive_nodes_b: list

    negative_pairs: list

    negative_distances: list

    shell_max_used: float


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# =============================================================================
# PDB location
# =============================================================================

def ppi_pdb_path(
    ppi_id: str,
) -> Path:
    """
    Resolve a PPIRef interface PDB robustly.

    We first try the conventional PPIRef shard path.

    If that fails, recursively search the local ppi_6A tree instead of
    assuming that every installed/released file follows exactly the same
    shard/case convention.
    """

    pdb_id = (
        ppi_id
        .split("_")[0]
    )

    if len(pdb_id) != 4:

        raise ValueError(
            f"Unexpected PDB ID: {pdb_id}"
        )

    # -------------------------------------------------------------------------
    # 1. Conventional PPIRef shard guess
    # -------------------------------------------------------------------------

    subdir = (
        pdb_id[
            1:3
        ]
        .lower()
    )

    expected = (
        PPIREF_ROOT
        / subdir
        / f"{ppi_id}.pdb"
    )

    if expected.exists():

        return expected

    # -------------------------------------------------------------------------
    # 2. Exact filename search anywhere under ppi_6A
    # -------------------------------------------------------------------------

    exact_matches = list(
        PPIREF_ROOT.rglob(
            f"{ppi_id}.pdb"
        )
    )

    if len(exact_matches) == 1:

        return exact_matches[
            0
        ]

    if len(exact_matches) > 1:

        raise RuntimeError(
            f"{ppi_id}: multiple exact PPIRef PDB matches:\n"
            +
            "\n".join(
                str(path)
                for path
                in exact_matches
            )
        )

    # -------------------------------------------------------------------------
    # 3. Case-insensitive filename fallback
    #
    # Useful when chain IDs / filenames differ only in capitalization.
    # -------------------------------------------------------------------------

    target_name = (
        f"{ppi_id}.pdb"
        .lower()
    )

    case_insensitive_matches = [
        path
        for path
        in PPIREF_ROOT.rglob(
            "*.pdb"
        )
        if path.name.lower()
        ==
        target_name
    ]

    if len(
        case_insensitive_matches
    ) == 1:

        return (
            case_insensitive_matches[
                0
            ]
        )

    if len(
        case_insensitive_matches
    ) > 1:

        raise RuntimeError(
            f"{ppi_id}: multiple case-insensitive PPIRef PDB matches:\n"
            +
            "\n".join(
                str(path)
                for path
                in case_insensitive_matches
            )
        )

    # -------------------------------------------------------------------------
    # 4. Diagnostic: find anything belonging to the same four-letter PDB ID.
    # -------------------------------------------------------------------------

    pdb_id_matches = [
        path
        for path
        in PPIREF_ROOT.rglob(
            "*.pdb"
        )
        if path.name.lower().startswith(
            pdb_id.lower()
            +
            "_"
        )
    ]

    diagnostic = (
        "\n".join(
            str(path)
            for path
            in pdb_id_matches[
                :20
            ]
        )
        if pdb_id_matches
        else
        "(none)"
    )

    raise FileNotFoundError(
        f"PPIRef PDB could not be resolved for: {ppi_id}\n"
        f"Expected path:\n{expected}\n\n"
        f"Files found for PDB ID {pdb_id}:\n"
        f"{diagnostic}"
    )


# =============================================================================
# Parse C-alpha coordinates
# =============================================================================

def read_interface_ca_coordinates(
    bundle,
):
    """
    Obtain C-alpha coordinates DIRECTLY from the canonical residue records
    already used by the PAIR-3D graph builder.

    This guarantees exact consistency with:

        - PPIRef AltLoc selection
        - residue filtering
        - N/CA/C validity
        - graph node ordering
        - interface indexing

    Interface node ordering is:

        [A_0, ..., A_(L_A-1),
         B_0, ..., B_(L_B-1)]
    """

    interface_graph = (
        bundle
        .views
        .interface
    )

    residues = (
        interface_graph
        .residues
    )

    expected_total = (
        bundle.len_a
        +
        bundle.len_b
    )

    if len(residues) != expected_total:

        raise AssertionError(
            f"{bundle.ppi_id}: interface residue count mismatch: "
            f"graph={len(residues)}, "
            f"expected={expected_total}"
        )

    # =========================================================================
    # Interface ordering is guaranteed by graph_builder:
    #
    #   [A residues][B residues]
    # =========================================================================

    residues_a = (
        residues[
            :bundle.len_a
        ]
    )

    residues_b = (
        residues[
            bundle.len_a:
            bundle.len_a
            +
            bundle.len_b
        ]
    )

    if len(residues_a) != bundle.len_a:

        raise AssertionError(
            f"{bundle.ppi_id}: "
            f"Chain A residue count mismatch: "
            f"{len(residues_a)} != {bundle.len_a}"
        )

    if len(residues_b) != bundle.len_b:

        raise AssertionError(
            f"{bundle.ppi_id}: "
            f"Chain B residue count mismatch: "
            f"{len(residues_b)} != {bundle.len_b}"
        )

    # =========================================================================
    # Canonical CA coordinates.
    #
    # These are exactly the coordinates used by graph construction.
    # =========================================================================

    coordinates_a = np.stack(
        [
            np.asarray(
                residue.ca,
                dtype=np.float64,
            )
            for residue
            in residues_a
        ],
        axis=0,
    )

    coordinates_b = np.stack(
        [
            np.asarray(
                residue.ca,
                dtype=np.float64,
            )
            for residue
            in residues_b
        ],
        axis=0,
    )

    # =========================================================================
    # Sanity
    # =========================================================================

    if coordinates_a.shape != (
        bundle.len_a,
        3,
    ):

        raise AssertionError(
            f"{bundle.ppi_id}: "
            f"unexpected Chain A coordinate shape: "
            f"{coordinates_a.shape}"
        )

    if coordinates_b.shape != (
        bundle.len_b,
        3,
    ):

        raise AssertionError(
            f"{bundle.ppi_id}: "
            f"unexpected Chain B coordinate shape: "
            f"{coordinates_b.shape}"
        )

    if not np.isfinite(
        coordinates_a
    ).all():

        raise AssertionError(
            f"{bundle.ppi_id}: "
            "non-finite Chain A CA coordinates."
        )

    if not np.isfinite(
        coordinates_b
    ).all():

        raise AssertionError(
            f"{bundle.ppi_id}: "
            "non-finite Chain B CA coordinates."
        )

    return (
        coordinates_a,
        coordinates_b,
    )


# =============================================================================
# Full A-B distance matrix
# =============================================================================

def cross_chain_distance_matrix(
    bundle,
):

    (
        coordinates_a,
        coordinates_b,
    ) = read_interface_ca_coordinates(
        bundle
    )

    difference = (
        coordinates_a[
            :,
            None,
            :
        ]
        -
        coordinates_b[
            None,
            :,
            :
        ]
    )

    distances = np.linalg.norm(
        difference,
        axis=-1,
    )

    return distances


# =============================================================================
# Near-contact negatives
# =============================================================================

def build_distance_hard_negatives(
    *,
    bundle,
    num_negatives,
):
    """
    Select spatially nearest A-B NON-EDGES.

    Primary shell:

        10 < d <= 14 A

    If there are not enough candidates, expand upper bound to
    16 A and then 18 A.

    Selection is deterministic:
        nearest candidate first.

    Global node index for chain B:
        len_a + local_B_index
    """

    true_pairs = (
        t6
        .build_physical_cross_pair_set(
            bundle
        )
    )

    distances = (
        cross_chain_distance_matrix(
            bundle
        )
    )

    selected_candidates = None
    shell_max_used = None

    for max_distance in (
        FALLBACK_MAX_DISTANCES
    ):

        candidates = []

        for local_a in range(
            distances.shape[0]
        ):

            for local_b in range(
                distances.shape[1]
            ):

                distance = float(
                    distances[
                        local_a,
                        local_b,
                    ]
                )

                node_a = (
                    local_a
                )

                node_b = (
                    bundle.len_a
                    +
                    local_b
                )

                pair = (
                    node_a,
                    node_b,
                )

                # Existing cross edge -> never negative.
                if pair in true_pairs:
                    continue

                if not (
                    NEGATIVE_MIN_DISTANCE
                    <
                    distance
                    <=
                    max_distance
                ):
                    continue

                candidates.append(
                    (
                        distance,
                        node_a,
                        node_b,
                    )
                )

        # Hardest first = nearest non-edge.
        candidates.sort(
            key=lambda item: (
                item[0],
                item[1],
                item[2],
            )
        )

        if len(candidates) >= num_negatives:

            selected_candidates = (
                candidates[
                    :num_negatives
                ]
            )

            shell_max_used = (
                max_distance
            )

            break

    if selected_candidates is None:

        raise RuntimeError(
            f"{bundle.ppi_id}: insufficient near-contact non-edges. "
            f"Need {num_negatives}; not enough even within "
            f"{NEGATIVE_MIN_DISTANCE:.1f}-"
            f"{FALLBACK_MAX_DISTANCES[-1]:.1f} A."
        )

    negative_pairs = [
        (
            node_a,
            node_b,
        )
        for (
            distance,
            node_a,
            node_b,
        )
        in selected_candidates
    ]

    negative_distances = [
        distance
        for (
            distance,
            node_a,
            node_b,
        )
        in selected_candidates
    ]

    return (
        negative_pairs,
        negative_distances,
        shell_max_used,
    )


# =============================================================================
# Build example
# =============================================================================

def make_distance_example(
    *,
    bundle,
    mask_seed,
):

    deletion = (
        delete_physical_cross_edges(
            bundle=bundle,
            mask_ratio=MASK_RATIO,
            seed=mask_seed,
        )
    )

    (
        positive_nodes_a,
        positive_nodes_b,
    ) = (
        t6
        .extract_positive_endpoints(
            bundle,
            deletion,
        )
    )

    (
        negative_pairs,
        negative_distances,
        shell_max_used,
    ) = build_distance_hard_negatives(
        bundle=bundle,

        num_negatives=len(
            positive_nodes_a
        ),
    )

    return DistanceRecoveryExample(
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

        negative_distances=(
            negative_distances
        ),

        shell_max_used=(
            shell_max_used
        ),
    )


# =============================================================================
# Fixed validation examples
# =============================================================================

def build_validation_examples(
    val_bundles,
):

    examples = {}

    for index, bundle in enumerate(
        val_bundles
    ):

        examples[
            bundle.ppi_id
        ] = make_distance_example(
            bundle=bundle,

            mask_seed=(
                VAL_MASK_BASE_SEED
                +
                index
            ),
        )

    return examples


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
        "=" * 120
    )

    print(
        "PAIR-3D v4.1 — V4.1-Test4: "
        "Near-contact Hard-negative Cross-context Ablation"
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
    ) = t6.load_small_dataset(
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

    # =========================================================================
    # Coordinate / indexing sanity for ALL PPIs first.
    # =========================================================================

    print(
        "\nCoordinate sanity"
    )

    print(
        "-" * 120
    )

    all_bundles = (
        train_bundles
        +
        val_bundles
    )

    for bundle in all_bundles:

        distances = (
            cross_chain_distance_matrix(
                bundle
            )
        )

        print(
            f"{bundle.ppi_id:18s} | "
            f"distance matrix="
            f"{tuple(distances.shape)} | "
            f"min={distances.min():6.2f} A | "
            f"max={distances.max():6.2f} A"
        )

    # =========================================================================
    # Fixed validation examples
    # =========================================================================

    validation_examples = (
        build_validation_examples(
            val_bundles
        )
    )

    print(
        "\nValidation hard negatives"
    )

    print(
        "-" * 120
    )

    for bundle in val_bundles:

        example = (
            validation_examples[
                bundle.ppi_id
            ]
        )

        distances = np.asarray(
            example
            .negative_distances,
            dtype=np.float64,
        )

        print(
            f"{bundle.ppi_id:18s} | "
            f"pos={len(example.positive_nodes_a):3d} | "
            f"neg={len(example.negative_pairs):3d} | "
            f"shell<= {example.shell_max_used:4.1f} A | "
            f"neg distance "
            f"min/mean/max="
            f"{distances.min():5.2f}/"
            f"{distances.mean():5.2f}/"
            f"{distances.max():5.2f} A"
        )

    # =========================================================================
    # Matched models
    # =========================================================================

    (
        intra_model,
        full_model,
    ) = t6.make_matched_models(
        device
    )

    intra_optimizer = (
        torch.optim.AdamW(
            intra_model.parameters(),
            lr=INITIAL_LR,
            weight_decay=WEIGHT_DECAY,
        )
    )

    full_optimizer = (
        torch.optim.AdamW(
            full_model.parameters(),
            lr=INITIAL_LR,
            weight_decay=WEIGHT_DECAY,
        )
    )

    intra_scheduler = (
        torch.optim
        .lr_scheduler
        .CosineAnnealingLR(
            intra_optimizer,
            T_max=NUM_STEPS,
            eta_min=MIN_LR,
        )
    )

    full_scheduler = (
        torch.optim
        .lr_scheduler
        .CosineAnnealingLR(
            full_optimizer,
            T_max=NUM_STEPS,
            eta_min=MIN_LR,
        )
    )

    # =========================================================================
    # Initial validation
    # =========================================================================

    initial_intra = t6.evaluate(
        model=intra_model,
        mode="intra",
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    initial_full = t6.evaluate(
        model=full_model,
        mode="full",
        val_bundles=val_bundles,
        validation_examples=(
            validation_examples
        ),
    )

    print(
        "\nInitial held-out"
    )

    print(
        "-" * 120
    )

    print(
        f"Intra | "
        f"AUPRC={initial_intra['auprc']:.4f} | "
        f"AUROC={initial_intra['auroc']:.4f} | "
        f"angle={initial_intra['angle']:.2f}°"
    )

    print(
        f"Full  | "
        f"AUPRC={initial_full['auprc']:.4f} | "
        f"AUROC={initial_full['auroc']:.4f} | "
        f"angle={initial_full['angle']:.2f}°"
    )

    # =========================================================================
    # Best checkpoints
    # =========================================================================

    best_intra_auprc = (
        initial_intra[
            "auprc"
        ]
    )

    best_full_auprc = (
        initial_full[
            "auprc"
        ]
    )

    best_intra_step = 0
    best_full_step = 0

    best_intra_state = copy.deepcopy(
        intra_model.state_dict()
    )

    best_full_state = copy.deepcopy(
        full_model.state_dict()
    )

    intra_history = []
    full_history = []

    rng = np.random.default_rng(
        SEED
        +
        777
    )

    # =========================================================================
    # Training
    # =========================================================================

    print(
        "\nTraining"
    )

    print(
        "-" * 120
    )

    for step in range(
        1,
        NUM_STEPS + 1,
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

        try:

            example = (
                make_distance_example(
                    bundle=bundle,

                    mask_seed=(
                        TRAIN_MASK_BASE_SEED
                        +
                        step
                    ),
                )
            )

        except RuntimeError as error:

            print(
                f"Step {step:4d} | "
                f"SKIP {bundle.ppi_id}: {error}"
            )

            continue

        # =====================================================================
        # Intra
        # =====================================================================

        intra_model.train()

        intra_optimizer.zero_grad(
            set_to_none=True
        )

        intra_result = (
            t6.forward_objective(
                model=intra_model,
                bundle=bundle,
                example=example,
                mode="intra",
            )
        )

        intra_loss = (
            intra_result[
                "loss"
            ]
        )

        intra_loss.backward()

        if not t6.gradients_finite(
            intra_model
        ):

            raise RuntimeError(
                "Non-finite Intra gradient."
            )

        intra_optimizer.step()
        intra_scheduler.step()

        intra_history.append(
            float(
                intra_loss.item()
            )
        )

        # =====================================================================
        # Full
        # =====================================================================

        full_model.train()

        full_optimizer.zero_grad(
            set_to_none=True
        )

        full_result = (
            t6.forward_objective(
                model=full_model,
                bundle=bundle,
                example=example,
                mode="full",
            )
        )

        full_loss = (
            full_result[
                "loss"
            ]
        )

        full_loss.backward()

        if not t6.gradients_finite(
            full_model
        ):

            raise RuntimeError(
                "Non-finite Full gradient."
            )

        full_optimizer.step()
        full_scheduler.step()

        full_history.append(
            float(
                full_loss.item()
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
                    intra_history
                ),
            )

            intra_ma = float(
                np.mean(
                    intra_history[
                        -window:
                    ]
                )
            )

            full_ma = float(
                np.mean(
                    full_history[
                        -window:
                    ]
                )
            )

            print(
                f"Step {step:4d} | "
                f"PPI={bundle.ppi_id:18s} | "
                f"Intra={float(intra_loss.item()):.4f} "
                f"(MA={intra_ma:.4f}) | "
                f"Full={float(full_loss.item()):.4f} "
                f"(MA={full_ma:.4f}) | "
                f"negShell<={example.shell_max_used:.0f}A"
            )

        # =====================================================================
        # Held-out
        # =====================================================================

        if (
            step % EVAL_EVERY == 0
            or
            step == NUM_STEPS
        ):

            intra_val = (
                t6.evaluate(
                    model=intra_model,
                    mode="intra",
                    val_bundles=val_bundles,
                    validation_examples=(
                        validation_examples
                    ),
                )
            )

            full_val = (
                t6.evaluate(
                    model=full_model,
                    mode="full",
                    val_bundles=val_bundles,
                    validation_examples=(
                        validation_examples
                    ),
                )
            )

            if (
                intra_val[
                    "auprc"
                ]
                >
                best_intra_auprc
            ):

                best_intra_auprc = (
                    intra_val[
                        "auprc"
                    ]
                )

                best_intra_step = (
                    step
                )

                best_intra_state = (
                    copy.deepcopy(
                        intra_model
                        .state_dict()
                    )
                )

            if (
                full_val[
                    "auprc"
                ]
                >
                best_full_auprc
            ):

                best_full_auprc = (
                    full_val[
                        "auprc"
                    ]
                )

                best_full_step = (
                    step
                )

                best_full_state = (
                    copy.deepcopy(
                        full_model
                        .state_dict()
                    )
                )

            print(
                "          VAL | "
                f"Intra "
                f"AUPRC={intra_val['auprc']:.4f} "
                f"AUROC={intra_val['auroc']:.4f} "
                f"ang={intra_val['angle']:.1f}° | "
                f"Full "
                f"AUPRC={full_val['auprc']:.4f} "
                f"AUROC={full_val['auroc']:.4f} "
                f"ang={full_val['angle']:.1f}°"
            )

    # =========================================================================
    # Restore independently selected best checkpoints
    # =========================================================================

    intra_model.load_state_dict(
        best_intra_state
    )

    full_model.load_state_dict(
        best_full_state
    )

    best_intra = (
        t6.evaluate(
            model=intra_model,
            mode="intra",
            val_bundles=val_bundles,
            validation_examples=(
                validation_examples
            ),
        )
    )

    best_full = (
        t6.evaluate(
            model=full_model,
            mode="full",
            val_bundles=val_bundles,
            validation_examples=(
                validation_examples
            ),
        )
    )

    # =========================================================================
    # Final comparison
    # =========================================================================

    print(
        "\n"
        +
        "=" * 120
    )

    print(
        "V4.1-Test4 Final Comparison"
    )

    print(
        "=" * 120
    )

    print(
        f"Intra best | "
        f"step={best_intra_step:4d} | "
        f"AUPRC={best_intra['auprc']:.4f} | "
        f"AUROC={best_intra['auroc']:.4f} | "
        f"angle={best_intra['angle']:.2f}°"
    )

    print(
        f"Full best  | "
        f"step={best_full_step:4d} | "
        f"AUPRC={best_full['auprc']:.4f} | "
        f"AUROC={best_full['auroc']:.4f} | "
        f"angle={best_full['angle']:.2f}°"
    )

    print(
        f"\nFull - Intra AUPRC : "
        f"{best_full['auprc'] - best_intra['auprc']:+.4f}"
    )

    print(
        f"Full - Intra AUROC : "
        f"{best_full['auroc'] - best_intra['auroc']:+.4f}"
    )

    print(
        f"Intra - Full angle : "
        f"{best_intra['angle'] - best_full['angle']:+.3f}°"
    )

    # =========================================================================
    # Per-PPI
    # =========================================================================

    intra_by_id = {
        item["ppi_id"]:
            item
        for item
        in best_intra["per_ppi"]
    }

    full_by_id = {
        item["ppi_id"]:
            item
        for item
        in best_full["per_ppi"]
    }

    full_pr_wins = 0
    full_roc_wins = 0

    print(
        "\nPer-PPI"
    )

    print(
        "-" * 120
    )

    for bundle in val_bundles:

        ppi_id = (
            bundle.ppi_id
        )

        intra_item = (
            intra_by_id[
                ppi_id
            ]
        )

        full_item = (
            full_by_id[
                ppi_id
            ]
        )

        if (
            full_item["auprc"]
            >
            intra_item["auprc"]
        ):
            full_pr_wins += 1

        if (
            full_item["auroc"]
            >
            intra_item["auroc"]
        ):
            full_roc_wins += 1

        print(
            f"{ppi_id:18s} | "
            f"Intra "
            f"PR={intra_item['auprc']:.4f} "
            f"ROC={intra_item['auroc']:.4f} "
            f"ang={intra_item['angle']:7.2f}° | "
            f"Full "
            f"PR={full_item['auprc']:.4f} "
            f"ROC={full_item['auroc']:.4f} "
            f"ang={full_item['angle']:7.2f}°"
        )

    print(
        "\nWin counts"
    )

    print(
        "-" * 120
    )

    print(
        f"Full AUPRC wins : "
        f"{full_pr_wins}/5"
    )

    print(
        f"Full AUROC wins : "
        f"{full_roc_wins}/5"
    )

    # =========================================================================
    # Diagnostic decision
    # =========================================================================

    primary_pass = (
        best_full[
            "auprc"
        ]
        >
        best_intra[
            "auprc"
        ]
    )

    majority_pass = (
        full_pr_wins
        >=
        3
    )

    above_random_pass = (
        best_full[
            "auprc"
        ]
        >
        0.60
    )

    print(
        "\nChecks"
    )

    print(
        "-" * 120
    )

    checks = [
        (
            "V4.1-4A Full improves near-contact held-out AUPRC",
            primary_pass,
        ),

        (
            "V4.1-4B Full AUPRC wins >=3/5 PPIs",
            majority_pass,
        ),

        (
            "V4.1-4C Full AUPRC > 0.60",
            above_random_pass,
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
        "\nInterpretation:"
    )

    print(
        "If Full remains clearly above Intra on near-contact negatives, "
        "the remaining cross-chain graph contains transferable information "
        "for reconstructing missing local contact topology."
    )

    print(
        "This should be interpreted as geometric/topological interaction "
        "context learning, not yet as biochemical binding semantics."
    )


if __name__ == "__main__":
    main()