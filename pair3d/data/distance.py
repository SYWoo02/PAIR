from __future__ import annotations
from pathlib import Path
import numpy as np
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PPIREF_ROOT = PROJECT_ROOT / "PPIRef/ppiref/data/ppiref/ppi_6A"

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

