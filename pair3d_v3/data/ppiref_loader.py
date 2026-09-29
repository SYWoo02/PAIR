"""
ppiref_loader.py

PAIR-3D v3
PPIRef residue-level data loader

Test18-B extension
===============================================================================

Original graph population policy is preserved:

    amino-acid residue
    AND N exists
    AND CA exists
    AND C exists

Test18-B additionally extracts side-chain heavy-atom coordinates.

The side-chain atoms are NOT required for a residue to remain in the graph.

Therefore:

    graph node population
    graph topology
    backbone geometry

remain unchanged.

Side-chain atoms
-------------------------------------------------------------------------------

Backbone atoms excluded:

    N
    CA
    C
    O
    OXT

Hydrogens / deuteriums are also excluded.

Examples of retained atoms:

    CB
    CG
    CG1
    CG2
    CD
    CD1
    CD2
    CE
    CE1
    CE2
    CZ
    NZ
    OD1
    OE1
    OG
    SG
    ...

These atoms are later used to compute a residue-level
side-chain heavy-atom centroid.

AltLoc policy
-------------------------------------------------------------------------------

PPIRef PDB files can contain alternate conformations.

For each residue:

    1. choose a preferred non-blank altLoc using summed occupancy
    2. prefer A on ties
    3. for each atom, use that conformer if present
    4. otherwise use blank conformer
    5. otherwise use highest-occupancy conformer

This avoids mixing A/B conformers unnecessarily.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa


# =============================================================================
# Project paths
# =============================================================================

SCRIPT_DIR = Path(
    __file__
).resolve().parent

PROJECT_ROOT = (
    SCRIPT_DIR.parent.parent
)

PPIREF_ROOT = (
    PROJECT_ROOT
    / "PPIRef"
)

PPIREF_PDB_DIR = (
    PPIREF_ROOT
    / "ppiref"
    / "data"
    / "ppiref"
    / "ppi_6A"
)

PPIREF_SPLIT_PATH = (
    PPIREF_ROOT
    / "ppiref"
    / "data"
    / "splits"
    / "ppiref_6A_filtered_clustered_04.json"
)


# =============================================================================
# Constants
# =============================================================================

BACKBONE_ATOM_NAMES = {
    "N",
    "CA",
    "C",
    "O",
    "OXT",
}


# =============================================================================
# Exceptions
# =============================================================================

class PPIRefLoaderError(RuntimeError):
    """Base exception for PAIR-3D PPIRef loading."""


class PDBFileNotFoundError(
    PPIRefLoaderError
):
    pass


class AmbiguousPDBFileError(
    PPIRefLoaderError
):
    pass


class ChainNotFoundError(
    PPIRefLoaderError
):
    pass


class AmbiguousChainError(
    PPIRefLoaderError
):
    pass


# =============================================================================
# Canonical residue record
# =============================================================================

@dataclass(frozen=True)
class ResidueRecord:
    """
    Canonical PAIR-3D residue record.

    Backbone coordinates:

        n
        ca
        c

    Test18-B:

        sidechain_atoms

    sidechain_atoms is a deterministic tuple:

        (
            ("CB", coord),
            ("CG", coord),
            ...
        )

    Coordinates are NumPy arrays of shape [3].
    """

    partner: str

    chain_id: str
    resolved_chain_id: str

    residue_index: int

    res_seq: int
    insertion_code: str

    res_name: str

    n: np.ndarray
    ca: np.ndarray
    c: np.ndarray

    sidechain_atoms: Tuple[
        Tuple[
            str,
            np.ndarray,
        ],
        ...
    ] = ()

    @property
    def key(
        self,
    ) -> Tuple[
        str,
        str,
        int,
        str,
    ]:

        return (
            self.partner,
            self.chain_id,
            self.res_seq,
            self.insertion_code,
        )

    @property
    def pdb_residue_key(
        self,
    ) -> Tuple[
        str,
        int,
        str,
    ]:

        return (
            self.resolved_chain_id,
            self.res_seq,
            self.insertion_code,
        )

    @property
    def num_sidechain_atoms(
        self,
    ) -> int:

        return len(
            self.sidechain_atoms
        )

    @property
    def has_sidechain_atoms(
        self,
    ) -> bool:

        return (
            self.num_sidechain_atoms
            >
            0
        )


# =============================================================================
# Loaded PPI object
# =============================================================================

@dataclass(frozen=True)
class PPIRecord:

    ppi_id: str
    pdb_id: str

    requested_chain_a: str
    requested_chain_b: str

    resolved_chain_a: str
    resolved_chain_b: str

    pdb_path: Path

    residues_a: Tuple[
        ResidueRecord,
        ...
    ]

    residues_b: Tuple[
        ResidueRecord,
        ...
    ]

    skipped_residues_a: int
    skipped_residues_b: int

    @property
    def num_residues_a(
        self,
    ) -> int:

        return len(
            self.residues_a
        )

    @property
    def num_residues_b(
        self,
    ) -> int:

        return len(
            self.residues_b
        )

    @property
    def num_residues(
        self,
    ) -> int:

        return (
            self.num_residues_a
            +
            self.num_residues_b
        )

    @property
    def all_residues(
        self,
    ) -> Tuple[
        ResidueRecord,
        ...
    ]:

        return (
            self.residues_a
            +
            self.residues_b
        )

    @property
    def num_residues_with_sidechain(
        self,
    ) -> int:

        return sum(
            int(
                residue.has_sidechain_atoms
            )
            for residue
            in self.all_residues
        )


# =============================================================================
# PPI ID parsing
# =============================================================================

def parse_ppi_id(
    ppi_id: str,
) -> Tuple[
    str,
    str,
    str,
]:

    parts = ppi_id.split(
        "_"
    )

    if len(parts) < 3:

        raise ValueError(
            "Unexpected PPIRef ID format: "
            f"{ppi_id}"
        )

    pdb_id = parts[0]
    chain_a = parts[-2]
    chain_b = parts[-1]

    if not pdb_id:

        raise ValueError(
            f"Empty PDB ID: {ppi_id}"
        )

    if (
        not chain_a
        or
        not chain_b
    ):

        raise ValueError(
            f"Empty partner chain: {ppi_id}"
        )

    return (
        pdb_id,
        chain_a,
        chain_b,
    )


# =============================================================================
# PDB resolution
# =============================================================================

def resolve_ppiref_pdb_path(
    ppi_id: str,
    pdb_root: Path = PPIREF_PDB_DIR,
) -> Path:

    pdb_id, _, _ = (
        parse_ppi_id(
            ppi_id
        )
    )

    if len(pdb_id) < 3:

        raise ValueError(
            f"Invalid PDB ID: {pdb_id}"
        )

    nested_dir = (
        pdb_root
        /
        pdb_id[1:3]
    )

    exact_path = (
        nested_dir
        /
        f"{ppi_id}.pdb"
    )

    if exact_path.exists():

        return exact_path

    if not nested_dir.exists():

        raise PDBFileNotFoundError(
            "PPIRef directory does not exist:\n"
            f"{nested_dir}\n"
            f"PPI ID: {ppi_id}"
        )

    target_name = (
        f"{ppi_id}.pdb"
        .lower()
    )

    matches = [
        path
        for path
        in nested_dir.glob(
            "*.pdb"
        )
        if (
            path.name.lower()
            ==
            target_name
        )
    ]

    if len(matches) == 1:

        return matches[0]

    if len(matches) > 1:

        raise AmbiguousPDBFileError(
            "Multiple case-insensitive matches.\n"
            f"PPI ID: {ppi_id}\n"
            f"Matches: {matches}"
        )

    raise PDBFileNotFoundError(
        "PPIRef PDB file not found.\n"
        f"PPI ID: {ppi_id}\n"
        f"Expected path: {exact_path}"
    )


# =============================================================================
# Chain resolution
# =============================================================================

def resolve_chain_id(
    model,
    requested_chain_id: str,
) -> str:

    available_chain_ids = [
        chain.id
        for chain in model
    ]

    if (
        requested_chain_id
        in available_chain_ids
    ):

        return requested_chain_id

    matches = [
        chain_id
        for chain_id
        in available_chain_ids
        if (
            chain_id.lower()
            ==
            requested_chain_id.lower()
        )
    ]

    if len(matches) == 1:

        return matches[0]

    if len(matches) > 1:

        raise AmbiguousChainError(
            "Ambiguous case-insensitive chain match.\n"
            f"Requested: {requested_chain_id}\n"
            f"Available: {available_chain_ids}\n"
            f"Matches: {matches}"
        )

    raise ChainNotFoundError(
        "Partner chain not found.\n"
        f"Requested: {requested_chain_id}\n"
        f"Available: {available_chain_ids}"
    )


# =============================================================================
# AltLoc utilities
# =============================================================================

def _clean_altloc(
    altloc,
) -> str:

    if altloc is None:
        return ""

    return str(
        altloc
    ).strip()


def _occupancy(
    atom,
) -> float:

    value = atom.get_occupancy()

    if value is None:
        return 0.0

    try:

        value = float(
            value
        )

    except (
        TypeError,
        ValueError,
    ):

        return 0.0

    if not np.isfinite(
        value
    ):

        return 0.0

    return value


def _atom_children(
    atom,
):
    """
    Atom -> [Atom]

    DisorderedAtom -> concrete alternate Atom children
    """

    if not atom.is_disordered():

        return [
            atom
        ]

    if hasattr(
        atom,
        "child_dict",
    ):

        return list(
            atom.child_dict.values()
        )

    return [
        atom
    ]


def _preferred_residue_altloc(
    residue,
) -> Optional[str]:
    """
    Choose preferred residue-level non-blank altLoc.
    """

    scores = {}

    for atom in residue:

        for child in (
            _atom_children(
                atom
            )
        ):

            altloc = (
                _clean_altloc(
                    child.get_altloc()
                )
            )

            if altloc == "":
                continue

            scores[
                altloc
            ] = (
                scores.get(
                    altloc,
                    0.0,
                )
                +
                _occupancy(
                    child
                )
            )

    if not scores:

        return None

    ranked = sorted(
        scores.items(),
        key=lambda item: (
            -item[1],
            0
            if item[0] == "A"
            else 1,
            item[0],
        ),
    )

    return ranked[0][0]


def _choose_atom(
    residue,
    atom_name: str,
    preferred_altloc: Optional[str],
):

    if atom_name not in residue:

        return None

    atom = residue[
        atom_name
    ]

    children = (
        _atom_children(
            atom
        )
    )

    # -------------------------------------------------------------------------
    # Preferred residue conformer
    # -------------------------------------------------------------------------

    if preferred_altloc is not None:

        matches = [
            child
            for child
            in children
            if (
                _clean_altloc(
                    child.get_altloc()
                )
                ==
                preferred_altloc
            )
        ]

        if matches:

            return max(
                matches,
                key=_occupancy,
            )

    # -------------------------------------------------------------------------
    # Blank conformer
    # -------------------------------------------------------------------------

    blank = [
        child
        for child
        in children
        if (
            _clean_altloc(
                child.get_altloc()
            )
            ==
            ""
        )
    ]

    if blank:

        return max(
            blank,
            key=_occupancy,
        )

    # -------------------------------------------------------------------------
    # Highest occupancy fallback
    # -------------------------------------------------------------------------

    ranked = sorted(
        children,
        key=lambda child: (
            -_occupancy(
                child
            ),
            0
            if (
                _clean_altloc(
                    child.get_altloc()
                )
                ==
                "A"
            )
            else 1,
            _clean_altloc(
                child.get_altloc()
            ),
        ),
    )

    if not ranked:

        return None

    return ranked[0]


# =============================================================================
# Atom helpers
# =============================================================================

def _atom_coordinate(
    atom,
) -> Optional[np.ndarray]:

    if atom is None:
        return None

    coordinate = np.asarray(
        atom.coord,
        dtype=np.float64,
    ).copy()

    if coordinate.shape != (
        3,
    ):
        return None

    if not np.all(
        np.isfinite(
            coordinate
        )
    ):
        return None

    return coordinate


def _required_coordinate(
    residue,
    atom_name: str,
    preferred_altloc: Optional[str],
) -> np.ndarray:

    atom = _choose_atom(
        residue=residue,
        atom_name=atom_name,
        preferred_altloc=(
            preferred_altloc
        ),
    )

    coordinate = (
        _atom_coordinate(
            atom
        )
    )

    if coordinate is None:

        raise KeyError(
            atom_name
        )

    return coordinate


def _is_hydrogen_like(
    atom,
    atom_name: str,
) -> bool:
    """
    Exclude hydrogen/deuterium atoms.

    Prefer element metadata where available,
    then fall back to atom-name convention.
    """

    element = str(
        getattr(
            atom,
            "element",
            "",
        )
        or
        ""
    ).strip().upper()

    if element in {
        "H",
        "D",
    }:

        return True

    cleaned = (
        atom_name
        .strip()
        .upper()
    )

    if not cleaned:

        return False

    # PDB atom names can start with a digit.
    cleaned = (
        cleaned.lstrip(
            "0123456789"
        )
    )

    return (
        cleaned.startswith(
            "H"
        )
        or
        cleaned.startswith(
            "D"
        )
    )


def _extract_sidechain_atoms(
    residue,
    preferred_altloc: Optional[str],
) -> Tuple[
    Tuple[
        str,
        np.ndarray,
    ],
    ...
]:
    """
    Extract one coordinate per side-chain heavy atom.

    Backbone atoms:

        N, CA, C, O, OXT

    are excluded.
    """

    selected = []

    atom_names = sorted(
        {
            str(
                atom.get_name()
            ).strip().upper()
            for atom
            in residue
        }
    )

    for atom_name in atom_names:

        if (
            atom_name
            in BACKBONE_ATOM_NAMES
        ):
            continue

        atom = _choose_atom(
            residue=residue,
            atom_name=atom_name,
            preferred_altloc=(
                preferred_altloc
            ),
        )

        if atom is None:
            continue

        if _is_hydrogen_like(
            atom,
            atom_name,
        ):
            continue

        coordinate = (
            _atom_coordinate(
                atom
            )
        )

        if coordinate is None:
            continue

        selected.append(
            (
                atom_name,
                coordinate,
            )
        )

    return tuple(
        selected
    )


# =============================================================================
# Partner residue extraction
# =============================================================================

def extract_partner_residues(
    chain,
    partner: str,
    requested_chain_id: str,
    resolved_chain_id: str,
) -> Tuple[
    Tuple[
        ResidueRecord,
        ...
    ],
    int,
]:

    if partner not in {
        "A",
        "B",
    }:

        raise ValueError(
            "partner must be A or B, "
            f"got {partner}"
        )

    residues: List[
        ResidueRecord
    ] = []

    skipped_count = 0

    for residue in chain:

        if not is_aa(
            residue,
            standard=False,
        ):
            continue

        preferred_altloc = (
            _preferred_residue_altloc(
                residue
            )
        )

        # ---------------------------------------------------------------------
        # Original backbone requirement
        # ---------------------------------------------------------------------

        try:

            n = _required_coordinate(
                residue,
                "N",
                preferred_altloc,
            )

            ca = _required_coordinate(
                residue,
                "CA",
                preferred_altloc,
            )

            c = _required_coordinate(
                residue,
                "C",
                preferred_altloc,
            )

        except KeyError:

            skipped_count += 1
            continue

        # ---------------------------------------------------------------------
        # Test18-B side-chain heavy atoms
        # ---------------------------------------------------------------------

        sidechain_atoms = (
            _extract_sidechain_atoms(
                residue,
                preferred_altloc,
            )
        )

        residue_index = len(
            residues
        )

        record = ResidueRecord(
            partner=partner,

            chain_id=(
                requested_chain_id
            ),

            resolved_chain_id=(
                resolved_chain_id
            ),

            residue_index=(
                residue_index
            ),

            res_seq=int(
                residue.id[1]
            ),

            insertion_code=(
                residue.id[2]
                .strip()
            ),

            res_name=str(
                residue.resname
            ).upper(),

            n=n,
            ca=ca,
            c=c,

            sidechain_atoms=(
                sidechain_atoms
            ),
        )

        residues.append(
            record
        )

    return (
        tuple(
            residues
        ),
        skipped_count,
    )


# =============================================================================
# Main loader
# =============================================================================

def load_ppi(
    ppi_id: str,
    pdb_root: Path = PPIREF_PDB_DIR,
) -> PPIRecord:

    (
        pdb_id,
        requested_chain_a,
        requested_chain_b,
    ) = parse_ppi_id(
        ppi_id
    )

    pdb_file = (
        resolve_ppiref_pdb_path(
            ppi_id=ppi_id,
            pdb_root=pdb_root,
        )
    )

    parser = PDBParser(
        QUIET=True
    )

    structure = parser.get_structure(
        ppi_id,
        str(
            pdb_file
        ),
    )

    try:

        model = structure[0]

    except KeyError as error:

        raise PPIRefLoaderError(
            "No model 0 found in PDB: "
            f"{pdb_file}"
        ) from error

    resolved_chain_a = (
        resolve_chain_id(
            model,
            requested_chain_a,
        )
    )

    resolved_chain_b = (
        resolve_chain_id(
            model,
            requested_chain_b,
        )
    )

    if (
        resolved_chain_a
        ==
        resolved_chain_b
    ):

        raise PPIRefLoaderError(
            "Both partners resolved to "
            "the same actual chain.\n"
            f"PPI ID: {ppi_id}"
        )

    residues_a, skipped_a = (
        extract_partner_residues(
            chain=model[
                resolved_chain_a
            ],
            partner="A",
            requested_chain_id=(
                requested_chain_a
            ),
            resolved_chain_id=(
                resolved_chain_a
            ),
        )
    )

    residues_b, skipped_b = (
        extract_partner_residues(
            chain=model[
                resolved_chain_b
            ],
            partner="B",
            requested_chain_id=(
                requested_chain_b
            ),
            resolved_chain_id=(
                resolved_chain_b
            ),
        )
    )

    if len(
        residues_a
    ) == 0:

        raise PPIRefLoaderError(
            "No valid N/CA/C residues "
            f"for partner A: {ppi_id}"
        )

    if len(
        residues_b
    ) == 0:

        raise PPIRefLoaderError(
            "No valid N/CA/C residues "
            f"for partner B: {ppi_id}"
        )

    return PPIRecord(
        ppi_id=ppi_id,
        pdb_id=pdb_id,

        requested_chain_a=(
            requested_chain_a
        ),

        requested_chain_b=(
            requested_chain_b
        ),

        resolved_chain_a=(
            resolved_chain_a
        ),

        resolved_chain_b=(
            resolved_chain_b
        ),

        pdb_path=pdb_file,

        residues_a=residues_a,
        residues_b=residues_b,

        skipped_residues_a=(
            skipped_a
        ),

        skipped_residues_b=(
            skipped_b
        ),
    )


# =============================================================================
# Convenience utilities
# =============================================================================

def residue_key_to_index(
    residues: Tuple[
        ResidueRecord,
        ...
    ],
) -> Dict[
    Tuple[
        str,
        str,
        int,
        str,
    ],
    int,
]:

    mapping = {}

    for index, residue in enumerate(
        residues
    ):

        key = residue.key

        if key in mapping:

            raise PPIRefLoaderError(
                "Duplicate residue key:\n"
                f"{key}"
            )

        mapping[
            key
        ] = index

    return mapping


def summarize_ppi(
    ppi: PPIRecord,
) -> str:

    sidechain_atom_count = sum(
        residue.num_sidechain_atoms
        for residue
        in ppi.all_residues
    )

    lines = [
        f"PPI ID                    : {ppi.ppi_id}",
        f"PDB path                  : {ppi.pdb_path}",
        (
            "Partner A                 : "
            f"{ppi.requested_chain_a} "
            f"-> {ppi.resolved_chain_a}"
        ),
        (
            "Partner B                 : "
            f"{ppi.requested_chain_b} "
            f"-> {ppi.resolved_chain_b}"
        ),
        (
            "Residues A                : "
            f"{ppi.num_residues_a}"
        ),
        (
            "Residues B                : "
            f"{ppi.num_residues_b}"
        ),
        (
            "Residues with side-chain  : "
            f"{ppi.num_residues_with_sidechain} / "
            f"{ppi.num_residues}"
        ),
        (
            "Side-chain heavy atoms    : "
            f"{sidechain_atom_count}"
        ),
        (
            "Skipped A                 : "
            f"{ppi.skipped_residues_a}"
        ),
        (
            "Skipped B                 : "
            f"{ppi.skipped_residues_b}"
        ),
    ]

    return "\n".join(
        lines
    )


# =============================================================================
# Standalone smoke test
# =============================================================================

def main():

    print(
        "=" * 80
    )

    print(
        "PAIR-3D PPIRef Loader "
        "Test18-B Centroid Smoke Test"
    )

    print(
        "=" * 80
    )

    ppi = load_ppi(
        "3hch_A_B"
    )

    print(
        "\n"
        +
        summarize_ppi(
            ppi
        )
    )

    print(
        "\nFirst residues"
    )

    print(
        "-" * 80
    )

    for residue in (
        ppi.all_residues[:10]
    ):

        atom_names = [
            name
            for name, _
            in residue.sidechain_atoms
        ]

        print(
            f"index={residue.residue_index:3d} "
            f"partner={residue.partner} "
            f"name={residue.res_name:>3s} "
            f"nSC={residue.num_sidechain_atoms:2d} "
            f"atoms={atom_names}"
        )

    assert (
        ppi.num_residues_a
        ==
        26
    )

    assert (
        ppi.num_residues_b
        ==
        24
    )

    assert (
        ppi.num_residues
        ==
        50
    )

    print(
        "\nSmoke test: PASS"
    )


if __name__ == "__main__":
    main()