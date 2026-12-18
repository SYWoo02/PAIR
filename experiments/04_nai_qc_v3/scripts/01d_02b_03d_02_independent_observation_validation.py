import os
import csv
import gzip
import json
import math
import hashlib

from pathlib import Path
from collections import Counter, defaultdict
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


ROOT = Path(os.environ["ROOT"])
V3 = Path(os.environ["V3"])
REG = Path(os.environ["REG"])
CHEM = Path(os.environ["CHEM"])
CORE = Path(os.environ["CORE"])
OBS = Path(os.environ["OBS"])

csv.field_size_limit(100 * 1024 * 1024)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    require(
        sha256(path) == expected,
        f"HASH_MISMATCH: {path}"
    )


def read_csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open

    with opener(
        path, "rt", encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pos_key(row):
    return tuple(row[k] for k in (
        "pdb_id", "label_asym_id", "label_seq_id"
    ))


def comp_key(row):
    return pos_key(row) + (row["raw_component_id"],)


def obs_key(row):
    return comp_key(row) + (
        row["model_id"], row["altloc_id"]
    )


def index_unique(rows, key_fn):
    result = {}

    for row in rows:
        key = key_fn(row)

        require(
            key not in result,
            f"DUPLICATE_KEY: {key}"
        )

        result[key] = row

    return result


def check(actual, expected, key, field):
    require(
        actual == expected,
        f"VALUE_MISMATCH: {key} | {field} | "
        f"ACTUAL={actual!r} | EXPECTED={expected!r}"
    )


def finite_number(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None

    return number if math.isfinite(number) else None


def tf(value):
    return "TRUE" if value else "FALSE"


# ==========================================
# 1. Pinned provenance verification
# ==========================================

PINNED = {
    CORE / "construction_summary.json":
        "c31af57d5be8f508fbc92dc30e8a15b58c460a65bffafcc3e2d24f4770365bae",

    OBS / "construction_summary.json":
        "79ff2c4e5c7a6cd51f454c3d9f9a5528fbaa32b449496cb5c85c4eefa476995c",

    CORE / "position_aligned_sequence_registry.csv.gz":
        "8d00d48a8f055538a7a209b1ab08d667baca366584f7cf0aca4714e6fe64969e",

    CORE / "raw_chemical_registry.csv.gz":
        "ef43f588aec15b33ed0641f02965bed8728df689be8e80148d38b2a2787493b7",

    OBS / "atom_observation_registry.csv.gz":
        "a5d90f2b631b80a53a99edae5eab875d16e6400f8e5647b21dab9876673a598b",

    REG / "00f_structure_registry.csv":
        "413c2932e8bb05fc51ef797acf78aafdaf942cc62aac76ae59067e48324a12c2",
}

for path, expected in PINNED.items():
    verify(path, expected)
    print("HASH_PASS:", path.name)

print("PINNED_INPUT_HASH_AUDIT_PASS")


# ==========================================
# 2. Load serialized registries
# ==========================================

positions = index_unique(
    read_csv(
        CORE / "position_aligned_sequence_registry.csv.gz"
    ),
    pos_key,
)

components = index_unique(
    read_csv(
        CORE / "raw_chemical_registry.csv.gz"
    ),
    comp_key,
)

observations = index_unique(
    read_csv(
        OBS / "atom_observation_registry.csv.gz"
    ),
    obs_key,
)

structures = index_unique(
    read_csv(REG / "00f_structure_registry.csv"),
    lambda r: r["pdb_id"],
)

core_summary = read_json(
    CORE / "construction_summary.json"
)

pilot = core_summary["pilot_structures"]

require(len(positions) == 10216, "POSITION_COUNT")
require(len(components) == 10217, "COMPONENT_COUNT")
require(len(observations) == 8415, "OBSERVATION_COUNT")
require(len(pilot) == 13, "PILOT_COUNT")
require(len(set(pilot)) == 13, "DUPLICATE_PILOT")

for registry in (positions, components, observations):
    require(
        {k[0] for k in registry} == set(pilot),
        "REGISTRY_PILOT_SCOPE_MISMATCH"
    )

print("SERIALIZED_REGISTRIES_LOADED")


# ==========================================
# 3. Independent mmCIF source loading
# ==========================================

def load_source(path, expected):
    with path.open("rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"

    opener = gzip.open if compressed else open

    h = hashlib.sha256()

    with opener(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    require(
        h.hexdigest() == expected,
        f"STRUCTURE_CONTENT_HASH_MISMATCH: {path}"
    )

    with opener(path, "rt", encoding="utf-8") as f:
        return MMCIF2Dict(f)


def category(cif, prefix, fields):
    columns = {}

    for field in fields:
        name = prefix + "." + field

        require(
            name in cif,
            f"MISSING_MMCIF_COLUMN: {name}"
        )

        columns[field] = cif[name]

    lengths = {len(v) for v in columns.values()}

    require(
        len(lengths) == 1,
        f"INCONSISTENT_CATEGORY_LENGTH: {prefix}"
    )

    for i in range(next(iter(lengths))):
        yield i + 1, {
            field: values[i]
            for field, values in columns.items()
        }


ATOM_FIELDS = [
    "id",
    "label_entity_id",
    "label_asym_id",
    "label_seq_id",
    "label_comp_id",
    "label_atom_id",
    "label_alt_id",
    "pdbx_PDB_model_num",
    "occupancy",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
]

BACKBONE = ("N", "CA", "C", "O")

totals = Counter()
seen_groups = set()
seen_components = set()
seen_positions = set()

print("\n===== INDEPENDENT SOURCE VALIDATION =====")


# ==========================================
# 4. Reconstruct source observation groups
# ==========================================

for pdb in pilot:

    structure = structures[pdb]

    path = Path(structure["selected_structure_path"])

    if not path.is_absolute():
        path = ROOT / path

    expected_hash = structure["content_sha256"]

    check(
        expected_hash,
        core_summary["structure_content_sha256"][pdb],
        pdb,
        "structure_content_sha256"
    )

    cif = load_source(path, expected_hash)

    protein_entities = {
        row["entity_id"]
        for _, row in category(
            cif, "_entity_poly", ["entity_id", "type"]
        )
        if row["type"].lower() == "polypeptide(l)"
    }

    protein_chains = {
        row["id"]: row["entity_id"]
        for _, row in category(
            cif, "_struct_asym", ["id", "entity_id"]
        )
        if row["entity_id"] in protein_entities
    }

    groups = defaultdict(list)
    source_indices = set()

    for index, atom in category(
        cif, "_atom_site", ATOM_FIELDS
    ):

        chain = atom["label_asym_id"]

        if chain not in protein_chains:
            continue

        pos = atom["label_seq_id"]

        if not (
            pos.isascii()
            and pos.isdigit()
            and int(pos) > 0
        ):
            totals["unnumbered_protein_atom_rows"] += 1
            continue

        pk = (pdb, chain, pos)
        ck = pk + (atom["label_comp_id"],)

        require(pk in positions, f"UNKNOWN_POSITION: {pk}")
        require(ck in components, f"UNKNOWN_COMPONENT: {ck}")

        check(
            atom["label_entity_id"],
            protein_chains[chain],
            ck,
            "source_entity_id"
        )

        key = ck + (
            atom["pdbx_PDB_model_num"],
            atom["label_alt_id"],
        )

        groups[key].append((index, atom))
        source_indices.add(index)

    saved_groups = {
        key: row
        for key, row in observations.items()
        if key[0] == pdb
    }

    check(
        set(saved_groups),
        set(groups),
        pdb,
        "observation_group_keys"
    )

    referenced_indices = set()

    pdb_component_counts = Counter()
    pdb_position_counts = Counter()


    # ======================================
    # 5. Validate each serialized group
    # ======================================

    for key, entries in groups.items():

        row = saved_groups[key]

        indices = [i for i, _ in entries]
        atoms = [atom for _, atom in entries]

        ids = [atom["id"] for atom in atoms]

        names = [
            atom["label_atom_id"]
            for atom in atoms
        ]

        occupancy = [
            atom["occupancy"]
            for atom in atoms
        ]

        check(
            int(row["atom_site_row_count"]),
            len(atoms),
            key,
            "atom_site_row_count"
        )

        for field, expected in (
            ("atom_site_row_indices", indices),
            ("atom_site_ids", ids),
            ("atom_names", names),
            ("occupancy_values", occupancy),
        ):
            check(
                json.loads(row[field]),
                expected,
                key,
                field
            )

        require(
            not referenced_indices.intersection(indices),
            f"DUPLICATE_ATOM_REFERENCE: {key}"
        )

        referenced_indices.update(indices)

        counts = Counter()

        for atom in atoms:

            xyz = [
                finite_number(atom[field])
                for field in ("Cartn_x", "Cartn_y", "Cartn_z")
            ]

            if all(value is not None for value in xyz):
                counts["finite_coordinate_row_count"] += 1
            else:
                counts["nonfinite_coordinate_row_count"] += 1

            occ = finite_number(atom["occupancy"])

            if occ is None:
                counts["invalid_occupancy_row_count"] += 1

            elif occ < 0 or occ > 1:
                counts["out_of_range_occupancy_row_count"] += 1

            elif occ == 0:
                counts["zero_occupancy_row_count"] += 1

            elif occ == 1:
                counts["unit_occupancy_row_count"] += 1

            else:
                counts["partial_occupancy_row_count"] += 1

        numeric_fields = [
            "finite_coordinate_row_count",
            "nonfinite_coordinate_row_count",
            "zero_occupancy_row_count",
            "partial_occupancy_row_count",
            "unit_occupancy_row_count",
            "invalid_occupancy_row_count",
            "out_of_range_occupancy_row_count",
        ]

        for field in numeric_fields:

            check(
                int(row[field]),
                counts[field],
                key,
                field
            )

            totals[field] += counts[field]

        check(
            json.loads(row["backbone_atom_names_present"]),
            [name for name in BACKBONE if name in names],
            key,
            "backbone_atom_names_present"
        )

        check(
            json.loads(row["backbone_atom_names_missing"]),
            [name for name in BACKBONE if name not in names],
            key,
            "backbone_atom_names_missing"
        )

        check(
            row["duplicate_atom_names_present"],
            tf(len(names) != len(set(names))),
            key,
            "duplicate_atom_names_present"
        )

        expected_metadata = {
            "entity_id": protein_chains[key[1]],
            "structure_content_sha256": expected_hash,
            "source_category": "_atom_site",
            "source_row_index_base": "1",
            "coordinate_validation_status":
                "PENDING_STRUCTURAL_QC",
            "backbone_geometry_verified": "FALSE",
            "conformer_selection_status": "NOT_SELECTED",
            "graph_node_eligibility_status":
                "PENDING_STRUCTURAL_QC",
            "training_eligible": "FALSE",
        }

        for field, expected in expected_metadata.items():
            check(row[field], expected, key, field)

        pdb_component_counts[key[:4]] += len(atoms)
        pdb_position_counts[key[:3]] += len(atoms)

        seen_groups.add(key)
        seen_components.add(key[:4])
        seen_positions.add(key[:3])

    check(
        referenced_indices,
        source_indices,
        pdb,
        "complete_atom_reference_coverage"
    )


    # ======================================
    # 6. Core registry consistency
    # ======================================

    for key, row in positions.items():

        if key[0] != pdb:
            continue

        n = pdb_position_counts[key]

        check(
            int(row["numbered_atom_row_count"]),
            n, key, "numbered_atom_row_count"
        )

        check(
            row["numbered_atom_site_present"],
            tf(n > 0), key, "numbered_atom_site_present"
        )

        check(
            row["training_eligible"],
            "FALSE", key, "training_eligible"
        )

    for key, row in components.items():

        if key[0] != pdb:
            continue

        n = pdb_component_counts[key]

        check(
            int(row["component_atom_row_count"]),
            n, key, "component_atom_row_count"
        )

        check(
            row["component_atom_site_present"],
            tf(n > 0), key, "component_atom_site_present"
        )

        check(
            row["training_eligible"],
            "FALSE", key, "training_eligible"
        )

    totals["structures"] += 1
    totals["observation_groups"] += len(groups)
    totals["atom_rows"] += len(source_indices)

    print(
        pdb,
        "| GROUPS:", len(groups),
        "| COMPONENTS:", len(pdb_component_counts),
        "| POSITIONS:", len(pdb_position_counts),
        "| ATOM_ROWS:", len(source_indices),
        "| STATUS: PASS"
    )


# ==========================================
# 7. Global conservation validation
# ==========================================

check(seen_groups, set(observations), "GLOBAL", "groups")

expected_totals = {
    "structures": 13,
    "observation_groups": 8415,
    "atom_rows": 68124,
    "unnumbered_protein_atom_rows": 0,
}

for field, expected in expected_totals.items():
    check(totals[field], expected, "GLOBAL", field)

check(len(seen_positions), 8287, "GLOBAL", "positions")
check(len(seen_components), 8288, "GLOBAL", "components")

check(
    len(set(positions) - seen_positions),
    1929, "GLOBAL", "absent_positions"
)

check(
    len(set(components) - seen_components),
    1929, "GLOBAL", "absent_components"
)

check(
    totals["finite_coordinate_row_count"]
    + totals["nonfinite_coordinate_row_count"],
    totals["atom_rows"],
    "GLOBAL", "coordinate_count_conservation"
)

occupancy_fields = [
    "zero_occupancy_row_count",
    "partial_occupancy_row_count",
    "unit_occupancy_row_count",
    "invalid_occupancy_row_count",
    "out_of_range_occupancy_row_count",
]

check(
    sum(totals[field] for field in occupancy_fields),
    totals["atom_rows"],
    "GLOBAL", "occupancy_count_conservation"
)

print("\nGLOBAL_OBSERVATION_CONSERVATION_PASS")
print("EXACT_SOURCE_ROW_REFERENCE_VALIDATION_PASS")
print("CORE_OBSERVATION_CONSISTENCY_PASS")


# ==========================================
# 8. Validation summary
# ==========================================

summary = {
    "validation_version": "V3-01D-2B-3D-2",

    "validation_script_sha256": sha256(__file__),

    "verified_input_files": {
        str(path.relative_to(ROOT)): digest
        for path, digest in PINNED.items()
    },

    "totals": dict(sorted(totals.items())),

    "observed_positions": len(seen_positions),
    "observed_components": len(seen_components),

    "absent_positions": len(
        set(positions) - seen_positions
    ),

    "absent_components": len(
        set(components) - seen_components
    ),

    "independent_observation_validation_complete": True,
    "source_row_reference_validation_pass": True,
    "observation_group_validation_pass": True,
    "atom_literal_preservation_pass": True,
    "coordinate_finiteness_count_validation_pass": True,
    "occupancy_count_validation_pass": True,
    "backbone_atom_inventory_validation_pass": True,
    "core_observation_consistency_pass": True,

    "independent_mapping_validation_complete": False,
    "author_mapping_adjudication_complete": False,
    "coordinate_validation_complete": False,
    "backbone_geometry_verified": False,
    "conformer_selection_complete": False,
    "full_registry_construction_complete": False,
    "residue_normalization_complete": False,
    "new_training_approvals": 0,
}

print("\n===== INDEPENDENT VALIDATION SUMMARY =====")

print(json.dumps(
    summary,
    indent=2,
    ensure_ascii=False,
    sort_keys=True
))

print("\nINDEPENDENT_ATOM_OBSERVATION_VALIDATION_PASS")
print("V3_01D_02B_03D_02_OBSERVATION_VALIDATION_FINISHED")
