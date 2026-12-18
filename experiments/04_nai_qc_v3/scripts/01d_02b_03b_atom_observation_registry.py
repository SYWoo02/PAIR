import os
import csv
import json
import gzip
import math
import hashlib

from pathlib import Path
from io import StringIO
from datetime import datetime, timezone
from collections import Counter, defaultdict
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


ROOT = Path(os.environ["ROOT"])
V3 = Path(os.environ["V3"])
REG = Path(os.environ["REG"])
CHEM = Path(os.environ["CHEM"])
CORE = Path(os.environ["CORE"])

OUT = CHEM / "01d_02b_03b_atom_observation_pilot"

NULL = {"", ".", "?"}
BACKBONE = ("N", "CA", "C", "O")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def read_csv(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open

    with opener(
        path, "rt", encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def json_value(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":")
    )


def finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def positive_integer(value):
    return (
        isinstance(value, str)
        and value.isascii()
        and value.isdigit()
        and int(value) > 0
    )


def component_key(row):
    return (
        row["pdb_id"],
        row["label_asym_id"],
        row["label_seq_id"],
        row["raw_component_id"],
    )


def position_key(row):
    return (
        row["pdb_id"],
        row["label_asym_id"],
        row["label_seq_id"],
    )


def category_rows(cif, category):
    prefix = category + "."

    columns = {
        key[len(prefix):]: values
        for key, values in cif.items()
        if key.startswith(prefix)
    }

    require(
        bool(columns),
        f"MISSING_CATEGORY: {category}"
    )

    require(
        len({len(v) for v in columns.values()}) == 1,
        f"CATEGORY_LENGTH_MISMATCH: {category}"
    )

    fields = list(columns)

    for values in zip(*(columns[f] for f in fields)):
        yield dict(zip(fields, values))


def write_csv(path, rows):
    require(bool(rows), f"EMPTY_OUTPUT: {path}")

    opener = gzip.open if path.suffix == ".gz" else open

    with opener(
        path, "wt", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


# ==========================================
# 1. Verify upstream provenance
# ==========================================

audit_path = (
    CHEM /
    "01d_02b_02c_independent_core_validation_summary.json"
)

require(
    sha256(audit_path)
    == "ed7134bb1cbd0af845616ef7c694a4cb07eef092517992c9024235d44031b300",
    "INDEPENDENT_CORE_AUDIT_HASH_MISMATCH"
)

audit = read_json(audit_path)

require(
    audit["independent_core_registry_validation_pass"],
    "CORE_VALIDATION_NOT_PASSED"
)

construction_path = CORE / "construction_summary.json"

require(
    sha256(construction_path)
    == audit["construction_summary_sha256"],
    "CORE_CONSTRUCTION_SUMMARY_HASH_MISMATCH"
)

construction = read_json(construction_path)

for name, expected in audit["validated_output_files"].items():

    require(
        sha256(CORE / name) == expected,
        f"CORE_OUTPUT_HASH_MISMATCH: {name}"
    )

for relpath, expected in construction["input_files"].items():

    require(
        sha256(ROOT / relpath) == expected,
        f"UPSTREAM_INPUT_HASH_MISMATCH: {relpath}"
    )


# Pin the source audit script and execution log.

source_audit_script = (
    V3 / "scripts" /
    "01d_02b_03a_observation_mapping_source_audit.py"
)

source_audit_log = (
    V3 / "logs" /
    "01d_02b_03a_observation_mapping_source_audit.log"
)

source_log_text = source_audit_log.read_text(
    encoding="utf-8"
)

require(
    "GLOBAL_OBSERVATION_CONSERVATION_PASS"
    in source_log_text,
    "SOURCE_AUDIT_CONSERVATION_NOT_PASSED"
)

require(
    "SOURCE_AUDIT_PASS: TRUE" in source_log_text,
    "SOURCE_AUDIT_NOT_PASSED"
)

require(
    source_log_text.rstrip().endswith(
        "V3_01D_02B_03A_OBSERVATION_MAPPING_SOURCE_AUDIT_FINISHED"
    ),
    "SOURCE_AUDIT_LOG_INCOMPLETE"
)

print("PINNED_UPSTREAM_HASH_AUDIT_PASS")


# ==========================================
# 2. Load validated Core Registry
# ==========================================

position_rows = read_csv(
    CORE / "position_aligned_sequence_registry.csv.gz"
)

chemical_rows = read_csv(
    CORE / "raw_chemical_registry.csv.gz"
)

positions = {
    position_key(r): r
    for r in position_rows
}

chemicals = {
    component_key(r): r
    for r in chemical_rows
}

require(
    len(positions) == len(position_rows) == 10216,
    "POSITION_KEY_COUNT_MISMATCH"
)

require(
    len(chemicals) == len(chemical_rows) == 10217,
    "COMPONENT_KEY_COUNT_MISMATCH"
)

structures = {
    r["pdb_id"]: r
    for r in read_csv(REG / "00f_structure_registry.csv")
}

pilot = construction["pilot_structures"]

require(
    len(pilot) == len(set(pilot)) == 13,
    "PILOT_STRUCTURE_COUNT_MISMATCH"
)

require(
    not OUT.exists(),
    f"OUTPUT_DIRECTORY_ALREADY_EXISTS: {OUT}"
)

print("VALIDATED_CORE_REGISTRY_LOADED")


# ==========================================
# 3. Construct observation groups
# ==========================================

observation_rows = []
structure_summaries = []

global_totals = Counter()

used_group_keys = set()
used_source_rows = set()

component_atom_counts = Counter()
position_atom_counts = Counter()

observed_component_keys = set()
observed_position_keys = set()

print("\n===== ATOM OBSERVATION CONSTRUCTION =====")

for pdb in pilot:

    entry = structures[pdb]

    path = Path(entry["selected_structure_path"])

    if not path.is_absolute():
        path = ROOT / path

    with path.open("rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"

    opener = gzip.open if compressed else open

    with opener(path, "rb") as f:
        raw = f.read()

    digest = hashlib.sha256(raw).hexdigest()

    require(
        digest == entry["content_sha256"]
        == construction["structure_content_sha256"][pdb],
        f"STRUCTURE_CONTENT_HASH_MISMATCH: {pdb}"
    )

    cif = MMCIF2Dict(
        StringIO(raw.decode("utf-8"))
    )

    expected_positions = {
        pk for pk in positions
        if pk[0] == pdb
    }

    expected_components = {
        rk for rk in chemicals
        if rk[0] == pdb
    }

    protein_chains = {
        pk[1] for pk in expected_positions
    }

    groups = defaultdict(list)

    local = Counter()

    atom_site_ids = set()

    for row_index, atom in enumerate(
        category_rows(cif, "_atom_site"), 1
    ):

        if atom["label_asym_id"] not in protein_chains:
            continue

        local["protein_atom_rows"] += 1

        if not positive_integer(atom["label_seq_id"]):

            local["unnumbered_protein_atom_rows"] += 1
            continue

        rk = (
            pdb,
            atom["label_asym_id"],
            atom["label_seq_id"],
            atom["label_comp_id"],
        )

        require(
            rk in expected_components,
            f"UNMATCHED_ATOM_COMPONENT: {rk}"
        )

        require(
            atom["label_entity_id"]
            == chemicals[rk]["entity_id"],
            f"ATOM_ENTITY_MISMATCH: {rk}"
        )

        model = atom["pdbx_PDB_model_num"]
        altloc = atom["label_alt_id"]

        require(
            model not in NULL,
            f"MISSING_MODEL_ID: {rk}"
        )

        require(
            atom["id"] not in atom_site_ids,
            f"DUPLICATE_ATOM_SITE_ID: {pdb}: {atom['id']}"
        )

        atom_site_ids.add(atom["id"])

        group_key = rk + (model, altloc)

        groups[group_key].append(
            (row_index, atom)
        )

        local["numbered_atom_rows"] += 1

    require(
        local["unnumbered_protein_atom_rows"] == 0,
        f"UNNUMBERED_PILOT_ATOMS: {pdb}"
    )

    # --------------------------------------
    # 3A. Materialize each observation group
    # --------------------------------------

    for gk, members in sorted(
        groups.items(),
        key=lambda item: (
            item[0][1],
            int(item[0][2]),
            item[0][3],
            item[0][4],
            item[0][5],
        )
    ):

        require(
            gk not in used_group_keys,
            f"DUPLICATE_OBSERVATION_KEY: {gk}"
        )

        used_group_keys.add(gk)

        rk = gk[:4]
        pk = gk[:3]

        indices = []
        ids = []
        names = []
        occupancies = []

        counts = Counter()

        for row_index, atom in members:

            source_key = (pdb, row_index)

            require(
                source_key not in used_source_rows,
                f"DUPLICATE_SOURCE_ROW: {source_key}"
            )

            used_source_rows.add(source_key)

            indices.append(row_index)
            ids.append(atom["id"])
            names.append(atom["label_atom_id"])

            occupancy = atom["occupancy"]
            occupancies.append(occupancy)

            coordinate_finite = all(
                finite(atom[f])
                for f in ("Cartn_x", "Cartn_y", "Cartn_z")
            )

            counts[
                "finite_coordinate_rows"
                if coordinate_finite
                else "nonfinite_coordinate_rows"
            ] += 1

            if not finite(occupancy):

                counts["invalid_occupancy_rows"] += 1

            else:

                occ = float(occupancy)

                if occ == 0:

                    counts["zero_occupancy_rows"] += 1

                elif 0 < occ < 1:

                    counts["partial_occupancy_rows"] += 1

                elif occ == 1:

                    counts["unit_occupancy_rows"] += 1

                else:

                    counts["out_of_range_occupancy_rows"] += 1

        n = len(members)

        require(
            len(indices)
            == len(ids)
            == len(names)
            == len(occupancies)
            == n,
            f"ATOM_LIST_LENGTH_MISMATCH: {gk}"
        )

        require(
            counts["finite_coordinate_rows"]
            + counts["nonfinite_coordinate_rows"] == n,
            f"COORDINATE_COUNT_MISMATCH: {gk}"
        )

        require(
            sum(
                counts[k]
                for k in (
                    "invalid_occupancy_rows",
                    "zero_occupancy_rows",
                    "partial_occupancy_rows",
                    "unit_occupancy_rows",
                    "out_of_range_occupancy_rows",
                )
            ) == n,
            f"OCCUPANCY_COUNT_MISMATCH: {gk}"
        )

        name_set = set(names)

        present = [
            name for name in BACKBONE
            if name in name_set
        ]

        missing = [
            name for name in BACKBONE
            if name not in name_set
        ]

        counts["observation_groups"] = 1

        counts["explicit_altloc_groups"] = int(
            gk[5] not in NULL
        )

        counts["groups_with_N_CA_C_O_names"] = int(
            not missing
        )

        counts["groups_with_duplicate_atom_names"] = int(
            len(names) != len(name_set)
        )

        local.update(counts)

        observation_rows.append({

            "pdb_id": pdb,
            "entity_id": chemicals[rk]["entity_id"],

            "label_asym_id": gk[1],
            "label_seq_id": gk[2],
            "raw_component_id": gk[3],

            "model_id": gk[4],
            "altloc_id": gk[5],

            "atom_site_row_count": n,

            "atom_site_row_indices": json_value(indices),
            "atom_site_ids": json_value(ids),
            "atom_names": json_value(names),
            "occupancy_values": json_value(occupancies),

            "finite_coordinate_row_count":
                counts["finite_coordinate_rows"],

            "nonfinite_coordinate_row_count":
                counts["nonfinite_coordinate_rows"],

            "zero_occupancy_row_count":
                counts["zero_occupancy_rows"],

            "partial_occupancy_row_count":
                counts["partial_occupancy_rows"],

            "unit_occupancy_row_count":
                counts["unit_occupancy_rows"],

            "invalid_occupancy_row_count":
                counts["invalid_occupancy_rows"],

            "out_of_range_occupancy_row_count":
                counts["out_of_range_occupancy_rows"],

            "backbone_atom_names_present":
                json_value(present),

            "backbone_atom_names_missing":
                json_value(missing),

            "duplicate_atom_names_present":
                str(len(names) != len(name_set)).upper(),

            "structure_content_sha256": digest,

            "source_category": "_atom_site",
            "source_row_index_base": 1,

            "coordinate_validation_status":
                "PENDING_STRUCTURAL_QC",

            "backbone_geometry_verified": "FALSE",

            "conformer_selection_status":
                "NOT_SELECTED",

            "graph_node_eligibility_status":
                "PENDING_STRUCTURAL_QC",

            "training_eligible": "FALSE",
        })

        component_atom_counts[rk] += n
        position_atom_counts[pk] += n

        observed_component_keys.add(rk)
        observed_position_keys.add(pk)

    # --------------------------------------
    # 3B. Per-structure conservation
    # --------------------------------------

    for rk in expected_components:

        require(
            component_atom_counts[rk]
            == int(chemicals[rk]["component_atom_row_count"]),
            f"COMPONENT_ATOM_CONSERVATION_ERROR: {rk}"
        )

    for pk in expected_positions:

        require(
            position_atom_counts[pk]
            == int(positions[pk]["numbered_atom_row_count"]),
            f"POSITION_ATOM_CONSERVATION_ERROR: {pk}"
        )

    require(
        local["numbered_atom_rows"]
        == sum(len(v) for v in groups.values()),
        f"STRUCTURE_ATOM_CONSERVATION_ERROR: {pdb}"
    )

    local["observed_components"] = sum(
        component_atom_counts[rk] > 0
        for rk in expected_components
    )

    local["observed_positions"] = sum(
        position_atom_counts[pk] > 0
        for pk in expected_positions
    )

    local["structures"] = 1

    global_totals.update(local)

    structure_summaries.append({
        "pdb_id": pdb,
        "structure_content_sha256": digest,
        "numbered_atom_rows": local["numbered_atom_rows"],
        "observation_groups": local["observation_groups"],
        "observed_components": local["observed_components"],
        "observed_positions": local["observed_positions"],
        "explicit_altloc_groups": local["explicit_altloc_groups"],
        "finite_coordinate_rows": local["finite_coordinate_rows"],
        "nonfinite_coordinate_rows": local["nonfinite_coordinate_rows"],
        "zero_occupancy_rows": local["zero_occupancy_rows"],
        "partial_occupancy_rows": local["partial_occupancy_rows"],
        "unit_occupancy_rows": local["unit_occupancy_rows"],
        "invalid_occupancy_rows": local["invalid_occupancy_rows"],
        "out_of_range_occupancy_rows": local["out_of_range_occupancy_rows"],
        "groups_with_N_CA_C_O_names": local["groups_with_N_CA_C_O_names"],
        "groups_with_duplicate_atom_names":
            local["groups_with_duplicate_atom_names"],
        "construction_status": "PASS",
        "training_eligible": "FALSE",
    })

    print(
        pdb,
        "| ATOMS:", local["numbered_atom_rows"],
        "| GROUPS:", local["observation_groups"],
        "| COMPONENTS:", local["observed_components"],
        "| ZERO_OCC:", local["zero_occupancy_rows"],
        "| STATUS: PASS"
    )

    del cif, raw, groups


# ==========================================
# 4. Global conservation checks
# ==========================================

expected_totals = {
    "structures": 13,
    "numbered_atom_rows": 68124,
    "observation_groups": 8415,
    "observed_components": 8288,
    "observed_positions": 8287,
    "explicit_altloc_groups": 162,
    "finite_coordinate_rows": 68124,
    "nonfinite_coordinate_rows": 0,
    "zero_occupancy_rows": 178,
    "partial_occupancy_rows": 1314,
    "unit_occupancy_rows": 66632,
    "invalid_occupancy_rows": 0,
    "out_of_range_occupancy_rows": 0,
    "groups_with_N_CA_C_O_names": 8264,
    "groups_with_duplicate_atom_names": 0,
    "unnumbered_protein_atom_rows": 0,
}

for key, expected in expected_totals.items():

    require(
        global_totals[key] == expected,
        f"GLOBAL_TOTAL_MISMATCH: {key}: "
        f"expected={expected} actual={global_totals[key]}"
    )

require(
    len(observation_rows)
    == len(used_group_keys)
    == 8415,
    "GLOBAL_OBSERVATION_KEY_MISMATCH"
)

require(
    len(used_source_rows) == 68124,
    "GLOBAL_SOURCE_ROW_COUNT_MISMATCH"
)

require(
    sum(r["atom_site_row_count"] for r in observation_rows)
    == 68124,
    "GLOBAL_ATOM_ROW_CONSERVATION_ERROR"
)

expected_observed_components = {
    rk for rk, r in chemicals.items()
    if int(r["component_atom_row_count"]) > 0
}

expected_observed_positions = {
    pk for pk, r in positions.items()
    if int(r["numbered_atom_row_count"]) > 0
}

require(
    observed_component_keys
    == expected_observed_components,
    "GLOBAL_OBSERVED_COMPONENT_KEY_MISMATCH"
)

require(
    observed_position_keys
    == expected_observed_positions,
    "GLOBAL_OBSERVED_POSITION_KEY_MISMATCH"
)

require(
    len(set(chemicals) - observed_component_keys) == 1929,
    "ABSENT_COMPONENT_COUNT_MISMATCH"
)

require(
    len(set(positions) - observed_position_keys) == 1929,
    "ABSENT_POSITION_COUNT_MISMATCH"
)

print("\nGLOBAL_OBSERVATION_CONSERVATION_PASS")
print("EXACT_OBSERVED_COMPONENT_COVERAGE_PASS")
print("EXACT_OBSERVED_POSITION_COVERAGE_PASS")
print("SOURCE_ROW_UNIQUENESS_PASS")


# ==========================================
# 5. Critical case validation
# ==========================================

observation_index = {
    (
        r["pdb_id"],
        r["label_asym_id"],
        r["label_seq_id"],
        r["raw_component_id"],
        r["model_id"],
        r["altloc_id"],
    ): r
    for r in observation_rows
}

print("\n===== CRITICAL OBSERVATION CASES =====")

critical_groups = {

    ("7a5v", "A", "334", "LYS", "1", "B"): 9,

    ("7a5v", "A", "334", "THR", "1", "A"): 7,

    ("5ivn", "B", "12", "6E4", "1", "."): 10,

    ("8xiq", "F", "1", "NIT", "1", "."): 15,

    ("8xiq", "F", "2", "FC0", "1", "."): 22,

    ("8xiq", "F", "3", "NLE", "1", "."): 19,

    ("8xiq", "F", "4", "A1D5B", "1", "."): 26,
}

for gk, expected in critical_groups.items():

    require(
        gk in observation_index,
        f"MISSING_CRITICAL_GROUP: {gk}"
    )

    r = observation_index[gk]

    require(
        r["atom_site_row_count"] == expected,
        f"CRITICAL_GROUP_ATOM_COUNT_MISMATCH: {gk}"
    )

    if gk[0] == "7a5v":

        require(
            all(
                float(v) == 0.5
                for v in json.loads(r["occupancy_values"])
            ),
            f"MICROHETEROGENEITY_OCCUPANCY_MISMATCH: {gk}"
        )

    print(
        gk,
        "| ATOMS:", expected,
        "| OCCUPANCY:", r["occupancy_values"],
        "| STATUS: PASS"
    )

micro_groups = {
    gk for gk in observation_index
    if gk[:3] == ("7a5v", "A", "334")
}

require(
    micro_groups == {
        gk for gk in critical_groups
        if gk[0] == "7a5v"
    },
    "MICROHETEROGENEITY_GROUP_SET_MISMATCH"
)

absent_targets = [

    ("7n9u", "D", "102", "UNK"),

    ("3k1k", "A", "1", "MSE"),

    ("9bt8", "C", "5", "TPO"),

    ("9bt8", "C", "8", "SEP"),
]

for rk in absent_targets:

    require(
        rk in chemicals
        and rk not in observed_component_keys,
        f"ABSENT_COMPONENT_OBSERVATION_ERROR: {rk}"
    )

    print(
        rk,
        "| OBSERVATION_GROUPS: 0",
        "| STATUS: PASS"
    )

print("CRITICAL_OBSERVATION_CASES_PASS")


# ==========================================
# 6. Write validated pilot outputs
# ==========================================

OUT.mkdir(parents=True, exist_ok=False)

observation_path = (
    OUT / "atom_observation_registry.csv.gz"
)

structure_summary_path = (
    OUT / "structure_observation_summary.csv"
)

write_csv(observation_path, observation_rows)

write_csv(
    structure_summary_path,
    structure_summaries
)

# Verify serialized output counts and key uniqueness.

written_rows = read_csv(observation_path)

written_keys = {

    (
        r["pdb_id"],
        r["label_asym_id"],
        r["label_seq_id"],
        r["raw_component_id"],
        r["model_id"],
        r["altloc_id"],
    )

    for r in written_rows
}

require(
    len(written_rows) == len(written_keys) == 8415,
    "SERIALIZED_OBSERVATION_COUNT_MISMATCH"
)

require(
    written_keys == used_group_keys,
    "SERIALIZED_OBSERVATION_KEY_MISMATCH"
)

require(
    sum(
        int(r["atom_site_row_count"])
        for r in written_rows
    ) == 68124,
    "SERIALIZED_ATOM_COUNT_MISMATCH"
)

require(
    all(
        r["training_eligible"] == "FALSE"
        for r in written_rows
    ),
    "UNEXPECTED_TRAINING_APPROVAL"
)

print("SERIALIZED_OUTPUT_VALIDATION_PASS")


# ==========================================
# 7. Construction summary
# ==========================================

summary = {

    "construction_version": "V3-01D-2B-3B",

    "generated_utc":
        datetime.now(timezone.utc).isoformat(),

    "scope": "PILOT_ATOM_OBSERVATION_REGISTRY_ONLY",

    "pilot_structures": pilot,

    "totals": dict(sorted(global_totals.items())),

    "absent_components": 1929,
    "absent_positions": 1929,

    "observation_primary_key": [
        "pdb_id",
        "label_asym_id",
        "label_seq_id",
        "raw_component_id",
        "model_id",
        "altloc_id",
    ],

    "source_row_reference": {
        "category": "_atom_site",
        "index_base": 1,
        "structure_content_hash_required": True,
        "original_atom_site_id_preserved": True,
    },

    "input_files": {

        str(p.relative_to(ROOT)): sha256(p)

        for p in [
            audit_path,
            construction_path,
            source_audit_script,
            source_audit_log,
            CORE / "position_aligned_sequence_registry.csv.gz",
            CORE / "raw_chemical_registry.csv.gz",
            REG / "00f_structure_registry.csv",
            CHEM / "01c_03_policy_freeze.json",
        ]
    },

    "structure_content_sha256":
        construction["structure_content_sha256"],

    "construction_script_sha256":
        sha256(Path(__file__)),

    "output_files": {

        observation_path.name:
            sha256(observation_path),

        structure_summary_path.name:
            sha256(structure_summary_path),
    },

    "source_row_conservation_pass": True,
    "component_coverage_pass": True,
    "position_coverage_pass": True,

    "pilot_atom_observation_registry_complete": True,

    "independent_observation_validation_complete": False,

    "author_mapping_registry_complete": False,
    "chemical_evidence_registry_complete": False,
    "chain_registry_complete": False,

    "full_registry_construction_complete": False,
    "residue_normalization_complete": False,

    "coordinate_validation_complete": False,
    "backbone_geometry_verified": False,
    "conformer_selection_complete": False,

    "zero_occupancy_atoms_removed": False,
    "altloc_atoms_removed": False,
    "missing_positions_imputed": False,

    "new_training_approvals": 0,
}

summary_path = OUT / "construction_summary.json"

with summary_path.open("w", encoding="utf-8") as f:

    json.dump(
        summary,
        f,
        ensure_ascii=False,
        indent=2
    )

    f.write("\n")

print("\n===== CONSTRUCTION SUMMARY =====")

print(json.dumps(
    summary,
    ensure_ascii=False,
    indent=2
))

print("\nOUTPUT_DIRECTORY:", OUT)
print("SUMMARY_SHA256:", sha256(summary_path))

print("ATOM_OBSERVATION_REGISTRY_CONSTRUCTION_PASS")

print(
    "V3_01D_02B_03B_ATOM_OBSERVATION_CONSTRUCTION_FINISHED"
)
