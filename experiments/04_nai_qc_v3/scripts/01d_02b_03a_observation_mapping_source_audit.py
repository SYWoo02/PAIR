import os
import csv
import json
import gzip
import math
import hashlib

from pathlib import Path
from io import StringIO
from collections import Counter, defaultdict
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


ROOT = Path(os.environ["ROOT"])
REG = Path(os.environ["REG"])
CHEM = Path(os.environ["CHEM"])
CORE = Path(os.environ["CORE"])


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

    return [
        dict(zip(fields, values))
        for values in zip(*(columns[f] for f in fields))
    ]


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


NULL = {"", ".", "?"}


# ==========================================
# 1. Verify validated upstream outputs
# ==========================================

audit_path = (
    CHEM /
    "01d_02b_02c_independent_core_validation_summary.json"
)

require(
    sha256(audit_path)
    == "ed7134bb1cbd0af845616ef7c694a4cb07eef092517992c9024235d44031b300",
    "INDEPENDENT_AUDIT_HASH_MISMATCH"
)

audit = read_json(audit_path)

require(
    audit["independent_core_registry_validation_pass"],
    "UPSTREAM_VALIDATION_NOT_PASSED"
)

require(
    audit["new_training_approvals"] == 0,
    "UNEXPECTED_TRAINING_APPROVAL"
)

construction_path = CORE / "construction_summary.json"

require(
    sha256(construction_path)
    == audit["construction_summary_sha256"],
    "CONSTRUCTION_SUMMARY_HASH_MISMATCH"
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

print("PINNED_UPSTREAM_HASH_AUDIT_PASS")


# ==========================================
# 2. Load validated registry keys
# ==========================================

position_rows = read_csv(
    CORE / "position_aligned_sequence_registry.csv.gz"
)

chemical_rows = read_csv(
    CORE / "raw_chemical_registry.csv.gz"
)

positions = {
    (
        r["pdb_id"],
        r["label_asym_id"],
        r["label_seq_id"],
    ): r
    for r in position_rows
}

chemicals = {
    (
        r["pdb_id"],
        r["label_asym_id"],
        r["label_seq_id"],
        r["raw_component_id"],
    ): r
    for r in chemical_rows
}

require(
    len(positions) == len(position_rows) == 10216,
    "POSITION_KEY_COUNT_MISMATCH"
)

require(
    len(chemicals) == len(chemical_rows) == 10217,
    "CHEMICAL_KEY_COUNT_MISMATCH"
)

structures = {
    r["pdb_id"]: r
    for r in read_csv(REG / "00f_structure_registry.csv")
}

pilot = construction["pilot_structures"]

print("VALIDATED_CORE_KEYS_LOADED")


# ==========================================
# 3. Required source fields
# ==========================================

ATOM_REQUIRED = {
    "id",
    "label_asym_id",
    "label_entity_id",
    "label_seq_id",
    "label_comp_id",
    "label_atom_id",
    "label_alt_id",
    "pdbx_PDB_model_num",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
    "occupancy",
    "auth_asym_id",
    "auth_seq_id",
    "auth_comp_id",
    "pdbx_PDB_ins_code",
}

SCHEME_REQUIRED = {
    "asym_id",
    "entity_id",
    "seq_id",
    "mon_id",
}

SCHEME_MAPPING_FIELDS = {
    "pdb_strand_id",
    "pdb_seq_num",
    "auth_seq_num",
    "pdb_mon_id",
    "auth_mon_id",
    "pdb_ins_code",
}

totals = Counter()
schema_coverage = defaultdict(Counter)

critical_examples = defaultdict(list)

critical_positions = {
    ("7a5v", "A", "334"),
    ("5ivn", "B", "12"),
    ("7n9u", "D", "102"),
    ("3k1k", "A", "1"),
    ("9bt8", "C", "5"),
    ("9bt8", "C", "8"),
}

critical_positions.update(
    ("8xiq", "F", str(i))
    for i in range(1, 5)
)

print("\n===== STRUCTURE SOURCE AUDIT =====")


# ==========================================
# 4. Audit each pilot structure
# ==========================================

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
        f"STRUCTURE_HASH_MISMATCH: {pdb}"
    )

    cif = MMCIF2Dict(
        StringIO(raw.decode("utf-8"))
    )

    atoms = category_rows(cif, "_atom_site")

    scheme = category_rows(
        cif, "_pdbx_poly_seq_scheme"
    )

    asym = category_rows(cif, "_struct_asym")

    atom_fields = set(atoms[0])
    scheme_fields = set(scheme[0])

    require(
        ATOM_REQUIRED.issubset(atom_fields),
        f"MISSING_ATOM_FIELDS: {pdb}: "
        f"{ATOM_REQUIRED - atom_fields}"
    )

    require(
        SCHEME_REQUIRED.issubset(scheme_fields),
        f"MISSING_SCHEME_FIELDS: {pdb}: "
        f"{SCHEME_REQUIRED - scheme_fields}"
    )

    for field in atom_fields:
        schema_coverage["_atom_site"][field] += 1

    for field in scheme_fields:
        schema_coverage["_pdbx_poly_seq_scheme"][field] += 1

    local = Counter()

    expected_keys = {
        rk for rk in chemicals
        if rk[0] == pdb
    }

    expected_positions = {
        pk for pk in positions
        if pk[0] == pdb
    }

    protein_chains = {
        pk[1] for pk in expected_positions
    }

    chain_entity = {
        r["id"]: r["entity_id"]
        for r in asym
    }

    scheme_keys = set()
    atom_counts = Counter()

    observation_groups = defaultdict(list)

    scheme_author_by_position = defaultdict(set)
    atom_author_by_position = defaultdict(set)

    reverse_scheme_author = defaultdict(set)
    reverse_atom_author = defaultdict(set)

    atom_ids = set()
    model_ids = set()
    altloc_ids = set()

    # --------------------------------------
    # 4A. Scheme mapping evidence
    # --------------------------------------

    for row_index, r in enumerate(scheme, 1):

        if r["asym_id"] not in protein_chains:
            continue

        rk = (
            pdb,
            r["asym_id"],
            r["seq_id"],
            r["mon_id"],
        )

        pk = rk[:3]

        require(
            rk in expected_keys,
            f"UNMATCHED_SCHEME_COMPONENT: {rk}"
        )

        require(
            r["entity_id"] == chemicals[rk]["entity_id"],
            f"SCHEME_ENTITY_MISMATCH: {rk}"
        )

        require(
            rk not in scheme_keys,
            f"DUPLICATE_SCHEME_COMPONENT: {rk}"
        )

        scheme_keys.add(rk)

        local["scheme_rows"] += 1

        for field in SCHEME_MAPPING_FIELDS:

            if field not in r:
                local["missing_scheme_field_" + field] += 1

            elif r[field] in NULL:
                local["null_scheme_value_" + field] += 1

        author = (
            r.get("pdb_strand_id", ""),
            r.get("auth_seq_num", ""),
            r.get("pdb_ins_code", ""),
        )

        if author[0] not in NULL and author[1] not in NULL:

            scheme_author_by_position[pk].add(author)

            reverse_scheme_author[author].add(pk)

        pdb_seq = r.get("pdb_seq_num", "")
        auth_seq = r.get("auth_seq_num", "")

        if (
            pdb_seq not in NULL
            and auth_seq not in NULL
            and pdb_seq != auth_seq
        ):
            local["scheme_pdb_auth_number_differences"] += 1

        if pk in critical_positions:

            critical_examples["scheme"].append({
                "component_key": rk,
                "category_row_index": row_index,
                "source_row": r,
            })

    require(
        scheme_keys == expected_keys,
        f"SCHEME_KEY_COVERAGE_MISMATCH: {pdb}"
    )

    # --------------------------------------
    # 4B. Atom observation evidence
    # --------------------------------------

    for row_index, r in enumerate(atoms, 1):

        if r["label_asym_id"] not in protein_chains:
            continue

        local["protein_atom_rows"] += 1

        if not positive_integer(r["label_seq_id"]):

            local["unnumbered_protein_atom_rows"] += 1
            continue

        rk = (
            pdb,
            r["label_asym_id"],
            r["label_seq_id"],
            r["label_comp_id"],
        )

        pk = rk[:3]

        require(
            rk in expected_keys,
            f"UNMATCHED_ATOM_COMPONENT: {rk}"
        )

        require(
            r["label_entity_id"]
            == chemicals[rk]["entity_id"]
            == chain_entity[r["label_asym_id"]],
            f"ATOM_ENTITY_MISMATCH: {rk}"
        )

        local["numbered_atom_rows"] += 1

        atom_counts[rk] += 1

        if r["id"] in atom_ids:
            local["duplicate_atom_site_ids"] += 1

        atom_ids.add(r["id"])

        model = r["pdbx_PDB_model_num"]
        altloc = r["label_alt_id"]

        model_ids.add(model)
        altloc_ids.add(altloc)

        if model in NULL:
            local["null_model_id_rows"] += 1

        group_key = rk + (model, altloc)

        observation_groups[group_key].append(r)

        coord_finite = all(
            finite(r[f])
            for f in ["Cartn_x", "Cartn_y", "Cartn_z"]
        )

        local[
            "finite_coordinate_rows"
            if coord_finite
            else "nonfinite_coordinate_rows"
        ] += 1

        occupancy = r["occupancy"]

        if not finite(occupancy):

            local["invalid_occupancy_rows"] += 1

        else:

            occ = float(occupancy)

            if occ == 0:
                local["zero_occupancy_rows"] += 1

            elif 0 < occ < 1:
                local["partial_occupancy_rows"] += 1

            elif occ == 1:
                local["unit_occupancy_rows"] += 1

            else:
                local["out_of_range_occupancy_rows"] += 1

        author = (
            r["auth_asym_id"],
            r["auth_seq_id"],
            r["pdbx_PDB_ins_code"],
        )

        if author[0] not in NULL and author[1] not in NULL:

            atom_author_by_position[pk].add(author)

            reverse_atom_author[author].add(pk)

        else:

            local["incomplete_atom_author_rows"] += 1

        if pk in critical_positions:

            critical_examples["atom_site"].append({
                "component_key": rk,
                "category_row_index": row_index,
                "source_row": r,
            })

    # --------------------------------------
    # 4C. Observation grouping audit
    # --------------------------------------

    for group_key, group in observation_groups.items():

        names = Counter(
            r["label_atom_id"] for r in group
        )

        if any(n > 1 for n in names.values()):

            local["groups_with_duplicate_atom_names"] += 1

        if group_key[-1] not in NULL:

            local["explicit_altloc_groups"] += 1

        if all(
            name in names
            for name in ["N", "CA", "C", "O"]
        ):

            local["groups_with_N_CA_C_O_names"] += 1

    local["observation_groups"] = len(
        observation_groups
    )

    local["observed_components"] = len(atom_counts)

    local["observed_positions"] = len({
        rk[:3] for rk in atom_counts
    })

    local["multiple_model_structures"] = int(
        len(model_ids) > 1
    )

    # --------------------------------------
    # 4D. Author mapping cardinality
    # --------------------------------------

    local["positions_with_scheme_author_mapping"] = len(
        scheme_author_by_position
    )

    local["positions_with_atom_author_mapping"] = len(
        atom_author_by_position
    )

    local["scheme_positions_with_multiple_author_keys"] = sum(
        len(keys) > 1
        for keys in scheme_author_by_position.values()
    )

    local["atom_positions_with_multiple_author_keys"] = sum(
        len(keys) > 1
        for keys in atom_author_by_position.values()
    )

    local["scheme_author_keys_with_multiple_positions"] = sum(
        len(keys) > 1
        for keys in reverse_scheme_author.values()
    )

    local["atom_author_keys_with_multiple_positions"] = sum(
        len(keys) > 1
        for keys in reverse_atom_author.values()
    )

    for pk in expected_positions:

        s = scheme_author_by_position.get(pk, set())
        a = atom_author_by_position.get(pk, set())

        if not s or not a:
            continue

        # Literal comparison only.
        # Do not merge "." and "?" insertion tokens.
        if s == a:

            local["scheme_atom_author_exact_agreement"] += 1

        else:

            local["scheme_atom_author_literal_difference"] += 1

            if len(critical_examples["mapping_differences"]) < 30:

                critical_examples["mapping_differences"].append({
                    "position_key": pk,
                    "scheme_author_keys": sorted(s),
                    "atom_author_keys": sorted(a),
                })

    # --------------------------------------
    # 4E. Core registry conservation
    # --------------------------------------

    for rk in expected_keys:

        require(
            atom_counts[rk]
            == int(chemicals[rk]["component_atom_row_count"]),
            f"COMPONENT_ATOM_COUNT_MISMATCH: {rk}"
        )

    position_atom_counts = Counter()

    for rk, count in atom_counts.items():
        position_atom_counts[rk[:3]] += count

    for pk in expected_positions:

        require(
            position_atom_counts[pk]
            == int(positions[pk]["numbered_atom_row_count"]),
            f"POSITION_ATOM_COUNT_MISMATCH: {pk}"
        )

    require(
        local["numbered_atom_rows"]
        == sum(len(v) for v in observation_groups.values()),
        f"OBSERVATION_GROUP_CONSERVATION_ERROR: {pdb}"
    )

    local["structures"] = 1

    totals.update(local)

    print(
        pdb,
        "| ATOMS:", local["numbered_atom_rows"],
        "| GROUPS:", local["observation_groups"],
        "| MODELS:", sorted(model_ids),
        "| ALTLOC:", sorted(altloc_ids),
        "| SCHEME:", local["scheme_rows"],
        "| AUTHOR_DIFF:",
        local["scheme_atom_author_literal_difference"],
        "| STATUS: PASS"
    )

    del cif, atoms, scheme, observation_groups


# ==========================================
# 5. Global conservation
# ==========================================

expected = audit["totals"]

require(
    totals["structures"] == expected["structures"],
    "GLOBAL_STRUCTURE_COUNT_MISMATCH"
)

require(
    totals["scheme_rows"] == expected["components"],
    "GLOBAL_SCHEME_COUNT_MISMATCH"
)

require(
    totals["numbered_atom_rows"]
    == expected["numbered_atom_rows"],
    "GLOBAL_ATOM_COUNT_MISMATCH"
)

require(
    totals["observed_components"]
    == expected["observed_components"],
    "GLOBAL_OBSERVED_COMPONENT_MISMATCH"
)

require(
    totals["observed_positions"]
    == expected["observed_positions"],
    "GLOBAL_OBSERVED_POSITION_MISMATCH"
)

require(
    totals["unnumbered_protein_atom_rows"] == 0,
    "UNEXPECTED_UNNUMBERED_PILOT_ATOMS"
)

require(
    totals["finite_coordinate_rows"]
    + totals["nonfinite_coordinate_rows"]
    == totals["numbered_atom_rows"],
    "COORDINATE_ROW_CONSERVATION_ERROR"
)

print("\nGLOBAL_OBSERVATION_CONSERVATION_PASS")


# ==========================================
# 6. Report source schema
# ==========================================

print("\n===== SOURCE SCHEMA COVERAGE =====")

for category, counts in sorted(schema_coverage.items()):

    print("\nCATEGORY:", category)

    for field, count in sorted(counts.items()):
        print(field, f"{count}/{len(pilot)}")


# ==========================================
# 7. Report source audit totals
# ==========================================

print("\n===== OBSERVATION & MAPPING TOTALS =====")

for key, count in sorted(totals.items()):
    print(key.upper() + ":", count)

print("\n===== CRITICAL SCHEME RECORDS =====")

for record in critical_examples["scheme"]:

    print(json.dumps(
        record,
        ensure_ascii=False
    ))

print("\n===== AUTHOR MAPPING DIFFERENCES =====")

for record in critical_examples["mapping_differences"]:

    print(json.dumps(
        record,
        ensure_ascii=False
    ))

print("\n===== CRITICAL ATOM GROUPS =====")

critical_groups = Counter()

for record in critical_examples["atom_site"]:

    r = record["source_row"]

    key = tuple(record["component_key"]) + (
        r["pdbx_PDB_model_num"],
        r["label_alt_id"],
        r["occupancy"],
        r["auth_asym_id"],
        r["auth_seq_id"],
        r["pdbx_PDB_ins_code"],
    )

    critical_groups[key] += 1

for key, count in sorted(critical_groups.items()):
    print(key, "| ATOM_ROWS:", count)

print("\n===== SOURCE AUDIT STATUS =====")

print("SOURCE_AUDIT_PASS: TRUE")
print("ATOM_OBSERVATION_REGISTRY_COMPLETE: FALSE")
print("AUTHOR_MAPPING_REGISTRY_COMPLETE: FALSE")
print("COORDINATE_VALIDATION_COMPLETE: FALSE")
print("BACKBONE_GEOMETRY_VERIFIED: FALSE")
print("NEW_TRAINING_APPROVALS: 0")

print(
    "V3_01D_02B_03A_OBSERVATION_MAPPING_SOURCE_AUDIT_FINISHED"
)
