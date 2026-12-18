import os
import csv
import gzip
import json
import hashlib

from pathlib import Path
from io import StringIO
from collections import Counter, defaultdict
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


ROOT = Path(os.environ["ROOT"])
REG = Path(os.environ["REG"])
CORE = Path(os.environ["CORE"])
OBS = Path(os.environ["OBS"])

NULL = {"", ".", "?"}

PINNED_OBS_SUMMARY = (
    "79ff2c4e5c7a6cd51f454c3d9f9a5528f"
    "baa32b449496cb5c85c4eefa476995c"
)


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
        k[len(prefix):]: v
        for k, v in cif.items()
        if k.startswith(prefix)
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


def pk(row):
    return (
        row["pdb_id"],
        row["label_asym_id"],
        row["label_seq_id"],
    )


def rk(row):
    return pk(row) + (row["raw_component_id"],)


def valid_author_key(key):
    return key[0] not in NULL and key[1] not in NULL


def classify(scheme_keys, atom_keys):

    if not scheme_keys and not atom_keys:
        return "BOTH_AUTHOR_UNAVAILABLE"

    if not scheme_keys:
        return "SCHEME_AUTHOR_UNAVAILABLE"

    if not atom_keys:
        return "ATOM_AUTHOR_UNAVAILABLE"

    if len(scheme_keys) != 1 or len(atom_keys) != 1:
        return "MULTIPLE_MAPPING_KEYS"

    s = next(iter(scheme_keys))
    a = next(iter(atom_keys))

    if s == a:
        return "EXACT_AGREEMENT"

    chain_diff = s[0] != a[0]
    number_diff = s[1] != a[1]
    ins_diff = s[2] != a[2]

    if (
        not chain_diff
        and not number_diff
        and ins_diff
        and s[2] in NULL
        and a[2] in NULL
    ):
        return "NULL_INSERTION_TOKEN_DIFFERENCE_ONLY"

    if sum((chain_diff, number_diff, ins_diff)) > 1:
        return "MULTIPLE_FIELD_DIFFERENCES"

    if chain_diff:
        return "CHAIN_IDENTIFIER_DIFFERENCE"

    if number_diff:
        return "RESIDUE_NUMBER_DIFFERENCE"

    if ins_diff:
        return "INSERTION_CODE_DIFFERENCE"

    raise RuntimeError("UNCLASSIFIED_MAPPING_DIFFERENCE")


# ==========================================
# 1. Upstream integrity
# ==========================================

obs_summary_path = OBS / "construction_summary.json"

require(
    sha256(obs_summary_path) == PINNED_OBS_SUMMARY,
    "OBSERVATION_SUMMARY_HASH_MISMATCH"
)

summary = read_json(obs_summary_path)

require(
    summary["pilot_atom_observation_registry_complete"],
    "OBSERVATION_CONSTRUCTION_NOT_COMPLETE"
)

for name, expected in summary["output_files"].items():

    require(
        sha256(OBS / name) == expected,
        f"OBSERVATION_OUTPUT_HASH_MISMATCH: {name}"
    )

for relpath, expected in summary["input_files"].items():

    require(
        sha256(ROOT / relpath) == expected,
        f"UPSTREAM_INPUT_HASH_MISMATCH: {relpath}"
    )

print("PINNED_UPSTREAM_HASH_AUDIT_PASS")


# ==========================================
# 2. Load registry keys
# ==========================================

position_rows = read_csv(
    CORE / "position_aligned_sequence_registry.csv.gz"
)

chemical_rows = read_csv(
    CORE / "raw_chemical_registry.csv.gz"
)

observation_rows = read_csv(
    OBS / "atom_observation_registry.csv.gz"
)

positions = {pk(r): r for r in position_rows}
chemicals = {rk(r): r for r in chemical_rows}

require(
    len(positions) == len(position_rows) == 10216,
    "POSITION_COUNT_MISMATCH"
)

require(
    len(chemicals) == len(chemical_rows) == 10217,
    "COMPONENT_COUNT_MISMATCH"
)

require(
    len(observation_rows) == 8415,
    "OBSERVATION_COUNT_MISMATCH"
)

structures = {
    r["pdb_id"]: r
    for r in read_csv(REG / "00f_structure_registry.csv")
}

obs_by_pdb = defaultdict(list)

for row in observation_rows:
    obs_by_pdb[row["pdb_id"]].append(row)

pilot = summary["pilot_structures"]

require(
    len(pilot) == len(set(pilot)) == 13,
    "PILOT_COUNT_MISMATCH"
)

print("VALIDATED_REGISTRY_KEYS_LOADED")


# ==========================================
# 3. Extract source-specific mappings
# ==========================================

scheme_author = defaultdict(set)
scheme_pdb = defaultdict(set)
atom_author = defaultdict(set)

scheme_component_records = defaultdict(list)
atom_component_records = defaultdict(Counter)

scheme_reverse = defaultdict(set)
atom_reverse = defaultdict(set)

used_atom_rows = set()
seen_scheme_components = set()

global_counts = Counter()
comparison_counts = Counter()
difference_records = []

print("\n===== PER-STRUCTURE MAPPING AUDIT =====")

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
        digest
        == entry["content_sha256"]
        == summary["structure_content_sha256"][pdb],
        f"STRUCTURE_HASH_MISMATCH: {pdb}"
    )

    cif = MMCIF2Dict(
        StringIO(raw.decode("utf-8"))
    )

    expected_positions = {
        key for key in positions if key[0] == pdb
    }

    expected_components = {
        key for key in chemicals if key[0] == pdb
    }

    chains = {
        key[1] for key in expected_positions
    }

    local = Counter()

    # --------------------------------------
    # 3A. Polymer scheme mapping
    # --------------------------------------

    scheme_rows = category_rows(
        cif, "_pdbx_poly_seq_scheme"
    )

    for index, row in enumerate(scheme_rows, 1):

        if row["asym_id"] not in chains:
            continue

        key = (
            pdb,
            row["asym_id"],
            row["seq_id"],
            row["mon_id"],
        )

        require(
            key in expected_components,
            f"UNMATCHED_SCHEME_COMPONENT: {key}"
        )

        require(
            key not in seen_scheme_components,
            f"DUPLICATE_SCHEME_COMPONENT: {key}"
        )

        require(
            row["entity_id"] == chemicals[key]["entity_id"],
            f"SCHEME_ENTITY_MISMATCH: {key}"
        )

        seen_scheme_components.add(key)

        position = key[:3]

        author_key = (
            row["pdb_strand_id"],
            row["auth_seq_num"],
            row["pdb_ins_code"],
        )

        pdb_key = (
            row["pdb_strand_id"],
            row["pdb_seq_num"],
            row["pdb_ins_code"],
        )

        scheme_component_records[key].append({
            "source_row_index": index,
            "source_row": row,
        })

        if valid_author_key(author_key):

            scheme_author[position].add(author_key)

            scheme_reverse[
                (pdb,) + author_key
            ].add(position)

        if valid_author_key(pdb_key):
            scheme_pdb[position].add(pdb_key)

        if (
            row["auth_seq_num"] not in NULL
            and row["pdb_seq_num"] not in NULL
            and row["auth_seq_num"] != row["pdb_seq_num"]
        ):
            local["scheme_pdb_auth_number_differences"] += 1

        local["scheme_rows"] += 1

    # --------------------------------------
    # 3B. Atom-site author mapping
    # --------------------------------------

    atom_rows = category_rows(cif, "_atom_site")

    for obs in obs_by_pdb[pdb]:

        key = rk(obs)

        require(
            key in expected_components,
            f"UNMATCHED_OBSERVATION_COMPONENT: {key}"
        )

        indices = json.loads(
            obs["atom_site_row_indices"]
        )

        atom_ids = json.loads(
            obs["atom_site_ids"]
        )

        require(
            len(indices)
            == len(atom_ids)
            == int(obs["atom_site_row_count"]),
            f"OBSERVATION_ARRAY_LENGTH_MISMATCH: {key}"
        )

        for index, atom_id in zip(indices, atom_ids):

            require(
                isinstance(index, int)
                and 1 <= index <= len(atom_rows),
                f"INVALID_ATOM_ROW_REFERENCE: {pdb}: {index}"
            )

            source_key = (pdb, index)

            require(
                source_key not in used_atom_rows,
                f"DUPLICATE_ATOM_REFERENCE: {source_key}"
            )

            used_atom_rows.add(source_key)

            atom = atom_rows[index - 1]

            actual_key = (
                pdb,
                atom["label_asym_id"],
                atom["label_seq_id"],
                atom["label_comp_id"],
            )

            require(
                actual_key == key,
                f"ATOM_COMPONENT_REFERENCE_MISMATCH: {key}"
            )

            require(
                atom["id"] == atom_id,
                f"ATOM_ID_REFERENCE_MISMATCH: {source_key}"
            )

            require(
                atom["label_entity_id"]
                == chemicals[key]["entity_id"],
                f"ATOM_ENTITY_MISMATCH: {key}"
            )

            require(
                atom["pdbx_PDB_model_num"] == obs["model_id"]
                and atom["label_alt_id"] == obs["altloc_id"],
                f"ATOM_GROUP_REFERENCE_MISMATCH: {source_key}"
            )

            author_key = (
                atom["auth_asym_id"],
                atom["auth_seq_id"],
                atom["pdbx_PDB_ins_code"],
            )

            atom_component_records[key][
                author_key + (atom["auth_comp_id"],)
            ] += 1

            if valid_author_key(author_key):

                atom_author[key[:3]].add(author_key)

                atom_reverse[
                    (pdb,) + author_key
                ].add(key[:3])

            local["atom_rows"] += 1

    # --------------------------------------
    # 3C. Position-level comparison
    # --------------------------------------

    local_classes = Counter()

    for position in sorted(expected_positions):

        s = scheme_author.get(position, set())
        a = atom_author.get(position, set())

        status = classify(s, a)

        local_classes[status] += 1
        comparison_counts[status] += 1

        if s and a:

            local["both_author_available"] += 1

            if s == a:
                local["literal_agreement"] += 1
            else:
                local["literal_difference"] += 1

        if status not in {
            "EXACT_AGREEMENT",
            "NULL_INSERTION_TOKEN_DIFFERENCE_ONLY",
            "BOTH_AUTHOR_UNAVAILABLE",
        }:

            difference_records.append({
                "position_key": position,
                "scheme_author_keys": sorted(s),
                "scheme_pdb_keys": sorted(
                    scheme_pdb.get(position, set())
                ),
                "atom_author_keys": sorted(a),
                "classification": status,
            })

    require(
        sum(local_classes.values())
        == len(expected_positions),
        f"POSITION_CLASSIFICATION_COUNT_MISMATCH: {pdb}"
    )

    require(
        local["scheme_rows"] == len(expected_components),
        f"SCHEME_COUNT_MISMATCH: {pdb}"
    )

    require(
        local["atom_rows"] == sum(
            int(r["atom_site_row_count"])
            for r in obs_by_pdb[pdb]
        ),
        f"ATOM_COUNT_MISMATCH: {pdb}"
    )

    local["structures"] = 1
    local["positions"] = len(expected_positions)

    global_counts.update(local)

    print(
        pdb,
        "| POSITIONS:", len(expected_positions),
        "| SCHEME:", local["scheme_rows"],
        "| ATOMS:", local["atom_rows"],
        "| CLASSES:", dict(sorted(local_classes.items())),
        "| STATUS: PASS"
    )

    del raw, cif, atom_rows, scheme_rows


# ==========================================
# 4. Global conservation
# ==========================================

expected = {
    "structures": 13,
    "positions": 10216,
    "scheme_rows": 10217,
    "atom_rows": 68124,
    "both_author_available": 8287,
    "literal_agreement": 71,
    "literal_difference": 8216,
    "scheme_pdb_auth_number_differences": 4,
}

for name, count in expected.items():

    require(
        global_counts[name] == count,
        f"GLOBAL_COUNT_MISMATCH: {name}: "
        f"expected={count} actual={global_counts[name]}"
    )

require(
    seen_scheme_components == set(chemicals),
    "SCHEME_COMPONENT_COVERAGE_MISMATCH"
)

require(
    len(used_atom_rows) == 68124,
    "ATOM_REFERENCE_COUNT_MISMATCH"
)

require(
    sum(comparison_counts.values()) == 10216,
    "CLASSIFICATION_CONSERVATION_ERROR"
)

require(
    len(scheme_author) == len(atom_author) == 8287,
    "AUTHOR_MAPPING_COVERAGE_MISMATCH"
)

require(
    sum(
        sum(v.values())
        for v in atom_component_records.values()
    ) == 68124,
    "COMPONENT_AUTHOR_MAPPING_CONSERVATION_ERROR"
)

print("\nGLOBAL_MAPPING_CONSERVATION_PASS")

print("\n===== MAPPING CLASSIFICATION TOTALS =====")

for name, count in sorted(comparison_counts.items()):
    print(name, count)


# ==========================================
# 5. Reverse mapping ambiguity
# ==========================================

scheme_collisions = {
    key: sorted(values)
    for key, values in scheme_reverse.items()
    if len(values) > 1
}

atom_collisions = {
    key: sorted(values)
    for key, values in atom_reverse.items()
    if len(values) > 1
}

require(
    len(scheme_collisions) == 1,
    "SCHEME_COLLISION_COUNT_MISMATCH"
)

require(
    len(atom_collisions) == 0,
    "ATOM_COLLISION_COUNT_MISMATCH"
)

print("\n===== SCHEME AUTHOR COLLISIONS =====")

for key, values in sorted(scheme_collisions.items()):
    print(key, "->", values)

print("\n===== ATOM AUTHOR COLLISIONS =====")

for key, values in sorted(atom_collisions.items()):
    print(key, "->", values)

print("ATOM_AUTHOR_COLLISION_COUNT:", len(atom_collisions))


# ==========================================
# 6. Critical cases
# ==========================================

critical_positions = [
    ("8xiq", "F", "1"),
    ("8xiq", "F", "2"),
    ("8xiq", "F", "3"),
    ("8xiq", "F", "4"),
    ("7a5v", "A", "334"),
    ("5ivn", "B", "12"),
    ("7n9u", "D", "102"),
    ("3k1k", "A", "1"),
    ("9bt8", "C", "5"),
    ("9bt8", "C", "8"),
]

print("\n===== CRITICAL POSITION MAPPINGS =====")

for position in critical_positions:

    require(
        position in positions,
        f"MISSING_CRITICAL_POSITION: {position}"
    )

    s = scheme_author.get(position, set())
    a = atom_author.get(position, set())

    print(json.dumps({
        "position_key": position,
        "scheme_author_keys": sorted(s),
        "scheme_pdb_keys": sorted(
            scheme_pdb.get(position, set())
        ),
        "atom_author_keys": sorted(a),
        "classification": classify(s, a),
    }, ensure_ascii=False))

    for key in sorted(chemicals):

        if key[:3] != position:
            continue

        print(json.dumps({
            "component_key": key,
            "scheme_records": scheme_component_records[key],
            "atom_author_records": [
                {
                    "author_key": author_key,
                    "atom_row_count": count,
                }
                for author_key, count in sorted(
                    atom_component_records[key].items()
                )
            ],
        }, ensure_ascii=False))


# ==========================================
# 7. Remaining differences
# ==========================================

print("\n===== NONTRIVIAL MAPPING DIFFERENCES =====")

for record in difference_records:
    print(json.dumps(record, ensure_ascii=False))

print(
    "NONTRIVIAL_DIFFERENCE_COUNT:",
    len(difference_records)
)

print("\n===== AUDIT SUMMARY =====")

print(json.dumps({
    "audit_version": "V3-01D-2B-3C-1",
    "observation_summary_sha256": PINNED_OBS_SUMMARY,
    "audit_script_sha256": sha256(Path(__file__)),
    "global_counts": dict(sorted(global_counts.items())),
    "classification_counts": dict(
        sorted(comparison_counts.items())
    ),
    "scheme_author_collision_count": len(scheme_collisions),
    "atom_author_collision_count": len(atom_collisions),
    "nontrivial_difference_count": len(difference_records),
    "author_mapping_difference_audit_pass": True,
    "author_mapping_registry_complete": False,
    "author_mapping_adjudication_complete": False,
    "raw_null_tokens_modified": False,
    "author_identifiers_imputed": False,
    "coordinate_validation_complete": False,
    "new_training_approvals": 0,
}, indent=2, ensure_ascii=False))

print("\nAUTHOR_MAPPING_DIFFERENCE_AUDIT_PASS")
print("V3_01D_02B_03C_01_AUTHOR_MAPPING_AUDIT_FINISHED")
