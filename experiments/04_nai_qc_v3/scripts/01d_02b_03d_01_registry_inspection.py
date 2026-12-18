import os
import csv
import gzip
import json
import hashlib

from pathlib import Path
from collections import Counter


ROOT = Path(os.environ["ROOT"])
CORE = Path(os.environ["CORE"])
OBS = Path(os.environ["OBS"])
MAP = Path(os.environ["MAP"])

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


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def jd(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )


def position_key(row):
    return (
        row["pdb_id"],
        row["label_asym_id"],
        row["label_seq_id"],
    )


def component_key(row):
    return position_key(row) + (
        row["raw_component_id"],
    )


# ==========================================
# 1. Pin construction summaries
# ==========================================

PINNED = {
    CORE: (
        "c31af57d5be8f508fbc92dc30e8a15b58"
        "c460a65bffafcc3e2d24f4770365bae"
    ),

    OBS: (
        "79ff2c4e5c7a6cd51f454c3d9f9a5528f"
        "baa32b449496cb5c85c4eefa476995c"
    ),

    MAP: (
        "0efa1d20fab6da701a70303209de7537e6"
        "d3a6c4cd47c95420472754f0e84d19"
    ),
}

summaries = {}

verified_files = set()

print("===== PINNED SUMMARY HASH AUDIT =====")

for directory, expected in PINNED.items():

    path = directory / "construction_summary.json"

    actual = sha256(path)

    require(
        actual == expected,
        f"SUMMARY_HASH_MISMATCH: {path}"
    )

    summaries[directory] = load_json(path)

    verified_files.add(str(path))

    print(directory.name, "| PASS", actual)


print("\n===== UPSTREAM INPUT / OUTPUT HASH AUDIT =====")

for directory, summary in summaries.items():

    for section in ["input_files", "output_files"]:

        entries = summary.get(section, {})

        require(
            isinstance(entries, dict),
            f"INVALID_HASH_MAP: {directory}: {section}"
        )

        for name, expected in entries.items():

            path = Path(name)

            if not path.is_absolute():

                if section == "input_files":
                    path = ROOT / path

                else:
                    path = directory / path

            require(
                path.is_file(),
                f"MISSING_FILE: {path}"
            )

            actual = sha256(path)

            require(
                actual == expected,
                f"UPSTREAM_HASH_MISMATCH: {path}"
            )

            verified_files.add(str(path))

            print(
                section,
                "|", path.name,
                "| PASS"
            )


print(
    "VERIFIED_UNIQUE_FILES:",
    len(verified_files)
)

print("PINNED_PROVENANCE_AUDIT_PASS")


# ==========================================
# 2. Inspect serialized registries
# ==========================================

FILES = {
    "POSITION": (
        CORE / "position_aligned_sequence_registry.csv.gz"
    ),

    "CHEMICAL": (
        CORE / "raw_chemical_registry.csv.gz"
    ),

    "OBSERVATION": (
        OBS / "atom_observation_registry.csv.gz"
    ),

    "MAPPING": (
        MAP / "author_mapping_registry.csv.gz"
    ),

    "POSITION_MAPPING": (
        MAP / "position_mapping_summary.csv.gz"
    ),
}

EXPECTED_ROWS = {
    "POSITION": 10216,
    "CHEMICAL": 10217,
    "MAPPING": 28722,
    "POSITION_MAPPING": 10216,
}

KEY_FIELDS = {
    "POSITION": [
        "pdb_id",
        "label_asym_id",
        "label_seq_id",
    ],

    "CHEMICAL": [
        "pdb_id",
        "label_asym_id",
        "label_seq_id",
        "raw_component_id",
    ],

    "OBSERVATION": [
        "pdb_id",
        "label_asym_id",
        "label_seq_id",
        "raw_component_id",
        "model_id",
        "altloc_id",
    ],

    "MAPPING": [
        "mapping_record_id",
    ],

    "POSITION_MAPPING": [
        "pdb_id",
        "label_asym_id",
        "label_seq_id",
    ],
}

registries = {}
schemas = {}

print("\n===== REGISTRY SCHEMA INSPECTION =====")

for name, path in FILES.items():

    with gzip.open(
        path,
        "rt",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        fields = reader.fieldnames

        require(
            fields is not None,
            f"MISSING_HEADER: {name}"
        )

        require(
            len(fields) == len(set(fields)),
            f"DUPLICATE_COLUMNS: {name}"
        )

        rows = list(reader)

    require(
        bool(rows),
        f"EMPTY_REGISTRY: {name}"
    )

    require(
        all(
            None not in row
            and all(v is not None for v in row.values())
            for row in rows
        ),
        f"MALFORMED_CSV_ROW: {name}"
    )

    require(
        set(KEY_FIELDS[name]).issubset(fields),
        f"MISSING_PRIMARY_KEY_FIELDS: {name}"
    )

    keys = [
        tuple(row[field] for field in KEY_FIELDS[name])
        for row in rows
    ]

    require(
        len(keys) == len(set(keys)),
        f"DUPLICATE_PRIMARY_KEYS: {name}"
    )

    if name in EXPECTED_ROWS:

        require(
            len(rows) == EXPECTED_ROWS[name],
            f"ROW_COUNT_MISMATCH: {name}"
        )

    require(
        "training_eligible" in fields,
        f"MISSING_TRAINING_FLAG: {name}"
    )

    require(
        all(
            row["training_eligible"] == "FALSE"
            for row in rows
        ),
        f"UNEXPECTED_TRAINING_APPROVAL: {name}"
    )

    registries[name] = rows
    schemas[name] = fields

    print("\nREGISTRY:", name)
    print("PATH:", path)
    print("ROWS:", len(rows))
    print("COLUMNS:", len(fields))
    print("PRIMARY_KEY:", KEY_FIELDS[name])
    print("DUPLICATE_PRIMARY_KEYS: 0")

    for i, field in enumerate(fields, 1):
        print(f"  {i:02d}. {field}")

    print("FIRST_ROW:")
    print(jd(rows[0]))

    print("SCHEMA_STATUS: PASS")


# ==========================================
# 3. Cross-registry key coverage
# ==========================================

position_keys = {
    position_key(row)
    for row in registries["POSITION"]
}

chemical_keys = {
    component_key(row)
    for row in registries["CHEMICAL"]
}

observation_components = {
    component_key(row)
    for row in registries["OBSERVATION"]
}

observation_positions = {
    position_key(row)
    for row in registries["OBSERVATION"]
}

mapping_components = {
    component_key(row)
    for row in registries["MAPPING"]
}

mapping_positions = {
    position_key(row)
    for row in registries["POSITION_MAPPING"]
}

require(
    {key[:3] for key in chemical_keys}
    == position_keys,
    "CHEMICAL_POSITION_COVERAGE_ERROR"
)

require(
    mapping_positions == position_keys,
    "POSITION_MAPPING_COVERAGE_ERROR"
)

require(
    mapping_components == chemical_keys,
    "MAPPING_COMPONENT_COVERAGE_ERROR"
)

require(
    observation_components.issubset(chemical_keys),
    "ORPHAN_OBSERVATION_COMPONENT"
)

require(
    observation_positions.issubset(position_keys),
    "ORPHAN_OBSERVATION_POSITION"
)

require(
    len(observation_components) == 8288,
    "OBSERVED_COMPONENT_COUNT_MISMATCH"
)

require(
    len(observation_positions) == 8287,
    "OBSERVED_POSITION_COUNT_MISMATCH"
)

atom_mapping_components = {
    component_key(row)
    for row in registries["MAPPING"]
    if row["mapping_source"] == "ATOM_AUTHOR"
}

require(
    atom_mapping_components == observation_components,
    "ATOM_MAPPING_OBSERVATION_COVERAGE_ERROR"
)

print("\n===== CROSS-REGISTRY KEY COVERAGE =====")

print("POSITION_KEYS:", len(position_keys))
print("CHEMICAL_KEYS:", len(chemical_keys))

print(
    "OBSERVATION_COMPONENT_KEYS:",
    len(observation_components)
)

print(
    "OBSERVATION_POSITION_KEYS:",
    len(observation_positions)
)

print(
    "ABSENT_POSITION_KEYS:",
    len(position_keys - observation_positions)
)

print(
    "ABSENT_COMPONENT_KEYS:",
    len(chemical_keys - observation_components)
)

print(
    "MAPPING_COMPONENT_KEYS:",
    len(mapping_components)
)

print(
    "POSITION_MAPPING_KEYS:",
    len(mapping_positions)
)

print("CROSS_REGISTRY_KEY_COVERAGE_PASS")


# ==========================================
# 4. Evidence reference count inspection
# ==========================================

obs_atom_rows = sum(
    int(row["atom_site_row_count"])
    for row in registries["OBSERVATION"]
)

mapping_source_counts = Counter()

mapping_evidence_counts = Counter()

for row in registries["MAPPING"]:

    source = row["mapping_source"]

    mapping_source_counts[source] += 1

    indices = json.loads(
        row["source_row_indices_json"]
    )

    require(
        len(indices) == int(row["source_row_count"]),
        "MAPPING_REFERENCE_LENGTH_MISMATCH"
    )

    require(
        len(indices) == len(set(indices)),
        "DUPLICATE_REFERENCE_WITHIN_MAPPING_ROW"
    )

    require(
        all(
            type(index) is int and index >= 1
            for index in indices
        ),
        "INVALID_SOURCE_ROW_INDEX"
    )

    mapping_evidence_counts[source] += len(indices)


require(
    obs_atom_rows == 68124,
    "OBSERVATION_ATOM_ROW_COUNT_MISMATCH"
)

require(
    dict(mapping_source_counts) == {
        "SCHEME_PDB": 10217,
        "SCHEME_AUTHOR": 10217,
        "ATOM_AUTHOR": 8288,
    },
    "MAPPING_SOURCE_COUNT_MISMATCH"
)

require(
    dict(mapping_evidence_counts) == {
        "SCHEME_PDB": 10217,
        "SCHEME_AUTHOR": 10217,
        "ATOM_AUTHOR": 68124,
    },
    "MAPPING_EVIDENCE_COUNT_MISMATCH"
)

print("\n===== EVIDENCE REFERENCE COUNTS =====")

print("OBSERVATION_ATOM_ROWS:", obs_atom_rows)

print(
    "MAPPING_SOURCE_COUNTS:",
    jd(dict(mapping_source_counts))
)

print(
    "MAPPING_EVIDENCE_COUNTS:",
    jd(dict(mapping_evidence_counts))
)

print("EVIDENCE_REFERENCE_COUNT_PASS")


# ==========================================
# 5. Inspect all component literal differences
# ==========================================

differences = [
    row
    for row in registries["MAPPING"]
    if row["component_literal_status"]
    == "COMPONENT_LITERAL_DIFFERENCE"
]

require(
    len(differences) == 8,
    "COMPONENT_LITERAL_DIFFERENCE_COUNT_MISMATCH"
)

require(
    all(
        row["mapping_source"] == "SCHEME_AUTHOR"
        for row in differences
    ),
    "UNEXPECTED_COMPONENT_DIFFERENCE_SOURCE"
)

print("\n===== ALL COMPONENT LITERAL DIFFERENCES =====")

for row in sorted(
    differences,
    key=component_key,
):

    print(jd({
        "component_key": component_key(row),

        "mapping_source": row["mapping_source"],

        "source_chain_id": row["source_chain_id"],

        "source_residue_number": (
            row["source_residue_number"]
        ),

        "source_component_id": (
            row["source_component_id"]
        ),

        "source_insertion_code": (
            row["source_insertion_code"]
        ),

        "source_row_indices": json.loads(
            row["source_row_indices_json"]
        ),

        "mapping_record_id": (
            row["mapping_record_id"]
        ),
    }))


print(
    "COMPONENT_LITERAL_DIFFERENCE_COUNT:",
    len(differences)
)

print("COMPONENT_LITERAL_DIFFERENCE_INSPECTION_PASS")


# ==========================================
# 6. Final inspection summary
# ==========================================

summary = {
    "inspection_version": "V3-01D-2B-3D-1",

    "verified_unique_files": len(verified_files),

    "registry_row_counts": {
        name: len(rows)
        for name, rows in registries.items()
    },

    "registry_column_counts": {
        name: len(fields)
        for name, fields in schemas.items()
    },

    "position_keys": len(position_keys),

    "chemical_keys": len(chemical_keys),

    "observed_position_keys": (
        len(observation_positions)
    ),

    "observed_component_keys": (
        len(observation_components)
    ),

    "observation_atom_rows": obs_atom_rows,

    "component_literal_difference_count": (
        len(differences)
    ),

    "provenance_hash_audit_pass": True,

    "registry_schema_inspection_pass": True,

    "cross_registry_key_coverage_pass": True,

    "evidence_reference_count_pass": True,

    "independent_source_row_validation_complete": False,

    "independent_observation_validation_complete": False,

    "independent_mapping_validation_complete": False,

    "author_mapping_adjudication_complete": False,

    "coordinate_validation_complete": False,

    "full_registry_construction_complete": False,

    "residue_normalization_complete": False,

    "new_training_approvals": 0,
}

print("\n===== INSPECTION SUMMARY =====")

print(jd(summary))

print("\nREGISTRY_SCHEMA_PROVENANCE_INSPECTION_PASS")

print(
    "V3_01D_02B_03D_01_"
    "REGISTRY_INSPECTION_FINISHED"
)
