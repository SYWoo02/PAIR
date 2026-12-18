import os
import csv
import gzip
import json
import hashlib
from pathlib import Path
from io import StringIO
from collections import Counter, defaultdict
from datetime import datetime, timezone

from Bio.PDB.MMCIF2Dict import MMCIF2Dict


ROOT = Path(os.environ["ROOT"])
V3 = Path(os.environ["V3"])
REG = Path(os.environ["REG"])
CHEM = Path(os.environ["CHEM"])
CORE = Path(os.environ["CORE"])
OBS = Path(os.environ["OBS"])
MAP = Path(os.environ["MAP"])

OUT = CHEM / (
    "01d_02b_03d_03_04_independent_mapping_validation_summary.json"
)

NULL = {"", ".", "?"}

SOURCES = (
    "SCHEME_PDB",
    "SCHEME_AUTHOR",
    "ATOM_AUTHOR",
)

csv.field_size_limit(100 * 1024 * 1024)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check(actual, expected, context):
    require(
        actual == expected,
        f"MISMATCH: {context} | "
        f"ACTUAL={str(actual)[:500]} | "
        f"EXPECTED={str(expected)[:500]}"
    )


def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open

    with opener(
        path, "rt", encoding="utf-8", newline=""
    ) as f:

        reader = csv.DictReader(f)
        fields = reader.fieldnames

        require(
            fields and len(fields) == len(set(fields)),
            f"INVALID_HEADER: {path}"
        )

        rows = list(reader)

    require(
        all(
            None not in r
            and all(v is not None for v in r.values())
            for r in rows
        ),
        f"MALFORMED_CSV: {path}"
    )

    return rows


def jd(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def tf(value):
    return "TRUE" if value else "FALSE"


def pk(row):
    return (
        row["pdb_id"],
        row["label_asym_id"],
        row["label_seq_id"],
    )


def ck(row):
    return pk(row) + (row["raw_component_id"],)


def mk(row):
    return ck(row) + (
        row["mapping_source"],
        row["source_chain_id"],
        row["source_residue_number"],
        row["source_insertion_code"],
        row["source_component_id"],
    )


def unique_index(rows, key_fn):
    result = {}

    for row in rows:
        key = key_fn(row)

        require(
            key not in result,
            f"DUPLICATE_KEY: {key}"
        )

        result[key] = row

    return result


def category(cif, prefix, fields):
    columns = {}

    for field in fields:
        name = prefix + "." + field

        require(
            name in cif,
            f"MISSING_SOURCE_COLUMN: {name}"
        )

        columns[field] = cif[name]

    lengths = {len(v) for v in columns.values()}

    require(
        len(lengths) == 1,
        f"CATEGORY_LENGTH_MISMATCH: {prefix}"
    )

    for i in range(next(iter(lengths))):
        yield i + 1, {
            field: values[i]
            for field, values in columns.items()
        }


def load_cif(path, expected_hash):
    with path.open("rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"

    opener = gzip.open if compressed else open

    with opener(path, "rb") as f:
        raw = f.read()

    check(
        hashlib.sha256(raw).hexdigest(),
        expected_hash,
        path
    )

    return MMCIF2Dict(
        StringIO(raw.decode("utf-8"))
    )


require(not OUT.exists(), f"OUTPUT_EXISTS: {OUT}")


# ==========================================
# 1. Frozen provenance verification
# ==========================================

PINNED_SUMMARIES = {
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
verified = {}

for directory, digest in PINNED_SUMMARIES.items():

    path = directory / "construction_summary.json"

    check(sha256(path), digest, path)

    summaries[directory] = read_json(path)
    verified[str(path.relative_to(ROOT))] = digest

    for section in ("input_files", "output_files"):

        entries = summaries[directory][section]

        for name, expected in entries.items():

            path = Path(name)

            if not path.is_absolute():
                path = (
                    ROOT / path
                    if section == "input_files"
                    else directory / path
                )

            check(sha256(path), expected, path)

            verified[str(path.relative_to(ROOT))] = expected


# Confirm previous independent observation validation.

obs_validator = (
    V3 / "scripts"
    / "01d_02b_03d_02_independent_observation_validation.py"
)

obs_log = (
    V3 / "logs"
    / "01d_02b_03d_02_independent_observation_validation_retry1.log"
)

check(
    sha256(obs_validator),
    "8e178bdebc81c1f91f94536a1ccc99fbc2261ef63d46e26376eee5d630375896",
    "observation_validator_hash"
)

log_text = obs_log.read_text()

require(
    "INDEPENDENT_ATOM_OBSERVATION_VALIDATION_PASS"
    in log_text,
    "PREVIOUS_OBSERVATION_VALIDATION_NOT_PASS"
)

marker = "===== INDEPENDENT VALIDATION SUMMARY ====="

require(
    log_text.count(marker) == 1,
    "OBSERVATION_SUMMARY_NOT_UNIQUE"
)

obs_summary, _ = json.JSONDecoder().raw_decode(
    log_text.split(marker, 1)[1].lstrip()
)

check(
    obs_summary["validation_script_sha256"],
    sha256(obs_validator),
    "observation_validation_script_provenance"
)

check(
    obs_summary["independent_observation_validation_complete"],
    True,
    "previous_observation_validation"
)

for name, digest in obs_summary["verified_input_files"].items():
    check(sha256(ROOT / name), digest, name)
    verified[name] = digest

verified[str(obs_validator.relative_to(ROOT))] = sha256(obs_validator)
verified[str(obs_log.relative_to(ROOT))] = sha256(obs_log)

print("PINNED_PROVENANCE_VALIDATION_PASS")


# ==========================================
# 2. Load registries
# ==========================================

positions = unique_index(
    read_csv(
        CORE / "position_aligned_sequence_registry.csv.gz"
    ), pk
)

components = unique_index(
    read_csv(
        CORE / "raw_chemical_registry.csv.gz"
    ), ck
)

observations = unique_index(
    read_csv(
        OBS / "atom_observation_registry.csv.gz"
    ),
    lambda r: ck(r) + (r["model_id"], r["altloc_id"])
)

mappings = unique_index(
    read_csv(
        MAP / "author_mapping_registry.csv.gz"
    ), mk
)

position_mapping = unique_index(
    read_csv(
        MAP / "position_mapping_summary.csv.gz"
    ), pk
)

structures = unique_index(
    read_csv(REG / "00f_structure_registry.csv"),
    lambda r: r["pdb_id"]
)

pilot = summaries[CORE]["pilot_structures"]

check(len(pilot), 13, "pilot_count")
check(len(set(pilot)), 13, "unique_pilot_count")
check(len(positions), 10216, "position_count")
check(len(components), 10217, "component_count")
check(len(observations), 8415, "observation_count")
check(len(mappings), 28722, "mapping_count")
check(len(position_mapping), 10216, "position_mapping_count")

check(set(position_mapping), set(positions), "position_mapping_keys")

for registry in (
    positions, components, observations,
    mappings, position_mapping
):
    check(
        {key[0] for key in registry},
        set(pilot),
        "registry_scope"
    )

    require(
        all(
            row["training_eligible"] == "FALSE"
            for row in registry.values()
        ),
        "UNEXPECTED_TRAINING_APPROVAL"
    )

print("REGISTRY_LOADING_PASS")


# ==========================================
# 3. Independent source reconstruction
# ==========================================

SCHEME_FIELDS = [
    "asym_id",
    "entity_id",
    "seq_id",
    "mon_id",
    "pdb_strand_id",
    "pdb_seq_num",
    "auth_seq_num",
    "pdb_mon_id",
    "auth_mon_id",
    "pdb_ins_code",
]

ATOM_FIELDS = [
    "id",
    "label_entity_id",
    "label_asym_id",
    "label_seq_id",
    "label_comp_id",
    "auth_asym_id",
    "auth_seq_id",
    "auth_comp_id",
    "pdbx_PDB_ins_code",
    "pdbx_PDB_model_num",
    "label_alt_id",
]

expected_mappings = defaultdict(list)
expected_observation_refs = defaultdict(list)

source_counts = Counter()
source_component_keys = set()

print("\n===== INDEPENDENT MAPPING RECONSTRUCTION =====")

for pdb in pilot:

    structure = structures[pdb]

    path = Path(structure["selected_structure_path"])

    if not path.is_absolute():
        path = ROOT / path

    digest = structure["content_sha256"]

    for summary in summaries.values():
        check(
            summary["structure_content_sha256"][pdb],
            digest,
            (pdb, "structure_provenance")
        )

    cif = load_cif(path, digest)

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

    local = Counter()

    for index, row in category(
        cif, "_pdbx_poly_seq_scheme", SCHEME_FIELDS
    ):

        chain = row["asym_id"]

        if chain not in protein_chains:
            continue

        key = (
            pdb, chain,
            row["seq_id"], row["mon_id"]
        )

        require(key in components, f"UNKNOWN_SCHEME_COMPONENT: {key}")

        check(
            row["entity_id"],
            components[key]["entity_id"],
            (key, "scheme_entity")
        )

        source_component_keys.add(key)

        for source, number, component in (
            ("SCHEME_PDB", "pdb_seq_num", "pdb_mon_id"),
            ("SCHEME_AUTHOR", "auth_seq_num", "auth_mon_id"),
        ):

            mapping_key = key + (
                source,
                row["pdb_strand_id"],
                row[number],
                row["pdb_ins_code"],
                row[component],
            )

            expected_mappings[mapping_key].append(
                (index, None)
            )

            local[source] += 1

    for index, row in category(
        cif, "_atom_site", ATOM_FIELDS
    ):

        chain = row["label_asym_id"]

        if chain not in protein_chains:
            continue

        pos = row["label_seq_id"]

        if not (
            pos.isascii()
            and pos.isdigit()
            and int(pos) > 0
        ):
            local["UNNUMBERED"] += 1
            continue

        key = (
            pdb, chain, pos,
            row["label_comp_id"]
        )

        require(key in components, f"UNKNOWN_ATOM_COMPONENT: {key}")

        check(
            row["label_entity_id"],
            components[key]["entity_id"],
            (key, "atom_entity")
        )

        mapping_key = key + (
            "ATOM_AUTHOR",
            row["auth_asym_id"],
            row["auth_seq_id"],
            row["pdbx_PDB_ins_code"],
            row["auth_comp_id"],
        )

        expected_mappings[mapping_key].append(
            (index, row["id"])
        )

        observation_key = key + (
            row["pdbx_PDB_model_num"],
            row["label_alt_id"],
        )

        expected_observation_refs[observation_key].append(
            (index, row["id"])
        )

        local["ATOM_AUTHOR"] += 1

    source_counts.update(local)

    print(pdb, "|", dict(local), "| PASS")

    del cif


check(
    source_component_keys,
    set(components),
    "complete_scheme_component_coverage"
)

check(
    set(expected_mappings),
    set(mappings),
    "complete_mapping_key_coverage"
)

check(
    source_counts["SCHEME_PDB"],
    10217,
    "scheme_pdb_evidence"
)

check(
    source_counts["SCHEME_AUTHOR"],
    10217,
    "scheme_author_evidence"
)

check(
    source_counts["ATOM_AUTHOR"],
    68124,
    "atom_author_evidence"
)

check(
    source_counts["UNNUMBERED"],
    0,
    "unnumbered_protein_atoms"
)

print("INDEPENDENT_MAPPING_RECONSTRUCTION_PASS")


# ==========================================
# 4. Exact mapping row validation
# ==========================================

mapping_counts = Counter()
literal_counts = defaultdict(Counter)

position_keys_by_source = {
    source: defaultdict(set)
    for source in SOURCES
}

reverse_keys = {
    source: defaultdict(set)
    for source in SOURCES
}

mapping_rows_by_position = defaultdict(list)

mapping_atom_refs = defaultdict(set)

differences = []

for key, refs in expected_mappings.items():

    row = mappings[key]

    pdb, chain, pos, raw_comp = key[:4]
    source, auth_chain, number, ins, comp = key[4:]

    refs = sorted(refs)

    indices = [i for i, _ in refs]

    ids = (
        [atom_id for _, atom_id in refs]
        if source == "ATOM_AUTHOR"
        else []
    )

    available = (
        auth_chain not in NULL
        and number not in NULL
    )

    if comp in NULL:
        status = "SOURCE_COMPONENT_UNAVAILABLE"
    elif comp == raw_comp:
        status = "EXACT_COMPONENT_LITERAL"
    else:
        status = "COMPONENT_LITERAL_DIFFERENCE"

    expected_fields = {
        "mapping_record_id":
            hashlib.sha256(jd(key).encode()).hexdigest(),

        "entity_id":
            components[key[:4]]["entity_id"],

        "mapping_available": tf(available),

        "component_literal_status": status,

        "source_category":
            "_atom_site"
            if source == "ATOM_AUTHOR"
            else "_pdbx_poly_seq_scheme",

        "source_row_count": str(len(refs)),
        "source_row_index_base": "1",

        "structure_content_sha256":
            structures[pdb]["content_sha256"],

        "mapping_adjudicated": "FALSE",
        "training_eligible": "FALSE",
    }

    for field, expected in expected_fields.items():
        check(row[field], expected, (key, field))

    check(
        json.loads(row["source_row_indices_json"]),
        indices,
        (key, "source_indices")
    )

    check(
        json.loads(row["original_atom_site_ids_json"]),
        ids,
        (key, "source_atom_ids")
    )

    mapping_counts[source] += 1
    literal_counts[source][status] += 1

    position_key = key[:3]

    mapping_rows_by_position[position_key].append(row)

    if available:

        author_position = (
            auth_chain, number, ins
        )

        position_keys_by_source[source][position_key].add(
            author_position
        )

        reverse_keys[source][
            (pdb,) + author_position
        ].add(position_key)

    if source == "ATOM_AUTHOR":

        ref_set = set(refs)

        require(
            not mapping_atom_refs[pdb].intersection(ref_set),
            f"DUPLICATE_MAPPING_ATOM_REFERENCE: {key}"
        )

        mapping_atom_refs[pdb].update(ref_set)

    if status == "COMPONENT_LITERAL_DIFFERENCE":
        differences.append(row)


check(
    dict(mapping_counts),
    {
        "SCHEME_PDB": 10217,
        "SCHEME_AUTHOR": 10217,
        "ATOM_AUTHOR": 8288,
    },
    "mapping_source_counts"
)

check(
    len({
        row["mapping_record_id"]
        for row in mappings.values()
    }),
    28722,
    "mapping_record_id_uniqueness"
)

check(len(differences), 8, "component_literal_differences")

require(
    all(
        row["mapping_source"] == "SCHEME_AUTHOR"
        for row in differences
    ),
    "UNEXPECTED_COMPONENT_DIFFERENCE_SOURCE"
)

print("EXACT_MAPPING_ROW_VALIDATION_PASS")


# ==========================================
# 5. Position mapping and collision audit
# ==========================================

collisions = {}

for source in SOURCES:

    collisions[source] = {
        key: values
        for key, values in reverse_keys[source].items()
        if len(values) > 1
    }

collision_positions = {
    source: {
        pos
        for values in collisions[source].values()
        for pos in values
    }
    for source in SOURCES
}

check(
    len(collisions["SCHEME_AUTHOR"]),
    1,
    "scheme_author_collision_count"
)

check(
    collision_positions["SCHEME_AUTHOR"],
    {
        ("8xiq", "F", str(i))
        for i in range(1, 5)
    },
    "scheme_author_collision_positions"
)

check(
    len(collisions["ATOM_AUTHOR"]),
    0,
    "atom_author_collision_count"
)


def normalized_null_keys(keys):
    return {
        (
            chain, number,
            "" if ins in NULL else ins
        )
        for chain, number, ins in keys
    }


def semantic_class(scheme, atom):

    if not scheme and not atom:
        return "BOTH_UNAVAILABLE"

    if not scheme:
        return "SCHEME_UNAVAILABLE"

    if not atom:
        return "ATOM_UNAVAILABLE"

    if scheme == atom:
        return "EXACT"

    if normalized_null_keys(scheme) == normalized_null_keys(atom):
        return "NULL_TOKEN_ONLY"

    return "SUBSTANTIVE_DIFFERENCE"


semantic_counts = Counter()
stored_class_counts = Counter()

semantic_to_stored = defaultdict(set)
stored_to_semantic = defaultdict(set)

availability_counts = defaultdict(Counter)

for key, row in position_mapping.items():

    check(
        row["entity_id"],
        positions[key]["entity_id"],
        (key, "entity_id")
    )

    source_sets = {
        source: position_keys_by_source[source].get(key, set())
        for source in SOURCES
    }

    local_counts = Counter(
        r["mapping_source"]
        for r in mapping_rows_by_position[key]
    )

    for source in SOURCES:

        prefix = source.lower()

        values = source_sets[source]

        check(
            row[prefix + "_available"],
            tf(bool(values)),
            (key, source, "availability")
        )

        check(
            {
                tuple(v)
                for v in json.loads(row[prefix + "_keys_json"])
            },
            values,
            (key, source, "author_keys")
        )

        check(
            int(row[prefix + "_mapping_rows"]),
            local_counts[source],
            (key, source, "mapping_rows")
        )

        availability_counts[source][
            "AVAILABLE" if values else "UNAVAILABLE"
        ] += 1

    semantic = semantic_class(
        source_sets["SCHEME_AUTHOR"],
        source_sets["ATOM_AUTHOR"]
    )

    stored = row["scheme_atom_mapping_classification"]

    semantic_counts[semantic] += 1
    stored_class_counts[stored] += 1

    semantic_to_stored[semantic].add(stored)
    stored_to_semantic[stored].add(semantic)

    for source in ("SCHEME_AUTHOR", "ATOM_AUTHOR"):

        check(
            row[source.lower() + "_reverse_collision"],
            tf(key in collision_positions[source]),
            (key, source, "collision_flag")
        )

    expected_differences = [
        {
            "raw_component_id": r["raw_component_id"],
            "mapping_source": r["mapping_source"],
            "source_component_id": r["source_component_id"],
        }
        for r in mapping_rows_by_position[key]
        if r["component_literal_status"]
        == "COMPONENT_LITERAL_DIFFERENCE"
    ]

    check(
        int(row["component_literal_difference_count"]),
        len(expected_differences),
        (key, "component_difference_count")
    )

    check(
        Counter(
            jd(v) for v in json.loads(
                row["component_literal_differences_json"]
            )
        ),
        Counter(jd(v) for v in expected_differences),
        (key, "component_difference_records")
    )

    for field in (
        "author_identifier_imputed",
        "author_mapping_adjudicated",
        "training_eligible",
    ):
        check(row[field], "FALSE", (key, field))


check(
    dict(semantic_counts),
    {
        "BOTH_UNAVAILABLE": 1929,
        "EXACT": 71,
        "NULL_TOKEN_ONLY": 8212,
        "SUBSTANTIVE_DIFFERENCE": 4,
    },
    "independent_mapping_semantic_counts"
)

require(
    all(len(v) == 1 for v in semantic_to_stored.values())
    and all(len(v) == 1 for v in stored_to_semantic.values()),
    "CLASSIFICATION_SEMANTIC_PARTITION_MISMATCH"
)

check(
    dict(stored_class_counts),
    summaries[MAP]["position_mapping_classification_counts"],
    "stored_classification_conservation"
)

print("\n===== CLASSIFICATION CORRESPONDENCE =====")

for semantic, labels in sorted(semantic_to_stored.items()):
    print(
        semantic,
        "| STORED:", sorted(labels),
        "| COUNT:", semantic_counts[semantic]
    )

print("POSITION_MAPPING_SEMANTIC_VALIDATION_PASS")


# ==========================================
# 6. Integrated cross-registry validation
# ==========================================

check(
    set(expected_observation_refs),
    set(observations),
    "observation_group_coverage"
)

observation_atom_refs = defaultdict(set)
component_atom_counts = Counter()
position_atom_counts = Counter()

for key, refs in expected_observation_refs.items():

    row = observations[key]

    refs = sorted(refs)

    indices = [i for i, _ in refs]
    ids = [atom_id for _, atom_id in refs]

    check(
        json.loads(row["atom_site_row_indices"]),
        indices,
        (key, "observation_indices")
    )

    check(
        json.loads(row["atom_site_ids"]),
        ids,
        (key, "observation_ids")
    )

    check(
        int(row["atom_site_row_count"]),
        len(refs),
        (key, "observation_count")
    )

    require(
        not observation_atom_refs[key[0]].intersection(refs),
        f"DUPLICATE_OBSERVATION_REFERENCE: {key}"
    )

    observation_atom_refs[key[0]].update(refs)

    component_atom_counts[key[:4]] += len(refs)
    position_atom_counts[key[:3]] += len(refs)


check(
    dict(observation_atom_refs),
    dict(mapping_atom_refs),
    "observation_mapping_exact_reference_coverage"
)

for key, row in components.items():

    count = component_atom_counts[key]

    check(
        int(row["component_atom_row_count"]),
        count,
        (key, "component_atom_count")
    )

    check(
        row["component_atom_site_present"],
        tf(count > 0),
        (key, "component_presence")
    )

for key, row in positions.items():

    count = position_atom_counts[key]

    check(
        int(row["numbered_atom_row_count"]),
        count,
        (key, "position_atom_count")
    )

    check(
        row["numbered_atom_site_present"],
        tf(count > 0),
        (key, "position_presence")
    )

check(len(component_atom_counts), 8288, "observed_components")
check(len(position_atom_counts), 8287, "observed_positions")
check(sum(component_atom_counts.values()), 68124, "atom_count")

check(
    len(set(components) - set(component_atom_counts)),
    1929,
    "absent_components"
)

check(
    len(set(positions) - set(position_atom_counts)),
    1929,
    "absent_positions"
)

print("INTEGRATED_CROSS_REGISTRY_VALIDATION_PASS")


# ==========================================
# 7. Critical identity differences
# ==========================================

expected_differences = {
    ("3rjq", "A", "206", "ARG", "ALA"),
    ("5ivn", "B", "12", "6E4", "LIG"),
    ("8xiq", "F", "1", "NIT", "LIG"),
    ("8xiq", "F", "2", "FC0", "LIG"),
    ("8xiq", "F", "3", "NLE", "LIG"),
    ("8xiq", "F", "4", "A1D5B", "LIG"),
    ("9pzz", "A", "39", "A1CM8", "CRN"),
    ("9pzz", "C", "39", "A1CM8", "CRN"),
}

actual_differences = {
    ck(row) + (row["source_component_id"],)
    for row in differences
}

check(
    actual_differences,
    expected_differences,
    "critical_identity_difference_set"
)

print("\n===== PRESERVED IDENTITY DIFFERENCES =====")

for key in sorted(actual_differences):
    print(key, "| ADJUDICATION: PENDING")

micro = mapping_rows_by_position[("7a5v", "A", "334")]

check(len(micro), 6, "microheterogeneity_mapping_rows")

for source in SOURCES:

    check(
        {
            r["raw_component_id"]
            for r in micro
            if r["mapping_source"] == source
        },
        {"LYS", "THR"},
        ("7a5v", source, "component_preservation")
    )

print("CRITICAL_CASE_VALIDATION_PASS")


# ==========================================
# 8. Final validation summary
# ==========================================

summary = {
    "validation_version": "V3-01D-2B-3D-3/4",

    "generated_utc":
        datetime.now(timezone.utc).isoformat(),

    "validation_script_sha256": sha256(__file__),

    "verified_input_files": verified,

    "structure_content_sha256":
        summaries[CORE]["structure_content_sha256"],

    "pilot_structures": pilot,

    "mapping_rows": len(mappings),
    "position_mapping_rows": len(position_mapping),
    "observation_groups": len(observations),

    "mapping_source_counts": dict(mapping_counts),
    "source_evidence_counts": dict(source_counts),

    "component_literal_status_counts": {
        k: dict(v) for k, v in literal_counts.items()
    },

    "position_mapping_availability_counts": {
        k: dict(v) for k, v in availability_counts.items()
    },

    "independent_semantic_classification_counts":
        dict(semantic_counts),

    "semantic_to_stored_classification": {
        k: sorted(v) for k, v in semantic_to_stored.items()
    },

    "reverse_collision_key_counts": {
        k: len(v) for k, v in collisions.items()
    },

    "component_literal_differences":
        sorted(actual_differences),

    "observed_positions": len(position_atom_counts),
    "observed_components": len(component_atom_counts),

    "atom_rows": sum(component_atom_counts.values()),

    "independent_observation_validation_complete": True,
    "independent_mapping_validation_complete": True,
    "exact_mapping_source_reference_validation_pass": True,
    "position_mapping_semantic_validation_pass": True,
    "integrated_cross_registry_validation_pass": True,

    "author_mapping_adjudication_complete": False,
    "author_identifiers_imputed": False,
    "coordinate_validation_complete": False,
    "conformer_selection_complete": False,
    "chemical_evidence_registry_complete": False,
    "chain_registry_complete": False,
    "full_registry_construction_complete": False,
    "residue_normalization_complete": False,

    "new_training_approvals": 0,
}

with OUT.open("x", encoding="utf-8") as f:
    json.dump(
        summary, f,
        ensure_ascii=False,
        indent=2,
        sort_keys=True
    )
    f.write("\n")

print("\n===== INDEPENDENT INTEGRATED VALIDATION SUMMARY =====")

print(json.dumps(
    summary,
    ensure_ascii=False,
    indent=2,
    sort_keys=True
))

print("\nSUMMARY_PATH:", OUT)
print("SUMMARY_SHA256:", sha256(OUT))

print("INDEPENDENT_AUTHOR_MAPPING_VALIDATION_PASS")
print("INTEGRATED_OBSERVATION_MAPPING_VALIDATION_PASS")
print("V3_01D_02B_03D_03_04_VALIDATION_FINISHED")
