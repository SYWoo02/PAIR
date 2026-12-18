import os
import csv
import gzip
import json
import hashlib
import runpy
import tempfile

from pathlib import Path
from io import StringIO
from datetime import datetime, timezone
from collections import Counter, defaultdict

from Bio.PDB.MMCIF2Dict import MMCIF2Dict


ROOT = Path(os.environ["ROOT"])
V3 = Path(os.environ["V3"])
CHEM = Path(os.environ["CHEM"])
CORE = Path(os.environ["CORE"])
OBS = Path(os.environ["OBS"])

OUT = CHEM / "01d_02b_03c_02_author_mapping_pilot"

AUDIT = (
    V3 / "scripts"
    / "01d_02b_03c_01_author_mapping_difference_audit.py"
)

PINNED_AUDIT_SHA = (
    "e9b37ac2b3fe71cc0f3d4ade229384fe4"
    "b4f4861e3089ef4be65670175dc40a0"
)

NULL = {"", ".", "?"}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def jd(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def truth(value):
    return "TRUE" if value else "FALSE"


def write_gzip_csv(path, rows):

    require(bool(rows), f"EMPTY_OUTPUT: {path}")

    fields = list(rows[0])

    with gzip.open(
        path, "wt", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="raise",
        )

        writer.writeheader()
        writer.writerows(rows)


# ==========================================
# 1. Verify and rerun validated source audit
# ==========================================

require(
    not OUT.exists(),
    f"OUTPUT_ALREADY_EXISTS: {OUT}"
)

require(
    sha256(AUDIT) == PINNED_AUDIT_SHA,
    "AUTHOR_MAPPING_AUDIT_SCRIPT_HASH_MISMATCH"
)

print("PINNED_MAPPING_AUDIT_HASH_PASS")

ctx = runpy.run_path(str(AUDIT))

require(
    sum(ctx["comparison_counts"].values()) == 10216,
    "UPSTREAM_CLASSIFICATION_COUNT_MISMATCH"
)

positions = ctx["positions"]
chemicals = ctx["chemicals"]
structures = ctx["structures"]
pilot = ctx["pilot"]

scheme_records = ctx["scheme_component_records"]
atom_records = ctx["atom_component_records"]

scheme_author = ctx["scheme_author"]
scheme_pdb = ctx["scheme_pdb"]
atom_author = ctx["atom_author"]

scheme_collisions = ctx["scheme_collisions"]
atom_collisions = ctx["atom_collisions"]

classify = ctx["classify"]
category_rows = ctx["category_rows"]

structure_hashes = ctx["summary"]["structure_content_sha256"]

print("\nVALIDATED_MAPPING_AUDIT_CONTEXT_LOADED")


# ==========================================
# 2. Reconstruct exact atom mapping references
# ==========================================

atom_refs = defaultdict(list)
atom_ids = defaultdict(list)

seen_source_rows = set()

print("\n===== ATOM MAPPING REFERENCE EXTRACTION =====")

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

    require(
        hashlib.sha256(raw).hexdigest()
        == structure_hashes[pdb]
        == entry["content_sha256"],
        f"STRUCTURE_HASH_MISMATCH: {pdb}"
    )

    cif = MMCIF2Dict(
        StringIO(raw.decode("utf-8"))
    )

    atoms = category_rows(cif, "_atom_site")

    local_count = 0

    for obs in ctx["obs_by_pdb"][pdb]:

        indices = json.loads(
            obs["atom_site_row_indices"]
        )

        ids = json.loads(obs["atom_site_ids"])

        require(
            len(indices)
            == len(ids)
            == int(obs["atom_site_row_count"]),
            "OBSERVATION_REFERENCE_LENGTH_MISMATCH"
        )

        for index, expected_id in zip(indices, ids):

            require(
                isinstance(index, int)
                and 1 <= index <= len(atoms),
                f"INVALID_ATOM_INDEX: {pdb}: {index}"
            )

            ref = (pdb, index)

            require(
                ref not in seen_source_rows,
                f"DUPLICATE_SOURCE_ROW: {ref}"
            )

            seen_source_rows.add(ref)

            atom = atoms[index - 1]

            key = (
                pdb,
                atom["label_asym_id"],
                atom["label_seq_id"],
                atom["label_comp_id"],
            )

            expected_key = (
                pdb,
                obs["label_asym_id"],
                obs["label_seq_id"],
                obs["raw_component_id"],
            )

            require(
                key == expected_key
                and key in chemicals,
                f"ATOM_COMPONENT_MISMATCH: {ref}"
            )

            require(
                atom["id"] == expected_id,
                f"ATOM_ID_MISMATCH: {ref}"
            )

            require(
                atom["label_entity_id"]
                == chemicals[key]["entity_id"],
                f"ATOM_ENTITY_MISMATCH: {ref}"
            )

            require(
                atom["pdbx_PDB_model_num"]
                == obs["model_id"]
                and atom["label_alt_id"]
                == obs["altloc_id"],
                f"ATOM_GROUP_MISMATCH: {ref}"
            )

            author_key = (
                atom["auth_asym_id"],
                atom["auth_seq_id"],
                atom["pdbx_PDB_ins_code"],
                atom["auth_comp_id"],
            )

            mapping_key = (key, author_key)

            atom_refs[mapping_key].append(index)
            atom_ids[mapping_key].append(atom["id"])

            local_count += 1

    print(
        pdb,
        "| REFERENCED_ATOMS:", local_count,
        "| STATUS: PASS"
    )

    del raw, cif, atoms


require(
    len(seen_source_rows) == 68124,
    "ATOM_REFERENCE_CONSERVATION_ERROR"
)

expected_atom_mapping_counts = {
    (key, author_key): count
    for key, records in atom_records.items()
    for author_key, count in records.items()
}

actual_atom_mapping_counts = {
    key: len(refs)
    for key, refs in atom_refs.items()
}

require(
    actual_atom_mapping_counts
    == expected_atom_mapping_counts,
    "ATOM_MAPPING_REFERENCE_COUNT_MISMATCH"
)

print("ATOM_MAPPING_REFERENCE_CONSERVATION_PASS")


# ==========================================
# 3. Construct source-specific mapping rows
# ==========================================

mapping_rows = []
mapping_keys = set()

source_counts = Counter()
source_evidence_counts = Counter()
component_status_counts = defaultdict(Counter)

mapping_by_position = defaultdict(list)


def add_mapping(
    key,
    source,
    author_key,
    category,
    indices,
    original_atom_ids=None,
):

    chain, number, insertion, component = author_key

    available = (
        chain not in NULL
        and number not in NULL
    )

    if component in NULL:
        component_status = "SOURCE_COMPONENT_UNAVAILABLE"

    elif component == key[3]:
        component_status = "EXACT_COMPONENT_LITERAL"

    else:
        component_status = "COMPONENT_LITERAL_DIFFERENCE"

    unique_key = key + (source,) + author_key

    require(
        unique_key not in mapping_keys,
        f"DUPLICATE_MAPPING_KEY: {unique_key}"
    )

    mapping_keys.add(unique_key)

    record = {
        "mapping_record_id": hashlib.sha256(
            jd(unique_key).encode("utf-8")
        ).hexdigest(),

        "pdb_id": key[0],
        "entity_id": chemicals[key]["entity_id"],
        "label_asym_id": key[1],
        "label_seq_id": key[2],
        "raw_component_id": key[3],

        "mapping_source": source,
        "source_chain_id": chain,
        "source_residue_number": number,
        "source_component_id": component,
        "source_insertion_code": insertion,

        "mapping_available": truth(available),
        "component_literal_status": component_status,

        "source_category": category,
        "source_row_indices_json": jd(indices),
        "source_row_count": len(indices),
        "source_row_index_base": 1,

        "original_atom_site_ids_json": jd(
            original_atom_ids
            if original_atom_ids is not None
            else []
        ),

        "structure_content_sha256": (
            structure_hashes[key[0]]
        ),

        "mapping_adjudicated": "FALSE",
        "training_eligible": "FALSE",
    }

    mapping_rows.append(record)

    mapping_by_position[key[:3]].append(record)

    source_counts[source] += 1
    source_evidence_counts[source] += len(indices)

    component_status_counts[source][
        component_status
    ] += 1


for key in sorted(chemicals):

    records = scheme_records[key]

    require(
        len(records) == 1,
        f"UNEXPECTED_SCHEME_RECORD_COUNT: {key}"
    )

    record = records[0]
    row = record["source_row"]
    index = record["source_row_index"]

    add_mapping(
        key,
        "SCHEME_PDB",
        (
            row["pdb_strand_id"],
            row["pdb_seq_num"],
            row["pdb_ins_code"],
            row["pdb_mon_id"],
        ),
        "_pdbx_poly_seq_scheme",
        [index],
    )

    add_mapping(
        key,
        "SCHEME_AUTHOR",
        (
            row["pdb_strand_id"],
            row["auth_seq_num"],
            row["pdb_ins_code"],
            row["auth_mon_id"],
        ),
        "_pdbx_poly_seq_scheme",
        [index],
    )

    for author_key in sorted(
        atom_records.get(key, {})
    ):

        ref_key = (key, author_key)

        paired = sorted(zip(
            atom_refs[ref_key],
            atom_ids[ref_key],
        ))

        add_mapping(
            key,
            "ATOM_AUTHOR",
            author_key,
            "_atom_site",
            [p[0] for p in paired],
            [p[1] for p in paired],
        )


require(
    source_counts["SCHEME_PDB"] == 10217,
    "SCHEME_PDB_ROW_COUNT_MISMATCH"
)

require(
    source_counts["SCHEME_AUTHOR"] == 10217,
    "SCHEME_AUTHOR_ROW_COUNT_MISMATCH"
)

require(
    source_counts["ATOM_AUTHOR"]
    == len(expected_atom_mapping_counts),
    "ATOM_AUTHOR_MAPPING_ROW_COUNT_MISMATCH"
)

require(
    source_evidence_counts["ATOM_AUTHOR"] == 68124,
    "ATOM_AUTHOR_EVIDENCE_COUNT_MISMATCH"
)

require(
    len(mapping_keys) == len(mapping_rows),
    "MAPPING_KEY_UNIQUENESS_ERROR"
)

require(
    len({
        r["mapping_record_id"]
        for r in mapping_rows
    }) == len(mapping_rows),
    "MAPPING_RECORD_ID_COLLISION"
)

print("\nMAPPING_REGISTRY_CONSERVATION_PASS")

print("\n===== MAPPING SOURCE COUNTS =====")

for source in sorted(source_counts):

    print(
        source,
        "| ROWS:", source_counts[source],
        "| EVIDENCE:", source_evidence_counts[source],
    )


# ==========================================
# 4. Position-level mapping summary
# ==========================================

scheme_collision_positions = {
    tuple(position)
    for values in scheme_collisions.values()
    for position in values
}

atom_collision_positions = {
    tuple(position)
    for values in atom_collisions.values()
    for position in values
}

position_summary = []
classification_counts = Counter()

availability_counts = defaultdict(Counter)

for key in sorted(positions):

    s = scheme_author.get(key, set())
    p = scheme_pdb.get(key, set())
    a = atom_author.get(key, set())

    classification = classify(s, a)

    classification_counts[classification] += 1

    records = mapping_by_position[key]

    source_row_counts = Counter(
        r["mapping_source"]
        for r in records
    )

    availability = {
        "SCHEME_PDB": bool(p),
        "SCHEME_AUTHOR": bool(s),
        "ATOM_AUTHOR": bool(a),
    }

    for source, available in availability.items():

        availability_counts[source][
            "AVAILABLE" if available else "UNAVAILABLE"
        ] += 1

    component_differences = [
        {
            "raw_component_id": r["raw_component_id"],
            "mapping_source": r["mapping_source"],
            "source_component_id": r["source_component_id"],
        }
        for r in records
        if r["component_literal_status"]
        == "COMPONENT_LITERAL_DIFFERENCE"
    ]

    record = {
        "pdb_id": key[0],
        "entity_id": positions[key]["entity_id"],
        "label_asym_id": key[1],
        "label_seq_id": key[2],

        "scheme_pdb_available": truth(bool(p)),
        "scheme_author_available": truth(bool(s)),
        "atom_author_available": truth(bool(a)),

        "scheme_pdb_keys_json": jd(sorted(p)),
        "scheme_author_keys_json": jd(sorted(s)),
        "atom_author_keys_json": jd(sorted(a)),

        "scheme_pdb_mapping_rows": (
            source_row_counts["SCHEME_PDB"]
        ),

        "scheme_author_mapping_rows": (
            source_row_counts["SCHEME_AUTHOR"]
        ),

        "atom_author_mapping_rows": (
            source_row_counts["ATOM_AUTHOR"]
        ),

        "scheme_atom_mapping_classification": (
            classification
        ),

        "scheme_author_reverse_collision": truth(
            key in scheme_collision_positions
        ),

        "atom_author_reverse_collision": truth(
            key in atom_collision_positions
        ),

        "component_literal_difference_count": (
            len(component_differences)
        ),

        "component_literal_differences_json": jd(
            component_differences
        ),

        "author_identifier_imputed": "FALSE",
        "author_mapping_adjudicated": "FALSE",
        "training_eligible": "FALSE",
    }

    position_summary.append(record)


require(
    len(position_summary) == 10216,
    "POSITION_SUMMARY_COUNT_MISMATCH"
)

require(
    classification_counts
    == ctx["comparison_counts"],
    "MAPPING_CLASSIFICATION_MISMATCH"
)

require(
    scheme_collision_positions == {
        ("8xiq", "F", str(i))
        for i in range(1, 5)
    },
    "SCHEME_COLLISION_POSITION_MISMATCH"
)

require(
    not atom_collision_positions,
    "UNEXPECTED_ATOM_AUTHOR_COLLISION"
)

print("POSITION_MAPPING_SUMMARY_PASS")


# ==========================================
# 5. Critical cases
# ==========================================

summary_by_key = {
    (
        r["pdb_id"],
        r["label_asym_id"],
        r["label_seq_id"],
    ): r
    for r in position_summary
}

print("\n===== CRITICAL MAPPING CASES =====")

for i, component in enumerate(
    ["NIT", "FC0", "NLE", "A1D5B"], 1
):

    key = ("8xiq", "F", str(i))
    records = mapping_by_position[key]

    author = [
        r for r in records
        if r["mapping_source"] == "SCHEME_AUTHOR"
    ]

    atom = [
        r for r in records
        if r["mapping_source"] == "ATOM_AUTHOR"
    ]

    require(
        len(author) == len(atom) == 1,
        f"CRITICAL_MAPPING_COUNT_MISMATCH: {key}"
    )

    require(
        author[0]["source_residue_number"] == "401"
        and author[0]["source_component_id"] == "LIG"
        and atom[0]["source_residue_number"] == str(i)
        and atom[0]["source_component_id"] == component,
        f"8XIQ_MAPPING_PRESERVATION_ERROR: {key}"
    )

    require(
        summary_by_key[key][
            "scheme_author_reverse_collision"
        ] == "TRUE",
        f"8XIQ_COLLISION_FLAG_MISSING: {key}"
    )

    print(
        key,
        "| SCHEME_AUTHOR: F401 LIG",
        "| ATOM_AUTHOR:", f"F{i} {component}",
        "| STATUS: PASS"
    )


key = ("7a5v", "A", "334")

records = mapping_by_position[key]

require(
    len(records) == 6,
    "MICROHETEROGENEITY_MAPPING_COUNT_MISMATCH"
)

for source in [
    "SCHEME_PDB",
    "SCHEME_AUTHOR",
    "ATOM_AUTHOR",
]:

    require(
        {
            r["raw_component_id"]
            for r in records
            if r["mapping_source"] == source
        } == {"LYS", "THR"},
        f"MICROHETEROGENEITY_COMPONENT_LOSS: {source}"
    )

print(
    key,
    "| MAPPING_ROWS: 6",
    "| COMPONENTS: LYS, THR",
    "| STATUS: PASS"
)


key = ("5ivn", "B", "12")

require(
    any(
        r["mapping_source"] == "SCHEME_AUTHOR"
        and r["raw_component_id"] == "6E4"
        and r["source_component_id"] == "LIG"
        and r["component_literal_status"]
        == "COMPONENT_LITERAL_DIFFERENCE"
        for r in mapping_by_position[key]
    ),
    "6E4_COMPONENT_DIFFERENCE_NOT_PRESERVED"
)

print(
    key,
    "| SCHEME_AUTHOR_COMPONENT: LIG",
    "| RAW_COMPONENT: 6E4",
    "| STATUS: PASS"
)


for key in [
    ("7n9u", "D", "102"),
    ("3k1k", "A", "1"),
    ("9bt8", "C", "5"),
    ("9bt8", "C", "8"),
]:

    row = summary_by_key[key]

    require(
        row["scheme_pdb_available"] == "TRUE"
        and row["scheme_author_available"] == "FALSE"
        and row["atom_author_available"] == "FALSE"
        and row["author_identifier_imputed"] == "FALSE",
        f"ABSENT_POSITION_MAPPING_ERROR: {key}"
    )

    print(
        key,
        "| SCHEME_PDB: AVAILABLE",
        "| AUTHOR: UNAVAILABLE",
        "| STATUS: PASS"
    )

print("CRITICAL_MAPPING_CASES_PASS")


# ==========================================
# 6. Serialize and verify outputs
# ==========================================

def verify_serialized(path, expected_rows):

    with gzip.open(
        path, "rt", encoding="utf-8", newline=""
    ) as f:

        actual_rows = list(csv.DictReader(f))

    expected = [
        {k: str(v) for k, v in row.items()}
        for row in expected_rows
    ]

    require(
        actual_rows == expected,
        f"SERIALIZED_CONTENT_MISMATCH: {path.name}"
    )


with tempfile.TemporaryDirectory(
    prefix=".author_mapping_",
    dir=CHEM,
) as tmp:

    staging = Path(tmp) / "registry"
    staging.mkdir()

    mapping_path = (
        staging / "author_mapping_registry.csv.gz"
    )

    position_path = (
        staging / "position_mapping_summary.csv.gz"
    )

    write_gzip_csv(mapping_path, mapping_rows)
    write_gzip_csv(position_path, position_summary)

    verify_serialized(mapping_path, mapping_rows)
    verify_serialized(position_path, position_summary)

    print("SERIALIZED_OUTPUT_VALIDATION_PASS")

    input_paths = [
        AUDIT,
        OBS / "construction_summary.json",
        OBS / "atom_observation_registry.csv.gz",
        CORE / "construction_summary.json",
        CORE / "position_aligned_sequence_registry.csv.gz",
        CORE / "raw_chemical_registry.csv.gz",
        Path(os.environ["REG"])
        / "00f_structure_registry.csv",
    ]

    summary = {
        "construction_version": "V3-01D-2B-3C-2",

        "generated_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "scope": "PILOT_AUTHOR_MAPPING_REGISTRY_ONLY",

        "pilot_structures": pilot,

        "total_mapping_rows": len(mapping_rows),
        "position_summary_rows": len(position_summary),

        "mapping_source_counts": dict(source_counts),

        "source_evidence_counts": dict(
            source_evidence_counts
        ),

        "component_literal_status_counts": {
            k: dict(v)
            for k, v in component_status_counts.items()
        },

        "position_mapping_availability_counts": {
            k: dict(v)
            for k, v in availability_counts.items()
        },

        "position_mapping_classification_counts": dict(
            classification_counts
        ),

        "scheme_author_collision_key_count": (
            len(scheme_collisions)
        ),

        "scheme_author_collision_position_count": (
            len(scheme_collision_positions)
        ),

        "atom_author_collision_key_count": (
            len(atom_collisions)
        ),

        "mapping_primary_key": [
            "pdb_id",
            "label_asym_id",
            "label_seq_id",
            "raw_component_id",
            "mapping_source",
            "source_chain_id",
            "source_residue_number",
            "source_insertion_code",
            "source_component_id",
        ],

        "source_row_reference_index_base": 1,

        "input_files": {
            str(p.relative_to(ROOT)): sha256(p)
            for p in input_paths
        },

        "structure_content_sha256": structure_hashes,

        "construction_script_sha256": sha256(
            Path(__file__)
        ),

        "output_files": {
            mapping_path.name: sha256(mapping_path),
            position_path.name: sha256(position_path),
        },

        "mapping_conservation_pass": True,
        "source_row_reference_conservation_pass": True,
        "position_classification_conservation_pass": True,
        "serialized_output_validation_pass": True,

        "pilot_author_mapping_registry_complete": True,

        "independent_observation_validation_complete": False,
        "independent_mapping_validation_complete": False,

        "author_mapping_adjudication_complete": False,
        "biological_chain_resolution_complete": False,

        "raw_null_tokens_modified": False,
        "author_identifiers_imputed": False,

        "chemical_evidence_registry_complete": False,
        "chain_registry_complete": False,
        "full_registry_construction_complete": False,

        "residue_normalization_complete": False,
        "coordinate_validation_complete": False,

        "new_training_approvals": 0,
    }

    summary_path = staging / "construction_summary.json"

    with summary_path.open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

        f.write("\n")

    require(
        not OUT.exists(),
        "OUTPUT_DIRECTORY_ALREADY_EXISTS"
    )

    staging.rename(OUT)


print("\n===== AUTHOR MAPPING CONSTRUCTION SUMMARY =====")

print(json.dumps(
    summary,
    indent=2,
    ensure_ascii=False,
))

print("\nOUTPUT_DIRECTORY:", OUT)

print(
    "SUMMARY_SHA256:",
    sha256(OUT / "construction_summary.json")
)

print("AUTHOR_MAPPING_REGISTRY_CONSTRUCTION_PASS")

print(
    "V3_01D_02B_03C_02_"
    "AUTHOR_MAPPING_CONSTRUCTION_FINISHED"
)
