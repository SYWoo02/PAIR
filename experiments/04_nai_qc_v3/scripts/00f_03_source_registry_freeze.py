import csv
import json
import hashlib
import re

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[3]

OUT = (
    ROOT / "experiments/04_nai_qc_v3/"
    "outputs/00_input_registry"
)

MANIFEST = (
    ROOT / "data_curation/reports/combined/step10c/"
    "10c_unified_nai_pair_manifest.csv"
)

STRUCTURES = OUT / "00f_structure_registry.csv"
PROVENANCE = OUT / "00f_structure_file_provenance.csv"

VALIDATION = (
    OUT / "00f_structure_validation_summary.json"
)

CONTENT_SUMMARY = (
    OUT / "00f_structure_content_summary.json"
)

REGISTRY_OUT = (
    OUT / "00f_source_record_registry.csv"
)

LINKS_OUT = (
    OUT / "00f_source_structure_links.csv"
)

SUMMARY_OUT = (
    OUT / "00f_input_registry_summary.json"
)

FREEZE_OUT = (
    OUT / "00f_input_registry_freeze.json"
)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def read_csv(path):

    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:

        reader = csv.DictReader(f)

        return list(reader), list(reader.fieldnames)


def write_csv(path, rows, fields):

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    with tmp.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    tmp.replace(path)


def write_json(path, obj):

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    with tmp.open("w", encoding="utf-8") as f:

        json.dump(
            obj,
            f,
            indent=2,
            ensure_ascii=False
        )

    tmp.replace(path)


def norm_pdb(value):

    value = value.strip().lower()

    if re.fullmatch(
        r"[0-9][a-z0-9]{3}", value
    ):
        return value

    if re.fullmatch(
        r"pdb_0000[0-9][a-z0-9]{3}", value
    ):
        return value[-4:]

    raise ValueError(
        "Unexpected PDB ID: " + value
    )


# ==================================================
# 1. Upstream audit validation
# ==================================================

print("===== UPSTREAM AUDIT VALIDATION =====")

validation = json.loads(
    VALIDATION.read_text(encoding="utf-8")
)

content_summary = json.loads(
    CONTENT_SUMMARY.read_text(encoding="utf-8")
)

assert validation["all_structures_pass"]
assert validation["structure_selection_complete"]
assert validation["required_pdb"] == 1930
assert content_summary["integrity_errors"] == 0

manifest_hash = sha256(MANIFEST)

assert manifest_hash == (
    validation["source_manifest_sha256"]
)

assert manifest_hash == (
    content_summary["source_manifest_sha256"]
)

source_rows, original_fields = read_csv(MANIFEST)
structures, _ = read_csv(STRUCTURES)
provenance, _ = read_csv(PROVENANCE)

assert len(source_rows) == 5819
assert len(structures) == 1930
assert len(provenance) == 2467

source_ids = [
    r["unified_record_id"]
    for r in source_rows
]

assert all(source_ids)
assert len(set(source_ids)) == 5819

assert Counter(
    r["source_dataset"] for r in source_rows
) == {
    "DeepNano": 1184,
    "SAbDab2": 4635
}

print("SOURCE_RECORDS:", len(source_rows))
print("STRUCTURES:", len(structures))
print("FILE_PROVENANCE:", len(provenance))
print("UPSTREAM_AUDIT_PASS")


# ==================================================
# 2. Structure registry validation
# ==================================================

print("\n===== STRUCTURE REGISTRY VALIDATION =====")

structure_by_pdb = {
    r["pdb_id"]: r
    for r in structures
}

assert len(structure_by_pdb) == 1930

provenance_by_pdb = defaultdict(list)

for r in provenance:

    provenance_by_pdb[r["pdb_id"]].append(r)

assert set(provenance_by_pdb) == set(
    structure_by_pdb
)

for pdb, structure in structure_by_pdb.items():

    assert structure["validation_status"] == "PASS"
    assert structure["training_eligible"] == "FALSE"

    candidates = provenance_by_pdb[pdb]

    selected = [
        r for r in candidates
        if r["selected_representative"] == "TRUE"
    ]

    assert len(selected) == 1

    assert selected[0]["file_path"] == (
        structure["selected_structure_path"]
    )

    assert all(
        r["content_sha256"] ==
        structure["content_sha256"]
        for r in candidates
    )

    assert len(candidates) == int(
        structure["candidate_count"]
    )

    path = ROOT / structure["selected_structure_path"]

    assert path.is_file(), str(path)

print("STRUCTURE_REGISTRY_PASS")


# ==================================================
# 3. Source record registry construction
# ==================================================

print("\n===== SOURCE RECORD LINKAGE =====")

registry = []
links = []

for index, r in enumerate(source_rows, start=1):

    pdb = norm_pdb(r["pdb_id"])
    structure = structure_by_pdb[pdb]

    dataset = r["source_dataset"]

    expected_namespace = {
        "DeepNano": "auth",
        "SAbDab2": "label"
    }[dataset]

    assert r["nb_chain_id_type"] == expected_namespace
    assert r["ag_chain_id_type"] == expected_namespace

    v3_id = "NAI3_SRC_" + hashlib.sha256(
        r["unified_record_id"].encode("utf-8")
    ).hexdigest()

    row = dict(r)

    row.update({

        "v3_source_record_id": v3_id,

        "v3_pdb_id": pdb,

        "v3_structure_path":
            structure["selected_structure_path"],

        "v3_structure_file_source":
            structure["selected_file_source"],

        "v3_structure_content_sha256":
            structure["content_sha256"],

        "v3_structure_validation_status":
            structure["validation_status"],

        "v3_source_structure_link_status":
            "LINKED",

        "v3_residue_chemistry_status":
            "PENDING",

        "v3_chain_resolution_status":
            "PENDING",

        "v3_domain_validation_status":
            "PENDING",

        "v3_partner_validation_status":
            "PENDING",

        "v3_structural_completeness_status":
            "PENDING",

        "v3_interface_validation_status":
            "PENDING",

        "v3_structural_interaction_id": "",

        "v3_ssl_eligible": "FALSE",

        "v3_supervised_eligible": "FALSE",

        "v3_training_eligible": "FALSE"
    })

    registry.append(row)

    links.append({

        "v3_source_record_id": v3_id,

        "unified_record_id":
            r["unified_record_id"],

        "source_dataset": dataset,

        "source_record_id":
            r["source_record_id"],

        "original_instance":
            r["instance"],

        "pdb_id": pdb,

        "original_structure_path":
            r["source_structure_path"],

        "selected_structure_path":
            structure["selected_structure_path"],

        "content_sha256":
            structure["content_sha256"],

        "link_status": "LINKED"
    })

    if index % 1000 == 0 or index == len(source_rows):

        print(
            "LINKED",
            index, "/", len(source_rows),
            flush=True
        )


# ==================================================
# 4. Registry consistency validation
# ==================================================

print("\n===== REGISTRY CONSISTENCY VALIDATION =====")

assert len(registry) == 5819
assert len(links) == 5819

assert len({
    r["v3_source_record_id"]
    for r in registry
}) == 5819

assert {
    r["v3_pdb_id"] for r in registry
} == set(structure_by_pdb)

assert Counter(
    r["v3_pdb_id"] for r in registry
) == {
    r["pdb_id"]: int(r["source_record_count"])
    for r in structures
}

assert Counter(
    r["pair_status"] for r in registry
) == {
    "COMPLETE": 5742,
    "INCOMPLETE": 77
}

assert len({
    r["instance"]
    for r in registry
    if r["source_dataset"] == "SAbDab2"
}) == 3391

assert all(
    r["v3_training_eligible"] == "FALSE"
    and r["v3_ssl_eligible"] == "FALSE"
    and r["v3_supervised_eligible"] == "FALSE"
    for r in registry
)

for original, current in zip(
    source_rows, registry
):

    assert all(
        original[field] == current[field]
        for field in original_fields
    )

print("ORIGINAL_METADATA_PRESERVED")
print("REGISTRY_CONSISTENCY_PASS")


# ==================================================
# 5. Registry output
# ==================================================

write_csv(
    REGISTRY_OUT,
    registry,
    list(registry[0])
)

write_csv(
    LINKS_OUT,
    links,
    list(links[0])
)

# Verify serialized outputs.

saved_registry, _ = read_csv(REGISTRY_OUT)
saved_links, _ = read_csv(LINKS_OUT)

assert saved_registry == registry
assert saved_links == links

pdb_record_counts = Counter(
    r["v3_pdb_id"] for r in registry
)

summary = {

    "audit_version": "V3-00F-3",

    "generated_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "source_manifest_sha256": manifest_hash,

    "source_records": len(registry),

    "unique_source_record_ids": len({
        r["v3_source_record_id"]
        for r in registry
    }),

    "source_dataset_counts": dict(Counter(
        r["source_dataset"] for r in registry
    )),

    "pair_status_counts": dict(Counter(
        r["pair_status"] for r in registry
    )),

    "unique_pdb": len(structure_by_pdb),

    "source_structure_links": len(links),

    "source_structure_link_counts": dict(Counter(
        r["link_status"] for r in links
    )),

    "records_per_pdb": {
        "minimum": min(pdb_record_counts.values()),
        "maximum": max(pdb_record_counts.values()),
        "mean": round(
            len(registry) / len(structure_by_pdb), 4
        )
    },

    "preserved_file_provenance": len(provenance),

    "original_metadata_preserved": True,

    "source_records_dropped": 0,

    "structure_registry_complete": True,

    "source_record_registry_complete": True,

    "input_registry_freeze_complete": True,

    "residue_chemistry_validation_complete": False,

    "chain_resolution_complete": False,

    "domain_validation_complete": False,

    "biological_partner_validation_complete": False,

    "structural_interaction_registry_complete": False,

    "final_dataset_freeze_complete": False,

    "new_training_approvals": 0
}

write_json(SUMMARY_OUT, summary)


# ==================================================
# 6. Reproducibility freeze
# ==================================================

input_paths = [
    MANIFEST,
    STRUCTURES,
    PROVENANCE,
    VALIDATION,
    CONTENT_SUMMARY,
    OUT / "00f_structure_file_candidates.csv",
    OUT / "00f_structure_content_groups.csv",
    Path(__file__).resolve()
]

output_paths = [
    REGISTRY_OUT,
    LINKS_OUT,
    SUMMARY_OUT
]

freeze = {

    "freeze_version": "V3-00F-3",

    "freeze_scope":
        "SOURCE_RECORD_AND_STRUCTURE_REGISTRY",

    "generated_utc":
        summary["generated_utc"],

    "input_files": {
        str(p.relative_to(ROOT)): sha256(p)
        for p in input_paths
    },

    "output_files": {
        str(p.relative_to(ROOT)): sha256(p)
        for p in output_paths
    },

    "source_records": 5819,

    "representative_structures": 1930,

    "biological_interactions_finalized": False,

    "training_dataset_approved": False
}

write_json(FREEZE_OUT, freeze)

print("\n===== INPUT REGISTRY SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\nV3_00F_03_INPUT_REGISTRY_FREEZE_FINISHED")
