#!/usr/bin/env python3
"""QC-R3M-24A: Antigen mapping expansion manifest.

Scope:
  Residue QC Candidate minus 1730 previously scanned instances.

Read-only inputs.
Does not modify curation data or training approval.
Python 3.8 compatible.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = (
    ROOT / "experiments/02_nai_qc_revalidation/"
    "outputs/mapping_qc"
)
SRC = ROOT / "data_curation/processed/sabdab2"

GROUPS = {
    "NAMESPACE_CONFLICT_REVIEW": 683,
    "NONPROTEIN_EXPLAINED_CANDIDATE": 565,
    "AUTH_PROVENANCE_REVIEW": 221,
    "COMPONENT_PROVENANCE_HOLD": 76,
    "LABEL_RECOVERY_REVIEW": 39,
}

OUT = BASE / "53_antigen_expansion_manifest.csv"
SUMMARY = BASE / "53_antigen_expansion_summary.json"
ISSUES = BASE / "53_antigen_expansion_path_issues.csv"


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def indexed(rows, label):
    result = {}
    for r in rows:
        inst = r["instance"]
        if not inst:
            raise ValueError("Empty instance: " + label)
        if inst in result:
            raise ValueError(
                "Duplicate instance in {}: {}".format(
                    label, inst
                )
            )
        result[inst] = r
    return result


def write_csv(path, rows, fields):
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)


def clean(value):
    value = str(value or "").strip()
    return "" if value in ("?", ".") else value


def resolve_path(value):
    value = clean(value)
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path


def structure_format(path):
    if path is None:
        return "PATH_MISSING"
    if path.name.lower().endswith(".cif.gz"):
        return "CIF_GZ"
    if path.name.lower().endswith(".cif"):
        return "CIF"
    return "OTHER_FORMAT"


manifest = indexed(
    read_csv(
        BASE / "32_sabdab2_eligibility_manifest.csv"
    ), "eligibility"
)

overlap = indexed(
    read_csv(
        BASE / "33_sabdab2_qc_overlap_flags.csv"
    ), "overlap flags"
)

integrity = indexed(
    read_csv(
        BASE / "38_residue_mapping_integrity.csv"
    ), "residue integrity"
)

resolver = indexed(
    read_csv(
        BASE / "09_chain_resolver_v2_adjudication.csv"
    ), "NB resolver"
)

source = indexed(
    read_csv(
        SRC / "sabdab2_full_instance_mapping.csv"
    ), "source mapping"
)

completed = indexed(
    read_csv(
        BASE / "52_structural_readiness_manifest.csv"
    ), "completed structural QC"
)

assert len(manifest) == 3391, len(manifest)
assert len(integrity) == 3391, len(integrity)
assert len(resolver) == 3391, len(resolver)
assert len(source) == 3391, len(source)
assert len(overlap) == 3391, len(overlap)
assert len(completed) == 1730, len(completed)

all_instances = set(manifest)

for label, dataset in (
    ("overlap", overlap),
    ("integrity", integrity),
    ("resolver", resolver),
    ("source", source),
):
    if set(dataset) != all_instances:
        raise RuntimeError(
            "Instance coverage mismatch: " + label
        )

eligible = {
    inst
    for inst, row in integrity.items()
    if row["residue_qc_readiness"]
        == "RESIDUE_QC_CANDIDATE"
}

assert len(eligible) == 3314, len(eligible)

completed_ids = set(completed)

if not completed_ids.issubset(eligible):
    raise RuntimeError(
        "Completed scan contains noneligible instances"
    )

remaining = eligible - completed_ids

assert len(remaining) == 1584, len(remaining)

priority_counts = Counter(
    manifest[inst]["qc_priority"]
    for inst in remaining
)

if dict(priority_counts) != GROUPS:
    raise RuntimeError(
        "Unexpected priority distribution: {}".format(
            dict(priority_counts)
        )
    )

# Preserve all original overlap flags without guessing
# individual column names.
overlap_columns = [
    key for key in next(iter(overlap.values())).keys()
    if key not in ("instance", "pdb_id")
]

results = []
path_issues = []

for inst in sorted(remaining):
    m = manifest[inst]
    i = integrity[inst]
    n = resolver[inst]
    s = source[inst]
    o = overlap[inst]

    if not (
        m["pdb_id"] == i["pdb_id"]
        == n["pdb_id"]
        == s["pdb_id"]
    ):
        raise RuntimeError(
            "PDB join mismatch: " + inst
        )

    path = resolve_path(
        s.get("source_structure_path", "")
    )

    exists = path is not None and path.is_file()
    fmt = structure_format(path)

    # Distinguish physical ability to run geometry
    # from biological provenance approval.
    if not exists:
        execution = "STRUCTURE_PATH_HOLD"
    elif fmt not in ("CIF", "CIF_GZ"):
        execution = "STRUCTURE_FORMAT_REVIEW"
    elif n["resolver_v2_status"] != "MAPPED_CANDIDATE":
        execution = "NB_RESOLVER_REVIEW"
    else:
        execution = "GEOMETRY_RUN_CANDIDATE"

    row = {
        "instance": inst,
        "pdb_id": s["pdb_id"],
        "qc_priority": m["qc_priority"],
        "resolver_v2_status":
            n["resolver_v2_status"],
        "resolver_v2_chain":
            n.get("resolver_v2_chain", ""),
        "residue_qc_readiness":
            i["residue_qc_readiness"],
        "source_structure_path":
            str(path) if path else "",
        "structure_exists": str(bool(exists)).upper(),
        "structure_format": fmt,
        "geometry_execution_status": execution,
        "geometry_contact_status": "NOT_EVALUATED",
        "mapping_provenance_final_approved": "FALSE",
        "partner_approved": "FALSE",
        "training_eligible": "FALSE",
    }

    for key in overlap_columns:
        row["overlap_" + key] = o.get(key, "")

    results.append(row)

    if execution != "GEOMETRY_RUN_CANDIDATE":
        path_issues.append({
            "instance": inst,
            "pdb_id": s["pdb_id"],
            "qc_priority": m["qc_priority"],
            "geometry_execution_status": execution,
            "source_structure_path":
                str(path) if path else "",
        })

fields = list(results[0])

write_csv(OUT, results, fields)

write_csv(
    ISSUES,
    path_issues,
    [
        "instance", "pdb_id", "qc_priority",
        "geometry_execution_status",
        "source_structure_path"
    ]
)

status_counts = Counter(
    r["geometry_execution_status"]
    for r in results
)

format_counts = Counter(
    r["structure_format"]
    for r in results
)

group_stats = {}

for group in GROUPS:
    subset = [
        r for r in results
        if r["qc_priority"] == group
    ]

    group_stats[group] = {
        "instances": len(subset),
        "unique_pdb": len({
            r["pdb_id"] for r in subset
        }),
        "execution_status": dict(Counter(
            r["geometry_execution_status"]
            for r in subset
        )),
    }

summary = {
    "audit": "QC-R3M-24A",
    "total_instances": len(manifest),
    "residue_qc_candidates": len(eligible),
    "previously_scanned": len(completed),
    "expansion_instances": len(results),
    "expansion_unique_pdb": len({
        r["pdb_id"] for r in results
    }),
    "structure_formats": dict(format_counts),
    "execution_status": dict(status_counts),
    "groups": group_stats,
    "overlap_columns_preserved": overlap_columns,
    "geometry_calculated": 0,
    "partner_approved": 0,
    "training_eligible": 0,
}

SUMMARY.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("===== QC-R3M-24A EXPANSION MANIFEST =====")
print("Total instances:", len(manifest))
print("Residue QC candidates:", len(eligible))
print("Previously scanned:", len(completed))
print("Expansion instances:", len(results))
print(
    "Expansion unique PDB:",
    summary["expansion_unique_pdb"]
)

print("\nGROUP COUNTS:")
for group, data in group_stats.items():
    print(
        group,
        "instances:", data["instances"],
        "unique_pdb:", data["unique_pdb"]
    )

print("\nEXECUTION STATUS:")
for key, count in status_counts.most_common():
    print(key, count)

print("\nSTRUCTURE FORMATS:")
for key, count in format_counts.most_common():
    print(key, count)

print("\nGROUP-SPECIFIC EXECUTION STATUS:")
for group, data in group_stats.items():
    print(group, data["execution_status"])

print("\nNON-RUN-CANDIDATE INSTANCES:")
for r in path_issues[:50]:
    print(
        r["instance"],
        r["qc_priority"],
        r["geometry_execution_status"],
        r["source_structure_path"]
    )

print("\nSAVED:", OUT)
print("SAVED:", SUMMARY)
print("SAVED:", ISSUES)
print("GEOMETRY CALCULATED: NONE")
print("TRAINING APPROVAL CHANGES: NONE")
