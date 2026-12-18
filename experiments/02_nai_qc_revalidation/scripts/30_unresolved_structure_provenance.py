#!/usr/bin/env python3
"""QC-R3M-17: Structure provenance for 36 unresolved PDBs.

Read-only diagnostic. No mapping reassignment.
"""

import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
BASE = QC / "outputs/mapping_qc"
SRC = ROOT / "data_curation"

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def clean(x):
    return str(x or "").strip()

targets = read(
    BASE / "29_unresolved_component_pdb_summary.csv"
)

instances = read(
    SRC / "processed/sabdab2/"
    "sabdab2_full_instance_mapping.csv"
)

by_pdb = defaultdict(list)
for r in instances:
    by_pdb[clean(r["pdb_id"]).lower()].append(r)

assert len(targets) == 36, len(targets)

output = []

for target in targets:
    pdb = clean(target["pdb_id"]).lower()
    rows = by_pdb[pdb]

    source_paths = sorted({
        clean(r.get("source_structure_path"))
        for r in rows
        if clean(r.get("source_structure_path"))
    })

    source_details = []

    for raw in source_paths:
        path = Path(raw)
        if not path.is_absolute():
            path = ROOT / path

        source_details.append({
            "path": str(path),
            "exists": path.is_file(),
            "suffixes": path.suffixes,
            "parent": str(path.parent),
        })

    original_dir = (
        SRC / "raw/sabdab2/original_cif"
    )

    original_candidates = [
        original_dir / f"{pdb}.cif.gz",
        original_dir / f"{pdb}.cif",
        original_dir / f"{pdb}.mmcif",
    ]

    existing_original = [
        str(p) for p in original_candidates
        if p.is_file()
    ]

    statuses = Counter(
        clean(r.get("source_structure_status"))
        for r in rows
    )

    output.append({
        "pdb_id": pdb,
        "unresolved_token_records":
            target["unresolved_token_records"],
        "affected_instances":
            target["affected_instances"],
        "all_mapping_instances": len(rows),
        "source_path_count": len(source_paths),
        "source_status_counts_json":
            json.dumps(dict(statuses)),
        "source_paths_json":
            json.dumps(source_details),
        "original_cif_exists":
            str(bool(existing_original)).upper(),
        "original_cif_paths_json":
            json.dumps(existing_original),
        "original_chain_provenance_verified": "FALSE",
        "partner_approved": "FALSE",
    })

out = BASE / "30_unresolved_structure_provenance.csv"

with out.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(output[0])
    )
    writer.writeheader()
    writer.writerows(output)

print("===== QC-R3M-17 STRUCTURE PROVENANCE =====")
print("Target PDB:", len(output))

print("\nSTRUCTURE SOURCE STATUS:")
source_counts = Counter()

for r in output:
    source_counts.update(
        json.loads(r["source_status_counts_json"])
    )

for status, n in source_counts.most_common():
    print(status or "<EMPTY>", n)

print("\nORIGINAL CIF COVERAGE:")
print("Present:", sum(
    r["original_cif_exists"] == "TRUE"
    for r in output
))
print("Absent:", sum(
    r["original_cif_exists"] == "FALSE"
    for r in output
))

print("\nTOP 20 TARGETS:")

for r in output[:20]:
    print(
        r["pdb_id"],
        "unresolved:", r["unresolved_token_records"],
        "original_cif:", r["original_cif_exists"],
        "source_status:",
        r["source_status_counts_json"],
        "source_paths:",
        r["source_paths_json"],
    )

print("\nSAVED:", out)
