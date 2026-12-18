#!/usr/bin/env python3
"""QC-R3M-10A: Select representative antigen namespace conflicts.

Read-only source and QC outputs.
Selection is diagnostic, not evidence of biological correctness.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
SRC = ROOT / "data_curation"
OUT = QC / "outputs/mapping_qc"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


rows = read(OUT / "15_antigen_namespace_all.csv")

conflicts = [
    r for r in rows
    if r["namespace_finding"] == "NAMESPACE_CONFLICT"
]

assert len(conflicts) == 1096

by_pdb = defaultdict(list)
for r in conflicts:
    by_pdb[r["pdb_id"]].append(r)

# Prioritize PDBs with many conflicts, then inspect different structures.
priority_pdbs = [
    pdb for pdb, _ in Counter({
        pdb: len(records)
        for pdb, records in by_pdb.items()
    }).most_common(20)
]

# Include known diagnostic examples.
for pdb in ("3ezj", "6gkd", "5uk4"):
    if pdb in by_pdb and pdb not in priority_pdbs:
        priority_pdbs.append(pdb)

selected = []

for pdb in priority_pdbs:
    # Two distinct instances per PDB, at most.
    unique_instances = set()

    for r in sorted(
        by_pdb[pdb],
        key=lambda x: (x["instance"], x["token"])
    ):
        if r["instance"] in unique_instances:
            continue

        selected.append(r)
        unique_instances.add(r["instance"])

        if len(unique_instances) == 2:
            break


records = []

for r in selected:
    records.append({
        "pdb_id": r["pdb_id"],
        "instance": r["instance"],
        "antigen_token": r["token"],
        "legacy_resolution_status":
            r["legacy_resolution_status"],
        "legacy_selected_label_chain":
            r["legacy_label_chain"],
        "label_candidate_chains_json":
            r["label_protein_hits_json"],
        "auth_candidate_chains_json":
            r["auth_protein_hits_json"],
        "label_observed":
            r["label_observed"],
        "original_token_namespace": "UNVERIFIED",
        "biological_partner_verified": "FALSE",
        "review_decision": "HOLD",
    })

dest = OUT / "22_antigen_conflict_provenance_targets.csv"

with dest.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(records[0])
    )
    writer.writeheader()
    writer.writerows(records)

print("===== QC-R3M-10A PROVENANCE TARGETS =====")
print("Selected PDB:", len(set(r["pdb_id"] for r in records)))
print("Selected records:", len(records))

for r in records:
    print(
        r["pdb_id"],
        r["instance"],
        "token:", r["antigen_token"],
        "legacy:", r["legacy_selected_label_chain"],
        "label:", r["label_candidate_chains_json"],
        "auth:", r["auth_candidate_chains_json"],
    )

print("\nSAVED:", dest)
