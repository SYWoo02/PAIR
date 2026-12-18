#!/usr/bin/env python3
"""QC-R3M-12: Antigen type vs namespace findings.

Read-only source audit.
No per-token antigen type assignment or label approval.
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"

source = (
    ROOT / "data_curation/raw/sabdab2/metadata/"
    "sabdab_summary_all_single_domain.csv"
)

audit = (
    QC / "outputs/mapping_qc/"
    "15_antigen_namespace_all.csv"
)

out = (
    QC / "outputs/mapping_qc/"
    "25_antigen_type_namespace_crosscheck.csv"
)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


metadata = read(source)
audit_rows = read(audit)

by_instance = {}
for r in metadata:
    key = r["INSTANCE"].strip()
    if key in by_instance:
        raise ValueError("Duplicate source INSTANCE: " + key)
    by_instance[key] = r

assert len(audit_rows) == 5855

records = []
missing = set()
counts = Counter()

for r in audit_rows:
    inst = r["instance"]
    meta = by_instance.get(inst)

    if meta is None:
        missing.add(inst)
        continue

    raw_types = meta["antigen_type"].strip()
    types = {
        x.strip().upper()
        for x in raw_types.split("|")
        if x.strip()
    }

    if types == {"PROTEIN"}:
        group = "PROTEIN_ONLY"
    elif "PROTEIN" in types:
        group = "PROTEIN_MIXED"
    elif types:
        group = "NO_PROTEIN_TYPE"
    else:
        group = "TYPE_EMPTY"

    finding = r["namespace_finding"]
    counts[(group, finding)] += 1

    records.append({
        "instance": inst,
        "pdb_id": r["pdb_id"],
        "antigen_token": r["token"],
        "original_antigen_chain":
            meta["antigen_chain"],
        "original_antigen_type": raw_types,
        "type_group": group,
        "namespace_finding": finding,
        "legacy_resolution_status":
            r["legacy_resolution_status"],
        "per_token_type_verified": "FALSE",
        "partner_approved": "FALSE",
    })

assert not missing, (
    "Missing source metadata: "
    + repr(sorted(missing)[:20])
)

with out.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(records[0])
    )
    writer.writeheader()
    writer.writerows(records)

print("===== QC-R3M-12 ANTIGEN TYPE CROSSCHECK =====")
print("Source metadata rows:", len(metadata))
print("QC token rows:", len(records))
print("QC instances:", len({
    r["instance"] for r in records
}))

print("\nTYPE GROUP x NAMESPACE FINDING:")
for (group, finding), n in sorted(counts.items()):
    print(f"{group:20} {finding:32} {n}")

unresolved = [
    r for r in records
    if r["namespace_finding"] ==
    "NO_PROTEIN_NAMESPACE_MATCH"
]

assert len(unresolved) == 1041

print("\n===== UNRESOLVED TOKEN TYPE GROUPS =====")
print("Token records:", len(unresolved))

for group, count in Counter(
    r["type_group"] for r in unresolved
).most_common():
    print(group, count)

print("\nUNRESOLVED INSTANCES BY TYPE GROUP:")
for group in (
    "PROTEIN_ONLY",
    "PROTEIN_MIXED",
    "NO_PROTEIN_TYPE",
    "TYPE_EMPTY",
):
    instances = {
        r["instance"] for r in unresolved
        if r["type_group"] == group
    }
    print(group, len(instances))

print("\n===== 9AXW ORIGINAL METADATA =====")
axw = [
    r for r in metadata
    if r["PDB"].lower().strip()
    in ("9axw", "pdb_00009axw")
]

print("Original 9AXW rows:", len(axw))

for r in axw:
    print(
        r["INSTANCE"],
        "Hchain:", r["Hchain"],
        "AG:", r["antigen_chain"],
        "type:", r["antigen_type"],
    )

print("\nSAVED:", out)
