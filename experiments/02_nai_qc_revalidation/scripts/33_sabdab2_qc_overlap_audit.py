#!/usr/bin/env python3
"""QC-R3M-20: Full overlap audit, without changing approvals."""

import csv
import json
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"
SRC = ROOT / "data_curation/processed/sabdab2"

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

manifest = read(BASE / "32_sabdab2_eligibility_manifest.csv")
namespace = read(BASE / "15_antigen_namespace_all.csv")
triage = read(BASE / "28_mixed_partner_completeness_triage.csv")
mapping = read(SRC / "sabdab2_full_instance_mapping.csv")

assert len(manifest) == 3391
assert len(namespace) == 5855
assert len(mapping) == 3391

def unique_index(rows):
    result = {}
    for r in rows:
        inst = r["instance"]
        if inst in result:
            raise ValueError("Duplicate instance: " + inst)
        result[inst] = r
    return result

mapping_by_id = unique_index(mapping)
triage_by_id = unique_index(triage)

by_instance = defaultdict(list)
for r in namespace:
    by_instance[r["instance"]].append(r)

assert set(mapping_by_id) == {
    r["instance"] for r in manifest
}
assert set(by_instance) == set(mapping_by_id)

# Discover NB-related source fields without guessing their schema.
nb_columns = [
    k for k in mapping[0]
    if (
        "nb" in k.lower()
        or "nanobody" in k.lower()
        or "hchain" in k.lower()
        or "heavy_chain" in k.lower()
    )
]

print("===== NB-RELATED SOURCE COLUMNS =====")
for c in nb_columns:
    print(c)

out_rows = []

for r in manifest:
    inst = r["instance"]
    pdb = r["pdb_id"]
    tokens = by_instance[inst]

    findings = Counter(
        x["namespace_finding"] for x in tokens
    )

    t = triage_by_id.get(inst)

    flags = {
        "has_namespace_conflict":
            findings["NAMESPACE_CONFLICT"] > 0,
        "has_auth_only":
            findings["AUTH_ONLY"] > 0,
        "has_label_only":
            findings["LABEL_ONLY"] > 0,
        "has_no_protein_namespace_match":
            findings["NO_PROTEIN_NAMESPACE_MATCH"] > 0,
        "has_mixed_nonprotein_explained":
            t is not None and t["triage_status"] ==
            "PROTEIN_PRESENT_NONPROTEIN_EXPLAINED",
        "has_component_unresolved":
            t is not None and t["triage_status"] ==
            "PROTEIN_PRESENT_COMPONENT_UNRESOLVED",
        "is_9dc3": pdb == "9dc3",
    }

    row = {
        "instance": inst,
        "pdb_id": pdb,
        "qc_priority": r["qc_priority"],
        **{k: str(v).upper() for k, v in flags.items()},
        "nb_source_fields_json": json.dumps(
            {k: mapping_by_id[inst].get(k, "")
             for k in nb_columns},
            ensure_ascii=False
        ),
        "nb_identity_verified": "FALSE",
        "antigen_partner_verified": "FALSE",
        "residue_labels_verified": "FALSE",
        "training_approved": "FALSE",
    }
    out_rows.append(row)

out = BASE / "33_sabdab2_qc_overlap_flags.csv"

with out.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
    w.writeheader()
    w.writerows(out_rows)

flag_cols = [k for k in out_rows[0] if
             k.startswith("has_") or k == "is_9dc3"]

print("\n===== QC-R3M-20 OVERLAP AUDIT =====")
print("Instances:", len(out_rows))

print("\nFLAG COUNTS (NONEXCLUSIVE):")
for k in flag_cols:
    print(k, sum(r[k] == "TRUE" for r in out_rows))

print("\n===== PRIORITY x FLAG =====")

priority_groups = defaultdict(list)
for r in out_rows:
    priority_groups[r["qc_priority"]].append(r)

for priority, rows in sorted(priority_groups.items()):
    print("\n", priority, len(rows))
    for k in flag_cols:
        count = sum(r[k] == "TRUE" for r in rows)
        if count:
            print(" ", k, count)

print("\n===== 1731 CONCORDANT CANDIDATES =====")
concordant = [
    r for r in out_rows
    if r["qc_priority"] ==
    "NAMESPACE_CONCORDANT_CANDIDATE"
]
print("Count:", len(concordant))
print("Unique PDB:", len({
    r["pdb_id"] for r in concordant
}))

print("\n===== 568 NONPROTEIN EXPLAINED =====")
explained = [
    r for r in out_rows
    if r["has_mixed_nonprotein_explained"] == "TRUE"
]
print("Count:", len(explained))
print("Namespace conflicts:", sum(
    r["has_namespace_conflict"] == "TRUE"
    for r in explained
))
print("Auth-only:", sum(
    r["has_auth_only"] == "TRUE"
    for r in explained
))
print("Label-only:", sum(
    r["has_label_only"] == "TRUE"
    for r in explained
))

print("\nSAVED:", out)
