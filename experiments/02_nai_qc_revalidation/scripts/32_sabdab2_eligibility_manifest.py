#!/usr/bin/env python3
"""QC-R3M-19: Conservative SAbDab2 eligibility manifest.

Read-only inputs. Never marks instances training-approved.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"
SRC = ROOT / "data_curation/processed/sabdab2"
OUT = BASE / "32_sabdab2_eligibility_manifest.csv"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


instances = read(SRC / "sabdab2_full_instance_mapping.csv")
namespace = read(BASE / "15_antigen_namespace_all.csv")
triage = read(BASE / "28_mixed_partner_completeness_triage.csv")

assert len(instances) == 3391
assert len(namespace) == 5855
assert len(triage) == 644

triage_map = {r["instance"]: r for r in triage}
assert len(triage_map) == 644

by_instance = defaultdict(list)
for r in namespace:
    by_instance[r["instance"]].append(r)

instance_ids = [r["instance"] for r in instances]
assert len(set(instance_ids)) == 3391
assert set(by_instance) == set(instance_ids)
assert set(triage_map).issubset(set(instance_ids))

rows = []

for r in instances:
    inst = r["instance"]
    pdb = r["pdb_id"].lower()
    tokens = by_instance[inst]
    t = triage_map.get(inst)

    findings = Counter(x["namespace_finding"] for x in tokens)

    # Evidence flags are not final eligibility decisions.
    if pdb == "9dc3":
        priority = "COMPLEX_CHAIN_PROVENANCE_HOLD"
    elif t is not None and t["triage_status"] == (
        "PROTEIN_PRESENT_COMPONENT_UNRESOLVED"
    ):
        priority = "COMPONENT_PROVENANCE_HOLD"
    elif t is not None and t["triage_status"] == (
        "PROTEIN_PRESENT_NONPROTEIN_EXPLAINED"
    ):
        priority = "NONPROTEIN_EXPLAINED_CANDIDATE"
    elif findings["NAMESPACE_CONFLICT"] > 0:
        priority = "NAMESPACE_CONFLICT_REVIEW"
    elif findings["LABEL_ONLY"] > 0:
        priority = "LABEL_RECOVERY_REVIEW"
    elif findings["NO_PROTEIN_NAMESPACE_MATCH"] > 0:
        priority = "OTHER_UNRESOLVED_REVIEW"
    elif findings["AUTH_ONLY"] > 0:
        priority = "AUTH_PROVENANCE_REVIEW"
    else:
        priority = "NAMESPACE_CONCORDANT_CANDIDATE"

    rows.append({
        "instance": inst,
        "pdb_id": pdb,
        "source_structure_path": r.get(
            "source_structure_path", ""
        ),
        "original_antigen_tokens": r.get(
            "antigen_tokens", ""
        ),
        "legacy_antigen_mapping_status": r.get(
            "antigen_mapping_status", ""
        ),
        "namespace_findings_json": json.dumps(
            dict(findings), sort_keys=True
        ),
        "mixed_component_triage": (
            t["triage_status"] if t else "NOT_APPLICABLE"
        ),
        "qc_priority": priority,
        "nb_copy_identity_verified": "FALSE",
        "protein_partner_complete_verified": "FALSE",
        "residue_mapping_qc_verified": "FALSE",
        "contact_qc_verified": "FALSE",
        "training_approved": "FALSE",
    })

with OUT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

counts = Counter(r["qc_priority"] for r in rows)

print("===== QC-R3M-19 ELIGIBILITY MANIFEST =====")
print("Instances:", len(rows))
print("Unique PDB:", len(set(r["pdb_id"] for r in rows)))

print("\nQC PRIORITY (mutually exclusive):")
for status, count in counts.most_common():
    print(status, count)

print("\nCROSS-CHECK:")
print("9DC3 instances:", sum(
    r["pdb_id"] == "9dc3" for r in rows
))
print("Mixed-type explained instances:", sum(
    r["mixed_component_triage"] ==
    "PROTEIN_PRESENT_NONPROTEIN_EXPLAINED"
    for r in rows
))
print("Mixed-type unresolved instances:", sum(
    r["mixed_component_triage"] ==
    "PROTEIN_PRESENT_COMPONENT_UNRESOLVED"
    for r in rows
))
print("Training approved:", sum(
    r["training_approved"] == "TRUE" for r in rows
))
print("\nSAVED:", OUT)
