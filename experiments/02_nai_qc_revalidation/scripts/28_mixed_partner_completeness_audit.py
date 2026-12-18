#!/usr/bin/env python3
"""QC-R3M-15: Mixed antigen partner completeness triage.

Token-level QC aggregation only.
No biological partner approval or label generation.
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

def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

entity_rows = read(
    BASE / "26_mixed_antigen_entity_audit.csv"
)

all_tokens = read(
    BASE / "15_antigen_namespace_all.csv"
)

metadata = {
    r["instance"]: r
    for r in read(
        SRC / "processed/sabdab2/"
        "sabdab2_full_instance_mapping.csv"
    )
}

by_instance = defaultdict(list)
for r in entity_rows:
    by_instance[r["instance"]].append(r)

all_by_instance = defaultdict(list)
for r in all_tokens:
    all_by_instance[r["instance"]].append(r)

assert len(entity_rows) == 1023
assert len(by_instance) == 644

result = []

for inst, unresolved in sorted(by_instance.items()):
    meta = metadata[inst]
    tokens = all_by_instance[inst]

    mapped = [
        r for r in tokens
        if r["legacy_resolution_status"]
        == "PROTEIN_AUTH_MATCH"
    ]

    nonprotein = [
        r for r in unresolved
        if r["entity_finding"]
        == "NONPROTEIN_ONLY"
    ]

    no_match = [
        r for r in unresolved
        if r["entity_finding"]
        == "NO_ENTITY_MATCH"
    ]

    other = [
        r for r in unresolved
        if r["entity_finding"] not in (
            "NONPROTEIN_ONLY",
            "NO_ENTITY_MATCH",
        )
    ]

    if other:
        status = "OTHER_ENTITY_EVIDENCE_REVIEW"
    elif not mapped:
        status = "NO_MAPPED_PROTEIN_PARTNER"
    elif no_match:
        status = "PROTEIN_PRESENT_COMPONENT_UNRESOLVED"
    elif len(nonprotein) == len(unresolved):
        status = "PROTEIN_PRESENT_NONPROTEIN_EXPLAINED"
    else:
        status = "INCOMPLETE_EVIDENCE_REVIEW"

    result.append({
        "instance": inst,
        "pdb_id": meta["pdb_id"],
        "original_antigen_tokens":
            meta["antigen_tokens"],
        "legacy_antigen_mapping_status":
            meta["antigen_mapping_status"],
        "mapped_protein_token_count":
            len(mapped),
        "mapped_protein_chains":
            meta["antigen_protein_chains"],
        "nonprotein_candidate_token_count":
            len(nonprotein),
        "no_entity_match_token_count":
            len(no_match),
        "other_entity_evidence_token_count":
            len(other),
        "unresolved_token_count":
            len(unresolved),
        "unresolved_token_details_json":
            json.dumps([
                {
                    "token": r["antigen_token"],
                    "finding": r["entity_finding"],
                }
                for r in unresolved
            ], ensure_ascii=False),
        "triage_status": status,
        "protein_partner_complete_verified": "FALSE",
        "namespace_provenance_verified": "FALSE",
        "biological_partner_verified": "FALSE",
        "contact_labels_approved": "FALSE",
    })

out = BASE / "28_mixed_partner_completeness_triage.csv"
write(out, result)

counts = Counter(
    r["triage_status"] for r in result
)

print("===== QC-R3M-15 PARTNER COMPLETENESS =====")
print("Instances:", len(result))
print("Unique PDB:", len({
    r["pdb_id"] for r in result
}))

print("\nINSTANCE TRIAGE:")
for status, n in counts.most_common():
    print(status, n)

print("\nNO MAPPED PROTEIN PARTNER:")
for r in result:
    if r["triage_status"] == "NO_MAPPED_PROTEIN_PARTNER":
        print(
            r["instance"],
            r["original_antigen_tokens"],
            r["unresolved_token_details_json"]
        )

print("\nCOMPONENT UNRESOLVED EXAMPLES:")
shown = 0
for r in result:
    if r["triage_status"] != \
       "PROTEIN_PRESENT_COMPONENT_UNRESOLVED":
        continue
    print(
        r["instance"],
        r["unresolved_token_details_json"]
    )
    shown += 1
    if shown >= 15:
        break

print("\nSAVED:", out)
