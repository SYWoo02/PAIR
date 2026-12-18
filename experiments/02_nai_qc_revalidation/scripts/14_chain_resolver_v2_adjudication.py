#!/usr/bin/env python3
"""QC-R3L: Conservative, permutation-invariant chain adjudication.

Consumes independently audited candidate sets.
Does not modify source mapping or approve training labels.
"""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
MAP = QC / "outputs/mapping_qc"

SOURCE = MAP / "08_chain_order_invariance_all.csv"
OUTPUT = MAP / "09_chain_resolver_v2_adjudication.csv"


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def clean(value):
    return str(value or "").strip()


def as_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return 0


records = load(SOURCE)
output = []

for r in records:
    instance = r["instance"]
    pdb = r["pdb_id"]

    legacy_status = clean(r.get("legacy_status"))
    preferred_count = as_int(r.get("preferred_count"))
    near_count = as_int(r.get("near_top_count"))

    candidates = sorted(set(
        json.loads(r.get("exact_top_labels_json") or "[]")
    ))

    if r.get("finding") in (
        "INVALID_VH",
        "STRUCTURE_MISSING",
        "NO_PROTEIN_CHAIN",
    ):
        decision = "INPUT_UNAVAILABLE"
        resolved = ""

    elif legacy_status == "MAPPED":
        if near_count > 1:
            decision = "AMBIGUOUS_CHAIN_COPY"
            resolved = ""
        elif not candidates:
            decision = "CANDIDATE_EVIDENCE_MISSING"
            resolved = ""
        else:
            decision = "MAPPED_CANDIDATE"
            resolved = candidates[0]

    elif preferred_count == 0:
        if near_count > 1:
            decision = "NO_AUTH_MATCH_AND_COPY_TIE"
        else:
            decision = "NO_AUTH_MATCH_REVIEW"
        resolved = ""

    elif near_count > 1:
        decision = "AMBIGUOUS_CHAIN_COPY"
        resolved = ""

    else:
        decision = legacy_status or "UNRESOLVED"
        resolved = ""

    output.append({
        "instance": instance,
        "pdb_id": pdb,
        "legacy_mapping_status": legacy_status,
        "legacy_selected_chain":
            clean(r.get("legacy_chain")),
        "resolver_v2_status": decision,
        "resolver_v2_chain": resolved,
        "exact_top_count": len(candidates),
        "near_top_count": near_count,
        "exact_top_candidates_json":
            json.dumps(candidates),
        "chain_identity_final_approved": "FALSE",
        "residue_mapping_final_approved": "FALSE",
        "partner_final_approved": "FALSE",
        "contact_final_approved": "FALSE",
        "training_eligible": "FALSE",
    })


fields = list(output[0])

with OUTPUT.open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(output)


print("===== QC-R3L CHAIN RESOLVER V2 =====")
print("Records:", len(output))

print("\nV2 STATUS:")
for status, count in Counter(
    r["resolver_v2_status"] for r in output
).most_common():
    print(status, count)

print("\nPREVIOUSLY MAPPED WITH CHANGED DECISION:")
changed = [
    r for r in output
    if r["legacy_mapping_status"] == "MAPPED"
    and r["resolver_v2_status"] != "MAPPED_CANDIDATE"
]

print(len(changed))
for r in changed[:20]:
    print(r["instance"], r["resolver_v2_status"])

print("\nAMBIGUOUS INSTANCES:")
ambiguous = [
    r for r in output
    if r["resolver_v2_status"] in (
        "AMBIGUOUS_CHAIN_COPY",
        "NO_AUTH_MATCH_AND_COPY_TIE"
    )
]

print("Count:", len(ambiguous))
print("By PDB:", dict(Counter(
    r["pdb_id"] for r in ambiguous
)))

print("\nSAVED:", OUTPUT)
