#!/usr/bin/env python3
"""QC-R3M-22C: Residue readiness exceptions and NB holds.

Read-only audit. No approval or source modifications.
"""

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = (
    ROOT / "experiments/02_nai_qc_revalidation/"
    "outputs/mapping_qc"
)

RESIDUE = BASE / "38_residue_mapping_integrity.csv"
RESOLVER = BASE / "09_chain_resolver_v2_adjudication.csv"

OUT = BASE / "39_residue_readiness_exceptions.csv"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def unique_index(rows):
    result = {}
    for r in rows:
        key = r["instance"].strip()
        if key in result:
            raise ValueError("Duplicate instance: " + key)
        result[key] = r
    return result


residue = unique_index(read(RESIDUE))
resolver = unique_index(read(RESOLVER))

assert len(residue) == 3391
assert len(resolver) == 3391
assert set(residue) == set(resolver)

NB_HOLD = {
    "NO_AUTH_MATCH_AND_COPY_TIE",
    "NO_AUTH_MATCH_REVIEW",
}

print("===== QC-R3M-22C READINESS CROSSCHECK =====")

cross = Counter()

for inst, r in residue.items():
    v = resolver[inst]
    cross[
        (
            r["residue_qc_readiness"],
            v["resolver_v2_status"]
        )
    ] += 1

print("\nREADINESS x RESOLVER STATUS:")
for (readiness, status), n in sorted(cross.items()):
    print(f"{readiness:34} {status:32} {n}")

print("\n===== NB HOLD COVERAGE =====")

holds = [
    (inst, residue[inst], v)
    for inst, v in resolver.items()
    if v["resolver_v2_status"] in NB_HOLD
]

assert len(holds) == 68

print("Total NB holds:", len(holds))

for readiness, n in Counter(
    r["residue_qc_readiness"]
    for _, r, _ in holds
).most_common():
    print(readiness, n)

print("\n===== MISSING OR NO MAPPED RESIDUES =====")

exception_statuses = {
    "MISSING_RESIDUE_RECORDS",
    "NO_MAPPED_RESIDUES",
}

exceptions = []

for inst, r in sorted(residue.items()):
    if r["residue_qc_readiness"] not in exception_statuses:
        continue

    v = resolver[inst]
    item = {
        "instance": inst,
        "pdb_id": r["pdb_id"],
        "readiness": r["residue_qc_readiness"],
        "nb_resolver_status": v["resolver_v2_status"],
        "nb_rows": r["nb_rows"],
        "ag_rows": r["ag_rows"],
        "nb_mapped": r["nb_mapped"],
        "ag_mapped": r["ag_mapped"],
        "nb_unobserved": r["nb_unobserved"],
        "ag_unobserved": r["ag_unobserved"],
        "antigen_qc_priority": r["antigen_qc_priority"],
        "review_required": "TRUE",
        "training_approved": "FALSE",
    }
    exceptions.append(item)

    print(
        inst,
        "readiness:", item["readiness"],
        "NB resolver:", item["nb_resolver_status"],
        "NB rows/mapped:",
        item["nb_rows"], item["nb_mapped"],
        "AG rows/mapped:",
        item["ag_rows"], item["ag_mapped"],
        "AG priority:", item["antigen_qc_priority"]
    )

assert len(exceptions) == 11, len(exceptions)

with OUT.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(
        f, fieldnames=list(exceptions[0])
    )
    w.writeheader()
    w.writerows(exceptions)

print("\n===== RESIDUE CANDIDATES BY AG PRIORITY =====")

candidates = [
    r for r in residue.values()
    if r["residue_qc_readiness"]
    == "RESIDUE_QC_CANDIDATE"
]

for priority, n in Counter(
    r["antigen_qc_priority"]
    for r in candidates
).most_common():
    print(priority, n)

print("\nSUMMARY:")
print("Residue QC candidates:", len(candidates))
print("NB holds:", len(holds))
print("Missing/no-mapped cases:", len(exceptions))
print("Training approvals changed: 0")
print("SAVED:", OUT)
