#!/usr/bin/env python3
"""QC-R3M-5: Global SAbDab2 antigen token resolution audit.

Uses existing source QC artifacts.
No source modification, namespace reassignment or label approval.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "data_curation"
QC = ROOT / "experiments/02_nai_qc_revalidation"
OUT = QC / "outputs/mapping_qc"
OUT.mkdir(parents=True, exist_ok=True)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def clean(value):
    return str(value or "").strip()


def write(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


instance_path = (
    SRC / "processed/sabdab2/"
    "sabdab2_full_instance_mapping.csv"
)

token_path = (
    SRC / "reports/sabdab2/"
    "sabdab2_full_antigen_token_audit.csv"
)

instances = {}

for r in read(instance_path):
    inst = clean(r.get("instance"))
    if inst in instances:
        raise ValueError(f"Duplicate instance: {inst}")
    instances[inst] = r

tokens = defaultdict(list)
unmatched_token_instances = set()
token_status_counts = Counter()

for r in read(token_path):
    inst = clean(r.get("instance"))

    if inst not in instances:
        raise ValueError(
            f"Token audit has unknown instance: {inst}"
        )

    tokens[inst].append(r)

    status = clean(r.get("resolution_status"))
    token_status_counts[status] += 1

    if status not in (
        "PROTEIN_AUTH_MATCH",
        "PROTEIN_AUTH_BASE_MATCH_REVIEW",
    ):
        unmatched_token_instances.add(inst)


output = []

for inst, meta in sorted(instances.items()):
    rows = tokens.get(inst, [])

    statuses = Counter(
        clean(r.get("resolution_status"))
        for r in rows
    )

    unresolved = [
        {
            "token": clean(r.get("antigen_token")),
            "status": clean(r.get("resolution_status")),
        }
        for r in rows
        if clean(r.get("resolution_status"))
        not in (
            "PROTEIN_AUTH_MATCH",
            "PROTEIN_AUTH_BASE_MATCH_REVIEW",
        )
    ]

    if not clean(meta.get("antigen_tokens")):
        finding = "NO_ANTIGEN_TOKENS"
    elif not rows:
        finding = "TOKEN_AUDIT_MISSING"
    elif len(unresolved) == len(rows):
        finding = "ALL_TOKENS_UNRESOLVED"
    elif unresolved:
        finding = "PARTIAL_TOKEN_RESOLUTION"
    elif statuses.get(
        "PROTEIN_AUTH_BASE_MATCH_REVIEW", 0
    ):
        finding = "AUTH_BASE_FALLBACK_REVIEW"
    else:
        finding = "ALL_TOKENS_AUTH_EXACT"

    output.append({
        "instance": inst,
        "pdb_id": clean(meta.get("pdb_id")).lower(),
        "nanobody_mapping_status":
            clean(meta.get("nanobody_mapping_status")),
        "antigen_mapping_status":
            clean(meta.get("antigen_mapping_status")),
        "original_antigen_tokens":
            clean(meta.get("antigen_tokens")),
        "resolved_protein_chains":
            clean(meta.get("antigen_protein_chains")),
        "token_rows": len(rows),
        "resolution_status_counts_json":
            json.dumps(dict(statuses)),
        "unresolved_tokens_json":
            json.dumps(unresolved),
        "finding": finding,
        "namespace_independently_verified": "FALSE",
        "biological_partner_approved": "FALSE",
        "epitope_labels_approved": "FALSE",
    })


out = OUT / "14_global_antigen_token_resolution.csv"
write(out, output, list(output[0]))

affected = [
    r for r in output
    if r["finding"] != "ALL_TOKENS_AUTH_EXACT"
]

print("===== QC-R3M-5 GLOBAL ANTIGEN AUDIT =====")
print("Total instances:", len(output))
print("Total token audit rows:", sum(token_status_counts.values()))

print("\nTOKEN RESOLUTION STATUSES:")
for status, count in token_status_counts.most_common():
    print(status or "<EMPTY>", count)

print("\nINSTANCE FINDINGS:")
for finding, count in Counter(
    r["finding"] for r in output
).most_common():
    print(finding, count)

print("\nPDB WITH NON-EXACT TOKEN RESOLUTION:")
pdb_counts = Counter(
    r["pdb_id"] for r in affected
)

print("Affected PDB:", len(pdb_counts))

for pdb, count in pdb_counts.most_common(25):
    print(pdb, count)

print("\n9AXW CHECK:")
for r in output:
    if r["pdb_id"] == "9axw":
        print(
            r["instance"],
            r["finding"],
            r["resolution_status_counts_json"],
        )

print("\nSAVED:", out)
