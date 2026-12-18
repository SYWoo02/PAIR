#!/usr/bin/env python3
"""QC-R3M: Remaining NB and 9AXW antigen exception triage.

Uses existing QC outputs; read-only source access.
No mapping correction or label approval.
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
        yield from csv.DictReader(f)


def clean(value):
    return str(value or "").strip()


def write(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


# 1. Unresolved NB instances outside the 62 alignment ties.
resolver = list(read(
    OUT / "09_chain_resolver_v2_adjudication.csv"
))

remaining = [
    r for r in resolver
    if r["resolver_v2_status"] == "NO_AUTH_MATCH_REVIEW"
]

assert len(remaining) == 6, (
    f"Unexpected remaining NB count: {len(remaining)}"
)

print("===== REMAINING 6 NB INSTANCES =====")

for r in remaining:
    print(
        r["instance"],
        "PDB:", r["pdb_id"],
        "legacy chain:", r["legacy_selected_chain"],
        "exact top:", r["exact_top_count"],
        "near top:", r["near_top_count"],
    )


# 2. 9AXW original antigen annotations.
instance_path = (
    SRC / "processed/sabdab2/"
    "sabdab2_full_instance_mapping.csv"
)

instances = [
    r for r in read(instance_path)
    if r["pdb_id"].lower() == "9axw"
]

print("\n===== 9AXW INSTANCE METADATA =====")
print("Instances:", len(instances))

# 3. Original antigen token resolution audit.
token_path = (
    SRC / "reports/sabdab2/"
    "sabdab2_full_antigen_token_audit.csv"
)

tokens = defaultdict(list)

for r in read(token_path):
    if r["instance"] in {
        x["instance"] for x in instances
    }:
        tokens[r["instance"]].append(r)

records = []

for r in instances:
    inst = r["instance"]
    token_rows = tokens.get(inst, [])

    statuses = Counter(
        x.get("resolution_status", "")
        for x in token_rows
    )

    if not clean(r.get("antigen_tokens")):
        finding = "ORIGINAL_ANTIGEN_TOKENS_EMPTY"
    elif not token_rows:
        finding = "TOKEN_AUDIT_RECORD_MISSING"
    elif all(
        not clean(x.get("original_label_chain"))
        for x in token_rows
    ):
        finding = "ALL_ANTIGEN_TOKENS_UNRESOLVED"
    else:
        finding = "PARTIAL_OR_RESOLVED_TOKEN_EVIDENCE"

    records.append({
        "instance": inst,
        "pdb_id": r["pdb_id"],
        "original_hchain": r["sabdab2_hchain"],
        "nanobody_label_chain":
            r["nanobody_label_chain"],
        "antigen_tokens": r["antigen_tokens"],
        "antigen_mapping_status":
            r["antigen_mapping_status"],
        "antigen_protein_chains":
            r["antigen_protein_chains"],
        "token_resolution_counts_json":
            json.dumps(dict(statuses)),
        "token_evidence_json":
            json.dumps(token_rows, ensure_ascii=False),
        "finding": finding,
        "antigen_partner_verified": "FALSE",
        "epitope_labels_approved": "FALSE",
    })

output = OUT / "10_9axw_antigen_mapping_triage.csv"
fields = [
    "instance", "pdb_id", "original_hchain",
    "nanobody_label_chain", "antigen_tokens",
    "antigen_mapping_status",
    "antigen_protein_chains",
    "token_resolution_counts_json",
    "token_evidence_json", "finding",
    "antigen_partner_verified",
    "epitope_labels_approved",
]

write(output, records, fields)

print("\n===== 9AXW ANTIGEN TRIAGE =====")

for r in records:
    print(
        r["instance"],
        "tokens:", repr(r["antigen_tokens"]),
        "AG status:", r["antigen_mapping_status"],
        "resolution:", r["token_resolution_counts_json"],
        "finding:", r["finding"],
    )

print("\nSUMMARY:")
print(dict(Counter(r["finding"] for r in records)))
print("\nSAVED:", output)
