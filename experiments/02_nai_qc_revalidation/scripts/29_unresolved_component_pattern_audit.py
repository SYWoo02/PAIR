#!/usr/bin/env python3
"""QC-R3M-16: Pattern audit of unresolved mixed antigen tokens.

Uses existing QC results. Does not modify source mappings.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
BASE = QC / "outputs/mapping_qc"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


triage = read(
    BASE / "28_mixed_partner_completeness_triage.csv"
)
entities = read(
    BASE / "26_mixed_antigen_entity_audit.csv"
)

review = {
    r["instance"]: r
    for r in triage
    if r["triage_status"]
    == "PROTEIN_PRESENT_COMPONENT_UNRESOLVED"
}

assert len(review) == 76, len(review)

targets = [
    r for r in entities
    if r["instance"] in review
    and r["entity_finding"] == "NO_ENTITY_MATCH"
]

assert len(targets) == 145, len(targets)

by_pdb = defaultdict(list)
by_instance = defaultdict(list)

for r in targets:
    by_pdb[r["pdb_id"]].append(r)
    by_instance[r["instance"]].append(r)

assert set(by_instance) == set(review)

length_counts = Counter(
    len(r["antigen_token"]) for r in targets
)

token_counts = Counter(
    r["antigen_token"] for r in targets
)

type_counts = Counter(
    r["original_antigen_type"] for r in targets
)

summary_rows = []

for pdb, rows in sorted(
    by_pdb.items(),
    key=lambda item: (-len(item[1]), item[0])
):
    instances = sorted({
        r["instance"] for r in rows
    })
    tokens = sorted({
        r["antigen_token"] for r in rows
    })

    summary_rows.append({
        "pdb_id": pdb,
        "unresolved_token_records": len(rows),
        "affected_instances": len(instances),
        "unique_tokens": len(tokens),
        "tokens_json": json.dumps(
            tokens, ensure_ascii=False
        ),
        "instances_json": json.dumps(
            instances, ensure_ascii=False
        ),
        "provenance_verified": "FALSE",
        "partner_approved": "FALSE",
    })

out = BASE / "29_unresolved_component_pdb_summary.csv"

with out.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(summary_rows[0])
    )
    writer.writeheader()
    writer.writerows(summary_rows)

print("===== QC-R3M-16 UNRESOLVED COMPONENT PATTERNS =====")
print("Unresolved token records:", len(targets))
print("Affected instances:", len(by_instance))
print("Affected PDB:", len(by_pdb))

print("\nTOKEN LENGTH DISTRIBUTION:")
for length, count in sorted(length_counts.items()):
    print(f"Length {length}: {count}")

print("\nTOP 20 TOKEN VALUES:")
for token, count in token_counts.most_common(20):
    print(repr(token), count)

print("\nORIGINAL ANTIGEN TYPE:")
for name, count in type_counts.most_common(15):
    print(repr(name), count)

print("\nTOP 20 PDB:")
for r in summary_rows[:20]:
    print(
        r["pdb_id"],
        "token_records:", r["unresolved_token_records"],
        "instances:", r["affected_instances"],
        "tokens:", r["tokens_json"],
    )

print("\nSAVED:", out)
