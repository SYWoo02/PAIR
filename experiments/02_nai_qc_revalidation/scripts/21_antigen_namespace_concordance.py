#!/usr/bin/env python3
"""QC-R3M-7: Compare legacy antigen resolution with namespace audit.

Diagnostic only. No automatic reassignment or label approval.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
BASE = QC / "outputs/mapping_qc"

SOURCE = BASE / "15_antigen_namespace_affected.csv"
OUTPUT = BASE / "17_antigen_namespace_concordance.csv"
SUMMARY = BASE / "18_antigen_namespace_concordance_summary.json"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


rows = read(SOURCE)
assert rows, "Empty namespace audit"

cross = Counter()
by_pdb = defaultdict(Counter)
by_instance = defaultdict(set)
discrepancies = []
output = []

for r in rows:
    legacy = r["legacy_resolution_status"]
    finding = r["namespace_finding"]
    pdb = r["pdb_id"]
    inst = r["instance"]

    label_hits = json.loads(r["label_protein_hits_json"])
    auth_hits = json.loads(r["auth_protein_hits_json"])

    cross[(legacy, finding)] += 1
    by_pdb[pdb][finding] += 1
    by_instance[inst].add(finding)

    legacy_label = r["legacy_label_chain"]

    if legacy == "PROTEIN_AUTH_MATCH":
        if not auth_hits:
            issue = "LEGACY_AUTH_MATCH_NOT_REPRODUCED"
        elif legacy_label not in auth_hits:
            issue = "LEGACY_SELECTED_CHAIN_NOT_IN_AUTH_HITS"
        else:
            issue = ""
    else:
        issue = ""

    if issue:
        discrepancies.append((inst, r["token"], issue))

    output.append({
        **r,
        "legacy_auth_reproduction_issue": issue,
        "namespace_review_required": (
            "TRUE" if finding in (
                "NAMESPACE_CONFLICT",
                "LABEL_ONLY",
                "NO_PROTEIN_NAMESPACE_MATCH",
                "STRUCTURE_AUDIT_ERROR",
            ) else "FALSE"
        ),
        "mapping_approved": "FALSE",
    })

with OUTPUT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(output[0]))
    writer.writeheader()
    writer.writerows(output)

summary = {
    "token_rows": len(rows),
    "pdb_count": len(by_pdb),
    "instance_count": len(by_instance),
    "cross_tab": [
        {
            "legacy_status": legacy,
            "namespace_finding": finding,
            "count": count,
        }
        for (legacy, finding), count in sorted(cross.items())
    ],
    "instance_counts_by_finding": {
        finding: len({
            r["instance"] for r in rows
            if r["namespace_finding"] == finding
        })
        for finding in sorted({
            r["namespace_finding"] for r in rows
        })
    },
    "pdb_counts_by_finding": {
        finding: len({
            r["pdb_id"] for r in rows
            if r["namespace_finding"] == finding
        })
        for finding in sorted({
            r["namespace_finding"] for r in rows
        })
    },
    "legacy_auth_reproduction_discrepancies": len(discrepancies),
    "partner_approved": False,
}

SUMMARY.write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("===== QC-R3M-7 CROSS TAB =====")

for (legacy, finding), count in sorted(cross.items()):
    print(f"{legacy:30} {finding:30} {count}")

print("\n===== AFFECTED INSTANCES BY FINDING =====")
for finding, count in summary["instance_counts_by_finding"].items():
    print(finding, count)

print("\n===== AFFECTED PDB BY FINDING =====")
for finding, count in summary["pdb_counts_by_finding"].items():
    print(finding, count)

print("\n===== TOP 15 CONFLICT PDB =====")
for pdb, count in Counter({
    pdb: c["NAMESPACE_CONFLICT"]
    for pdb, c in by_pdb.items()
}).most_common(15):
    if count:
        print(pdb, count)

print("\n===== LEGACY AUTH REPRODUCTION DISCREPANCIES =====")
print("Count:", len(discrepancies))
for item in discrepancies[:15]:
    print(*item)

print("\n===== CONFLICT EXAMPLES =====")
conflicts = [
    r for r in rows
    if r["namespace_finding"] == "NAMESPACE_CONFLICT"
]
for r in conflicts[:15]:
    print(
        r["instance"],
        "token:", r["token"],
        "legacy:", r["legacy_label_chain"],
        "label:", r["label_protein_hits_json"],
        "auth:", r["auth_protein_hits_json"],
    )

print("\nSAVED:", OUTPUT)
print("SAVED:", SUMMARY)
