#!/usr/bin/env python3
"""QC-R3M-9: Global antigen namespace risk audit.

Read-only analysis of existing namespace audit outputs.
No partner reassignment or training-label approval.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
BASE = QC / "outputs/mapping_qc"

ALL = BASE / "15_antigen_namespace_all.csv"
AFFECTED = BASE / "15_antigen_namespace_affected.csv"

OUT = BASE / "19_global_antigen_instance_risk.csv"
DETAIL = BASE / "20_global_namespace_conflict_details.csv"
SUMMARY = BASE / "21_global_namespace_risk_summary.json"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if not rows:
        raise ValueError("No rows")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


all_rows = read(ALL)
affected_rows = read(AFFECTED)

assert len(all_rows) == 5855, len(all_rows)

# Check that previously audited rows are reproduced exactly.
def signature(r):
    return (
        r["instance"],
        r["pdb_id"],
        r["token"],
        r["legacy_resolution_status"],
        r["legacy_label_chain"],
        r["label_protein_hits_json"],
        r["auth_protein_hits_json"],
        r["label_observed"],
        r["namespace_finding"],
        r["audit_error"],
    )


all_signatures = Counter(map(signature, all_rows))
affected_signatures = Counter(map(signature, affected_rows))
missing_from_all = affected_signatures - all_signatures

if missing_from_all:
    raise AssertionError(
        "Affected-scope results differ from full audit: "
        + repr(list(missing_from_all.items())[:5])
    )


by_instance = defaultdict(list)
by_pdb = defaultdict(list)

for r in all_rows:
    by_instance[r["instance"]].append(r)
    by_pdb[r["pdb_id"]].append(r)

assert len(by_instance) == 3391, len(by_instance)
assert len(by_pdb) == 1838, len(by_pdb)

status_counts = Counter(
    r["namespace_finding"] for r in all_rows
)

expected = {
    "BOTH_SAME": 3235,
    "AUTH_ONLY": 394,
    "NAMESPACE_CONFLICT": 1096,
    "LABEL_ONLY": 89,
    "NO_PROTEIN_NAMESPACE_MATCH": 1041,
}

assert dict(status_counts) == expected, status_counts

conflicts = [
    r for r in all_rows
    if r["namespace_finding"] == "NAMESPACE_CONFLICT"
]

conflict_details = []

for r in conflicts:
    label_hits = json.loads(
        r["label_protein_hits_json"]
    )
    auth_hits = json.loads(
        r["auth_protein_hits_json"]
    )

    label_observed = (
        r["label_observed"].upper() == "TRUE"
    )

    conflict_details.append({
        "instance": r["instance"],
        "pdb_id": r["pdb_id"],
        "token": r["token"],
        "legacy_label_chain":
            r["legacy_label_chain"],
        "label_candidates_json":
            json.dumps(label_hits),
        "auth_candidates_json":
            json.dumps(auth_hits),
        "label_observed": str(
            label_observed
        ).upper(),
        "auth_candidate_count": len(auth_hits),
        "review_priority": (
            "OBSERVED_NAMESPACE_CONFLICT"
            if label_observed
            else "UNOBSERVED_LABEL_CANDIDATE_REVIEW"
        ),
        "partner_identity_approved": "FALSE",
    })

write(DETAIL, conflict_details)

instance_rows = []

for instance, rows in sorted(by_instance.items()):
    counts = Counter(
        r["namespace_finding"] for r in rows
    )

    observed_conflicts = sum(
        r["namespace_finding"] == "NAMESPACE_CONFLICT"
        and r["label_observed"] == "TRUE"
        for r in rows
    )

    if counts["NAMESPACE_CONFLICT"]:
        finding = "NAMESPACE_CONFLICT_REVIEW"
    elif counts["LABEL_ONLY"]:
        finding = "LABEL_RECOVERY_CANDIDATE_REVIEW"
    elif counts["NO_PROTEIN_NAMESPACE_MATCH"]:
        finding = "UNRESOLVED_COMPONENT_REVIEW"
    elif counts["AUTH_ONLY"]:
        finding = "AUTH_ONLY_PROVENANCE_REVIEW"
    else:
        finding = "NAMESPACE_CONCORDANT_CANDIDATE"

    instance_rows.append({
        "instance": instance,
        "pdb_id": rows[0]["pdb_id"],
        "token_count": len(rows),
        "both_same_count": counts["BOTH_SAME"],
        "auth_only_count": counts["AUTH_ONLY"],
        "label_only_count": counts["LABEL_ONLY"],
        "conflict_count": counts["NAMESPACE_CONFLICT"],
        "observed_conflict_count":
            observed_conflicts,
        "unresolved_count":
            counts["NO_PROTEIN_NAMESPACE_MATCH"],
        "namespace_risk_status": finding,
        "partner_identity_approved": "FALSE",
        "epitope_labels_approved": "FALSE",
    })

write(OUT, instance_rows)

finding_counts = Counter(
    r["namespace_risk_status"]
    for r in instance_rows
)

conflict_pdb = Counter(
    r["pdb_id"] for r in conflicts
)

conflict_instances = {
    r["instance"] for r in conflicts
}

observed_conflicts = sum(
    r["label_observed"] == "TRUE"
    for r in conflicts
)

summary = {
    "total_instances": len(by_instance),
    "total_pdb": len(by_pdb),
    "total_tokens": len(all_rows),
    "affected_scope_reproduced": True,
    "token_status_counts": dict(status_counts),
    "instance_risk_counts": dict(finding_counts),
    "conflict_token_count": len(conflicts),
    "conflict_instance_count":
        len(conflict_instances),
    "conflict_pdb_count": len(conflict_pdb),
    "observed_label_conflicts":
        observed_conflicts,
    "unobserved_label_conflicts":
        len(conflicts) - observed_conflicts,
    "partner_approved": False,
}

SUMMARY.write_text(
    json.dumps(
        summary, indent=2, ensure_ascii=False
    ),
    encoding="utf-8"
)

print("===== QC-R3M-9 GLOBAL NAMESPACE RISK =====")
print("PDB:", len(by_pdb))
print("Instances:", len(by_instance))
print("Tokens:", len(all_rows))
print("Affected scope reproduction: PASS")

print("\nTOKEN STATUS:")
for k, v in status_counts.most_common():
    print(k, v)

print("\nINSTANCE RISK:")
for k, v in finding_counts.most_common():
    print(k, v)

print("\nCONFLICT COVERAGE:")
print("Conflict tokens:", len(conflicts))
print("Conflict instances:", len(conflict_instances))
print("Conflict PDB:", len(conflict_pdb))
print("Observed label conflicts:", observed_conflicts)
print(
    "Unobserved label conflicts:",
    len(conflicts) - observed_conflicts
)

print("\nTOP 20 CONFLICT PDB:")
for pdb, count in conflict_pdb.most_common(20):
    print(pdb, count)

print("\nSAVED:", OUT)
print("SAVED:", DETAIL)
print("SAVED:", SUMMARY)
