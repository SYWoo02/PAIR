#!/usr/bin/env python3
"""
QC-R3M-25B-2: Primary VH Risk Triage.

Scope: 1708 provisional primary candidates.
Read-only analysis of previous QC outputs.

No biological partner approval.
No training eligibility changes.
Python 3.8 compatible.
"""

import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[3]

BASE = (
    ROOT / "experiments/02_nai_qc_revalidation"
    / "outputs/mapping_qc"
)


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        raise RuntimeError("No output rows")

    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def unique_index(rows, name):
    result = {}

    for row in rows:
        inst = row["instance"]

        if inst in result:
            raise RuntimeError(
                "Duplicate {}: {}".format(name, inst)
            )

        result[inst] = row

    return result


gate = unique_index(
    read_csv(
        BASE / "63_primary_v1_candidate_gate.csv"
    ),
    "gate"
)

vh = unique_index(
    read_csv(
        BASE / "64_initial_vh_completeness_screen.csv"
    ),
    "vh"
)

primary_ids = {
    inst for inst, row in gate.items()
    if row["candidate_gate"]
    == "PROVISIONAL_PRIMARY_POOL"
}

assert len(primary_ids) == 1708
assert primary_ids.issubset(set(vh))

results = []

for inst in sorted(primary_ids):
    g = gate[inst]
    v = vh[inst]

    fraction = float(v["vh_mapped_fraction"])
    x_count = int(v["vh_x_count"])
    noncanonical = int(v["noncanonical_count"])
    unobserved = int(v["unobserved_count"])

    internal_run = int(
        v["longest_internal_unobserved_run"]
    )

    flags = []

    if x_count:
        flags.append("UNKNOWN_VH_IDENTITY")

    if noncanonical:
        flags.append("NONCANONICAL_REFERENCE")

    if fraction < 0.50:
        flags.append("SEVERE_VH_INCOMPLETENESS")
    elif fraction < 0.95:
        flags.append("LOW_VH_COMPLETENESS")

    if unobserved:
        flags.append("VH_UNOBSERVED_PRESENT")

    if internal_run:
        flags.append("INTERNAL_UNOBSERVED_PRESENT")

    if internal_run >= 5:
        flags.append("LONG_INTERNAL_UNOBSERVED_RUN")

    # Priority is an exclusive screening class.
    # It is not a final inclusion/exclusion decision.
    if x_count or noncanonical:
        risk = "IDENTITY_HOLD_RECOMMENDED"

    elif fraction < 0.50:
        risk = "SEVERE_COMPLETENESS_HOLD_RECOMMENDED"

    elif fraction < 0.95:
        risk = "COMPLETENESS_LOCAL_REVIEW"

    elif unobserved:
        risk = "OBSERVATION_LOCAL_REVIEW"

    else:
        risk = "VH_MAPPING_CLEAR_CANDIDATE"

    if risk in (
        "IDENTITY_HOLD_RECOMMENDED",
        "SEVERE_COMPLETENESS_HOLD_RECOMMENDED",
    ):
        action = "HOLD_PENDING_VERIFICATION"

    elif risk in (
        "COMPLETENESS_LOCAL_REVIEW",
        "OBSERVATION_LOCAL_REVIEW",
    ):
        action = "CHECK_INTERFACE_LOCAL_MISSINGNESS"

    else:
        action = "PROCEED_TO_PARTNER_PROVENANCE"

    results.append({
        "instance": inst,
        "pdb_id": g["pdb_id"],
        "pair_instance_id": g["pair_instance_id"],

        "source_structure_path":
            g["source_structure_path"],

        "nanobody_label_chain":
            g["nanobody_label_chain"],

        "antigen_label_chains":
            g["antigen_label_chains"],

        "original_antigen_tokens":
            g["original_antigen_tokens"],

        "candidate_gate_25A":
            g["candidate_gate"],

        "vh_total": int(v["vh_total"]),
        "vh_mapped": int(v["vh_mapped"]),
        "vh_mapped_fraction": fraction,

        "vh_x_count": x_count,
        "noncanonical_count": noncanonical,
        "unobserved_count": unobserved,

        "longest_nonmapped_run":
            int(v["longest_nonmapped_run"]),

        "longest_internal_unobserved_run":
            internal_run,

        "nonmapped_spans": v["nonmapped_spans"],
        "unobserved_spans": v["unobserved_spans"],

        "screening_priority":
            v["screening_priority"],

        "vh_risk_class": risk,
        "recommended_next_action": action,
        "vh_risk_flags": "|".join(flags),

        "interface_local_risk_verified": "FALSE",
        "biological_partner_approved": "FALSE",
        "training_eligible": "FALSE",

        "audit_version": "QC-R3M-25B-2",
    })


assert len(results) == 1708

risk_counts = Counter(
    r["vh_risk_class"] for r in results
)

action_counts = Counter(
    r["recommended_next_action"] for r in results
)

priority = [
    r for r in results
    if r["vh_risk_class"] in (
        "IDENTITY_HOLD_RECOMMENDED",
        "SEVERE_COMPLETENESS_HOLD_RECOMMENDED",
        "COMPLETENESS_LOCAL_REVIEW",
    )
]

out1 = BASE / "65_primary_vh_risk_triage.csv"
out2 = BASE / "65_primary_vh_priority_review.csv"
out3 = BASE / "65_primary_vh_risk_summary.json"

write_csv(out1, results)

if priority:
    write_csv(out2, priority)
else:
    # Still create a header-only file.
    with out2.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0].keys())
        )
        writer.writeheader()

summary = {
    "audit": "QC-R3M-25B-2",
    "primary_pool": 1708,
    "unique_pdb": len({
        r["pdb_id"] for r in results
    }),
    "risk_classes": dict(risk_counts),
    "recommended_actions": dict(action_counts),
    "priority_review_instances": len(priority),
    "identity_review_instances": sum(
        r["noncanonical_count"] > 0
        or r["vh_x_count"] > 0
        for r in results
    ),
    "below_95_percent": sum(
        r["vh_mapped_fraction"] < 0.95
        for r in results
    ),
    "below_50_percent": sum(
        r["vh_mapped_fraction"] < 0.50
        for r in results
    ),
    "with_internal_unobserved": sum(
        r["longest_internal_unobserved_run"] > 0
        for r in results
    ),
    "with_long_internal_unobserved": sum(
        r["longest_internal_unobserved_run"] >= 5
        for r in results
    ),
    "final_gate_changed": False,
    "training_approvals": 0,
}

out3.write_text(
    json.dumps(
        summary, indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("===== QC-R3M-25B-2 PRIMARY VH RISK TRIAGE =====")
print("Primary instances:", len(results))
print("Unique PDB:", summary["unique_pdb"])

print("\nRISK CLASSES:")
for name, count in risk_counts.most_common():
    print(name, count)

print("\nRECOMMENDED ACTIONS:")
for name, count in action_counts.most_common():
    print(name, count)

print("\nADDITIONAL RISK STATISTICS:")
for name in (
    "priority_review_instances",
    "identity_review_instances",
    "below_95_percent",
    "below_50_percent",
    "with_internal_unobserved",
    "with_long_internal_unobserved",
):
    print(name, summary[name])

print("\nHOLD RECOMMENDATIONS:")
for r in results:
    if r["recommended_next_action"] == (
        "HOLD_PENDING_VERIFICATION"
    ):
        print(
            r["instance"],
            r["vh_risk_class"],
            "VH:", r["vh_mapped"], "/", r["vh_total"],
            "X:", r["vh_x_count"],
            "NONCANONICAL:", r["noncanonical_count"]
        )

print("\nSAVED:", out1)
print("SAVED:", out2)
print("SAVED:", out3)
print("TRAINING APPROVAL CHANGES: NONE")
