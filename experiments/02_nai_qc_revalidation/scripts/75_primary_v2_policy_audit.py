#!/usr/bin/env python3
"""QC-R3M-25F-1: Primary v2 policy reassessment.

Read-only analysis of existing QC outputs.
Does not grant new partner or training approvals.
Python 3.8 compatible.
"""
import csv
import json
from collections import Counter
from pathlib import Path

BASE = (
    Path(__file__).resolve().parents[1]
    / "outputs/mapping_qc"
)


def read_index(filename, expected):
    result = {}
    with (BASE / filename).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        for r in csv.DictReader(f):
            inst = r["instance"]
            if inst in result:
                raise RuntimeError(
                    "Duplicate instance: " + inst
                )
            result[inst] = r

    if len(result) != expected:
        raise RuntimeError(
            "{}: expected {}, got {}".format(
                filename, expected, len(result)
            )
        )
    return result


def write_csv(filename, rows, fields):
    path = BASE / filename
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path


def to_int(value):
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return 0


def to_float(value):
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return 0.0


final = read_index(
    "74_partner_final_adjudication.csv", 3314
)
ready = read_index(
    "69_unified_interface_partner_readiness.csv", 3391
)
vh_a = read_index(
    "64_initial_vh_completeness_screen.csv", 1730
)
vh_b = read_index(
    "58_expansion_vh_completeness_screen.csv", 1584
)
copy = read_index(
    "72_partner_ambiguity_resolution.csv", 605
)
source = read_index(
    "71_independent_partner_source_audit.csv", 3314
)

vh = dict(vh_a)
if set(vh) & set(vh_b):
    raise RuntimeError("VH group overlap")
vh.update(vh_b)

assert set(final) == set(vh)
assert set(final).issubset(ready)

FIELDS = [
    "instance",
    "pdb_id",
    "source_group",
    "primary_v1_status",
    "partner_v1_status",
    "source_chain_evidence_state",
    "partner_v2_review_type",
    "copy_resolution_class",
    "selected_contact_pairs_5A",
    "vh_mapped_fraction",
    "vh_screening_priority",
    "vh_unobserved_count",
    "vh_internal_unobserved_run",
    "vh_x_count",
    "vh_noncanonical_count",
    "interface_evidence_25D",
    "contact_pairs_5A",
    "v2_review_tier",
    "v2_pending_evidence",
    "v2_final_approval",
    "audit_version",
]

records = []

for inst in sorted(final):
    f = final[inst]
    r = ready[inst]
    v = vh[inst]
    c = copy.get(inst, {})
    s = source[inst]

    flags = set(filter(
        None,
        f["partner_decision_reasons"].split("|")
    ))

    fraction = to_float(v["vh_mapped_fraction"])
    x = to_int(v["vh_x_count"])
    nc = to_int(v["noncanonical_count"])
    unobserved = to_int(v["unobserved_count"])
    internal = to_int(
        v["longest_internal_unobserved_run"]
    )
    contacts = to_int(f["geometry_contact_pairs_5A"])

    if f["partner_provenance_25E"] == "PARTNER_APPROVED":
        partner_type = "PREVIOUSLY_APPROVED"

    elif "SOURCE_AUTH_TOKEN_MISMATCH" in flags:
        partner_type = "TOKEN_COMPONENT_REVIEW"

    elif "MULTICHAIN_ANTIGEN_REVIEW" in flags:
        partner_type = "MULTICHAIN_PARTNER_REVIEW"

    elif "SAME_ENTITY_COPY_PRESENT" in flags:
        partner_type = "COPY_AWARE_PARTNER_REVIEW"

    else:
        partner_type = "OTHER_PARTNER_REVIEW"

    pending = []

    if f["primary_v1_status"] == "HOLD":
        tier = "HOLD_EXISTING"

    elif f["primary_v1_status"] == "PRIMARY_V1":
        tier = "V1_FROZEN"

    elif x or nc or fraction < 0.50:
        tier = "V2_IDENTITY_OR_SEVERE_REVIEW"
        pending.append("RESIDUE_IDENTITY_OR_SEVERE_MAPPING")

    elif f["biological_partner_approved"] == "TRUE":
        if fraction >= 0.95 and contacts > 0:
            tier = "V2_PRIORITY_INTERFACE_REVIEW"
        else:
            tier = "V2_EXTENDED_INTERFACE_REVIEW"
        pending.append("INTERFACE_LOCAL_MISSINGNESS")

    elif contacts == 0:
        tier = "V2_GEOMETRY_REVIEW"
        pending.append("NO_OBSERVED_5A_CONTACT")

    elif partner_type == "TOKEN_COMPONENT_REVIEW":
        tier = "V2_TOKEN_COMPONENT_REVIEW"
        pending.append("TOKEN_BY_TOKEN_ENTITY_VALIDATION")

    elif partner_type == "MULTICHAIN_PARTNER_REVIEW":
        tier = "V2_MULTICHAIN_REVIEW"
        pending.append("MULTICHAIN_PARTNER_CONTEXT")

    elif partner_type == "COPY_AWARE_PARTNER_REVIEW":
        tier = "V2_COPY_REVIEW"
        pending.append("COPY_SPECIFIC_CONTACT_AND_ANNOTATION")

    else:
        tier = "V2_OTHER_PARTNER_REVIEW"
        pending.append("PARTNER_ANNOTATION_EVIDENCE")

    if unobserved and tier != "V1_FROZEN":
        pending.append("UNOBSERVED_LOCALIZATION")

    if internal >= 5:
        pending.append("LONG_INTERNAL_MISSING_SEGMENT")

    if (
        r["interface_evidence_state"] !=
        "OBSERVED_INTERFACE_GEOMETRY_SUPPORTED"
    ):
        pending.append("INTERFACE_EVIDENCE_REVIEW")

    if (
        s["source_chain_evidence_state"] !=
        "SOURCE_CHAIN_ENTITY_CONSISTENT"
    ):
        pending.append("SOURCE_CHAIN_CONFLICT")

    records.append({
        "instance": inst,
        "pdb_id": f["pdb_id"],
        "source_group": f["source_group"],
        "primary_v1_status": f["primary_v1_status"],
        "partner_v1_status": f["partner_provenance_25E"],
        "source_chain_evidence_state":
            s["source_chain_evidence_state"],
        "partner_v2_review_type": partner_type,
        "copy_resolution_class":
            c.get("resolution_class", ""),
        "selected_contact_pairs_5A":
            c.get("selected_total_contact_pairs_5A", ""),
        "vh_mapped_fraction": fraction,
        "vh_screening_priority": v["screening_priority"],
        "vh_unobserved_count": unobserved,
        "vh_internal_unobserved_run": internal,
        "vh_x_count": x,
        "vh_noncanonical_count": nc,
        "interface_evidence_25D":
            r["interface_evidence_state"],
        "contact_pairs_5A": contacts,
        "v2_review_tier": tier,
        "v2_pending_evidence":
            "|".join(dict.fromkeys(pending)),
        "v2_final_approval": "PENDING",
        "audit_version": "QC-R3M-25F-1",
    })

assert len(records) == 3314

priority = [
    r for r in records
    if r["v2_review_tier"] ==
    "V2_PRIORITY_INTERFACE_REVIEW"
]

all_path = write_csv(
    "75_primary_v2_policy_audit.csv", records, FIELDS
)
priority_path = write_csv(
    "75_v2_priority_interface_review.csv",
    priority, FIELDS
)

counts = Counter(r["v2_review_tier"] for r in records)
partner_types = Counter(
    r["partner_v2_review_type"] for r in records
)

report = {
    "audit": "QC-R3M-25F-1",
    "total": len(records),
    "v1_frozen": counts["V1_FROZEN"],
    "review_tiers": dict(counts),
    "partner_review_types": dict(partner_types),
    "priority_interface_review": len(priority),
    "new_partner_approvals": 0,
    "new_training_approvals": 0,
}

summary_path = BASE / "75_primary_v2_policy_summary.json"
summary_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("===== QC-R3M-25F-1 PRIMARY V2 POLICY AUDIT =====")
print("Total instances:", len(records))
print("Primary v1 preserved:", counts["V1_FROZEN"])

print("\nV2 REVIEW TIERS:")
for name, n in counts.most_common():
    print(name, n)

print("\nPARTNER REVIEW TYPES:")
for name, n in partner_types.most_common():
    print(name, n)

print("\nPRIORITY INTERFACE REVIEW:", len(priority))

print("\nSAVED:", all_path)
print("SAVED:", priority_path)
print("SAVED:", summary_path)
print("NEW APPROVALS: NONE")
