#!/usr/bin/env python3
"""
QC-R3M-25E-1: Full Partner Provenance Screening.

Scope:
  3314 residue-QC instances
  77 out-of-scope instances excluded

This is evidence-based screening, NOT biological
partner approval or independent mmCIF verification.

Read-only inputs. Python 3.8 compatible.
"""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = (
    ROOT / "experiments/02_nai_qc_revalidation"
    / "outputs/mapping_qc"
)

OUT_FULL = BASE / "70_full_partner_provenance_screen.csv"
OUT_QUEUE = BASE / "71_partner_resolution_priority_queue.csv"
OUT_SUMMARY = BASE / "70_partner_screen_summary.json"


def read_index(filename, expected):
    path = BASE / filename
    result = {}

    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        for row in csv.DictReader(f):
            inst = row["instance"]

            if inst in result:
                raise RuntimeError(
                    "Duplicate instance in {}: {}".format(
                        filename, inst
                    )
                )

            result[inst] = row

    if len(result) != expected:
        raise RuntimeError(
            "{} expected {} got {}".format(
                filename, expected, len(result)
            )
        )

    return result


def valid(value):
    return str(value or "").strip() not in (
        "", ".", "?", "[]", "{}", "None"
    )


def truthy(value):
    text = str(value or "").strip()

    return text not in (
        "", ".", "?", "0", "FALSE", "False",
        "false", "[]", "{}", "None"
    )


def integer(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return 0


def write_csv(path, rows, fields):
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)


gate = read_index(
    "63_primary_v1_candidate_gate.csv", 3391
)
readiness = read_index(
    "69_unified_interface_partner_readiness.csv",
    3391
)
namespace = read_index(
    "59_namespace_instance_inventory.csv", 683
)
tokens = read_index(
    "60_namespace_token_reconciliation.csv",
    683
)

if set(gate) != set(readiness):
    raise RuntimeError(
        "63 and 69 instance sets do not match"
    )

if set(namespace) != set(tokens):
    raise RuntimeError(
        "59 and 60 instance sets do not match"
    )

target = {
    inst for inst, r in readiness.items()
    if r["readiness_status"] != "OUT_OF_SCOPE_HOLD"
}

if len(target) != 3314:
    raise RuntimeError(
        "Expected 3314 QC instances, got {}".format(
            len(target)
        )
    )

if not set(namespace).issubset(target):
    raise RuntimeError(
        "Namespace instances outside QC target"
    )

FIELDS = [
    "instance",
    "pdb_id",
    "source_group",
    "source_structure_path",
    "nanobody_label_chain",
    "nanobody_auth_chain",
    "original_antigen_tokens",
    "antigen_label_chains",
    "antigen_auth_chains",
    "antigen_entity_ids",
    "antigen_mapped_residue_records",
    "geometry_contact_pairs_5A",
    "qc_readiness_25D",
    "namespace_inventory_status",
    "token_reconciliation_status",
    "auth_label_relation_verified",
    "same_entity_alternatives",
    "multiple_ag_entities",
    "partner_provenance_class",
    "partner_review_priority",
    "partner_review_reasons",
    "source_annotation_crosscheck",
    "independent_mmcif_crosscheck",
    "biological_partner_approved",
    "training_eligible",
    "audit_version",
]

records = []

for inst in sorted(target):
    g = gate[inst]
    r = readiness[inst]
    ns = namespace.get(inst, {})
    tok = tokens.get(inst, {})

    reasons = []

    required = (
        "source_structure_path",
        "nanobody_label_chain",
        "nanobody_auth_chain",
        "original_antigen_tokens",
        "antigen_label_chains",
        "antigen_auth_chains",
        "antigen_entity_ids",
    )

    missing_fields = [
        field for field in required
        if not valid(g.get(field))
    ]

    if missing_fields:
        reasons.append(
            "MISSING_FIELDS:" + ",".join(missing_fields)
        )

    if integer(
        g.get("antigen_mapped_residue_records")
    ) == 0:
        reasons.append("NO_MAPPED_ANTIGEN_RESIDUES")

    if r["readiness_status"] == "HOLD":
        reasons.append("EXISTING_STRUCTURAL_OR_IDENTITY_HOLD")

    if r["interface_evidence_state"] != (
        "OBSERVED_INTERFACE_GEOMETRY_SUPPORTED"
    ):
        reasons.append("INTERFACE_EVIDENCE_REVIEW")

    copy_alternative = truthy(
        tok.get("same_entity_alternatives")
    )
    multi_entity = truthy(
        tok.get("multiple_ag_entities")
    )

    if copy_alternative:
        reasons.append("SAME_ENTITY_COPY_ALTERNATIVE")

    if multi_entity:
        reasons.append("MULTIPLE_ANTIGEN_ENTITIES")

    token_status = tok.get(
        "token_reconciliation_status", ""
    )

    if ns and token_status != (
        "EXACT_UNIQUE_AUTH_MATCH"
    ):
        reasons.append(
            "ANTIGEN_TOKEN_NAMESPACE_EXCEPTION"
        )

    # These are source-derived screening categories,
    # not final biological partner confirmations.
    if missing_fields or (
        "NO_MAPPED_ANTIGEN_RESIDUES" in reasons
    ):
        partner_class = "CHAIN_MAPPING_REVIEW"
        priority = "P0"

    elif (
        "ANTIGEN_TOKEN_NAMESPACE_EXCEPTION" in reasons
    ):
        partner_class = "TOKEN_NAMESPACE_REVIEW"
        priority = "P0"

    elif copy_alternative or multi_entity:
        partner_class = "COPY_OR_MULTI_ENTITY_REVIEW"
        priority = "P1"

    elif ns:
        partner_class = "NAMESPACE_RECONCILED_CANDIDATE"
        priority = "P2"

    else:
        partner_class = "ANNOTATED_CHAIN_CANDIDATE"
        priority = "P2"

    # Existing structural holds still need to be
    # recorded, but are not approved by this process.
    if r["readiness_status"] == "HOLD":
        reasons.append("NOT_ELIGIBLE_FOR_CURRENT_PRIMARY")

    # The prior 60 audit provides a namespace/token
    # consistency finding only for its 683 instances.
    annotation_check = (
        token_status if ns
        else "NOT_IN_60_TOKEN_RECONCILIATION"
    )

    # Critical: no independent mmCIF structural
    # partner-selection validation occurs in 70.
    records.append({
        "instance": inst,
        "pdb_id": g["pdb_id"],
        "source_group": g["source_group"],
        "source_structure_path":
            g["source_structure_path"],
        "nanobody_label_chain":
            g["nanobody_label_chain"],
        "nanobody_auth_chain":
            g["nanobody_auth_chain"],
        "original_antigen_tokens":
            g["original_antigen_tokens"],
        "antigen_label_chains":
            g["antigen_label_chains"],
        "antigen_auth_chains":
            g["antigen_auth_chains"],
        "antigen_entity_ids":
            g["antigen_entity_ids"],
        "antigen_mapped_residue_records":
            g["antigen_mapped_residue_records"],
        "geometry_contact_pairs_5A":
            r["contact_pairs_5A"],
        "qc_readiness_25D":
            r["readiness_status"],
        "namespace_inventory_status":
            ns.get("namespace_inventory_status", ""),
        "token_reconciliation_status":
            token_status,
        "auth_label_relation_verified":
            tok.get(
                "auth_label_relation_verified", ""
            ),
        "same_entity_alternatives":
            tok.get("same_entity_alternatives", ""),
        "multiple_ag_entities":
            tok.get("multiple_ag_entities", ""),
        "partner_provenance_class":
            partner_class,
        "partner_review_priority":
            priority,
        "partner_review_reasons":
            "|".join(dict.fromkeys(reasons)),
        "source_annotation_crosscheck":
            annotation_check,
        "independent_mmcif_crosscheck":
            "PENDING_25E_2",
        "biological_partner_approved": "FALSE",
        "training_eligible": "FALSE",
        "audit_version": "QC-R3M-25E-1",
    })

if len(records) != 3314:
    raise RuntimeError("Incomplete 25E screening")

# P0 and P1 get priority for independent
# structural provenance investigation.
queue = [
    row for row in records
    if row["partner_review_priority"]
    in ("P0", "P1")
]

queue.sort(
    key=lambda row: (
        {"P0": 0, "P1": 1}[
            row["partner_review_priority"]
        ],
        row["pdb_id"],
        row["instance"],
    )
)

write_csv(OUT_FULL, records, FIELDS)
write_csv(OUT_QUEUE, queue, FIELDS)

class_counts = Counter(
    row["partner_provenance_class"]
    for row in records
)
priority_counts = Counter(
    row["partner_review_priority"]
    for row in records
)
reason_counts = Counter()

for row in records:
    for reason in row[
        "partner_review_reasons"
    ].split("|"):
        if reason:
            reason_counts[reason] += 1

summary = {
    "audit": "QC-R3M-25E-1",
    "total_screened": len(records),
    "unique_pdb": len({
        row["pdb_id"] for row in records
    }),
    "excluded_out_of_scope": 77,
    "classes": dict(class_counts),
    "priorities": dict(priority_counts),
    "reasons": dict(reason_counts),
    "priority_resolution_queue": len(queue),
    "independent_mmcif_validation":
        "PENDING_25E_2",
    "biological_partner_approvals": 0,
    "training_approvals": 0,
}

OUT_SUMMARY.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print(
    "===== QC-R3M-25E-1 FULL PARTNER PROVENANCE SCREEN ====="
)
print("Screened instances:", len(records))
print("Unique PDB:", summary["unique_pdb"])
print("Out of scope:", 77)

print("\nPARTNER PROVENANCE CLASSES:")
for name, num in class_counts.most_common():
    print(name, num)

print("\nREVIEW PRIORITIES:")
for name, num in priority_counts.most_common():
    print(name, num)

print("\nTOP REASONS:")
for name, num in reason_counts.most_common(15):
    print(name, num)

print("\nPRIORITY RESOLUTION QUEUE:")
print("P0 + P1:", len(queue))

print("\nSAVED:", OUT_FULL)
print("SAVED:", OUT_QUEUE)
print("SAVED:", OUT_SUMMARY)

print("INDEPENDENT MMCIF PARTNER VALIDATION: PENDING")
print("BIOLOGICAL PARTNER APPROVAL CHANGES: NONE")
print("TRAINING APPROVAL CHANGES: NONE")
