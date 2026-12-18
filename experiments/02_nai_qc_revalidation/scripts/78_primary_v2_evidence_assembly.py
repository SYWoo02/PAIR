#!/usr/bin/env python3
"""QC-R3M-25F-4: Evidence-based Primary v2 assembly.

Python 3.8 compatible.

- Preserve all 257 Primary v1 instances.
- Permit verified selected-only same-entity copies.
- Permit annotation-consistent multi-chain antigens.
- Keep unresolved token, multi-copy and VH risks in REVIEW.
- Require NAI-03 Graph Integrity PASS.
- Never grant training eligibility before leakage audit.

Operational partner support is not experimental proof of binding.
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
NAI = (
    ROOT / "experiments/03_nai_interface_extraction"
    / "outputs"
)


def load(name, expected, directory=BASE):
    result = {}
    with (directory / name).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        for row in csv.DictReader(f):
            inst = row["instance"]
            if inst in result:
                raise RuntimeError(
                    "Duplicate instance: " + inst
                )
            result[inst] = row

    if len(result) != expected:
        raise RuntimeError(
            "{} expected {}, got {}".format(
                name, expected, len(result)
            )
        )
    return result


def flag(value):
    return str(value).upper() == "TRUE"


def integer(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def split(value):
    return set(filter(None, str(value).split("|")))


def save(name, rows, fields):
    path = BASE / name
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


final = load(
    "74_partner_final_adjudication.csv", 3314
)
policy = load(
    "75_primary_v2_policy_audit.csv", 3314
)
source = load(
    "71_independent_partner_source_audit.csv", 3314
)
tokens = load(
    "76_antigen_token_component_evidence.csv", 692
)
copies = load(
    "77_copy_aware_partner_evidence.csv", 2001
)
extracted = load(
    "02_extraction_manifest.csv",
    3314,
    NAI / "full_02"
)
validated = load(
    "03_graph_integrity_report.csv",
    3314,
    NAI / "validation_03"
)

all_ids = set(final)
for name, table in [
    ("policy", policy),
    ("source", source),
    ("extracted", extracted),
    ("validated", validated),
]:
    if set(table) != all_ids:
        raise RuntimeError(name + " instance mismatch")

if not set(tokens).issubset(all_ids):
    raise RuntimeError("Token population mismatch")

if not set(copies).issubset(all_ids):
    raise RuntimeError("Copy population mismatch")

FIELDS = [
    "instance",
    "pdb_id",
    "source_group",
    "source_structure_path",
    "nanobody_label_chain",
    "selected_ag_label_chains",
    "resolved_ag_auth_chains",
    "resolved_ag_entity_ids",
    "primary_v1_status",
    "partner_v1_status",
    "source_consistent",
    "token_exact",
    "token_review_class",
    "copy_evidence_class",
    "vh_screening_priority",
    "vh_mapped_fraction",
    "graph_validation_status",
    "graph_path",
    "graph_contact_pairs",
    "all_selected_ag_chains_contacted",
    "partner_v2_evidence",
    "partner_v2_operational_approved",
    "primary_v2_status",
    "v2_decision_reasons",
    "extraction_ready",
    "training_eligible",
    "audit_version",
]

rows = []
counts = Counter()
partner_counts = Counter()
reason_counts = Counter()

for idx, inst in enumerate(sorted(final), 1):
    f = final[inst]
    p = policy[inst]
    s = source[inst]
    e = extracted[inst]
    v = validated[inst]
    t = tokens.get(inst)
    c = copies.get(inst)

    reasons = []
    prior_reasons = split(
        f["partner_decision_reasons"]
    )

    primary_v1 = (
        f["primary_v1_status"] == "PRIMARY_V1"
    )
    hold = (
        f["primary_v1_status"] == "HOLD"
    )

    graph_ok = (
        v["validation_status"] == "PASS"
        and e["extraction_status"] in (
            "SUCCESS", "EXISTS"
        )
    )

    source_ok = (
        s["source_chain_evidence_state"]
        == "SOURCE_CHAIN_ENTITY_CONSISTENT"
    )
    token_exact = flag(
        f["source_token_exact_match"]
    )
    protein_ok = flag(
        f["protein_entity_verified"]
    )

    copy_class = (
        c["copy_evidence_class"] if c else "NO_COPY_FLAG"
    )

    selected_ag = split(
        f["selected_ag_label_chains"]
    )

    graph_contacts = 0
    contacted_chains = set()
    graph_path = e["graph_path"]

    # Read the actual graph to verify all selected
    # antigen chains have observed interface contacts.
    if graph_ok:
        try:
            path = Path(graph_path)
            if not path.is_absolute():
                path = ROOT / path

            with path.open(encoding="utf-8") as file:
                graph = json.load(file)

            if graph["instance"] != inst:
                raise ValueError("Graph instance mismatch")

            nodes = graph["input_graph"]["nodes"]
            contacts = graph["supervision"][
                "cross_interface_contacts"
            ]

            graph_contacts = len(contacts)
            contacted_chains = {
                nodes[x["ag_node"]]["label_chain"]
                for x in contacts
            }

        except Exception as exc:
            graph_ok = False
            reasons.append(
                "GRAPH_READ_OR_SCHEMA_ERROR:" +
                type(exc).__name__
            )

    all_ag_contact = (
        bool(selected_ag)
        and selected_ag.issubset(contacted_chains)
    )

    if not graph_ok:
        reasons.append("GRAPH_VALIDATION_NOT_PASS")
    if not source_ok:
        reasons.append("SOURCE_CHAIN_NOT_CONSISTENT")
    if not protein_ok:
        reasons.append("AG_PROTEIN_ENTITY_NOT_VERIFIED")
    if not token_exact:
        reasons.append("SOURCE_TOKEN_NOT_EXACT")
    if not all_ag_contact:
        reasons.append("SELECTED_AG_CHAIN_CONTACT_NOT_COMPLETE")

    # An unverified token namespace or omitted component
    # must not be silently accepted.
    if t is not None:
        reasons.append(
            "TOKEN_COMPONENT_REVIEW_PENDING"
        )

    if c is not None:
        if copy_class != "SELECTED_ONLY_CONTACT":
            reasons.append(
                "COPY_EVIDENCE_" + copy_class
            )
        elif integer(
            c["selected_contact_pairs_5A"]
        ) < 1:
            reasons.append(
                "SELECTED_COPY_CONTACT_NOT_POSITIVE"
            )

    # Restrict relaxed v2 partner policy to issues
    # explicitly addressed by this evidence.
    permitted_previous_reasons = {
        "SAME_ENTITY_COPY_PRESENT",
        "MULTICHAIN_ANTIGEN_REVIEW",
        "ANTIGEN_ENTITY_COUNT_NOT_ONE",
    }

    unresolved_previous = (
        prior_reasons - permitted_previous_reasons
    )

    if (
        f["partner_provenance_25E"]
        != "PARTNER_APPROVED"
        and unresolved_previous
    ):
        reasons.append(
            "UNRESOLVED_PREVIOUS_PARTNER_EVIDENCE"
        )

    common_partner_ok = (
        graph_ok
        and source_ok
        and protein_ok
        and token_exact
        and t is None
        and all_ag_contact
        and graph_contacts >= 1
        and (
            c is None or (
                copy_class == "SELECTED_ONLY_CONTACT"
                and integer(
                    c["selected_contact_pairs_5A"]
                ) >= 1
            )
        )
    )

    prior_approved = (
        f["partner_provenance_25E"]
        == "PARTNER_APPROVED"
    )

    new_partner_ok = (
        common_partner_ok
        and not unresolved_previous
    )

    # Preserve prior v1 without reopening its freeze.
    if primary_v1:
        partner_state = "V1_PRESERVED"
        partner_ok = True
    elif new_partner_ok:
        partner_state = "V2_ANNOTATION_SUPPORTED"
        partner_ok = True
    else:
        partner_state = "V2_REVIEW"
        partner_ok = False

    vh_clear = (
        p["vh_screening_priority"]
        == "NO_MAPPING_EXCEPTION_DETECTED"
    )

    if not vh_clear:
        reasons.append(
            "VH_INTERFACE_LOCAL_REVIEW_REQUIRED"
        )

    if graph_contacts < 10:
        reasons.append(
            "LOW_INTERFACE_CONTACT_COUNT"
        )

    if hold:
        primary_state = "HOLD"
        partner_ok = False
        partner_state = "V2_HOLD"
        reasons.append("PREVIOUS_HOLD")

    elif primary_v1:
        if not graph_ok:
            raise RuntimeError(
                "Frozen Primary v1 graph failed: " + inst
            )
        primary_state = "PRIMARY_V2_RETAINED"

    elif (
        partner_ok
        and vh_clear
        and graph_contacts >= 10
    ):
        primary_state = "PRIMARY_V2_ADDED"

    else:
        primary_state = "V2_REVIEW"

    extraction_ready = (
        primary_state in (
            "PRIMARY_V2_RETAINED",
            "PRIMARY_V2_ADDED",
        )
    )

    if primary_state == "PRIMARY_V2_ADDED":
        # Every added instance must meet the evidence gate.
        assert common_partner_ok
        assert not unresolved_previous
        assert vh_clear
        assert graph_ok
        assert not hold

    if primary_v1 and primary_state != "PRIMARY_V2_RETAINED":
        raise RuntimeError("Primary v1 not preserved")

    reason_string = "|".join(
        dict.fromkeys(reasons)
    )

    rows.append({
        "instance": inst,
        "pdb_id": f["pdb_id"],
        "source_group": f["source_group"],
        "source_structure_path":
            f["source_structure_path"],
        "nanobody_label_chain":
            f["nanobody_label_chain"],
        "selected_ag_label_chains":
            f["selected_ag_label_chains"],
        "resolved_ag_auth_chains":
            f["resolved_ag_auth_chains"],
        "resolved_ag_entity_ids":
            f["resolved_ag_entity_ids"],
        "primary_v1_status":
            f["primary_v1_status"],
        "partner_v1_status":
            f["partner_provenance_25E"],
        "source_consistent":
            str(source_ok).upper(),
        "token_exact": str(token_exact).upper(),
        "token_review_class":
            t["component_review_class"] if t else "",
        "copy_evidence_class": copy_class,
        "vh_screening_priority":
            p["vh_screening_priority"],
        "vh_mapped_fraction":
            p["vh_mapped_fraction"],
        "graph_validation_status":
            v["validation_status"],
        "graph_path": graph_path if graph_ok else "",
        "graph_contact_pairs": graph_contacts,
        "all_selected_ag_chains_contacted":
            str(all_ag_contact).upper(),
        "partner_v2_evidence": partner_state,
        "partner_v2_operational_approved":
            str(partner_ok).upper(),
        "primary_v2_status": primary_state,
        "v2_decision_reasons": reason_string,
        "extraction_ready":
            str(extraction_ready).upper(),
        "training_eligible": "FALSE",
        "audit_version": "QC-R3M-25F-4-v1",
    })

    counts[primary_state] += 1
    partner_counts[partner_state] += 1
    reason_counts.update(reasons)

    if idx % 500 == 0:
        print(
            "ASSEMBLED", idx, "/ 3314",
            flush=True
        )

primary = [
    r for r in rows
    if r["extraction_ready"] == "TRUE"
]
review = [
    r for r in rows
    if r["extraction_ready"] != "TRUE"
]

assert len(rows) == 3314
assert len({r["instance"] for r in rows}) == 3314
assert counts["PRIMARY_V2_RETAINED"] == 257
assert len(primary) + len(review) == 3314
assert all(r["training_eligible"] == "FALSE" for r in rows)

paths = [
    save(
        "78_primary_v2_evidence_manifest.csv",
        rows, FIELDS
    ),
    save(
        "78_primary_v2_candidate_manifest.csv",
        primary, FIELDS
    ),
    save(
        "78_primary_v2_review_hold.csv",
        review, FIELDS
    ),
]

summary = {
    "audit": "QC-R3M-25F-4-v1",
    "total": 3314,
    "retained_v1": counts["PRIMARY_V2_RETAINED"],
    "newly_added": counts["PRIMARY_V2_ADDED"],
    "v2_total": len(primary),
    "v2_unique_pdb": len({
        r["pdb_id"] for r in primary
    }),
    "primary_status": dict(counts),
    "partner_evidence": dict(partner_counts),
    "reasons": dict(reason_counts),
    "training_approvals": 0,
    "approval_scope": (
        "Annotation-supported operational dataset gate; "
        "not independent biological binding validation"
    ),
}

summary_path = BASE / "78_primary_v2_assembly_summary.json"
summary_path.write_text(
    json.dumps(
        summary, indent=2, ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n===== PRIMARY V2 EVIDENCE ASSEMBLY =====")
print("Total instances:", len(rows))
print("Previous Primary v1:", 257)

print("\nPRIMARY V2:")
for name, n in counts.most_common():
    print(name, n)

print("\nPARTNER EVIDENCE:")
for name, n in partner_counts.most_common():
    print(name, n)

print("\nNEWLY ADDED:", counts["PRIMARY_V2_ADDED"])
print("PRIMARY V2 TOTAL:", len(primary))
print("PRIMARY V2 UNIQUE PDB:", summary["v2_unique_pdb"])

print("\nTOP REMAINING REASONS:")
for name, n in reason_counts.most_common(12):
    print(name, n)

for path in paths:
    print("SAVED:", path)
print("SAVED:", summary_path)
print("TRAINING APPROVALS: 0")
