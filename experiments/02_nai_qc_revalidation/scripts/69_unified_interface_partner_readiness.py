#!/usr/bin/env python3
"""
QC-R3M-25D: Unified Interface & Partner Readiness.

Read-only integration of existing QC evidence.
No biological partner approvals are inferred from contacts,
chain-name matches, or mapping coverage.

DIAGNOSTIC_PILOT is not EXTRACTION_READY.
Python 3.8 compatible.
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


def read(name):
    with (BASE / name).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def index(name, expected):
    rows = read(name)
    out = {}
    for r in rows:
        k = r["instance"]
        if k in out:
            raise RuntimeError(
                "Duplicate instance in {}: {}".format(name, k)
            )
        out[k] = r
    if len(out) != expected:
        raise RuntimeError(
            "{}: expected {}, got {}".format(
                name, expected, len(out)
            )
        )
    return out


def count(row, key, default=0):
    value = str(row.get(key, "")).strip()
    return int(value) if value else default


def fraction(row, key, default=0.0):
    value = str(row.get(key, "")).strip()
    return float(value) if value else default


def yes(value):
    return str(value).strip().upper() in (
        "TRUE", "YES", "1"
    )


def has_value(value):
    return str(value or "").strip() not in (
        "", ".", "?", "[]"
    )


def write(name, records, fields):
    p = BASE / name
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)
    return p


gate = index("63_primary_v1_candidate_gate.csv", 3391)
initial_geo = index("52_structural_readiness_manifest.csv", 1730)
exp_geo = index("67_expansion_geometry_summary.csv", 1584)

initial_vh = index("64_initial_vh_completeness_screen.csv", 1730)
exp_vh = index("58_expansion_vh_completeness_screen.csv", 1584)
initial_risk = index("65_primary_vh_risk_triage.csv", 1708)

namespace = index("59_namespace_instance_inventory.csv", 683)
tokens = index("60_namespace_token_reconciliation.csv", 683)
regression = index("68_expansion_geometry_regression.csv", 50)

# Verify the 50-instance pilot regression is clean.
if any(
    not yes(r["numerical_match"])
    or not yes(r["status_match"])
    for r in regression.values()
):
    raise RuntimeError(
        "Geometry regression has mismatches; stop integration"
    )

initial_ids = set(initial_geo)
exp_ids = set(exp_geo)

if initial_ids & exp_ids:
    raise RuntimeError("Initial and expansion groups overlap")

if initial_ids | exp_ids != set(initial_vh) | set(exp_vh):
    raise RuntimeError("Geometry and VH coverage differ")

if initial_ids | exp_ids != {
    k for k, v in gate.items()
    if v["source_group"] != "OUTSIDE_RESIDUE_QC_CANDIDATES"
}:
    raise RuntimeError("QC population and gate population differ")

if not set(namespace).issubset(exp_ids):
    raise RuntimeError("Namespace inventory outside expansion")

if set(namespace) != set(tokens):
    raise RuntimeError("Namespace and token inventories differ")

fields = [
    "instance", "pair_instance_id", "pdb_id",
    "source_group", "source_structure_path",
    "nanobody_label_chain", "nanobody_auth_chain",
    "original_antigen_tokens",
    "antigen_label_chains", "antigen_auth_chains",
    "antigen_entity_ids",
    "candidate_gate_25A",
    "geometry_status_original",
    "geometry_status_full",
    "contact_pairs_5A",
    "nb_mapped_residues", "ag_mapped_residues",
    "nb_observed_residues", "ag_observed_residues",
    "nb_missing_mapped_keys",
    "ag_missing_mapped_keys",
    "initial_interface_near_missing",
    "initial_coordinate_gap",
    "vh_mapped_fraction", "vh_screening_priority",
    "vh_x_count", "vh_noncanonical_count",
    "vh_unobserved_count",
    "vh_internal_unobserved_run",
    "vh_risk_25B",
    "namespace_inventory_status",
    "token_reconciliation_status",
    "same_entity_alternatives",
    "multiple_ag_entities",
    "partner_evidence_state",
    "interface_evidence_state",
    "readiness_status",
    "readiness_reasons",
    "diagnostic_pilot_eligible",
    "diagnostic_pilot_selected",
    "biological_partner_approved",
    "training_eligible",
    "audit_version",
]

records = []

for inst, g in sorted(gate.items()):
    initial = inst in initial_ids
    expansion = inst in exp_ids

    gr = (
        initial_geo[inst] if initial else
        exp_geo[inst] if expansion else {}
    )
    vr = (
        initial_vh[inst] if initial else
        exp_vh[inst] if expansion else {}
    )
    ns = namespace.get(inst, {})
    tr = tokens.get(inst, {})
    risk = initial_risk.get(inst, {})

    reasons = []
    hold = False

    full_geo_status = gr.get("geometry_status", "")
    contacts = count(gr, "contact_pairs_5A")

    nb_mapped = count(
        gr,
        "nb_mapped_residues" if initial else "nb_mapped_keys"
    )
    ag_mapped = count(
        gr,
        "ag_mapped_residues" if initial else "ag_mapped_keys"
    )
    nb_obs = count(
        gr,
        "nb_observed_residues" if initial else "nb_observed_keys"
    )
    ag_obs = count(
        gr,
        "ag_observed_residues" if initial else "ag_observed_keys"
    )

    nb_gap = (
        max(0, nb_mapped - nb_obs) if initial
        else count(gr, "nb_missing_mapped_keys")
    )
    ag_gap = (
        max(0, ag_mapped - ag_obs) if initial
        else count(gr, "ag_missing_mapped_keys")
    )

    vh_fraction = fraction(vr, "vh_mapped_fraction")
    vh_x = count(vr, "vh_x_count")
    vh_nc = count(vr, "noncanonical_count")
    vh_unobs = count(vr, "unobserved_count")
    vh_internal = count(
        vr, "longest_internal_unobserved_run"
    )
    vh_priority = vr.get("screening_priority", "")

    initial_near = (
        yes(gr.get("has_interface_near_missing"))
        if initial else False
    )
    initial_gap = (
        yes(gr.get("has_coordinate_gap"))
        if initial else False
    )

    # Structural and VH decisions
    if not initial and not expansion:
        hold = True
        reasons.append("OUTSIDE_CURRENT_QC_SCOPE")
        interface_state = "NOT_EVALUATED"

    else:
        if contacts == 0:
            hold = True
            reasons.append("NO_5A_CONTACT")

        if nb_mapped == 0 or ag_mapped == 0:
            hold = True
            reasons.append("EMPTY_MAPPED_PARTNER")

        if nb_obs == 0 or ag_obs == 0:
            hold = True
            reasons.append("EMPTY_OBSERVED_PARTNER")

        if vh_x or vh_nc:
            # Conservative temporary hold, including known MSE.
            hold = True
            reasons.append("VH_IDENTITY_REQUIRES_POLICY")

        if vh_fraction < 0.50:
            hold = True
            reasons.append("SEVERE_VH_COMPLETENESS")

        elif vh_fraction < 0.95:
            reasons.append("VH_COMPLETENESS_LOCAL_REVIEW")

        if vh_unobs:
            reasons.append("VH_UNOBSERVED_LOCAL_IMPACT_UNVERIFIED")

        if vh_internal >= 5:
            reasons.append("LONG_INTERNAL_VH_UNOBSERVED_RUN")

        if nb_gap or ag_gap or initial_gap:
            reasons.append("MAPPED_COORDINATE_GAP")

        if initial_near:
            reasons.append("INTERFACE_NEAR_MISSINGNESS")

        if initial and g["candidate_gate"] != (
            "PROVISIONAL_PRIMARY_POOL"
        ):
            reasons.append("INITIAL_NONPRIMARY_GEOMETRY_GATE")

        if expansion and full_geo_status != (
            "CONTACT_FOUND_CANDIDATE"
        ):
            reasons.append("EXPANSION_GEOMETRY_REVIEW")

        if (
            not contacts or not nb_obs or not ag_obs
            or nb_gap or ag_gap or initial_gap or initial_near
            or vh_unobs or vh_fraction < 0.95
        ):
            interface_state = "REVIEW_REQUIRED"
        else:
            interface_state = (
                "OBSERVED_INTERFACE_GEOMETRY_SUPPORTED"
            )

    # Partner / namespace decisions:
    # chain mapping and exact auth tokens do NOT constitute
    # biological partner approval.
    chain_fields_ok = all(has_value(g.get(k)) for k in (
        "source_structure_path",
        "nanobody_label_chain",
        "original_antigen_tokens",
        "antigen_label_chains",
        "antigen_auth_chains",
        "antigen_entity_ids",
    ))

    if not chain_fields_ok:
        reasons.append("INCOMPLETE_CHAIN_PROVENANCE")
        partner_state = "CHAIN_MAPPING_INCOMPLETE"

    elif ns:
        # All namespace inventory entries need deliberate
        # partner provenance review, regardless of exact
        # original-token/auth agreement.
        partner_state = "NAMESPACE_PARTNER_REVIEW"
        reasons.append("NAMESPACE_PARTNER_REVIEW")

        if tr.get("token_reconciliation_status") != (
            "EXACT_UNIQUE_AUTH_MATCH"
        ):
            reasons.append("ANTIGEN_TOKEN_EXCEPTION")

        if has_value(tr.get("same_entity_alternatives")):
            raw = str(
                tr.get("same_entity_alternatives", "")
            ).strip()
            if raw not in ("0", "FALSE", "False"):
                reasons.append("SAME_ENTITY_COPY_ALTERNATIVES")

        if has_value(tr.get("multiple_ag_entities")):
            raw = str(
                tr.get("multiple_ag_entities", "")
            ).strip()
            if raw not in ("0", "FALSE", "False"):
                reasons.append("MULTIPLE_AG_ENTITIES")

    else:
        partner_state = "CHAIN_ANNOTATED_PARTNER_UNAPPROVED"
        reasons.append("BIOLOGICAL_PARTNER_NOT_APPROVED")

    # No automatic partner approval from QC proxies.
    if not initial and not expansion:
        readiness = "OUT_OF_SCOPE_HOLD"
    elif hold:
        readiness = "HOLD"
    else:
        readiness = "REVIEW"

    # Diagnostic only: conservative subset used to validate
    # the extraction implementation, NOT a training dataset.
    pilot_ok = (
        initial
        and readiness == "REVIEW"
        and g["candidate_gate"] == "PROVISIONAL_PRIMARY_POOL"
        and vh_priority == "NO_MAPPING_EXCEPTION_DETECTED"
        and interface_state ==
            "OBSERVED_INTERFACE_GEOMETRY_SUPPORTED"
        and chain_fields_ok
        and not ns
        and contacts >= 10
        and not initial_gap
        and not initial_near
        and not nb_gap
        and not ag_gap
    )

    records.append({
        "instance": inst,
        "pair_instance_id": g["pair_instance_id"],
        "pdb_id": g["pdb_id"],
        "source_group": g["source_group"],
        "source_structure_path": g["source_structure_path"],
        "nanobody_label_chain": g["nanobody_label_chain"],
        "nanobody_auth_chain": g["nanobody_auth_chain"],
        "original_antigen_tokens":
            g["original_antigen_tokens"],
        "antigen_label_chains": g["antigen_label_chains"],
        "antigen_auth_chains": g["antigen_auth_chains"],
        "antigen_entity_ids": g["antigen_entity_ids"],
        "candidate_gate_25A": g["candidate_gate"],
        "geometry_status_original": g["geometry_status"],
        "geometry_status_full": full_geo_status,
        "contact_pairs_5A": contacts if gr else "",
        "nb_mapped_residues": nb_mapped if gr else "",
        "ag_mapped_residues": ag_mapped if gr else "",
        "nb_observed_residues": nb_obs if gr else "",
        "ag_observed_residues": ag_obs if gr else "",
        "nb_missing_mapped_keys": nb_gap if gr else "",
        "ag_missing_mapped_keys": ag_gap if gr else "",
        "initial_interface_near_missing":
            str(initial_near).upper() if initial else "",
        "initial_coordinate_gap":
            str(initial_gap).upper() if initial else "",
        "vh_mapped_fraction":
            vh_fraction if vr else "",
        "vh_screening_priority": vh_priority,
        "vh_x_count": vh_x if vr else "",
        "vh_noncanonical_count": vh_nc if vr else "",
        "vh_unobserved_count": vh_unobs if vr else "",
        "vh_internal_unobserved_run":
            vh_internal if vr else "",
        "vh_risk_25B": risk.get("vh_risk_class", ""),
        "namespace_inventory_status":
            ns.get("namespace_inventory_status", ""),
        "token_reconciliation_status":
            tr.get("token_reconciliation_status", ""),
        "same_entity_alternatives":
            tr.get("same_entity_alternatives", ""),
        "multiple_ag_entities":
            tr.get("multiple_ag_entities", ""),
        "partner_evidence_state": partner_state,
        "interface_evidence_state": interface_state,
        "readiness_status": readiness,
        "readiness_reasons": "|".join(dict.fromkeys(reasons)),
        "diagnostic_pilot_eligible": str(pilot_ok).upper(),
        "diagnostic_pilot_selected": "FALSE",
        "biological_partner_approved": "FALSE",
        "training_eligible": "FALSE",
        "audit_version": "QC-R3M-25D-v1",
    })

assert len(records) == 3391

# Select up to 50 diagnostic instances across distinct PDBs.
eligible = [
    r for r in records
    if r["diagnostic_pilot_eligible"] == "TRUE"
]

# Balanced by PDB identity, not by a prediction label.
eligible.sort(key=lambda r: (
    r["pdb_id"], r["instance"]
))

selected = []
seen_pdb = set()

for r in eligible:
    if r["pdb_id"] in seen_pdb:
        continue
    selected.append(r)
    seen_pdb.add(r["pdb_id"])
    if len(selected) == 50:
        break

for r in selected:
    r["diagnostic_pilot_selected"] = "TRUE"

out_manifest = write(
    "69_unified_interface_partner_readiness.csv",
    records, fields
)

out_pilot = write(
    "69_nai_diagnostic_pilot_manifest.csv",
    selected, fields
)

state_counts = Counter(
    r["readiness_status"] for r in records
)
partner_counts = Counter(
    r["partner_evidence_state"] for r in records
)
interface_counts = Counter(
    r["interface_evidence_state"] for r in records
)
reason_counts = Counter()

for r in records:
    for reason in filter(
        None, r["readiness_reasons"].split("|")
    ):
        reason_counts[reason] += 1

summary = {
    "audit": "QC-R3M-25D-v1",
    "total_instances": len(records),
    "initial_instances": len(initial_ids),
    "expansion_instances": len(exp_ids),
    "out_of_scope": 77,
    "geometry_candidate_prior_estimate": 3285,
    "readiness": dict(state_counts),
    "partner_evidence": dict(partner_counts),
    "interface_evidence": dict(interface_counts),
    "reason_counts": dict(reason_counts),
    "diagnostic_pilot_eligible": len(eligible),
    "diagnostic_pilot_selected": len(selected),
    "diagnostic_pilot_unique_pdb": len(seen_pdb),
    "pilot_purpose": "EXTRACTION_IMPLEMENTATION_QC_ONLY",
    "biological_partner_approvals": 0,
    "training_approvals": 0,
    "new_approvals_inferred": False,
}

out_summary = BASE / "69_unified_readiness_summary.json"
out_summary.write_text(
    json.dumps(
        summary, indent=2, ensure_ascii=False
    ),
    encoding="utf-8"
)

print("===== QC-R3M-25D UNIFIED READINESS =====")
print("Total instances:", len(records))
print("Initial QC:", len(initial_ids))
print("Expansion QC:", len(exp_ids))

print("\nREADINESS:")
for k, v in state_counts.most_common():
    print(k, v)

print("\nPARTNER EVIDENCE:")
for k, v in partner_counts.most_common():
    print(k, v)

print("\nINTERFACE EVIDENCE:")
for k, v in interface_counts.most_common():
    print(k, v)

print("\nTOP READINESS REASONS:")
for k, v in reason_counts.most_common(15):
    print(k, v)

print("\nDIAGNOSTIC EXTRACTION PILOT:")
print("Eligible:", len(eligible))
print("Selected:", len(selected))
print("Unique PDB:", len(seen_pdb))

print("\nSAVED:", out_manifest)
print("SAVED:", out_pilot)
print("SAVED:", out_summary)
print("BIOLOGICAL PARTNER APPROVALS: 0")
print("TRAINING APPROVAL CHANGES: NONE")
