#!/usr/bin/env python3
"""
QC-R3M-25E-FINAL:
Conservative annotation-supported partner adjudication
and Primary Dataset v1 freeze.

Python 3.8 compatible.
All previous QC and data_curation files are read-only.

PARTNER_APPROVED means annotation-supported dataset
partner validation, not experimental proof of binding.

training_eligible stays FALSE pending split/leakage audit.
"""
import ast
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"
SRC = ROOT / "data_curation/processed/sabdab2"


def clean(value):
    s = str(value if value is not None else "").strip()
    return "" if s in ("", ".", "?") else s


def yes(value):
    return clean(value).upper() == "TRUE"


def number(value):
    try:
        return int(clean(value))
    except (TypeError, ValueError):
        return 0


def read_index(name, expected):
    result = {}
    with (BASE / name).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        for row in csv.DictReader(f):
            inst = row["instance"]
            if inst in result:
                raise RuntimeError("Duplicate {} in {}".format(inst, name))
            result[inst] = row
    if len(result) != expected:
        raise RuntimeError(
            "{}: expected {}, got {}".format(name, expected, len(result))
        )
    return result


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def values(data, name):
    v = data.get(name, [])
    return v if isinstance(v, list) else [v]


def load_cif(path):
    if str(path).lower().endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def token_set(raw):
    """
    Conservative parser for source antigen tokens.

    Supports:
      A
      A,B
      A|B
      ['A', 'B']
      ["A", "B"]

    Ambiguous representations are NOT auto-approved.
    """
    s = clean(raw)
    if not s:
        return None

    if s.startswith(("[", "(", "{")):
        try:
            obj = ast.literal_eval(s)
        except (SyntaxError, ValueError):
            return None

        if isinstance(obj, (list, tuple, set)):
            items = list(obj)
        else:
            return None
    else:
        items = re.split(r"[,;|]", s)

    parsed = []
    for item in items:
        value = clean(item).strip("'\" ")
        if not value or re.search(r"\s", value):
            return None
        parsed.append(value)

    if not parsed or len(parsed) != len(set(parsed)):
        return None

    return set(parsed)


def cif_inventory(data):
    labels = values(data, "_struct_asym.id")
    entities = values(data, "_struct_asym.entity_id")
    if len(labels) != len(entities):
        raise ValueError("struct_asym mismatch")

    entity_of = {}
    for label, entity in zip(labels, entities):
        label = clean(label)
        entity = clean(entity)
        if label and entity:
            if label in entity_of and entity_of[label] != entity:
                raise ValueError("Conflicting entity for " + label)
            entity_of[label] = entity

    poly_ids = values(data, "_entity_poly.entity_id")
    poly_types = values(data, "_entity_poly.type")
    if len(poly_ids) != len(poly_types):
        raise ValueError("entity_poly mismatch")

    protein_entities = {
        clean(e)
        for e, t in zip(poly_ids, poly_types)
        if clean(t).lower().startswith("polypeptide")
    }

    alabel = values(data, "_atom_site.label_asym_id")
    aauth = values(data, "_atom_site.auth_asym_id")
    if len(alabel) != len(aauth):
        raise ValueError("atom_site auth/label mismatch")

    auth_of = defaultdict(set)
    for label, auth in zip(alabel, aauth):
        label = clean(label)
        auth = clean(auth)
        if label and auth:
            auth_of[label].add(auth)

    return entity_of, protein_entities, auth_of


def selected_ag_mapping(instances):
    result = defaultdict(set)
    path = SRC / "sabdab2_full_antigen_residue_mapping.csv"

    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            inst = row["instance"]
            if inst not in instances:
                continue
            if clean(row["mapping_status"]) != "MAPPED":
                continue

            label = clean(row["original_label_chain"])
            seq = clean(row["original_label_seq_id"])
            if label and seq:
                result[inst].add((label, seq))

    return result


gate = read_index("63_primary_v1_candidate_gate.csv", 3391)
ready = read_index("69_unified_interface_partner_readiness.csv", 3391)
screen = read_index("70_full_partner_provenance_screen.csv", 3314)
source = read_index("71_independent_partner_source_audit.csv", 3314)
resolution = read_index("72_partner_ambiguity_resolution.csv", 605)

if set(gate) != set(ready):
    raise RuntimeError("63/69 instance mismatch")
if set(screen) != set(source):
    raise RuntimeError("70/71 instance mismatch")
if not set(resolution).issubset(screen):
    raise RuntimeError("72 instance mismatch")

qc_ids = {
    inst for inst, row in ready.items()
    if row["readiness_status"] != "OUT_OF_SCOPE_HOLD"
}

if qc_ids != set(screen) or len(qc_ids) != 3314:
    raise RuntimeError("QC population mismatch")

mapped_ag = selected_ag_mapping(qc_ids)

by_path = defaultdict(list)
for inst in qc_ids:
    path = Path(gate[inst]["source_structure_path"])
    if not path.is_absolute():
        path = ROOT / path
    by_path[path].append(inst)


FIELDS = [
    "instance", "pair_instance_id", "pdb_id",
    "source_structure_path", "source_group",
    "nanobody_label_chain", "nanobody_auth_chain",
    "antigen_label_chains", "antigen_auth_chains",
    "antigen_entity_ids", "original_antigen_tokens",
    "selected_ag_label_chains",
    "resolved_ag_auth_chains",
    "resolved_ag_entity_ids",
    "source_token_exact_match",
    "protein_entity_verified",
    "same_entity_alternative_chains",
    "partner_provenance_25E",
    "partner_decision_reasons",
    "biological_partner_approved",
    "geometry_contact_pairs_5A",
    "interface_evidence_state",
    "vh_screening_priority",
    "qc_readiness_25D",
    "primary_v1_status",
    "primary_decision_reasons",
    "extraction_ready",
    "training_eligible",
    "audit_version",
]

records = []
processed = 0

for path, instances in sorted(
    by_path.items(), key=lambda x: str(x[0])
):
    load_error = ""
    try:
        entity_of, proteins, auth_of = cif_inventory(
            load_cif(path)
        )
    except Exception as exc:
        entity_of, proteins, auth_of = {}, set(), {}
        load_error = "{}: {}".format(
            type(exc).__name__, exc
        )[:300]

    for inst in sorted(instances):
        g = gate[inst]
        r = ready[inst]
        s = source[inst]
        p = screen[inst]

        partner_reasons = []
        selected = {
            key[0] for key in mapped_ag.get(inst, set())
        }
        original_tokens = token_set(
            g["original_antigen_tokens"]
        )

        resolved_auth = set()
        resolved_entities = set()
        entity_ok = bool(selected)
        auth_unique = bool(selected)

        for label in selected:
            entity = entity_of.get(label, "")
            if not entity or entity not in proteins:
                entity_ok = False
            if entity:
                resolved_entities.add(entity)

            auths = auth_of.get(label, set())
            if len(auths) != 1:
                auth_unique = False
            else:
                resolved_auth.update(auths)

        alternatives = sorted(
            label for label, entity in entity_of.items()
            if label not in selected
            and entity in resolved_entities
            and entity in proteins
        )

        exact = (
            original_tokens is not None
            and auth_unique
            and original_tokens == resolved_auth
        )

        if load_error:
            partner_reasons.append("MMCIF_LOAD_ERROR")
        if s["source_chain_evidence_state"] != (
            "SOURCE_CHAIN_ENTITY_CONSISTENT"
        ):
            partner_reasons.append("SOURCE_PROVENANCE_NOT_CLEAR")
        if not selected:
            partner_reasons.append("NO_MAPPED_ANTIGEN")
        if not entity_ok:
            partner_reasons.append("AG_NOT_VERIFIED_POLYPEPTIDE")
        if not auth_unique:
            partner_reasons.append("AG_AUTH_CHAIN_NOT_UNIQUE")
        if original_tokens is None:
            partner_reasons.append("SOURCE_TOKENS_NOT_PARSEABLE")
        elif not exact:
            partner_reasons.append("SOURCE_AUTH_TOKEN_MISMATCH")
        if len(selected) != 1:
            partner_reasons.append("MULTICHAIN_ANTIGEN_REVIEW")
        if alternatives:
            partner_reasons.append("SAME_ENTITY_COPY_PRESENT")
        if inst in resolution:
            partner_reasons.append(
                "AMBIGUITY_72_" +
                resolution[inst]["resolution_class"]
            )
        if len(resolved_entities) != 1:
            partner_reasons.append("ANTIGEN_ENTITY_COUNT_NOT_ONE")

        # Only the previous unambiguous provenance classes
        # are eligible for automatic annotation-supported
        # approval; all 605 ambiguity cases remain REVIEW.
        unambiguous = p["partner_provenance_class"] in (
            "ANNOTATED_CHAIN_CANDIDATE",
            "NAMESPACE_RECONCILED_CANDIDATE",
        )

        approved = (
            not load_error
            and unambiguous
            and inst not in resolution
            and s["source_chain_evidence_state"]
                == "SOURCE_CHAIN_ENTITY_CONSISTENT"
            and bool(selected)
            and entity_ok
            and auth_unique
            and exact
            and len(selected) == 1
            and len(resolved_entities) == 1
            and not alternatives
        )

        if approved:
            partner_state = "PARTNER_APPROVED"
            partner_reasons = [
                "ANNOTATION_AUTH_ENTITY_UNIQUE_CONFIRMED"
            ]
        elif load_error or not selected or not entity_ok:
            partner_state = "PARTNER_HOLD"
        else:
            partner_state = "PARTNER_REVIEW"

        primary_reasons = []
        contacts = number(r["contact_pairs_5A"])

        interface_clear = (
            r["interface_evidence_state"] ==
                "OBSERVED_INTERFACE_GEOMETRY_SUPPORTED"
            and contacts >= 10
            and r["vh_screening_priority"] ==
                "NO_MAPPING_EXCEPTION_DETECTED"
            and r["readiness_status"] == "REVIEW"
        )

        if not approved:
            primary_reasons.append("PARTNER_NOT_APPROVED")
        if contacts < 10:
            primary_reasons.append("INSUFFICIENT_5A_CONTACTS_FOR_V1")
        if r["interface_evidence_state"] != (
            "OBSERVED_INTERFACE_GEOMETRY_SUPPORTED"
        ):
            primary_reasons.append("INTERFACE_NOT_CLEAR")
        if r["vh_screening_priority"] != (
            "NO_MAPPING_EXCEPTION_DETECTED"
        ):
            primary_reasons.append("VH_SCREENING_NOT_CLEAR")
        if r["readiness_status"] == "HOLD":
            primary_reasons.append("PREVIOUS_QC_HOLD")

        primary = approved and interface_clear

        if primary:
            primary_state = "PRIMARY_V1"
        elif (
            partner_state == "PARTNER_HOLD"
            or r["readiness_status"] == "HOLD"
        ):
            primary_state = "HOLD"
        else:
            primary_state = "PRIMARY_REVIEW"

        records.append({
            "instance": inst,
            "pair_instance_id": g["pair_instance_id"],
            "pdb_id": g["pdb_id"],
            "source_structure_path": str(path),
            "source_group": g["source_group"],
            "nanobody_label_chain": g["nanobody_label_chain"],
            "nanobody_auth_chain": g["nanobody_auth_chain"],
            "antigen_label_chains": g["antigen_label_chains"],
            "antigen_auth_chains": g["antigen_auth_chains"],
            "antigen_entity_ids": g["antigen_entity_ids"],
            "original_antigen_tokens":
                g["original_antigen_tokens"],
            "selected_ag_label_chains":
                "|".join(sorted(selected)),
            "resolved_ag_auth_chains":
                "|".join(sorted(resolved_auth)),
            "resolved_ag_entity_ids":
                "|".join(sorted(resolved_entities)),
            "source_token_exact_match": str(bool(exact)).upper(),
            "protein_entity_verified": str(entity_ok).upper(),
            "same_entity_alternative_chains":
                "|".join(alternatives),
            "partner_provenance_25E": partner_state,
            "partner_decision_reasons":
                "|".join(partner_reasons),
            "biological_partner_approved":
                str(approved).upper(),
            "geometry_contact_pairs_5A": contacts,
            "interface_evidence_state":
                r["interface_evidence_state"],
            "vh_screening_priority":
                r["vh_screening_priority"],
            "qc_readiness_25D": r["readiness_status"],
            "primary_v1_status": primary_state,
            "primary_decision_reasons":
                "|".join(primary_reasons),
            "extraction_ready": str(primary).upper(),
            "training_eligible": "FALSE",
            "audit_version": "QC-R3M-25E-FINAL-v1",
        })
        processed += 1

    if processed % 200 < len(instances):
        print(
            "ADJUDICATED", processed, "/ 3314",
            flush=True
        )

if len(records) != 3314:
    raise RuntimeError("Incomplete final adjudication")

primary_rows = [
    row for row in records
    if row["primary_v1_status"] == "PRIMARY_V1"
]
review_rows = [
    row for row in records
    if row["primary_v1_status"] != "PRIMARY_V1"
]

if any(
    row["biological_partner_approved"] != "TRUE"
    or row["extraction_ready"] != "TRUE"
    or row["training_eligible"] != "FALSE"
    for row in primary_rows
):
    raise RuntimeError("Primary safety invariant failed")

if len({
    row["instance"] for row in records
}) != len(records):
    raise RuntimeError("Duplicate output instance")

out_all = BASE / "74_partner_final_adjudication.csv"
out_primary = BASE / "74_primary_v1_frozen_manifest.csv"
out_review = BASE / "74_primary_v1_review_hold.csv"
out_summary = BASE / "74_primary_v1_freeze_summary.json"

write_csv(out_all, records, FIELDS)
write_csv(out_primary, primary_rows, FIELDS)
write_csv(out_review, review_rows, FIELDS)

partner_counts = Counter(
    row["partner_provenance_25E"] for row in records
)
primary_counts = Counter(
    row["primary_v1_status"] for row in records
)
reasons = Counter()
for row in records:
    for reason in row["primary_decision_reasons"].split("|"):
        if reason:
            reasons[reason] += 1

summary = {
    "audit": "QC-R3M-25E-FINAL-v1",
    "qc_instances": 3314,
    "out_of_scope_unchanged": 77,
    "partner_decisions": dict(partner_counts),
    "primary_decisions": dict(primary_counts),
    "primary_v1_instances": len(primary_rows),
    "primary_v1_unique_pdb": len({
        row["pdb_id"] for row in primary_rows
    }),
    "primary_v1_source_groups": dict(Counter(
        row["source_group"] for row in primary_rows
    )),
    "primary_decision_reasons": dict(reasons),
    "partner_approval_definition":
        "SAbDab source annotation + exact auth chain "
        "+ protein entity + unique copy; no ambiguity",
    "training_approvals": 0,
    "model_leakage_audit": "PENDING",
}

out_summary.write_text(
    json.dumps(
        summary, indent=2, ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n===== QC-R3M-25E-FINAL PRIMARY V1 FREEZE =====")
print("QC instances:", len(records))
print("Out-of-scope unchanged:", 77)

print("\nPARTNER DECISIONS:")
for name, n in partner_counts.most_common():
    print(name, n)

print("\nPRIMARY DECISIONS:")
for name, n in primary_counts.most_common():
    print(name, n)

print("\nPRIMARY V1:")
print("Instances:", len(primary_rows))
print("Unique PDB:", summary["primary_v1_unique_pdb"])
print("Source groups:", summary["primary_v1_source_groups"])

print("\nTOP NON-PRIMARY REASONS:")
for name, n in reasons.most_common(12):
    print(name, n)

print("\nSAVED:", out_all)
print("SAVED:", out_primary)
print("SAVED:", out_review)
print("SAVED:", out_summary)
print("TRAINING APPROVALS: 0")
