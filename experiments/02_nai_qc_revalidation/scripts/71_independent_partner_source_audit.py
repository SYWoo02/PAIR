#!/usr/bin/env python3
"""
QC-R3M-25E-2A: Independent mmCIF Chain/Entity Audit.

Checks 3314 instances against original mmCIF:
  - Nanobody label/auth chain correspondence
  - Antigen mapped label/auth/entity correspondence
  - Chain/entity inventory and ambiguity evidence

Does NOT infer biological binding partner identity
from spatial contact or a chain-name match.

Read-only. Python 3.8 compatible.
"""
import csv
import gzip
import json
from collections import defaultdict, Counter
from pathlib import Path
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"
SRC = ROOT / "data_curation/processed/sabdab2"

def clean(x):
    s = str(x if x is not None else "").strip()
    return "" if s in ("", ".", "?") else s

def as_list(data, key):
    v = data.get(key, [])
    return v if isinstance(v, list) else [v]

def read(name):
    with (BASE / name).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))

def indexed(rows):
    result = {}
    for r in rows:
        inst = r["instance"]
        if inst in result:
            raise ValueError("Duplicate instance: " + inst)
        result[inst] = r
    return result

def load_cif(path):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))

def write(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def cif_inventory(data):
    """mmCIF structure asym IDs and observed author chains."""
    labels = as_list(data, "_struct_asym.id")
    entities = as_list(data, "_struct_asym.entity_id")

    if len(labels) != len(entities):
        raise ValueError("struct_asym ID/entity length mismatch")

    entity_by_label = {}
    for label, ent in zip(labels, entities):
        label, ent = clean(label), clean(ent)
        if not label or not ent:
            continue
        if label in entity_by_label and entity_by_label[label] != ent:
            raise ValueError("Conflicting struct_asym entity")
        entity_by_label[label] = ent

    alabel = as_list(data, "_atom_site.label_asym_id")
    aauth = as_list(data, "_atom_site.auth_asym_id")
    aentity = as_list(data, "_atom_site.label_entity_id")

    if not (len(alabel) == len(aauth) == len(aentity)):
        raise ValueError("atom_site chain/entity length mismatch")

    auth_by_label = defaultdict(set)
    atom_entity_by_label = defaultdict(set)

    for label, auth, ent in zip(alabel, aauth, aentity):
        label = clean(label)
        auth = clean(auth)
        ent = clean(ent)
        if not label:
            continue
        if auth:
            auth_by_label[label].add(auth)
        if ent:
            atom_entity_by_label[label].add(ent)

    return entity_by_label, auth_by_label, atom_entity_by_label

screen = indexed(read("70_full_partner_provenance_screen.csv"))
gate = indexed(read("63_primary_v1_candidate_gate.csv"))
readiness = indexed(read("69_unified_interface_partner_readiness.csv"))

if len(screen) != 3314:
    raise RuntimeError("Expected 3314 screened instances")
if not set(screen).issubset(set(gate) & set(readiness)):
    raise RuntimeError("Input population mismatch")

target = set(screen)
ag_records = defaultdict(list)

mapping_file = SRC / "sabdab2_full_antigen_residue_mapping.csv"
with mapping_file.open(encoding="utf-8-sig", newline="") as f:
    for r in csv.DictReader(f):
        inst = r["instance"]
        if inst not in target:
            continue
        if clean(r["mapping_status"]) != "MAPPED":
            continue
        ag_records[inst].append((
            clean(r["original_label_chain"]),
            clean(r["original_auth_chain"]),
            clean(r["original_entity_id"]),
            clean(r["original_label_seq_id"]),
        ))

by_path = defaultdict(list)

for inst, r in screen.items():
    p = Path(r["source_structure_path"])
    if not p.is_absolute():
        p = ROOT / p
    by_path[p].append(inst)

FIELDS = [
    "instance", "pdb_id", "source_structure_path",
    "prior_partner_class", "prior_priority",
    "qc_readiness_25D",
    "nb_label_chain", "nb_auth_chain",
    "nb_label_in_struct_asym",
    "nb_auth_matches_atom_site",
    "nb_atom_auth_values",
    "ag_mapped_residue_records",
    "ag_unique_label_chains",
    "ag_missing_struct_asym_labels",
    "ag_auth_mismatch_records",
    "ag_entity_mismatch_records",
    "ag_unobserved_auth_chain_checks",
    "ag_unobserved_entity_checks",
    "ag_empty_coordinate_keys",
    "ag_distinct_mapped_entities",
    "source_chain_evidence_state",
    "remaining_partner_ambiguity",
    "independent_biological_partner_approval",
    "training_eligible",
    "error",
    "audit_version",
]

results = []
processed = 0

for path, instances in sorted(
    by_path.items(), key=lambda kv: str(kv[0])
):
    try:
        entity_map, auth_map, atom_entity_map = (
            cif_inventory(load_cif(path))
        )
        load_error = ""
    except Exception as exc:
        entity_map, auth_map, atom_entity_map = {}, {}, {}
        load_error = "{}: {}".format(
            type(exc).__name__, exc
        )[:500]

    for inst in sorted(instances):
        r = screen[inst]
        g = gate[inst]
        records = ag_records.get(inst, [])

        nb_label = clean(g["nanobody_label_chain"])
        nb_auth = clean(g["nanobody_auth_chain"])
        nb_present = nb_label in entity_map
        nb_auth_values = auth_map.get(nb_label, set())

        nb_auth_ok = (
            nb_auth in nb_auth_values
            if nb_auth_values else False
        )

        missing_label = set()
        auth_mismatch = 0
        entity_mismatch = 0
        auth_unchecked = 0
        entity_unchecked = 0
        empty_keys = 0
        mapped_labels = set()
        mapped_entities = set()

        for label, auth, ent, seq in records:
            if not label or not seq:
                empty_keys += 1
                continue

            mapped_labels.add(label)

            if ent:
                mapped_entities.add(ent)

            if label not in entity_map:
                missing_label.add(label)
            elif not ent:
                entity_unchecked += 1
            elif ent != entity_map[label]:
                entity_mismatch += 1

            observed_auths = auth_map.get(label, set())

            if not auth or not observed_auths:
                auth_unchecked += 1
            elif auth not in observed_auths:
                auth_mismatch += 1

            observed_entities = atom_entity_map.get(label, set())
            if (
                ent and observed_entities
                and ent not in observed_entities
            ):
                entity_mismatch += 1

        # Biological ambiguity remains independent of
        # whether source chain IDs are consistent.
        ambiguity = (
            r["partner_provenance_class"] in (
                "TOKEN_NAMESPACE_REVIEW",
                "COPY_OR_MULTI_ENTITY_REVIEW",
            )
        )

        if load_error:
            state = "SOURCE_LOAD_ERROR"
        elif not nb_present or not nb_auth_ok:
            state = "NB_CHAIN_CONFLICT_OR_UNRESOLVED"
        elif not records:
            state = "NO_MAPPED_AG_RECORDS"
        elif (
            missing_label or auth_mismatch
            or entity_mismatch or empty_keys
        ):
            state = "AG_SOURCE_PROVENANCE_CONFLICT"
        elif auth_unchecked or entity_unchecked:
            state = "SOURCE_PROVENANCE_PARTIAL"
        else:
            state = "SOURCE_CHAIN_ENTITY_CONSISTENT"

        results.append({
            "instance": inst,
            "pdb_id": r["pdb_id"],
            "source_structure_path": str(path),
            "prior_partner_class":
                r["partner_provenance_class"],
            "prior_priority":
                r["partner_review_priority"],
            "qc_readiness_25D":
                readiness[inst]["readiness_status"],
            "nb_label_chain": nb_label,
            "nb_auth_chain": nb_auth,
            "nb_label_in_struct_asym":
                str(nb_present).upper(),
            "nb_auth_matches_atom_site":
                str(nb_auth_ok).upper(),
            "nb_atom_auth_values":
                "|".join(sorted(nb_auth_values)),
            "ag_mapped_residue_records": len(records),
            "ag_unique_label_chains":
                "|".join(sorted(mapped_labels)),
            "ag_missing_struct_asym_labels":
                "|".join(sorted(missing_label)),
            "ag_auth_mismatch_records": auth_mismatch,
            "ag_entity_mismatch_records": entity_mismatch,
            "ag_unobserved_auth_chain_checks":
                auth_unchecked,
            "ag_unobserved_entity_checks":
                entity_unchecked,
            "ag_empty_coordinate_keys": empty_keys,
            "ag_distinct_mapped_entities":
                "|".join(sorted(mapped_entities)),
            "source_chain_evidence_state": state,
            "remaining_partner_ambiguity":
                str(ambiguity).upper(),
            "independent_biological_partner_approval":
                "FALSE",
            "training_eligible": "FALSE",
            "error": load_error,
            "audit_version": "QC-R3M-25E-2A",
        })

        processed += 1

    if processed % 100 < len(instances):
        print(
            "AUDITED", processed, "/ 3314",
            flush=True
        )

if len(results) != 3314:
    raise RuntimeError("Incomplete audit")

exceptions = [
    r for r in results
    if (
        r["source_chain_evidence_state"]
            != "SOURCE_CHAIN_ENTITY_CONSISTENT"
        or r["remaining_partner_ambiguity"] == "TRUE"
        or r["qc_readiness_25D"] == "HOLD"
    )
]

out_full = BASE / "71_independent_partner_source_audit.csv"
out_exc = BASE / "71_independent_partner_exceptions.csv"
out_json = BASE / "71_independent_partner_audit_summary.json"

write(out_full, results, FIELDS)
write(out_exc, exceptions, FIELDS)

states = Counter(
    r["source_chain_evidence_state"]
    for r in results
)
priorities = Counter(
    r["prior_priority"] for r in results
)

summary = {
    "audit": "QC-R3M-25E-2A",
    "instances": len(results),
    "unique_pdb": len({
        r["pdb_id"] for r in results
    }),
    "source_states": dict(states),
    "prior_priorities": dict(priorities),
    "exception_queue": len(exceptions),
    "remaining_partner_ambiguity": sum(
        r["remaining_partner_ambiguity"] == "TRUE"
        for r in results
    ),
    "source_load_errors": sum(
        bool(r["error"]) for r in results
    ),
    "biological_partner_approvals": 0,
    "training_approvals": 0,
}

out_json.write_text(
    json.dumps(
        summary, indent=2, ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n===== QC-R3M-25E-2A INDEPENDENT SOURCE AUDIT =====")
print("Instances:", len(results))
print("Unique PDB:", summary["unique_pdb"])

print("\nSOURCE EVIDENCE STATES:")
for state, num in states.most_common():
    print(state, num)

print("\nRemaining Partner Ambiguity:",
      summary["remaining_partner_ambiguity"])
print("Exception Queue:", len(exceptions))
print("Source Load Errors:", summary["source_load_errors"])

print("\nSAVED:", out_full)
print("SAVED:", out_exc)
print("SAVED:", out_json)
print("BIOLOGICAL PARTNER APPROVAL CHANGES: NONE")
print("TRAINING APPROVAL CHANGES: NONE")
