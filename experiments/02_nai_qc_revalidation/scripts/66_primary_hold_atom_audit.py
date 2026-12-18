#!/usr/bin/env python3
"""QC-R3M-25B-3: Targeted atom audit for 16 primary HOLD recommendations.
Python 3.8. Read-only. No approval changes.
"""
import csv
import gzip
import json
import math
from pathlib import Path
from collections import Counter, defaultdict
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"
SRC = ROOT / "data_curation/processed/sabdab2"

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def clean(x):
    x = str(x or "").strip()
    return "" if x in ("", ".", "?") else x

def column(d, key):
    v = d.get(key, [])
    return v if isinstance(v, list) else [v]

def load_cif(path):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))

def write(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)

gate = {r["instance"]: r for r in read(
    BASE / "63_primary_v1_candidate_gate.csv"
)}
triage = [r for r in read(
    BASE / "65_primary_vh_risk_triage.csv"
) if r["recommended_next_action"] == "HOLD_PENDING_VERIFICATION"]

assert len(triage) == 16

target = {r["instance"] for r in triage}
vh = defaultdict(list)

with (SRC / "sabdab2_full_nanobody_residue_mapping.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    for r in csv.DictReader(f):
        if r["instance"] in target:
            vh[r["instance"]].append(r)

assert set(vh) == target

by_path = defaultdict(list)
for r in triage:
    inst = r["instance"]
    path = Path(gate[inst]["source_structure_path"])
    if not path.is_absolute():
        path = ROOT / path
    by_path[path].append(inst)

details = []
errors = []
processed = set()

for path, instances in sorted(by_path.items(), key=lambda x: str(x[0])):
    try:
        d = load_cif(path)

        names = [
            "_atom_site.label_asym_id",
            "_atom_site.label_seq_id",
            "_atom_site.label_comp_id",
            "_atom_site.type_symbol",
            "_atom_site.occupancy",
        ]
        arrays = [column(d, k) for k in names]
        if len(set(map(len, arrays))) != 1:
            raise ValueError("atom_site length mismatch")

        n = len(arrays[0])
        models = column(d, "_atom_site.pdbx_PDB_model_num")
        if len(models) not in (0, n):
            raise ValueError("model column length mismatch")

        first_model = clean(models[0]) if len(models) == n else ""

        atoms = defaultdict(list)

        for i in range(n):
            if models and clean(models[i]) != first_model:
                continue

            label, seq, comp, element, occ = (
                clean(a[i]) for a in arrays
            )
            if not label or not seq or not comp:
                continue
            if element.upper() in ("H", "D"):
                continue
            try:
                occupancy = float(occ)
            except ValueError:
                continue
            if not math.isfinite(occupancy) or occupancy <= 0:
                continue

            atoms[(label, seq)].append(comp)

        for inst in instances:
            for r in vh[inst]:
                status = clean(r["mapping_status"])
                label = clean(r["original_label_chain"])
                seq = clean(r["original_label_seq_id"])
                comps = atoms.get((label, seq), []) if label and seq else []

                details.append({
                    "instance": inst,
                    "pdb_id": gate[inst]["pdb_id"],
                    "vh_sequence_index": r["vh_sequence_index"],
                    "vh_amino_acid": r["vh_amino_acid"],
                    "mapping_status": status,
                    "original_label_chain": label,
                    "original_label_seq_id": seq,
                    "original_reference_amino_acid":
                        r["original_reference_amino_acid"],
                    "original_observed_amino_acid":
                        r["original_observed_amino_acid"],
                    "coordinate_key_available": str(
                        bool(label and seq)).upper(),
                    "positive_occupancy_heavy_atom_records": len(comps),
                    "atom_component_codes": "|".join(sorted(set(comps))),
                    "atoms_present_at_mapping_key": str(
                        bool(comps)).upper(),
                })
            processed.add(inst)

    except Exception as exc:
        for inst in instances:
            errors.append({
                "instance": inst,
                "source_structure_path": str(path),
                "error": "{}: {}".format(type(exc).__name__, exc),
            })

by_inst = defaultdict(list)
for r in details:
    by_inst[r["instance"]].append(r)

summary_rows = []

for inst in sorted(target):
    rr = by_inst.get(inst, [])
    status = Counter(r["mapping_status"] for r in rr)
    with_atoms = Counter(
        r["mapping_status"]
        for r in rr
        if r["atoms_present_at_mapping_key"] == "TRUE"
    )
    missing_key = Counter(
        r["mapping_status"]
        for r in rr
        if r["coordinate_key_available"] == "FALSE"
    )

    summary_rows.append({
        "instance": inst,
        "pdb_id": gate[inst]["pdb_id"],
        "vh_total": len(rr),
        "status_counts": json.dumps(dict(status), sort_keys=True),
        "atom_present_by_status": json.dumps(
            dict(with_atoms), sort_keys=True),
        "missing_coordinate_key_by_status": json.dumps(
            dict(missing_key), sort_keys=True),
        "noncanonical_with_atoms":
            with_atoms["NONCANONICAL_REFERENCE"],
        "unobserved_with_atoms": with_atoms["UNOBSERVED"],
        "unobserved_without_coordinate_key":
            missing_key["UNOBSERVED"],
        "audit_completed": str(inst in processed).upper(),
        "training_eligible": "FALSE",
    })

out_detail = BASE / "66_primary_hold_atom_details.csv"
out_summary = BASE / "66_primary_hold_atom_summary.csv"
out_error = BASE / "66_primary_hold_atom_errors.csv"

detail_fields = [
    "instance", "pdb_id", "vh_sequence_index", "vh_amino_acid",
    "mapping_status", "original_label_chain",
    "original_label_seq_id", "original_reference_amino_acid",
    "original_observed_amino_acid", "coordinate_key_available",
    "positive_occupancy_heavy_atom_records",
    "atom_component_codes", "atoms_present_at_mapping_key"
]
write(out_detail, details, detail_fields)
write(out_summary, summary_rows, list(summary_rows[0]))
write(out_error, errors, ["instance", "source_structure_path", "error"])

print("===== QC-R3M-25B-3 TARGETED HOLD ATOM AUDIT =====")
print("Target instances:", len(target))
print("Processed:", len(processed))
print("Errors:", len(errors))

for r in summary_rows:
    print(
        r["instance"],
        "noncanonical_atoms:", r["noncanonical_with_atoms"],
        "unobserved_atoms:", r["unobserved_with_atoms"],
        "unobserved_no_key:",
            r["unobserved_without_coordinate_key"],
        "complete:", r["audit_completed"]
    )

print("SAVED:", out_detail)
print("SAVED:", out_summary)
print("SAVED:", out_error)
print("TRAINING APPROVAL CHANGES: NONE")
