#!/usr/bin/env python3
"""QC-R3M-23B: Coordinate gap causes and low-contact review.

Read-only source files. No mapping or label approval.
"""

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "data_curation/processed/sabdab2"
BASE = (
    ROOT / "experiments/02_nai_qc_revalidation/"
    "outputs/mapping_qc"
)

FULL = BASE / "43_concordant_contact_geometry_full.csv"
OUT = BASE / "45_coordinate_gap_cause_audit.csv"
LOW_OUT = BASE / "45_low_contact_review.csv"

TARGET_PDB = {"7n9t", "6ey6", "8g0w"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def clean(v):
    v = str(v or "").strip()
    return "" if v in ("?", ".") else v


def column(d, key, n=None, default=""):
    v = d.get(key, [])
    if not isinstance(v, list):
        v = [v]
    if n is not None and not v:
        return [default] * n
    if n is not None and len(v) != n:
        raise ValueError(f"Column length mismatch: {key}")
    return v


def load_cif(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


full = list(read(FULL))
assert len(full) == 1730

targets = {
    r["instance"]: r
    for r in full
    if r["pdb_id"].lower() in TARGET_PDB
}

assert len(targets) == 15, len(targets)

nb = defaultdict(set)
ag = defaultdict(set)

for filename, dest in (
    ("sabdab2_full_nanobody_residue_mapping.csv", nb),
    ("sabdab2_full_antigen_residue_mapping.csv", ag),
):
    for r in read(SRC / filename):
        inst = r["instance"]
        if inst not in targets:
            continue
        if r["mapping_status"].strip() != "MAPPED":
            continue
        dest[inst].add((
            clean(r["original_label_chain"]),
            clean(r["original_label_seq_id"]),
        ))

by_pdb = defaultdict(list)
for inst, r in targets.items():
    by_pdb[r["pdb_id"].lower()].append(inst)

output = []
cause_counts = Counter()

for pdb, instances in sorted(by_pdb.items()):
    paths = {targets[i]["source_path"] for i in instances}
    assert len(paths) == 1, (pdb, paths)

    path = Path(next(iter(paths)))
    d = load_cif(path)

    labels = column(d, "_atom_site.label_asym_id")
    n = len(labels)

    seqs = column(d, "_atom_site.label_seq_id", n)
    models = column(
        d, "_atom_site.pdbx_PDB_model_num", n, "1"
    )
    elements = column(d, "_atom_site.type_symbol", n)
    occs = column(d, "_atom_site.occupancy", n, "1")
    xs = column(d, "_atom_site.Cartn_x", n)
    ys = column(d, "_atom_site.Cartn_y", n)
    zs = column(d, "_atom_site.Cartn_z", n)

    first_model = next(
        (clean(x) for x in models if clean(x)), "1"
    )

    needed = set()
    for inst in instances:
        needed |= nb[inst] | ag[inst]

    atom_stats = defaultdict(lambda: {
        "heavy_atoms": 0,
        "positive_occupancy_atoms": 0,
        "zero_or_negative_occupancy_atoms": 0,
        "invalid_coordinates": 0,
        "valid_heavy_atoms": 0,
    })

    for j in range(n):
        if clean(models[j]) != first_model:
            continue

        if clean(elements[j]).upper() in ("H", "D"):
            continue

        key = (clean(labels[j]), clean(seqs[j]))
        if key not in needed:
            continue

        s = atom_stats[key]
        s["heavy_atoms"] += 1

        try:
            occ = float(occs[j])
        except (ValueError, TypeError):
            s["invalid_coordinates"] += 1
            continue

        if not math.isfinite(occ):
            s["invalid_coordinates"] += 1
            continue

        if occ <= 0:
            s["zero_or_negative_occupancy_atoms"] += 1
            continue

        s["positive_occupancy_atoms"] += 1

        try:
            xyz = (
                float(xs[j]),
                float(ys[j]),
                float(zs[j]),
            )
            valid = all(math.isfinite(x) for x in xyz)
        except (ValueError, TypeError):
            valid = False

        if valid:
            s["valid_heavy_atoms"] += 1
        else:
            s["invalid_coordinates"] += 1

    print(f"\n===== {pdb.upper()} =====")

    for inst in sorted(instances):
        for side, keys in (("NB", nb[inst]), ("AG", ag[inst])):
            absent = 0

            for key in sorted(keys):
                s = atom_stats[key]

                if s["valid_heavy_atoms"] > 0:
                    continue

                if s["heavy_atoms"] == 0:
                    cause = "ATOM_RECORD_ABSENT"
                elif (
                    s["positive_occupancy_atoms"] == 0
                    and s["zero_or_negative_occupancy_atoms"] > 0
                    and s["invalid_coordinates"] == 0
                ):
                    cause = "ZERO_OCCUPANCY_ONLY"
                else:
                    cause = "INVALID_COORDINATES"

                absent += 1
                cause_counts[(side, cause)] += 1

                output.append({
                    "instance": inst,
                    "pdb_id": pdb,
                    "side": side,
                    "label_chain": key[0],
                    "label_seq_id": key[1],
                    "cause": cause,
                    **s,
                    "contact_label_approved": "FALSE",
                })

            expected = (
                int(targets[inst][f"{side.lower()}_mapped_residues"])
                - int(targets[inst][f"{side.lower()}_observed_residues"])
            )

            assert absent == expected, (
                inst, side, absent, expected
            )

            print(inst, side, "missing:", absent)

with OUT.open("w", encoding="utf-8", newline="") as f:
    fields = (
        list(output[0])
        if output else [
            "instance", "pdb_id", "side",
            "label_chain", "label_seq_id",
            "cause", "contact_label_approved"
        ]
    )
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(output)

print("\n===== COORDINATE GAP CAUSES =====")
for (side, cause), count in sorted(cause_counts.items()):
    print(side, cause, count)

print("Missing residue records:", len(output))

# Low-contact triage, without excluding anything.
low = [
    r for r in full
    if r["geometry_status"] == "CONTACT_FOUND_CANDIDATE"
    and int(r["selected_pairs_5A"]) <= 10
]

low.sort(
    key=lambda r: (
        int(r["selected_pairs_5A"]),
        r["instance"]
    )
)

low_rows = [{
    "instance": r["instance"],
    "pdb_id": r["pdb_id"],
    "contact_pairs_4A": r["selected_pairs_4A"],
    "contact_pairs_5A": r["selected_pairs_5A"],
    "contact_pairs_6A": r["selected_pairs_6A"],
    "nb_contact_residues_5A":
        r["nb_contact_residues_5A"],
    "ag_contact_residues_5A":
        r["ag_contact_residues_5A"],
    "geometry_review": "LOW_CONTACT_REVIEW",
    "training_approved": "FALSE",
} for r in low]

with LOW_OUT.open("w", encoding="utf-8", newline="") as f:
    fields = [
        "instance", "pdb_id",
        "contact_pairs_4A",
        "contact_pairs_5A",
        "contact_pairs_6A",
        "nb_contact_residues_5A",
        "ag_contact_residues_5A",
        "geometry_review",
        "training_approved",
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(low_rows)

print("\n===== LOW CONTACT INTERFACES =====")
print("Contact pairs <= 10:", len(low))
print("Unique PDB:", len({r["pdb_id"] for r in low}))

for r in low_rows[:30]:
    print(
        r["instance"],
        "4A:", r["contact_pairs_4A"],
        "5A:", r["contact_pairs_5A"],
        "6A:", r["contact_pairs_6A"],
        "NB:", r["nb_contact_residues_5A"],
        "AG:", r["ag_contact_residues_5A"]
    )

print("\nSAVED:", OUT)
print("SAVED:", LOW_OUT)
print("TRAINING APPROVAL CHANGES: NONE")
