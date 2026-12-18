#!/usr/bin/env python3
"""QC-R3M-22E: Altloc sensitivity for the contact pilot.

Read-only audit. No mapping or training approval.
"""

import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"
SRC = ROOT / "data_curation/processed/sabdab2"

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def col(d, name, n=None, default=""):
    vals = d.get(name, [])
    if not isinstance(vals, list):
        vals = [vals]
    if n is not None and not vals:
        return [default] * n
    if n is not None and len(vals) != n:
        raise ValueError(name)
    return vals

def load(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))

pilot = [
    r for r in read(BASE / "40_contact_geometry_pilot.csv")
    if r["has_altloc"] == "TRUE"
]

assert len(pilot) == 8, len(pilot)
selected = {r["instance"] for r in pilot}

nb = defaultdict(set)
ag = defaultdict(set)

for path, target in [
    (SRC / "sabdab2_full_nanobody_residue_mapping.csv", nb),
    (SRC / "sabdab2_full_antigen_residue_mapping.csv", ag),
]:
    for r in read(path):
        if r["instance"] in selected and r["mapping_status"] == "MAPPED":
            target[r["instance"]].add((
                r["original_label_chain"],
                r["original_label_seq_id"],
            ))

def coordinate_index(d, needed):
    labels = col(d, "_atom_site.label_asym_id")
    n = len(labels)

    seqs = col(d, "_atom_site.label_seq_id", n)
    models = col(d, "_atom_site.pdbx_PDB_model_num", n, "1")
    elems = col(d, "_atom_site.type_symbol", n)
    names = col(d, "_atom_site.label_atom_id", n)
    alts = col(d, "_atom_site.label_alt_id", n, ".")
    occs = col(d, "_atom_site.occupancy", n, "1")
    xs = col(d, "_atom_site.Cartn_x", n)
    ys = col(d, "_atom_site.Cartn_y", n)
    zs = col(d, "_atom_site.Cartn_z", n)

    first = next((x for x in models if x not in ("?", ".")), "1")

    # Residue -> atom records.
    records = defaultdict(list)

    for i in range(n):
        if models[i] != first:
            continue
        if elems[i].upper() in ("H", "D"):
            continue

        key = (labels[i], seqs[i])
        if key not in needed:
            continue

        try:
            occ = float(occs[i])
            xyz = (float(xs[i]), float(ys[i]), float(zs[i]))
        except (ValueError, TypeError):
            continue

        if occ <= 0 or not all(map(math.isfinite, xyz)):
            continue

        alt = alts[i] if alts[i] not in ("?", ".") else ""

        records[key].append((names[i], alt, occ, xyz))

    return records

def select_atoms(records, policy):
    coords = {}
    alt_residues = 0

    for key, atoms in records.items():
        alternatives = {
            alt for _, alt, _, _ in atoms if alt
        }

        if alternatives:
            alt_residues += 1

        if policy == "ALL":
            chosen = atoms
        else:
            # Prefer the conformer with greatest summed occupancy.
            scores = defaultdict(float)
            for name, alt, occ, xyz in atoms:
                if alt:
                    scores[alt] += occ

            preferred = (
                sorted(scores, key=lambda a: (-scores[a], a))[0]
                if scores else ""
            )

            compatible = [
                a for a in atoms
                if a[1] in ("", preferred)
            ]

            # Deduplicate atom names, preferring the chosen
            # alternate over the common unlabelled record.
            best = {}
            for a in compatible:
                name, alt, occ, xyz = a
                rank = (alt == preferred and bool(alt), occ)
                if name not in best or rank > best[name][0]:
                    best[name] = (rank, a)

            chosen = [v[1] for v in best.values()]

        if chosen:
            coords[key] = [a[3] for a in chosen]

    return coords, alt_residues

def flatten(coords, keys):
    xyz = []
    residue_ids = []

    for key in sorted(keys):
        for p in coords.get(key, []):
            xyz.append(p)
            residue_ids.append(key)

    return np.asarray(xyz).reshape(-1, 3), residue_ids

def count_contacts(coords, nb_keys, ag_keys, cutoff):
    a, akeys = flatten(coords, nb_keys)
    b, bkeys = flatten(coords, ag_keys)

    if not len(a) or not len(b):
        return 0

    tree_a = cKDTree(a)
    tree_b = cKDTree(b)
    neighbors = tree_a.query_ball_tree(tree_b, cutoff)

    pairs = set()

    for i, js in enumerate(neighbors):
        for j in js:
            if np.linalg.norm(a[i] - b[j]) <= cutoff:
                pairs.add((akeys[i], bkeys[j]))

    return len(pairs)

output = []

for r in pilot:
    inst = r["instance"]
    path = Path(r["source_structure_path"])
    if not path.is_absolute():
        path = ROOT / path

    needed = nb[inst] | ag[inst]
    records = coordinate_index(load(path), needed)

    all_coords, alt_count = select_atoms(records, "ALL")
    clean_coords, _ = select_atoms(records, "SELECTED")

    if {k[0] for k in nb[inst]} & {k[0] for k in ag[inst]}:
        raise ValueError(f"Self-chain: {inst}")

    row = {
        "instance": inst,
        "pdb_id": r["pdb_id"],
        "altloc_mapped_residues": alt_count,
        "original_5A_pairs": r["contact_pairs_5A"],
        "recomputed_all_5A_pairs": count_contacts(
            all_coords, nb[inst], ag[inst], 5.0
        ),
        "selected_4A_pairs": count_contacts(
            clean_coords, nb[inst], ag[inst], 4.0
        ),
        "selected_5A_pairs": count_contacts(
            clean_coords, nb[inst], ag[inst], 5.0
        ),
        "selected_6A_pairs": count_contacts(
            clean_coords, nb[inst], ag[inst], 6.0
        ),
        "partner_approved": "FALSE",
        "training_approved": "FALSE",
    }

    output.append(row)
    print(
        inst,
        "altloc_residues:", alt_count,
        "original:", row["original_5A_pairs"],
        "all:", row["recomputed_all_5A_pairs"],
        "selected:", row["selected_5A_pairs"],
        flush=True
    )

out = BASE / "41_altloc_contact_sensitivity.csv"

with out.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(output[0]))
    writer.writeheader()
    writer.writerows(output)

print("\n===== QC-R3M-22E ALTLOC SENSITIVITY =====")
print("Instances:", len(output))
print("Altloc residues in mapped NB/AG:", sum(
    r["altloc_mapped_residues"] for r in output
))
print("Original vs all-coordinate disagreements:", sum(
    int(r["original_5A_pairs"]) != r["recomputed_all_5A_pairs"]
    for r in output
))
print("All vs selected 5A differences:", sum(
    r["recomputed_all_5A_pairs"] != r["selected_5A_pairs"]
    for r in output
))
print("Selected-policy 5A contact absent:", sum(
    r["selected_5A_pairs"] == 0 for r in output
))
print("SAVED:", out)
print("TRAINING APPROVAL CHANGES: NONE")
