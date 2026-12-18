#!/usr/bin/env python3
"""QC-R3M-22D: Independent coordinate-contact pilot.

30 distinct PDBs, one concordant candidate each.
Read-only inputs. No partner or training approval.
"""

import csv
import gzip
import json
import math
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "data_curation/processed/sabdab2"
BASE = (
    ROOT / "experiments/02_nai_qc_revalidation/"
    "outputs/mapping_qc"
)

LIMIT = 30

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def clean(x):
    x = str(x or "").strip()
    return "" if x in ("?", ".") else x

def values(d, key, n=None, default=""):
    v = d.get(key, [])
    if not isinstance(v, list):
        v = [v]
    if n is not None and not v:
        return [default] * n
    if n is not None and len(v) != n:
        raise ValueError(f"Bad column length: {key}")
    return v

def load_cif(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))

manifest = read(BASE / "32_sabdab2_eligibility_manifest.csv")
integrity = {
    r["instance"]: r
    for r in read(BASE / "38_residue_mapping_integrity.csv")
}
resolver = {
    r["instance"]: r
    for r in read(BASE / "09_chain_resolver_v2_adjudication.csv")
}
source = {
    r["instance"]: r
    for r in read(SRC / "sabdab2_full_instance_mapping.csv")
}

# Deterministic pilot: first eligible instance per PDB.
selected = []
seen_pdb = set()

for r in sorted(manifest, key=lambda x: (x["pdb_id"], x["instance"])):
    inst = r["instance"]
    pdb = r["pdb_id"]

    if r["qc_priority"] != "NAMESPACE_CONCORDANT_CANDIDATE":
        continue
    if integrity[inst]["residue_qc_readiness"] != "RESIDUE_QC_CANDIDATE":
        continue
    if resolver[inst]["resolver_v2_status"] != "MAPPED_CANDIDATE":
        continue
    if pdb in seen_pdb:
        continue

    seen_pdb.add(pdb)
    selected.append(inst)

    if len(selected) == LIMIT:
        break

assert len(selected) == LIMIT
selected_set = set(selected)

# Only retain mapped residue identifiers for selected instances.
nb = defaultdict(set)
ag = defaultdict(set)
ag_tokens = defaultdict(lambda: defaultdict(set))

for r in read(SRC / "sabdab2_full_nanobody_residue_mapping.csv"):
    inst = r["instance"]
    if inst in selected_set and r["mapping_status"] == "MAPPED":
        nb[inst].add((
            clean(r["original_label_chain"]),
            clean(r["original_label_seq_id"]),
        ))

for r in read(SRC / "sabdab2_full_antigen_residue_mapping.csv"):
    inst = r["instance"]
    if inst in selected_set and r["mapping_status"] == "MAPPED":
        key = (
            clean(r["original_label_chain"]),
            clean(r["original_label_seq_id"]),
        )
        ag[inst].add(key)
        ag_tokens[inst][r["antigen_token"]].add(key)

def atom_residues(d):
    labels = values(d, "_atom_site.label_asym_id")
    n = len(labels)
    seqs = values(d, "_atom_site.label_seq_id", n)
    elements = values(d, "_atom_site.type_symbol", n)
    models = values(d, "_atom_site.pdbx_PDB_model_num", n, "1")
    occs = values(d, "_atom_site.occupancy", n, "1")
    altlocs = values(d, "_atom_site.label_alt_id", n, ".")
    xs = values(d, "_atom_site.Cartn_x", n)
    ys = values(d, "_atom_site.Cartn_y", n)
    zs = values(d, "_atom_site.Cartn_z", n)

    first_model = next(
        (clean(x) for x in models if clean(x)), "1"
    )

    coords = defaultdict(list)
    has_altloc = False

    for i in range(n):
        if clean(models[i]) != first_model:
            continue
        if clean(elements[i]).upper() in ("H", "D"):
            continue

        key = (clean(labels[i]), clean(seqs[i]))

        if not key[0] or not key[1]:
            continue

        try:
            occ = float(occs[i])
            xyz = (float(xs[i]), float(ys[i]), float(zs[i]))
        except (TypeError, ValueError):
            continue

        if occ <= 0 or not all(math.isfinite(x) for x in xyz):
            continue

        if clean(altlocs[i]):
            has_altloc = True

        coords[key].append(xyz)

    return coords, has_altloc

def flatten(coords, residue_keys):
    atoms = []
    residues = []

    for key in sorted(residue_keys):
        for xyz in coords.get(key, []):
            atoms.append(xyz)
            residues.append(key)

    if not atoms:
        return np.empty((0, 3)), []

    return np.asarray(atoms, dtype=float), residues

def contacts(a_xyz, a_keys, b_xyz, b_keys, threshold):
    tree_a = cKDTree(a_xyz)
    tree_b = cKDTree(b_xyz)

    neighbors = tree_a.query_ball_tree(tree_b, threshold)

    pairs = {
        (a_keys[i], b_keys[j])
        for i, js in enumerate(neighbors)
        for j in js
        if np.linalg.norm(a_xyz[i] - b_xyz[j]) <= threshold
    }

    return pairs

results = []

for i, inst in enumerate(selected, 1):
    meta = source[inst]
    pdb = meta["pdb_id"]

    raw_path = clean(meta["source_structure_path"])
    path = Path(raw_path)
    if not path.is_absolute():
        path = ROOT / path

    row = {
        "instance": inst,
        "pdb_id": pdb,
        "source_structure_path": str(path),
        "nb_mapped_residues": len(nb[inst]),
        "ag_mapped_residues": len(ag[inst]),
        "nb_observed_residues": 0,
        "ag_observed_residues": 0,
        "contact_pairs_4A": 0,
        "contact_pairs_5A": 0,
        "contact_pairs_6A": 0,
        "nb_contact_residues_5A": 0,
        "ag_contact_residues_5A": 0,
        "has_altloc": "FALSE",
        "geometry_status": "",
        "error": "",
        "partner_approved": "FALSE",
        "training_approved": "FALSE",
    }

    try:
        d = load_cif(path)
        coords, has_altloc = atom_residues(d)
        row["has_altloc"] = str(has_altloc).upper()

        nb_keys = nb[inst]
        ag_keys = ag[inst]

        row["nb_observed_residues"] = sum(
            key in coords for key in nb_keys
        )
        row["ag_observed_residues"] = sum(
            key in coords for key in ag_keys
        )

        nb_chains = {key[0] for key in nb_keys}
        ag_chains = {key[0] for key in ag_keys}

        if nb_chains & ag_chains:
            row["geometry_status"] = "SELF_CHAIN_REVIEW"
        else:
            a_xyz, a_keys = flatten(coords, nb_keys)
            b_xyz, b_keys = flatten(coords, ag_keys)

            if len(a_xyz) == 0 or len(b_xyz) == 0:
                row["geometry_status"] = "NO_OBSERVED_ATOMS"
            else:
                c4 = contacts(a_xyz, a_keys, b_xyz, b_keys, 4.0)
                c5 = contacts(a_xyz, a_keys, b_xyz, b_keys, 5.0)
                c6 = contacts(a_xyz, a_keys, b_xyz, b_keys, 6.0)

                row["contact_pairs_4A"] = len(c4)
                row["contact_pairs_5A"] = len(c5)
                row["contact_pairs_6A"] = len(c6)

                row["nb_contact_residues_5A"] = len({
                    x[0] for x in c5
                })
                row["ag_contact_residues_5A"] = len({
                    x[1] for x in c5
                })

                row["geometry_status"] = (
                    "CONTACT_FOUND_CANDIDATE" if c5
                    else "NO_5A_CONTACT_REVIEW"
                )

    except Exception as exc:
        row["geometry_status"] = "ERROR"
        row["error"] = f"{type(exc).__name__}: {exc}"[:300]

    results.append(row)
    print(
        f"PILOT {i}/{LIMIT}",
        pdb, inst,
        row["geometry_status"],
        "5A_pairs=", row["contact_pairs_5A"],
        flush=True
    )

out = BASE / "40_contact_geometry_pilot.csv"

with out.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)

print("\n===== QC-R3M-22D CONTACT PILOT =====")
print("Instances:", len(results))
print("PDB:", len({r["pdb_id"] for r in results}))

print("\nGEOMETRY STATUS:")
for k, v in Counter(
    r["geometry_status"] for r in results
).most_common():
    print(k, v)

print("\nOBSERVED RESIDUE COVERAGE:")
print(
    "NB:", sum(r["nb_observed_residues"] for r in results),
    "/", sum(r["nb_mapped_residues"] for r in results)
)
print(
    "AG:", sum(r["ag_observed_residues"] for r in results),
    "/", sum(r["ag_mapped_residues"] for r in results)
)

print("\nALTLOC PRESENT:", sum(
    r["has_altloc"] == "TRUE" for r in results
))
print("SELF-CHAIN:", sum(
    r["geometry_status"] == "SELF_CHAIN_REVIEW"
    for r in results
))

print("\nSAVED:", out)
print("TRAINING APPROVAL CHANGES: NONE")
