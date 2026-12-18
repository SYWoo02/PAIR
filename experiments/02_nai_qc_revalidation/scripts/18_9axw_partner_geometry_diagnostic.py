#!/usr/bin/env python3
"""QC-R3M-4: 9AXW candidate pair geometry (diagnostic only)."""

import csv
import gzip
import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
MAP = QC / "outputs/mapping_qc"
COORD = QC / "outputs/coordinate_qc"

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def col(d, key, n=None, default=""):
    v = d.get(key, [])
    if not isinstance(v, list):
        v = [v]
    if n is not None and not v:
        return [default] * n
    if n is not None and len(v) != n:
        raise ValueError("Column length mismatch: " + key)
    return v

source = [
    r for r in read(COORD / "02_priority_structure_coordinate_qc.csv")
    if r["dataset"] == "SAbDab2"
    and r["pdb_id"].lower() == "9axw"
]
assert len(source) == 1
path = Path(source[0]["structure_path"])

with path.open("rb") as f:
    compressed = f.read(2) == b"\x1f\x8b"

if compressed:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = MMCIF2Dict(f)
else:
    d = MMCIF2Dict(str(path))

labels = col(d, "_atom_site.label_asym_id")
n = len(labels)

auths = col(d, "_atom_site.auth_asym_id", n)
seqids = col(d, "_atom_site.label_seq_id", n)
xs = col(d, "_atom_site.Cartn_x", n)
ys = col(d, "_atom_site.Cartn_y", n)
zs = col(d, "_atom_site.Cartn_z", n)
elements = col(d, "_atom_site.type_symbol", n)
models = col(d, "_atom_site.pdbx_PDB_model_num", n, "1")
altlocs = col(d, "_atom_site.label_alt_id", n, ".")
occupancies = col(d, "_atom_site.occupancy", n, "")

first_model = next(
    (v for v in models if v not in ("", ".", "?")), "1"
)

chain_atoms = defaultdict(list)
auth_by_label = defaultdict(set)

for i in range(n):
    if models[i] != first_model:
        continue
    if altlocs[i] not in (".", "?", "A", ""):
        continue
    if elements[i].upper() in ("H", "D"):
        continue

    try:
        seq = int(seqids[i])
        xyz = (float(xs[i]), float(ys[i]), float(zs[i]))
        occ = float(occupancies[i])
    except (ValueError, TypeError):
        continue

    if not np.all(np.isfinite(xyz)):
        continue

    chain_atoms[labels[i]].append((xyz, seq, occ))
    auth_by_label[labels[i]].add(auths[i])


def evaluate(nb_label, ag_label, strict=False):
    nb = [
        x for x in chain_atoms.get(nb_label, [])
        if not strict or x[2] > 0
    ]
    ag = [
        x for x in chain_atoms.get(ag_label, [])
        if not strict or x[2] > 0
    ]

    if not nb or not ag:
        return {
            "min_distance": None,
            "nb_contact_residues": 0,
            "ag_contact_residues": 0,
            "status": "NO_USABLE_ATOMS",
        }

    nb_xyz = np.array([x[0] for x in nb])
    ag_xyz = np.array([x[0] for x in ag])

    tree = cKDTree(ag_xyz)
    dist, nearest = tree.query(nb_xyz, k=1)

    min_dist = float(np.min(dist))

    nb_hits = {
        nb[i][1] for i in np.where(dist <= 5.0)[0]
    }

    # Independent antigen-side query.
    nb_tree = cKDTree(nb_xyz)
    ag_dist, _ = nb_tree.query(ag_xyz, k=1)
    ag_hits = {
        ag[i][1] for i in np.where(ag_dist <= 5.0)[0]
    }

    return {
        "min_distance": round(min_dist, 4),
        "nb_contact_residues": len(nb_hits),
        "ag_contact_residues": len(ag_hits),
        "status": (
            "CONTACT_WITHIN_5A"
            if min_dist <= 5.0
            else "NO_CONTACT_WITHIN_5A"
        ),
    }


candidates = read(
    MAP / "12_9axw_label_partner_candidates.csv"
)

records = []

for r in candidates:
    nb = r["nb_label_chain"]
    antigen_chains = r["candidate_antigen_chains"].split("|")

    for ag in antigen_chains:
        geometry = evaluate(nb, ag)
        strict = evaluate(nb, ag, strict=True)

        records.append({
            "instance": r["instance"],
            "nb_label_chain": nb,
            "nb_auth_chains_json": json.dumps(
                sorted(auth_by_label.get(nb, []))
            ),
            "ag_label_chain": ag,
            "ag_auth_chains_json": json.dumps(
                sorted(auth_by_label.get(ag, []))
            ),
            "min_distance_A": geometry["min_distance"],
            "nb_contact_residues_5A":
                geometry["nb_contact_residues"],
            "ag_contact_residues_5A":
                geometry["ag_contact_residues"],
            "geometry_status": geometry["status"],
            "strict_min_distance_A":
                strict["min_distance"],
            "strict_geometry_status": strict["status"],
            "partner_identity_verified": "FALSE",
            "contact_labels_approved": "FALSE",
        })

out = MAP / "13_9axw_candidate_pair_geometry.csv"

with out.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)

print("===== QC-R3M-4 9AXW PAIR GEOMETRY =====")
print("Instances:", len(candidates))
print("Candidate pairs:", len(records))

for r in records:
    print(
        r["instance"],
        f"NB:{r['nb_label_chain']}",
        f"AG:{r['ag_label_chain']}",
        f"distance:{r['min_distance_A']}",
        f"NB contacts:{r['nb_contact_residues_5A']}",
        f"AG contacts:{r['ag_contact_residues_5A']}",
        r["geometry_status"],
    )

print("\nSAVED:", out)
