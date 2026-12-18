#!/usr/bin/env python3
"""QC-R3M-23D: Alternative protein-chain geometry scan.

Read-only. Structural proximity is not partner approval.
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
SRC = ROOT / "data_curation/processed/sabdab2"
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def clean(x):
    x = str(x or "").strip()
    return "" if x in ("?", ".") else x


def col(d, key, n=None, default=""):
    v = d.get(key, [])
    if not isinstance(v, list):
        v = [v]
    if n is not None and not v:
        return [default] * n
    if n is not None and len(v) != n:
        raise ValueError(key)
    return v


def load(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def protein_chains(d):
    eids = col(d, "_entity_poly.entity_id")
    types = col(d, "_entity_poly.type", len(eids))
    protein_entities = {
        eid for eid, typ in zip(eids, types)
        if clean(typ).lower().startswith("polypeptide")
    }

    labels = col(d, "_struct_asym.id")
    entity_ids = col(
        d, "_struct_asym.entity_id", len(labels)
    )
    return {
        label for label, eid in zip(labels, entity_ids)
        if eid in protein_entities
    }


def coordinates(d, allowed_chains):
    labels = col(d, "_atom_site.label_asym_id")
    n = len(labels)
    seqs = col(d, "_atom_site.label_seq_id", n)
    atoms = col(d, "_atom_site.label_atom_id", n)
    alts = col(d, "_atom_site.label_alt_id", n, ".")
    occs = col(d, "_atom_site.occupancy", n, "1")
    elems = col(d, "_atom_site.type_symbol", n)
    models = col(d, "_atom_site.pdbx_PDB_model_num", n, "1")
    xs = col(d, "_atom_site.Cartn_x", n)
    ys = col(d, "_atom_site.Cartn_y", n)
    zs = col(d, "_atom_site.Cartn_z", n)

    first = next(
        (clean(m) for m in models if clean(m)), "1"
    )

    records = defaultdict(list)

    for i in range(n):
        chain = clean(labels[i])
        seq = clean(seqs[i])

        if chain not in allowed_chains or not seq:
            continue
        if clean(models[i]) != first:
            continue
        if clean(elems[i]).upper() in ("H", "D"):
            continue

        try:
            occ = float(occs[i])
            xyz = (
                float(xs[i]), float(ys[i]), float(zs[i])
            )
        except (ValueError, TypeError):
            continue

        if (
            not math.isfinite(occ)
            or occ <= 0
            or not all(map(math.isfinite, xyz))
        ):
            continue

        records[(chain, seq)].append((
            clean(atoms[i]), clean(alts[i]), occ, xyz
        ))

    # Same representative-altloc policy as QC-R3M-22F.
    result = {}
    for key, items in records.items():
        scores = defaultdict(float)
        for name, alt, occ, xyz in items:
            if alt:
                scores[alt] += occ

        preferred = (
            min(scores, key=lambda a: (-scores[a], a))
            if scores else ""
        )

        best = {}
        for name, alt, occ, xyz in items:
            if alt not in ("", preferred):
                continue
            rank = (int(bool(alt) and alt == preferred), occ)
            if name not in best or rank > best[name][0]:
                best[name] = (rank, xyz)

        result[key] = [v[1] for v in best.values()]

    return result


def flatten(coords, keys):
    points, ids = [], []

    for key in sorted(keys):
        for xyz in coords.get(key, []):
            points.append(xyz)
            ids.append(key)

    return np.asarray(points).reshape(-1, 3), ids


def measure(coords, nb_keys, ag_keys):
    a, aids = flatten(coords, nb_keys)
    b, bids = flatten(coords, ag_keys)

    if not len(a) or not len(b):
        return None, 0, 0, 0

    ta = cKDTree(a)
    tb = cKDTree(b)

    min_distance = float(
        min(ta.query(b, k=1)[0])
    )

    counts = []
    for cutoff in (4.0, 5.0, 6.0):
        neighbors = ta.query_ball_tree(tb, cutoff)
        pairs = {
            (aids[i], bids[j])
            for i, js in enumerate(neighbors)
            for j in js
            if np.linalg.norm(a[i] - b[j]) <= cutoff
        }
        counts.append(len(pairs))

    return min_distance, *counts


low = list(read(BASE / "45_low_contact_review.csv"))
full = {
    r["instance"]: r
    for r in read(BASE / "43_concordant_contact_geometry_full.csv")
}

assert len(low) == 7
targets = {r["instance"] for r in low}

nb = defaultdict(set)
ag = defaultdict(set)

for filename, destination in (
    ("sabdab2_full_nanobody_residue_mapping.csv", nb),
    ("sabdab2_full_antigen_residue_mapping.csv", ag),
):
    for r in read(SRC / filename):
        inst = r["instance"]
        if inst not in targets or r["mapping_status"] != "MAPPED":
            continue

        destination[inst].add((
            clean(r["original_label_chain"]),
            clean(r["original_label_seq_id"]),
        ))

by_path = defaultdict(list)
for r in low:
    inst = r["instance"]
    by_path[Path(full[inst]["source_path"])].append(inst)

output = []

for path, instances in sorted(by_path.items()):
    d = load(path)
    proteins = protein_chains(d)
    coords = coordinates(d, proteins)

    for inst in instances:
        nb_keys = nb[inst]
        ag_keys = ag[inst]
        nb_chains = {k[0] for k in nb_keys}
        selected_chains = {k[0] for k in ag_keys}

        if len(nb_chains) != 1 or len(selected_chains) != 1:
            raise ValueError(f"Unexpected chain composition: {inst}")

        selected_chain = next(iter(selected_chains))

        if selected_chain in nb_chains:
            raise ValueError(f"Self-chain: {inst}")

        candidate_rows = []

        for chain in sorted(proteins - nb_chains):
            chain_keys = {
                k for k in coords if k[0] == chain
            }

            distance, p4, p5, p6 = measure(
                coords, nb_keys, chain_keys
            )

            candidate_rows.append({
                "instance": inst,
                "pdb_id": full[inst]["pdb_id"],
                "candidate_ag_label_chain": chain,
                "is_original_ag": chain == selected_chain,
                "observed_ag_residues": len(chain_keys),
                "minimum_distance_A": distance,
                "contact_pairs_4A": p4,
                "contact_pairs_5A": p5,
                "contact_pairs_6A": p6,
                "original_mapped_ag_pairs_5A": int(
                    full[inst]["selected_pairs_5A"]
                ) if chain == selected_chain else "",
                "partner_approved": "FALSE",
            })

        candidate_rows.sort(
            key=lambda r: (
                -r["contact_pairs_5A"],
                r["candidate_ag_label_chain"]
            )
        )

        for rank, row in enumerate(candidate_rows, 1):
            row["contact_rank"] = rank
            output.append(row)

        print(f"\n===== {inst} =====")
        for row in candidate_rows[:10]:
            print(
                "AG:", row["candidate_ag_label_chain"],
                "original:", row["is_original_ag"],
                "min_A:", row["minimum_distance_A"],
                "4/5/6A:",
                row["contact_pairs_4A"],
                row["contact_pairs_5A"],
                row["contact_pairs_6A"],
                "rank:", row["contact_rank"],
            )

out = BASE / "47_low_contact_alternative_partner_scan.csv"

with out.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(output[0])
    )
    writer.writeheader()
    writer.writerows(output)

print("\nSAVED:", out)
print("TRAINING APPROVAL CHANGES: NONE")
