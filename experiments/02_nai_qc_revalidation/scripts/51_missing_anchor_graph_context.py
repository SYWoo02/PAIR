#!/usr/bin/env python3
"""QC-R3M-23E-3: Observed graph context around missing segments.

Diagnostic only; NOT an estimate of missing edges or embedding drift.
Python 3.8 compatible.
"""

import csv
import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
BASE = (ROOT / "experiments/02_nai_qc_revalidation"
        / "outputs/mapping_qc")
SRC = ROOT / "data_curation/processed/sabdab2"


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, records, fields):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def clean(x):
    x = str(x or "").strip()
    return "" if x in ("?", ".") else x


def column(d, name, n=None, default=""):
    v = d.get(name, [])
    if not isinstance(v, list):
        v = [v]
    if n is not None and not v:
        return [default] * n
    if n is not None and len(v) != n:
        raise ValueError("Bad CIF column length: " + name)
    return v


def read_cif(path):
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def coordinates(d, needed):
    labels = column(d, "_atom_site.label_asym_id")
    n = len(labels)
    seqs = column(d, "_atom_site.label_seq_id", n)
    names = column(d, "_atom_site.label_atom_id", n)
    elements = column(d, "_atom_site.type_symbol", n)
    alts = column(d, "_atom_site.label_alt_id", n, ".")
    occs = column(d, "_atom_site.occupancy", n, "1")
    models = column(d, "_atom_site.pdbx_PDB_model_num", n, "1")
    xs = column(d, "_atom_site.Cartn_x", n)
    ys = column(d, "_atom_site.Cartn_y", n)
    zs = column(d, "_atom_site.Cartn_z", n)

    first = next((clean(m) for m in models if clean(m)), "1")
    atoms = defaultdict(list)

    for i in range(n):
        if clean(models[i]) != first:
            continue
        if clean(elements[i]).upper() in ("H", "D"):
            continue
        key = (clean(labels[i]), clean(seqs[i]))
        if key not in needed:
            continue
        try:
            occ = float(occs[i])
            xyz = tuple(float(x[i]) for x in (xs, ys, zs))
        except (ValueError, TypeError):
            continue
        if (not math.isfinite(occ) or occ <= 0
                or not all(math.isfinite(t) for t in xyz)):
            continue
        atoms[key].append(
            (clean(names[i]), clean(alts[i]), occ, xyz)
        )

    result = {}
    for key, entries in atoms.items():
        score = defaultdict(float)
        for name, alt, occ, xyz in entries:
            if alt:
                score[alt] += occ

        preferred = (
            sorted(score, key=lambda a: (-score[a], a))[0]
            if score else ""
        )
        best = {}
        for name, alt, occ, xyz in entries:
            if alt not in ("", preferred):
                continue
            rank = (int(bool(alt) and alt == preferred), occ)
            if name not in best or rank > best[name][0]:
                best[name] = (rank, xyz)

        if best:
            result[key] = np.asarray(
                [v[1] for v in best.values()], dtype=float
            )
    return result


def neighbor_residues(coords, anchor, candidates, cutoff):
    """Unique residue keys within cutoff of observed anchor atoms."""
    if anchor not in coords:
        return set()

    keys = [k for k in sorted(candidates) if k in coords
            and k != anchor]
    if not keys:
        return set()

    points = np.vstack([coords[k] for k in keys])
    owners = [
        k for k in keys for _ in range(len(coords[k]))
    ]
    tree = cKDTree(points)
    found = set()

    for p in coords[anchor]:
        for index in tree.query_ball_point(p, cutoff):
            found.add(owners[index])

    return found


segments = rows(BASE / "48_missing_segment_anchor_proximity.csv")
assert len(segments) == 40, len(segments)

full = {
    r["instance"]: r
    for r in rows(BASE / "43_concordant_contact_geometry_full.csv")
}
instances = {r["instance"] for r in segments}
assert len(instances) == 12, len(instances)

mapped = defaultdict(set)

for side, filename in (
    ("NB", "sabdab2_full_nanobody_residue_mapping.csv"),
    ("AG", "sabdab2_full_antigen_residue_mapping.csv"),
):
    with open(SRC / filename, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            inst = r["instance"]
            if inst not in instances or r["mapping_status"] != "MAPPED":
                continue
            mapped[(inst, side)].add((
                clean(r["original_label_chain"]),
                clean(r["original_label_seq_id"])
            ))

by_path = defaultdict(list)
for inst in instances:
    path = Path(full[inst]["source_path"])
    if not path.is_absolute():
        path = ROOT / path
    by_path[path].append(inst)

coords_by_path = {}
for path, group in by_path.items():
    needed = set()
    for inst in group:
        needed |= mapped[(inst, "NB")]
        needed |= mapped[(inst, "AG")]
    coords_by_path[str(path)] = coordinates(read_cif(path), needed)

path_by_instance = {
    inst: str(path)
    for path, group in by_path.items()
    for inst in group
}

detail = []
summary = []

for segment in segments:
    inst = segment["instance"]
    side = segment["side"]
    opposite = "AG" if side == "NB" else "NB"
    coords = coords_by_path[path_by_instance[inst]]
    own = mapped[(inst, side)]
    partner = mapped[(inst, opposite)]

    anchor_records = []
    for flank in ("left", "right"):
        seq = clean(segment[flank + "_anchor_seq_id"])
        if not seq:
            continue

        key = (segment["label_chain"], seq)
        if key not in own or key not in coords:
            raise RuntimeError("Anchor mismatch: {} {}".format(inst, key))

        p5 = neighbor_residues(coords, key, partner, 5.0)
        p10 = neighbor_residues(coords, key, partner, 10.0)

        # Exclude other chains when estimating SAME-CHAIN local context.
        own_chain = {k for k in own if k[0] == key[0]}
        s8 = neighbor_residues(coords, key, own_chain, 8.0)

        rec = {
            "instance": inst,
            "side": side,
            "missing_chain": segment["label_chain"],
            "missing_start": segment["start_label_seq_id"],
            "missing_end": segment["end_label_seq_id"],
            "flank": flank,
            "anchor_seq_id": seq,
            "anchor_contact_degree_5A": len(p5),
            "anchor_partner_neighbors_10A": len(p10),
            "anchor_same_chain_neighbors_8A": len(s8),
            "anchor_has_5A_contact": int(bool(p5)),
            "anchor_context_only": "TRUE",
        }
        anchor_records.append(rec)
        detail.append(rec)

    max_contact = max(
        [r["anchor_contact_degree_5A"] for r in anchor_records],
        default=0
    )
    max_partner10 = max(
        [r["anchor_partner_neighbors_10A"] for r in anchor_records],
        default=0
    )
    max_same8 = max(
        [r["anchor_same_chain_neighbors_8A"] for r in anchor_records],
        default=0
    )

    if max_contact:
        status = "OBSERVED_ANCHOR_CONTACT_REVIEW"
    elif max_partner10:
        status = "OBSERVED_ANCHOR_NEAR_REVIEW"
    else:
        status = "NO_LOCAL_CONTACT_EVIDENCE_UNRESOLVED"

    summary.append({
        "instance": inst,
        "pdb_id": segment["pdb_id"],
        "side": side,
        "chain": segment["label_chain"],
        "missing_start": segment["start_label_seq_id"],
        "missing_end": segment["end_label_seq_id"],
        "missing_length": segment["missing_count"],
        "available_anchor_count": len(anchor_records),
        "max_anchor_contact_degree_5A": max_contact,
        "max_anchor_partner_neighbors_10A": max_partner10,
        "max_anchor_same_chain_neighbors_8A": max_same8,
        "graph_context_review": status,
        "actual_missing_edges_known": "FALSE",
        "training_approved": "FALSE",
    })

detail_out = BASE / "51_missing_anchor_graph_context.csv"
summary_out = BASE / "51_missing_graph_context_summary.csv"

detail_fields = [
    "instance", "side", "missing_chain", "missing_start",
    "missing_end", "flank", "anchor_seq_id",
    "anchor_contact_degree_5A",
    "anchor_partner_neighbors_10A",
    "anchor_same_chain_neighbors_8A",
    "anchor_has_5A_contact", "anchor_context_only"
]
summary_fields = [
    "instance", "pdb_id", "side", "chain",
    "missing_start", "missing_end", "missing_length",
    "available_anchor_count",
    "max_anchor_contact_degree_5A",
    "max_anchor_partner_neighbors_10A",
    "max_anchor_same_chain_neighbors_8A",
    "graph_context_review",
    "actual_missing_edges_known", "training_approved"
]

write(detail_out, detail, detail_fields)
write(summary_out, summary, summary_fields)

print("===== QC-R3M-23E-3 GRAPH CONTEXT =====")
print("Instances:", len(instances))
print("Missing segments:", len(summary))
print("Observed anchor records:", len(detail))

for status, count in Counter(
    r["graph_context_review"] for r in summary
).most_common():
    print(status, count)

print("\nSEGMENTS WITH OBSERVED ANCHOR CONTACT:")
for r in summary:
    if r["max_anchor_contact_degree_5A"]:
        print(
            r["instance"], r["side"],
            r["chain"],
            "{}-{}".format(r["missing_start"], r["missing_end"]),
            "contact_degree:", r["max_anchor_contact_degree_5A"],
            "partner_neighbors_10A:",
            r["max_anchor_partner_neighbors_10A"],
        )

print("\nSAVED:", detail_out)
print("SAVED:", summary_out)
print("TRAINING APPROVAL CHANGES: NONE")
