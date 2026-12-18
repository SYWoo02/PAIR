#!/usr/bin/env python3
"""QC-R3M-10B: Geometry comparison for conflict candidates.

Diagnostic only. Never changes existing mapping or approves labels.
"""

import csv
import gzip
import json
import numpy as np

from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
SRC = ROOT / "data_curation"
OUT = QC / "outputs/mapping_qc"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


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
        raise ValueError("Column length mismatch: " + key)
    return v


def load_cif(path):
    with path.open("rb") as f:
        gz = f.read(2) == b"\x1f\x8b"

    if gz:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def extract_structure(path):
    d = load_cif(path)

    asym = column(d, "_struct_asym.id")
    entities = column(d, "_struct_asym.entity_id", len(asym))
    entity_by_label = dict(zip(asym, entities))

    labels = column(d, "_atom_site.label_asym_id")
    n = len(labels)

    seqids = column(d, "_atom_site.label_seq_id", n)
    x = column(d, "_atom_site.Cartn_x", n)
    y = column(d, "_atom_site.Cartn_y", n)
    z = column(d, "_atom_site.Cartn_z", n)

    elements = column(d, "_atom_site.type_symbol", n)
    models = column(d, "_atom_site.pdbx_PDB_model_num", n, "1")
    alts = column(d, "_atom_site.label_alt_id", n, ".")
    occs = column(d, "_atom_site.occupancy", n, "1")

    first = next(
        (clean(m) for m in models if clean(m)), "1"
    )

    chains = defaultdict(lambda: {"xyz": [], "seq": []})

    for i in range(n):
        if clean(models[i]) != first:
            continue
        if clean(alts[i]) not in ("", "A"):
            continue
        if clean(elements[i]).upper() in ("H", "D"):
            continue

        try:
            seq = int(clean(seqids[i]))
            xyz = (
                float(x[i]), float(y[i]), float(z[i])
            )
            occ = float(occs[i])
        except (ValueError, TypeError):
            continue

        if occ <= 0 or not np.all(np.isfinite(xyz)):
            continue

        label = clean(labels[i])
        chains[label]["xyz"].append(xyz)
        chains[label]["seq"].append(seq)

    for c in chains.values():
        c["xyz"] = np.asarray(c["xyz"], dtype=float)
        c["seq"] = np.asarray(c["seq"], dtype=int)

    return chains, entity_by_label


def geometry(nb, ag):
    empty = {
        "min_distance_A": None,
        "nb_contacts_4A": 0,
        "ag_contacts_4A": 0,
        "nb_contacts_5A": 0,
        "ag_contacts_5A": 0,
        "nb_contacts_6A": 0,
        "ag_contacts_6A": 0,
        "status": "NO_USABLE_ATOMS",
    }

    if nb is None or ag is None:
        return empty.copy()

    a = nb["xyz"]
    b = ag["xyz"]

    if len(a) == 0 or len(b) == 0:
        return empty.copy()

    dist_a, _ = cKDTree(b).query(a)
    dist_b, _ = cKDTree(a).query(b)

    result = {
        "min_distance_A": round(
            float(np.min(dist_a)), 4
        ),
    }

    for cutoff in (4, 5, 6):
        result[f"nb_contacts_{cutoff}A"] = len(set(
            nb["seq"][dist_a <= cutoff].tolist()
        ))
        result[f"ag_contacts_{cutoff}A"] = len(set(
            ag["seq"][dist_b <= cutoff].tolist()
        ))

    result["status"] = (
        "CONTACT_5A"
        if result["min_distance_A"] <= 5
        else "NO_CONTACT_5A"
    )
    return result


targets = read(
    OUT / "22_antigen_conflict_provenance_targets.csv"
)

metadata = {
    r["instance"]: r
    for r in read(
        SRC / "processed/sabdab2/"
        "sabdab2_full_instance_mapping.csv"
    )
}

assert len(targets) == 40

by_pdb = defaultdict(list)
for r in targets:
    by_pdb[r["pdb_id"]].append(r)

records = []
pdb_errors = {}

for pdb, rows in sorted(by_pdb.items()):
    # Resolve the structure from original instance provenance.
    # This follows the policy used by QC-R3M-6.
    paths = {
        str(metadata[r["instance"]].get(
            "source_structure_path", ""
        )).strip()
        for r in rows
    }

    paths.discard("")

    if len(paths) != 1:
        pdb_errors[pdb] = (
            "STRUCTURE_PATH_NOT_UNIQUE_OR_MISSING: "
            + repr(sorted(paths))
        )
        continue

    path = Path(next(iter(paths)))

    if not path.is_absolute():
        path = ROOT / path

    if not path.is_file():
        pdb_errors[pdb] = (
            "STRUCTURE_FILE_NOT_FOUND: " + str(path)
        )
        continue

    try:
        chains, entity_by_label = extract_structure(path)
    except Exception as exc:
        pdb_errors[pdb] = (
            f"{type(exc).__name__}: {exc}"
        )
        continue

    for r in rows:
        inst = r["instance"]
        meta = metadata[inst]

        nb_label = clean(meta["nanobody_label_chain"])
        nb = chains.get(nb_label)

        candidate_groups = [
            (
                "LABEL",
                json.loads(
                    r["label_candidate_chains_json"]
                )
            ),
            (
                "AUTH",
                json.loads(
                    r["auth_candidate_chains_json"]
                )
            ),
        ]

        for namespace, candidates in candidate_groups:
            for ag_label in candidates:
                ag = chains.get(ag_label)

                metrics = geometry(nb, ag)

                records.append({
                    "pdb_id": pdb,
                    "instance": inst,
                    "original_hchain":
                        clean(meta.get("sabdab2_hchain")),
                    "nb_label_chain": nb_label,
                    "antigen_token": r["antigen_token"],
                    "candidate_namespace": namespace,
                    "ag_label_chain": ag_label,
                    "ag_entity_id":
                        entity_by_label.get(ag_label, ""),
                    **metrics,
                    "namespace_provenance_verified": "FALSE",
                    "partner_approved": "FALSE",
                    "epitope_approved": "FALSE",
                })

out = (
    OUT / "23_antigen_conflict_geometry_comparison.csv"
)

if not records:
    raise RuntimeError(
        f"No records generated: {pdb_errors}"
    )

with out.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(records[0])
    )
    writer.writeheader()
    writer.writerows(records)

summary = Counter(
    (r["candidate_namespace"], r["status"])
    for r in records
)

print("===== QC-R3M-10B GEOMETRY COMPARISON =====")
print("Target records:", len(targets))
print("Candidate geometry records:", len(records))
print("PDB errors:", pdb_errors)

print("\nCONTACT STATUS:")
for key, count in sorted(summary.items()):
    print(key, count)

print("\nCANDIDATE COMPARISONS:")

for r in records:
    print(
        r["instance"],
        "token:", r["antigen_token"],
        r["candidate_namespace"],
        "NB:", r["nb_label_chain"],
        "AG:", r["ag_label_chain"],
        "entity:", r["ag_entity_id"],
        "min_A:", r["min_distance_A"],
        "NB_5A:", r["nb_contacts_5A"],
        "AG_5A:", r["ag_contacts_5A"],
        r["status"],
    )

print("\nSAVED:", out)
