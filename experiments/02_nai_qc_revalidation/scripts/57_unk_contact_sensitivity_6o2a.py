#!/usr/bin/env python3
"""QC-R3M-24B-2C: 6O2A-N UNK contact sensitivity audit.

Compare:
 A: MAPPED NB residues
 B: MAPPED + coordinate-valid NONCANONICAL_REFERENCE NB residues

Antigen remains fixed. No identity inference or approvals.
Python 3.8 compatible.
"""

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"
SRC = ROOT / "data_curation/processed/sabdab2"
INSTANCE = "pdb_00006o2a-N"
CUTOFFS = (4.0, 5.0, 6.0)
BACKBONE = {"N", "CA", "C", "O", "OXT"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def clean(v):
    v = str(v or "").strip()
    return "" if v in ("?", ".") else v


def column(d, name, n=None, default=""):
    v = d.get(name, [])
    if not isinstance(v, list):
        v = [v]
    if n is not None and not v:
        return [default] * n
    if n is not None and len(v) != n:
        raise ValueError("CIF column mismatch: " + name)
    return v


def load_cif(path):
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def residue_key(r):
    return (
        clean(r["original_label_chain"]),
        clean(r["original_label_seq_id"])
    )


pilot = {
    r["instance"]: r
    for r in read(BASE / "54_expansion_stratified_contact_pilot.csv")
}
assert INSTANCE in pilot

source = Path(pilot[INSTANCE]["source_structure_path"])
if not source.is_absolute():
    source = ROOT / source

nb_rows = [
    r for r in read(
        SRC / "sabdab2_full_nanobody_residue_mapping.csv"
    )
    if r["instance"] == INSTANCE
]
ag_rows = [
    r for r in read(
        SRC / "sabdab2_full_antigen_residue_mapping.csv"
    )
    if r["instance"] == INSTANCE
    and r["mapping_status"] == "MAPPED"
]

mapped = {
    residue_key(r)
    for r in nb_rows if r["mapping_status"] == "MAPPED"
}
unk = {
    residue_key(r)
    for r in nb_rows
    if r["mapping_status"] == "NONCANONICAL_REFERENCE"
}
ag = {residue_key(r) for r in ag_rows}

assert len(nb_rows) == 121, len(nb_rows)
assert len(mapped) == 48, len(mapped)
assert len(unk) == 72, len(unk)
assert len(ag) == 214, len(ag)
assert not (mapped & unk)
assert not ((mapped | unk) & ag)

needed = mapped | unk | ag

d = load_cif(source)
labels = column(d, "_atom_site.label_asym_id")
n = len(labels)

seqs = column(d, "_atom_site.label_seq_id", n)
names = column(d, "_atom_site.label_atom_id", n)
components = column(d, "_atom_site.label_comp_id", n)
elements = column(d, "_atom_site.type_symbol", n)
alts = column(d, "_atom_site.label_alt_id", n, ".")
occs = column(d, "_atom_site.occupancy", n, "1")
models = column(d, "_atom_site.pdbx_PDB_model_num", n, "1")
xs = column(d, "_atom_site.Cartn_x", n)
ys = column(d, "_atom_site.Cartn_y", n)
zs = column(d, "_atom_site.Cartn_z", n)

first_model = next(
    (clean(m) for m in models if clean(m)), "1"
)

# Each atom: atom name, altloc, occupancy, xyz, component ID.
raw_atoms = defaultdict(list)

for i in range(n):
    if clean(models[i]) != first_model:
        continue
    if clean(elements[i]).upper() in ("H", "D"):
        continue

    key = (clean(labels[i]), clean(seqs[i]))
    if key not in needed:
        continue

    try:
        occ = float(occs[i])
        xyz = np.asarray(
            [float(xs[i]), float(ys[i]), float(zs[i])],
            dtype=float
        )
    except (ValueError, TypeError):
        continue

    if not math.isfinite(occ) or occ <= 0:
        continue
    if not np.all(np.isfinite(xyz)):
        continue

    raw_atoms[key].append((
        clean(names[i]),
        clean(alts[i]),
        occ,
        xyz,
        clean(components[i])
    ))

# Use one occupancy-ranked altloc per residue,
# retaining shared blank-altloc atoms.
selected = {}

for key, entries in raw_atoms.items():
    alt_score = defaultdict(float)

    for name, alt, occ, xyz, comp in entries:
        if alt:
            alt_score[alt] += occ

    preferred = (
        sorted(
            alt_score,
            key=lambda a: (-alt_score[a], a)
        )[0]
        if alt_score else ""
    )

    best = {}
    for name, alt, occ, xyz, comp in entries:
        if alt not in ("", preferred):
            continue

        rank = (
            int(bool(alt) and alt == preferred),
            occ
        )

        if name not in best or rank > best[name][0]:
            best[name] = (
                rank, name, xyz, comp
            )

    if best:
        selected[key] = [
            (v[1], v[2], v[3])
            for _, v in sorted(best.items())
        ]


def contact_pairs(nb_keys, ag_keys, cutoff):
    """Unique NB/AG residue contacts and minimum atom distances."""
    nb_atoms = []
    ag_atoms = []

    for key in sorted(nb_keys):
        for atom_name, xyz, comp in selected.get(key, []):
            nb_atoms.append((key, atom_name, xyz))

    for key in sorted(ag_keys):
        for atom_name, xyz, comp in selected.get(key, []):
            ag_atoms.append((key, atom_name, xyz))

    if not nb_atoms or not ag_atoms:
        return {}

    nb_xyz = np.asarray([a[2] for a in nb_atoms])
    ag_xyz = np.asarray([a[2] for a in ag_atoms])

    tree = cKDTree(ag_xyz)
    pairs = {}

    for i, xyz in enumerate(nb_xyz):
        hits = tree.query_ball_point(xyz, cutoff)

        for j in hits:
            nb_key, nb_atom, _ = nb_atoms[i]
            ag_key, ag_atom, _ = ag_atoms[j]
            dist = float(np.linalg.norm(xyz - ag_xyz[j]))
            pair = (nb_key, ag_key)

            if pair not in pairs or dist < pairs[pair][0]:
                pairs[pair] = (
                    dist, nb_atom, ag_atom
                )

    return pairs


observed_mapped = mapped & set(selected)
observed_unk = unk & set(selected)
observed_ag = ag & set(selected)

assert len(observed_mapped) == 48, len(observed_mapped)
assert len(observed_unk) == 71, len(observed_unk)
assert len(observed_ag) == 214, len(observed_ag)

# Verify that the records belong to UNK components.
unk_components = Counter()
for key in observed_unk:
    for _, _, comp in selected[key]:
        unk_components[comp] += 1

if set(unk_components) != {"UNK"}:
    raise RuntimeError(
        "Unexpected UNK component codes: {}".format(
            dict(unk_components)
        )
    )

baseline = {}
expanded = {}

for cutoff in CUTOFFS:
    baseline[cutoff] = contact_pairs(
        mapped, ag, cutoff
    )
    expanded[cutoff] = contact_pairs(
        mapped | observed_unk, ag, cutoff
    )

# The 24B pilot reported 5 selected 5A pairs.
if len(baseline[5.0]) != 5:
    raise RuntimeError(
        "Baseline 5A not reproduced: got {}, expected 5. "
        "Check 22F atom/altloc policy before interpreting.".format(
            len(baseline[5.0])
        )
    )

for cutoff in CUTOFFS:
    if not (
        set(baseline[cutoff])
        <= set(expanded[cutoff])
    ):
        raise RuntimeError("Nonmonotonic expansion")

# Pair-level audit at 5A.
pair_rows = []

for pair, (dist, nb_atom, ag_atom) in sorted(
    expanded[5.0].items()
):
    nk, ak = pair
    new = pair not in baseline[5.0]

    if new and nk not in observed_unk:
        raise RuntimeError(
            "Unexpected new non-UNK pair: {}".format(pair)
        )

    pair_rows.append({
        "instance": INSTANCE,
        "nb_label_chain": nk[0],
        "nb_label_seq_id": nk[1],
        "nb_identity_status":
            "UNK" if nk in unk else "MAPPED",
        "ag_label_chain": ak[0],
        "ag_label_seq_id": ak[1],
        "min_atom_distance_A": round(dist, 6),
        "closest_nb_atom": nb_atom,
        "closest_ag_atom": ag_atom,
        "new_in_geometry_only": str(new).upper(),
        "contact_approved": "FALSE",
    })

# Describe all 72 UNK residues, including absent coordinates.
unk_rows = []
unk_contact_keys = {
    nk for nk, ak in expanded[5.0]
    if nk in unk
}

for r in sorted(
    (
        r for r in nb_rows
        if r["mapping_status"] == "NONCANONICAL_REFERENCE"
    ),
    key=lambda x: int(x["vh_sequence_index"])
):
    key = residue_key(r)
    atoms = selected.get(key, [])
    atom_names = {a[0] for a in atoms}

    backbone = sorted(atom_names & BACKBONE)
    sidechain = sorted(atom_names - BACKBONE)

    unk_rows.append({
        "instance": INSTANCE,
        "vh_sequence_index": r["vh_sequence_index"],
        "label_chain": key[0],
        "label_seq_id": key[1],
        "residue_identity": "UNK",
        "valid_selected_heavy_atoms": len(atoms),
        "backbone_atom_names": "|".join(backbone),
        "other_atom_names": "|".join(sidechain),
        "has_N_CA_C_O": str(
            {"N", "CA", "C", "O"}.issubset(atom_names)
        ).upper(),
        "has_non_backbone_atom": str(
            bool(sidechain)
        ).upper(),
        "contacts_antigen_5A": str(
            key in unk_contact_keys
        ).upper(),
        "identity_inferred": "FALSE",
        "training_approved": "FALSE",
    })

pair_out = BASE / "57_unk_expanded_contact_pairs_5A.csv"
unk_out = BASE / "57_unk_atom_composition.csv"
summary_out = BASE / "57_unk_contact_sensitivity_summary.json"

write(pair_out, pair_rows, [
    "instance", "nb_label_chain", "nb_label_seq_id",
    "nb_identity_status", "ag_label_chain",
    "ag_label_seq_id", "min_atom_distance_A",
    "closest_nb_atom", "closest_ag_atom",
    "new_in_geometry_only", "contact_approved"
])

write(unk_out, unk_rows, list(unk_rows[0]))

threshold_summary = {}

for cutoff in CUTOFFS:
    old = set(baseline[cutoff])
    new = set(expanded[cutoff])
    added = new - old

    threshold_summary[str(int(cutoff)) + "A"] = {
        "baseline_contact_pairs": len(old),
        "expanded_contact_pairs": len(new),
        "added_contact_pairs": len(added),
        "baseline_nb_contact_residues": len({
            nk for nk, ak in old
        }),
        "expanded_nb_contact_residues": len({
            nk for nk, ak in new
        }),
        "added_unk_contact_residues": len({
            nk for nk, ak in added if nk in unk
        }),
        "added_ag_contact_residues": len(
            {ak for nk, ak in new}
            - {ak for nk, ak in old}
        ),
    }

summary = {
    "audit": "QC-R3M-24B-2C",
    "instance": INSTANCE,
    "source_structure_path": str(source),
    "first_model": first_model,
    "mapped_nb": len(mapped),
    "observed_unk_nb": len(observed_unk),
    "absent_unk_nb": len(unk - observed_unk),
    "observed_ag": len(observed_ag),
    "unk_atom_component_counts": dict(unk_components),
    "unk_with_backbone_N_CA_C_O": sum(
        r["has_N_CA_C_O"] == "TRUE" for r in unk_rows
    ),
    "unk_with_non_backbone_atom": sum(
        r["has_non_backbone_atom"] == "TRUE"
        for r in unk_rows
    ),
    "thresholds": threshold_summary,
    "identity_inferred": False,
    "partner_approved": False,
    "training_eligible": False,
}

summary_out.write_text(
    json.dumps(
        summary, indent=2, ensure_ascii=False
    ),
    encoding="utf-8"
)

print("===== QC-R3M-24B-2C UNK CONTACT SENSITIVITY =====")
print("Instance:", INSTANCE)
print("Mapped NB:", len(observed_mapped))
print("Valid UNK NB:", len(observed_unk))
print("Absent UNK NB:", len(unk - observed_unk))
print("Mapped AG:", len(observed_ag))

print("\nCONTACT COMPARISON:")
for cutoff in CUTOFFS:
    name = str(int(cutoff)) + "A"
    s = threshold_summary[name]
    print(
        name,
        "baseline:", s["baseline_contact_pairs"],
        "expanded:", s["expanded_contact_pairs"],
        "added:", s["added_contact_pairs"],
        "added UNK contact residues:",
        s["added_unk_contact_residues"],
        "new AG contact residues:",
        s["added_ag_contact_residues"]
    )

print("\nUNK ATOM COMPOSITION:")
print(
    "UNK with N/CA/C/O:",
    summary["unk_with_backbone_N_CA_C_O"]
)
print(
    "UNK with non-backbone atom:",
    summary["unk_with_non_backbone_atom"]
)
print("Component codes:", dict(unk_components))

print("\nSAVED:", pair_out)
print("SAVED:", unk_out)
print("SAVED:", summary_out)
print("TRAINING APPROVAL CHANGES: NONE")
