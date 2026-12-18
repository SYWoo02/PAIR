#!/usr/bin/env python3
"""QC-R3M-24B-2B: VH identity / atom-record audit.

Python 3.8 compatible.
No modification of curation or training eligibility.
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

TARGETS = {
    "pdb_00006o2a-N",
    "pdb_00007aqz-D",
    "pdb_00008be5-N",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def clean(x):
    x = str(x or "").strip()
    return "" if x in ("?", ".") else x


def col(d, name, n=None, default=""):
    v = d.get(name, [])
    if not isinstance(v, list):
        v = [v]
    if n is not None and not v:
        return [default] * n
    if n is not None and len(v) != n:
        raise ValueError("CIF column mismatch: " + name)
    return v


def load(path):
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def finite_positive(value):
    try:
        x = float(value)
        return math.isfinite(x) and x > 0
    except (ValueError, TypeError):
        return False


pilot = {
    r["instance"]: r
    for r in read_csv(
        BASE / "54_expansion_stratified_contact_pilot.csv"
    )
    if r["instance"] in TARGETS
}
assert set(pilot) == TARGETS

mapping = defaultdict(list)

for r in read_csv(
    SRC / "sabdab2_full_nanobody_residue_mapping.csv"
):
    if r["instance"] in TARGETS:
        mapping[r["instance"]].append(r)

outputs = []

for inst in sorted(TARGETS):
    source = Path(pilot[inst]["source_structure_path"])
    if not source.is_absolute():
        source = ROOT / source

    d = load(source)
    labels = col(d, "_atom_site.label_asym_id")
    n = len(labels)

    seqs = col(d, "_atom_site.label_seq_id", n)
    comp = col(d, "_atom_site.label_comp_id", n)
    elements = col(d, "_atom_site.type_symbol", n)
    occs = col(d, "_atom_site.occupancy", n, "1")
    models = col(d, "_atom_site.pdbx_PDB_model_num", n, "1")
    xs = col(d, "_atom_site.Cartn_x", n)
    ys = col(d, "_atom_site.Cartn_y", n)
    zs = col(d, "_atom_site.Cartn_z", n)

    first = next(
        (clean(m) for m in models if clean(m)), "1"
    )

    atom_data = defaultdict(lambda: {
        "heavy_atom_count": 0,
        "valid_heavy_atom_count": 0,
        "component_codes": set(),
    })

    needed = {
        (
            clean(r["original_label_chain"]),
            clean(r["original_label_seq_id"])
        )
        for r in mapping[inst]
    }

    for i in range(n):
        if clean(models[i]) != first:
            continue
        if clean(elements[i]).upper() in ("H", "D"):
            continue

        key = (clean(labels[i]), clean(seqs[i]))
        if key not in needed:
            continue

        s = atom_data[key]
        s["heavy_atom_count"] += 1
        s["component_codes"].add(clean(comp[i]))

        valid_xyz = all(
            finite_positive_coord
            for finite_positive_coord in [
                # Finite values are sufficient for XYZ;
                # negative coordinates are allowed.
                True
            ]
        )

        try:
            xyz = [float(xs[i]), float(ys[i]), float(zs[i])]
            valid_xyz = all(math.isfinite(v) for v in xyz)
        except (ValueError, TypeError):
            valid_xyz = False

        if finite_positive(occs[i]) and valid_xyz:
            s["valid_heavy_atom_count"] += 1

    entity_ids = col(d, "_entity_poly_seq.entity_id")
    mon_ids = col(
        d, "_entity_poly_seq.mon_id", len(entity_ids)
    )
    numbers = col(
        d, "_entity_poly_seq.num", len(entity_ids)
    )

    reference = {
        (clean(e), clean(num)): clean(mon)
        for e, num, mon
        in zip(entity_ids, numbers, mon_ids)
    }

    rows = sorted(
        mapping[inst],
        key=lambda r: int(r["vh_sequence_index"])
    )

    print("\n===== {} =====".format(inst))
    print("Structure:", source)
    print("Mapping status:", dict(Counter(
        r["mapping_status"] for r in rows
    )))

    summary = Counter()

    for r in rows:
        key = (
            clean(r["original_label_chain"]),
            clean(r["original_label_seq_id"])
        )
        s = atom_data[key]

        if r["mapping_status"] == "MAPPED":
            continue

        entity = clean(r["original_entity_id"])
        ref_mon = reference.get(
            (entity, key[1]), ""
        )

        if s["valid_heavy_atom_count"] > 0:
            finding = "VALID_ATOMS_PRESENT"
        elif s["heavy_atom_count"] > 0:
            finding = "ATOM_RECORDS_NO_VALID_COORDS"
        else:
            finding = "NO_HEAVY_ATOM_RECORDS"

        summary[(r["mapping_status"], finding)] += 1

        outputs.append({
            "instance": inst,
            "vh_sequence_index": r["vh_sequence_index"],
            "vh_amino_acid": r["vh_amino_acid"],
            "mapping_status": r["mapping_status"],
            "label_chain": key[0],
            "label_seq_id": key[1],
            "entity_id": entity,
            "mapping_reference_aa":
                r["original_reference_amino_acid"],
            "mapping_observed_aa":
                r["original_observed_amino_acid"],
            "cif_entity_poly_seq_mon_id": ref_mon,
            "cif_atom_component_codes": "|".join(
                sorted(s["component_codes"])
            ),
            "heavy_atom_count": s["heavy_atom_count"],
            "valid_heavy_atom_count":
                s["valid_heavy_atom_count"],
            "finding": finding,
            "training_approved": "FALSE",
        })

    for (status, finding), count in sorted(summary.items()):
        print(status, finding, count)

    print("\nRepresentative NON-MAPPED records:")
    subset = [
        r for r in outputs if r["instance"] == inst
    ]
    for r in subset[:12]:
        print(
            "VH:", r["vh_sequence_index"],
            "status:", r["mapping_status"],
            "ref:", r["cif_entity_poly_seq_mon_id"],
            "atom_comp:", r["cif_atom_component_codes"],
            "valid_atoms:", r["valid_heavy_atom_count"],
            "finding:", r["finding"]
        )

out = BASE / "56_vh_identity_atom_audit.csv"

with out.open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(outputs[0])
    )
    writer.writeheader()
    writer.writerows(outputs)

print("\n===== QC-R3M-24B-2B SUMMARY =====")
print("Non-mapped records:", len(outputs))
for (status, finding), count in sorted(Counter(
    (r["mapping_status"], r["finding"])
    for r in outputs
).items()):
    print(status, finding, count)

print("\nSAVED:", out)
print("TRAINING APPROVAL CHANGES: NONE")
