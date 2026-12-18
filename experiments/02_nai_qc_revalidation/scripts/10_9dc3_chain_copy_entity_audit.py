#!/usr/bin/env python3
"""QC-R3E: 9DC3 chain-copy/entity provenance audit.

Read-only. Reports structural evidence without changing
chain assignments or approving labels.
"""

import csv
import gzip
import hashlib
import json
from collections import defaultdict, Counter
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
COORD = QC / "outputs/coordinate_qc"
MAP = QC / "outputs/mapping_qc"
OUT = MAP / "04_9dc3_chain_copy_entity_audit.csv"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def clean(value):
    return str(value or "").strip()


def column(cif, key, n=None, default=""):
    x = cif.get(key)
    if x is None:
        return [default] * n if n is not None else []
    if not isinstance(x, list):
        x = [x]
    if n is not None and len(x) != n:
        raise ValueError(f"Length mismatch: {key}")
    return x


path_rows = [
    r for r in read(
        COORD / "02_priority_structure_coordinate_qc.csv"
    )
    if r["dataset"] == "SAbDab2"
    and r["pdb_id"].lower() == "9dc3"
    and r["status"] == "COORDINATE_DIAGNOSTIC_COMPLETE"
]

assert len(path_rows) == 1

path = Path(path_rows[0]["structure_path"])

with path.open("rb") as f:
    compressed = f.read(2) == b"\x1f\x8b"

if compressed:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        cif = MMCIF2Dict(f)
else:
    cif = MMCIF2Dict(str(path))

# Structural polymer chain identities from struct_asym.
asym = column(cif, "_struct_asym.id")
asym_entity = column(
    cif, "_struct_asym.entity_id", len(asym)
)

entity_by_label = dict(zip(asym, asym_entity))

# First-model observed heavy atom residues.
labels = column(cif, "_atom_site.label_asym_id")
n = len(labels)

auths = column(cif, "_atom_site.auth_asym_id", n)
seqids = column(cif, "_atom_site.label_seq_id", n)
monomers = column(cif, "_atom_site.label_comp_id", n)
elements = column(cif, "_atom_site.type_symbol", n)
models = column(cif, "_atom_site.pdbx_PDB_model_num", n, "1")

first_model = next(
    (
        clean(m) for m in models
        if clean(m) not in ("", ".", "?")
    ),
    "1",
)

chains = defaultdict(lambda: {
    "auth_counts": Counter(),
    "residues": {},
    "heavy_atoms": 0,
})

for label, auth, seq, mon, element, model in zip(
    labels, auths, seqids, monomers, elements, models
):
    if clean(model) != first_model:
        continue

    try:
        seq = int(clean(seq))
    except (ValueError, TypeError):
        continue

    if clean(element).upper() in ("H", "D"):
        continue

    rec = chains[clean(label)]
    rec["auth_counts"][clean(auth)] += 1
    rec["heavy_atoms"] += 1

    old = rec["residues"].get(seq)
    if old is not None and old != clean(mon):
        raise ValueError(
            f"Conflicting residue type: {label} {seq}"
        )

    rec["residues"][seq] = clean(mon)


def signature(label):
    rec = chains.get(label)
    if rec is None:
        return ""

    text = ";".join(
        f"{seq}:{mon}"
        for seq, mon in sorted(rec["residues"].items())
    )
    return hashlib.sha256(text.encode()).hexdigest()


def matching_labels(value, kind):
    if kind == "label":
        return sorted([value] if value in chains else [])

    return sorted(
        label for label, rec in chains.items()
        if value in rec["auth_counts"]
    )


instances = [
    r for r in read(
        MAP / "03_original_hchain_mmcif_audit.csv"
    )
    if r["pdb_id"] == "9dc3"
]

mapped_label = "IB"
mapped_entity = entity_by_label.get(mapped_label, "")
mapped_signature = signature(mapped_label)

same_entity = sorted(
    label for label in chains
    if entity_by_label.get(label) == mapped_entity
)

same_signature = sorted(
    label for label in chains
    if signature(label) == mapped_signature
)

records = []

for r in instances:
    original = r["sabdab2_hchain"]

    label_matches = matching_labels(original, "label")
    auth_matches = matching_labels(original, "auth")

    direct_candidates = sorted(
        set(label_matches + auth_matches)
    )

    candidate_entities = sorted({
        entity_by_label.get(label, "")
        for label in direct_candidates
    })

    records.append({
        "instance": r["instance"],
        "original_hchain": original,
        "mapped_label_chain": mapped_label,
        "mapped_auth_chains_json": json.dumps(
            sorted(chains[mapped_label]["auth_counts"])
        ),
        "mapped_entity_id": mapped_entity,
        "original_label_matches_json":
            json.dumps(label_matches),
        "original_auth_matches_json":
            json.dumps(auth_matches),
        "direct_candidate_entities_json":
            json.dumps(candidate_entities),
        "direct_candidate_same_entity":
            str(
                bool(direct_candidates)
                and mapped_entity in candidate_entities
            ).upper(),
        "same_entity_copy_count": len(same_entity),
        "same_observed_signature_copy_count":
            len(same_signature),
        "direct_id_match_found":
            str(bool(direct_candidates)).upper(),
        "chain_copy_identity_verified": "FALSE",
        "training_labels_approved": "FALSE",
    })


fields = list(records[0])

with OUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)


print("===== 9DC3 STRUCTURE INVENTORY =====")
print("First model:", first_model)
print("Observed chain count:", len(chains))
print("IB Entity:", mapped_entity)
print("IB Auth chains:", dict(chains["IB"]["auth_counts"]))
print("IB observed residues:", len(chains["IB"]["residues"]))
print("IB heavy atoms:", chains["IB"]["heavy_atoms"])

print("\nSAME ENTITY AS IB:")
print("Count:", len(same_entity))
print("First 30:", same_entity[:30])

print("\nSAME OBSERVED RESIDUE SIGNATURE AS IB:")
print("Count:", len(same_signature))
print("First 30:", same_signature[:30])

print("\n===== INSTANCE COMPARISON =====")
print("Records:", len(records))
print("Direct original H ID found:", sum(
    r["direct_id_match_found"] == "TRUE"
    for r in records
))
print("Direct candidates in IB entity:", sum(
    r["direct_candidate_same_entity"] == "TRUE"
    for r in records
))

for r in records[:15]:
    print(
        r["instance"],
        "original:", r["original_hchain"],
        "label:", r["original_label_matches_json"],
        "auth:", r["original_auth_matches_json"],
        "entities:", r["direct_candidate_entities_json"]
    )

print("\nSAVED:", OUT)
