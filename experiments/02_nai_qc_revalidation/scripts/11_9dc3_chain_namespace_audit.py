#!/usr/bin/env python3
"""QC-R3F: 9DC3 chain namespace / copy provenance.

Read-only diagnostic.
Does not assign instance-to-copy mappings or approve labels.
"""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
COORD = QC / "outputs/coordinate_qc"
MAP = QC / "outputs/mapping_qc"

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def clean(v):
    v = str(v or "").strip()
    return "" if v in (".", "?") else v

def col(cif, key, n=None):
    x = cif.get(key, [])
    if not isinstance(x, list):
        x = [x]
    if n is not None and not x:
        return [""] * n
    if n is not None and len(x) != n:
        raise ValueError(f"Column length mismatch: {key}")
    return x

def save(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)

source = [
    r for r in read(
        COORD / "02_priority_structure_coordinate_qc.csv"
    )
    if r["dataset"] == "SAbDab2"
    and r["pdb_id"].lower() == "9dc3"
]

assert len(source) == 1
path = Path(source[0]["structure_path"])

with path.open("rb") as f:
    compressed = f.read(2) == b"\x1f\x8b"

if compressed:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        cif = MMCIF2Dict(f)
else:
    cif = MMCIF2Dict(str(path))

# 1. Structural Chain / Entity definitions.
asym = col(cif, "_struct_asym.id")
entities = col(cif, "_struct_asym.entity_id", len(asym))
entity_by_label = dict(zip(asym, entities))

# 2. Polymer sequence scheme.
scheme_asym = col(cif, "_pdbx_poly_seq_scheme.asym_id")
scheme_strand = col(
    cif, "_pdbx_poly_seq_scheme.pdb_strand_id",
    len(scheme_asym)
)

scheme_by_label = defaultdict(set)

for label, strand in zip(scheme_asym, scheme_strand):
    if clean(label) and clean(strand):
        scheme_by_label[clean(label)].add(clean(strand))

# 3. Observed atom-site Chain ID relationships.
labels = col(cif, "_atom_site.label_asym_id")
n = len(labels)

auths = col(cif, "_atom_site.auth_asym_id", n)
models = col(cif, "_atom_site.pdbx_PDB_model_num", n)
seqids = col(cif, "_atom_site.label_seq_id", n)
elements = col(cif, "_atom_site.type_symbol", n)

first_model = next(
    (clean(v) for v in models if clean(v)), "1"
)

atom_auth_by_label = defaultdict(set)
observed_residues = defaultdict(set)
heavy_atom_counts = Counter()

for i in range(n):
    if models and clean(models[i]) != first_model:
        continue

    label = clean(labels[i])
    auth = clean(auths[i])

    try:
        seq = int(clean(seqids[i]))
    except (ValueError, TypeError):
        continue

    if clean(elements[i]).upper() in ("H", "D"):
        continue

    atom_auth_by_label[label].add(auth)
    observed_residues[label].add(seq)
    heavy_atom_counts[label] += 1

# 4. Independent chain inventory.
chain_rows = []

for label in sorted(atom_auth_by_label):
    chain_rows.append({
        "label_chain": label,
        "entity_id": entity_by_label.get(label, ""),
        "atom_auth_chains_json": json.dumps(
            sorted(atom_auth_by_label[label])
        ),
        "scheme_pdb_strand_ids_json": json.dumps(
            sorted(scheme_by_label[label])
        ),
        "observed_residue_count":
            len(observed_residues[label]),
        "observed_heavy_atoms":
            heavy_atom_counts[label],
        "same_entity_as_IB": str(
            entity_by_label.get(label)
            == entity_by_label.get("IB")
        ).upper(),
    })

chain_out = MAP / "05_9dc3_chain_namespace_inventory.csv"
save(chain_out, chain_rows, list(chain_rows[0]))

# 5. Original SAbDab H chain identifier lookup.
instances = [
    r for r in read(
        MAP / "03_original_hchain_mmcif_audit.csv"
    )
    if r["pdb_id"] == "9dc3"
]

instance_rows = []

for r in instances:
    h = clean(r["sabdab2_hchain"])

    label_hits = sorted([
        label for label in atom_auth_by_label
        if label == h
    ])

    auth_hits = sorted([
        label for label, authset in
        atom_auth_by_label.items()
        if h in authset
    ])

    scheme_hits = sorted([
        label for label, strands in
        scheme_by_label.items()
        if h in strands
    ])

    candidates = sorted(
        set(label_hits + auth_hits + scheme_hits)
    )

    candidate_entities = sorted({
        entity_by_label.get(label, "")
        for label in candidates
    })

    instance_rows.append({
        "instance": r["instance"],
        "sabdab2_hchain": h,
        "mapped_nb_label": r["mapped_nb_label_chain"],
        "mapped_nb_auth": r["mapped_nb_auth_chain"],
        "hchain_label_hits_json": json.dumps(label_hits),
        "hchain_auth_hits_json": json.dumps(auth_hits),
        "hchain_scheme_hits_json": json.dumps(scheme_hits),
        "candidate_labels_json": json.dumps(candidates),
        "candidate_entities_json":
            json.dumps(candidate_entities),
        "candidate_count": len(candidates),
        "copy_identity_verified": "FALSE",
        "mapping_approved": "FALSE",
        "training_labels_approved": "FALSE",
    })

instance_out = MAP / "06_9dc3_hchain_namespace_evidence.csv"
save(instance_out, instance_rows, list(instance_rows[0]))

print("===== QC-R3F SUMMARY =====")
print("Observed chains:", len(chain_rows))
print("Original H instances:", len(instance_rows))
print("IB entity:", entity_by_label.get("IB"))
print("IB author IDs:", sorted(atom_auth_by_label.get("IB", [])))
print("IB sequence-scheme IDs:",
      sorted(scheme_by_label.get("IB", [])))

print("\nH CHAIN MATCH COVERAGE:")
for field in (
    "hchain_label_hits_json",
    "hchain_auth_hits_json",
    "hchain_scheme_hits_json",
    "candidate_labels_json",
):
    count = sum(
        bool(json.loads(r[field]))
        for r in instance_rows
    )
    print(field, count, "/", len(instance_rows))

print("\nCANDIDATE COUNT DISTRIBUTION:")
print(dict(Counter(
    r["candidate_count"] for r in instance_rows
)))

print("\nFIRST 15 INSTANCES:")
for r in instance_rows[:15]:
    print(
        r["instance"],
        "H:", r["sabdab2_hchain"],
        "label:", r["hchain_label_hits_json"],
        "auth:", r["hchain_auth_hits_json"],
        "scheme:", r["hchain_scheme_hits_json"],
        "entities:", r["candidate_entities_json"],
    )

print("\nENTITY DISTRIBUTION:")
print(dict(Counter(
    r["entity_id"] for r in chain_rows
)))

print("\nSAVED:", chain_out)
print("SAVED:", instance_out)
