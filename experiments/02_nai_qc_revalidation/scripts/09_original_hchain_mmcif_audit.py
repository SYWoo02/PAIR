#!/usr/bin/env python3
"""QC-R3D: SAbDab H-chain identity vs mmCIF.

Read-only. No automatic mapping correction or label approval.
"""

import csv
import gzip
import json
from collections import defaultdict, Counter
from pathlib import Path
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
SRC = ROOT / "data_curation"
IN = QC / "outputs/mapping_qc"
COORD = QC / "outputs/coordinate_qc"
OUT = IN / "03_original_hchain_mmcif_audit.csv"

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)

def clean(v):
    return str(v or "").strip()

def col(cif, key, n=None, default=""):
    value = cif.get(key)
    if value is None:
        if n is None:
            return []
        return [default] * n
    if not isinstance(value, list):
        value = [value]
    if n is not None and len(value) != n:
        raise ValueError(f"Column length mismatch: {key}")
    return value

# Previously identified exception instances.
audit = list(rows(IN / "02_instance_identifier_provenance.csv"))
targets = {r["instance"] for r in audit}

# Use verified paths from the independent coordinate audit.
paths = {}
for r in rows(COORD / "02_priority_structure_coordinate_qc.csv"):
    if r["dataset"] != "SAbDab2":
        continue
    if r["status"] != "COORDINATE_DIAGNOSTIC_COMPLETE":
        continue
    paths[r["pdb_id"].lower()] = Path(r["structure_path"])

# Load original metadata only for target instances.
metadata = defaultdict(list)
source_path = (
    SRC / "processed/sabdab2/"
    "sabdab2_full_instance_mapping.csv"
)
for r in rows(source_path):
    if clean(r.get("instance")) in targets:
        metadata[r["instance"]].append(r)

# For each PDB, build label/auth/entity chain inventory.
inventory = {}

for pdb in sorted({r["pdb_id"].lower() for r in audit}):
    path = paths.get(pdb)
    if path is None or not path.is_file():
        inventory[pdb] = None
        continue

    # Detect gzip using file magic bytes, not filename extension.
    with path.open("rb") as probe:
        is_gzip = probe.read(2) == bytes([0x1f, 0x8b])

    if is_gzip:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            cif = MMCIF2Dict(f)
    else:
        cif = MMCIF2Dict(str(path))
    labels = col(cif, "_atom_site.label_asym_id")
    n = len(labels)
    auths = col(cif, "_atom_site.auth_asym_id", n)
    entities = col(cif, "_atom_site.label_entity_id", n)
    seqids = col(cif, "_atom_site.label_seq_id", n)
    models = col(cif, "_atom_site.pdbx_PDB_model_num", n, "1")
    elements = col(cif, "_atom_site.type_symbol", n)

    first = next(
        (clean(v) for v in models if clean(v) not in ("", ".", "?")),
        "1",
    )

    label_records = defaultdict(lambda: {
        "auth": Counter(),
        "entity": Counter(),
        "atoms": 0,
    })
    auth_to_labels = defaultdict(set)

    for label, auth, entity, seq, model, element in zip(
        labels, auths, entities, seqids, models, elements
    ):
        if clean(model) != first:
            continue

        try:
            int(clean(seq))
        except (TypeError, ValueError):
            continue

        if clean(element).upper() in ("H", "D"):
            continue

        record = label_records[clean(label)]
        record["auth"][clean(auth)] += 1
        record["entity"][clean(entity)] += 1
        record["atoms"] += 1
        auth_to_labels[clean(auth)].add(clean(label))

    inventory[pdb] = {
        "label_records": label_records,
        "auth_to_labels": auth_to_labels,
    }

    print(
        "INVENTORY", pdb,
        "label chains:", len(label_records),
        "auth chains:", len(auth_to_labels),
        flush=True,
    )

output = []

for r in audit:
    inst = r["instance"]
    pdb = r["pdb_id"].lower()
    source_rows = metadata.get(inst, [])
    info = inventory.get(pdb)

    for meta in source_rows or [{}]:
        original_h = clean(meta.get("sabdab2_hchain"))
        mapped_label = clean(meta.get("nanobody_label_chain"))
        mapped_auth = clean(meta.get("nanobody_auth_chain"))

        if info is None:
            h_auth_candidates = []
            h_label_match = False
            mapped_label_auths = []
            mapped_label_entities = []
            mapped_label_atoms = 0
            finding = "STRUCTURE_NOT_AVAILABLE"
        else:
            by_label = info["label_records"]
            by_auth = info["auth_to_labels"]

            h_auth_candidates = sorted(
                by_auth.get(original_h, set())
            )
            h_label_match = original_h in by_label

            mapped_record = by_label.get(mapped_label)
            mapped_label_auths = (
                sorted(mapped_record["auth"])
                if mapped_record else []
            )
            mapped_label_entities = (
                sorted(mapped_record["entity"])
                if mapped_record else []
            )
            mapped_label_atoms = (
                mapped_record["atoms"]
                if mapped_record else 0
            )

            if not original_h:
                finding = "ORIGINAL_HCHAIN_MISSING"
            elif not h_auth_candidates and not h_label_match:
                finding = "ORIGINAL_HCHAIN_NOT_IN_ATOM_SITE"
            elif h_auth_candidates == [mapped_label]:
                finding = "ORIGINAL_HCHAIN_AUTH_SUPPORTS_MAPPING"
            elif h_label_match and original_h == mapped_label:
                finding = "ORIGINAL_HCHAIN_LABEL_SUPPORTS_MAPPING"
            else:
                finding = "ORIGINAL_HCHAIN_MAPPING_DISCREPANCY"

        output.append({
            "instance": inst,
            "pdb_id": pdb,
            "sabdab2_hchain": original_h,
            "mapped_nb_label_chain": mapped_label,
            "mapped_nb_auth_chain": mapped_auth,
            "source_vh_identity":
                clean(meta.get("vh_alignment_identity")),
            "hchain_auth_to_labels_json":
                json.dumps(h_auth_candidates),
            "hchain_exists_as_label": str(h_label_match).upper(),
            "mapped_label_auths_json":
                json.dumps(mapped_label_auths),
            "mapped_label_entities_json":
                json.dumps(mapped_label_entities),
            "mapped_label_heavy_atoms":
                mapped_label_atoms,
            "finding": finding,
            "chain_identity_approved": "FALSE",
            "residue_mapping_approved": "FALSE",
            "training_labels_approved": "FALSE",
        })

fields = [
    "instance", "pdb_id", "sabdab2_hchain",
    "mapped_nb_label_chain", "mapped_nb_auth_chain",
    "source_vh_identity",
    "hchain_auth_to_labels_json",
    "hchain_exists_as_label",
    "mapped_label_auths_json",
    "mapped_label_entities_json",
    "mapped_label_heavy_atoms",
    "finding", "chain_identity_approved",
    "residue_mapping_approved",
    "training_labels_approved",
]

with OUT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(output)

print("\n===== QC-R3D SUMMARY =====")
print("Records:", len(output))
print("Unique instances:", len({r["instance"] for r in output}))

for finding, count in Counter(r["finding"] for r in output).most_common():
    print(finding, count)

print("\n===== 9DC3 FIRST 12 =====")
for r in [x for x in output if x["pdb_id"] == "9dc3"][:12]:
    print(
        r["instance"],
        "SAbDab H:", r["sabdab2_hchain"],
        "H as auth -> label:", r["hchain_auth_to_labels_json"],
        "mapped label:", r["mapped_nb_label_chain"],
        "mapped label auth:", r["mapped_label_auths_json"],
        "finding:", r["finding"],
    )

print("\n===== PER-PDB FINDINGS =====")
for pdb in sorted({r["pdb_id"] for r in output}):
    group = [r for r in output if r["pdb_id"] == pdb]
    print(pdb, dict(Counter(x["finding"] for x in group)))

print("\nSAVED:", OUT)
