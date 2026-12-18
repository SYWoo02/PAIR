#!/usr/bin/env python3
"""QC-R3C: Instance ID and source chain provenance.

Metadata diagnostic only.
No chain correction or biological partner assignment.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
SOURCE = ROOT / "data_curation"
OUT = QC / "outputs/mapping_qc"
OUT.mkdir(parents=True, exist_ok=True)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def clean(value):
    return str(value or "").strip()


audit = list(read(
    OUT / "01_instance_chain_identity_audit.csv"
))

targets = {r["instance"] for r in audit}

path = (
    SOURCE / "processed/sabdab2/"
    "sabdab2_full_instance_mapping.csv"
)

source_rows = defaultdict(list)

for row in read(path):
    inst = clean(row.get("instance"))
    if inst in targets:
        source_rows[inst].append(row)

records = []

for row in audit:
    inst = row["instance"]
    meta = source_rows[inst]

    # Keep duplicate metadata rows visible.
    for m in meta:
        suffix = inst.rsplit("-", 1)[-1]

        nb_label = clean(m.get("nanobody_label_chain"))
        nb_auth = clean(m.get("nanobody_auth_chain"))

        records.append({
            "instance": inst,
            "pdb_id": row["pdb_id"],
            "instance_suffix": suffix,
            "nanobody_label_chain": nb_label,
            "nanobody_auth_chain": nb_auth,
            "sabdab2_hchain": clean(m.get("sabdab2_hchain")),
            "antigen_protein_chains":
                clean(m.get("antigen_protein_chains")),
            "vh_alignment_identity":
                clean(m.get("vh_alignment_identity")),
            "suffix_equals_label":
                str(suffix == nb_label).upper(),
            "suffix_equals_auth":
                str(suffix == nb_auth).upper(),
            "mapping_status":
                row["finding"],
            "chain_identity_approved": "FALSE",
            "residue_mapping_approved": "FALSE",
        })

    if not meta:
        records.append({
            "instance": inst,
            "pdb_id": row["pdb_id"],
            "instance_suffix": inst.rsplit("-", 1)[-1],
            "mapping_status": "SOURCE_METADATA_MISSING",
            "chain_identity_approved": "FALSE",
            "residue_mapping_approved": "FALSE",
        })


fields = [
    "instance", "pdb_id", "instance_suffix",
    "nanobody_label_chain", "nanobody_auth_chain",
    "sabdab2_hchain", "antigen_protein_chains",
    "vh_alignment_identity",
    "suffix_equals_label", "suffix_equals_auth",
    "mapping_status",
    "chain_identity_approved", "residue_mapping_approved",
]

output = OUT / "02_instance_identifier_provenance.csv"

with output.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)

print("===== QC-R3C SUMMARY =====")
print("Metadata records:", len(records))
print("Unique instances:", len({
    r["instance"] for r in records
}))

print("\nINSTANCE SUFFIX VS NB CHAIN")
print("Label:", dict(Counter(
    r.get("suffix_equals_label", "UNKNOWN")
    for r in records
)))
print("Auth:", dict(Counter(
    r.get("suffix_equals_auth", "UNKNOWN")
    for r in records
)))

print("\n===== 9DC3 FIRST 12 =====")
for r in [
    x for x in records if x["pdb_id"] == "9dc3"
][:12]:
    print(
        r["instance"],
        "suffix:", r["instance_suffix"],
        "NB label:", r.get("nanobody_label_chain", ""),
        "NB auth:", r.get("nanobody_auth_chain", ""),
        "SAbDab H:", r.get("sabdab2_hchain", ""),
        "VH identity:", r.get("vh_alignment_identity", "")
    )

print("\n===== OTHER PDB METADATA =====")
for pdb in sorted({r["pdb_id"] for r in records}):
    subset = [r for r in records if r["pdb_id"] == pdb]
    print(
        pdb,
        "rows:", len(subset),
        "NB labels:", sorted({
            r.get("nanobody_label_chain", "")
            for r in subset
        }),
        "NB auth:", sorted({
            r.get("nanobody_auth_chain", "")
            for r in subset
        }),
        "VH identities:", sorted({
            r.get("vh_alignment_identity", "")
            for r in subset
        })
    )

print("\nSAVED:", output)
