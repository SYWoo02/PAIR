#!/usr/bin/env python3
"""QC-R3B: Original instance NB chain vs legacy mapping chain.

Evidence comparison only.
No automatic correction, partner assignment, or label approval.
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


provenance_path = (
    QC / "outputs/coordinate_qc/"
    "07_chain_identity_provenance.csv"
)

provenance = list(read(provenance_path))
target_instances = {r["instance"] for r in provenance}

instance_path = (
    SOURCE / "processed/sabdab2/"
    "sabdab2_full_instance_mapping.csv"
)

metadata = defaultdict(list)

for row in read(instance_path):
    inst = clean(row.get("instance"))
    if inst in target_instances:
        metadata[inst].append(row)


records = []

for item in provenance:
    inst = item["instance"]
    pdb = item["pdb_id"].lower()

    source_rows = metadata.get(inst, [])

    source_nb_chains = sorted({
        clean(r.get("nanobody_label_chain"))
        for r in source_rows
        if clean(r.get("nanobody_label_chain"))
    })

    mapping_nb_chains = json.loads(
        item["nb_mapping_chains_json"]
    )

    # Compare only explicit source NB chain declarations.
    if len(source_rows) == 0:
        finding = "SOURCE_INSTANCE_NOT_FOUND"
    elif not source_nb_chains:
        finding = "SOURCE_NB_CHAIN_UNAVAILABLE"
    elif len(source_nb_chains) > 1:
        finding = "SOURCE_NB_CHAIN_CONFLICT"
    elif not mapping_nb_chains:
        finding = "MAPPING_NB_CHAIN_UNAVAILABLE"
    elif (
        len(mapping_nb_chains) == 1
        and mapping_nb_chains[0] == source_nb_chains[0]
    ):
        finding = "SOURCE_MAPPING_NB_CHAIN_MATCH"
    else:
        finding = "SOURCE_MAPPING_NB_CHAIN_MISMATCH"

    records.append({
        "instance": inst,
        "pdb_id": pdb,
        "source_row_count": len(source_rows),
        "source_nb_chains_json": json.dumps(
            source_nb_chains
        ),
        "mapping_nb_chains_json": json.dumps(
            mapping_nb_chains
        ),
        "finding": finding,
        "source_nanobody_auth_chains_json": json.dumps(
            sorted({
                clean(r.get("nanobody_auth_chain"))
                for r in source_rows
                if clean(r.get("nanobody_auth_chain"))
            })
        ),
        "source_antigen_protein_chains_json": json.dumps(
            sorted({
                clean(r.get("antigen_protein_chains"))
                for r in source_rows
                if clean(r.get("antigen_protein_chains"))
            }),
            ensure_ascii=False,
        ),
        "source_vh_alignment_identity_json": json.dumps(
            sorted({
                clean(r.get("vh_alignment_identity"))
                for r in source_rows
                if clean(r.get("vh_alignment_identity"))
            })
        ),
        "chain_identity_approved": "FALSE",
        "residue_mapping_approved": "FALSE",
        "training_labels_approved": "FALSE",
    })


fields = list(records[0])
output_path = OUT / "01_instance_chain_identity_audit.csv"

with output_path.open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)


print("===== QC-R3B SUMMARY =====")
print("Instances:", len(records))

for finding, count in Counter(
    r["finding"] for r in records
).most_common():
    print(finding, count)


print("\n===== 9DC3 INSTANCE CHAIN COMPARISON =====")

subset = [
    r for r in records
    if r["pdb_id"] == "9dc3"
]

print("9DC3 instances:", len(subset))
print("Source NB chain distribution:")

for chains, count in Counter(
    r["source_nb_chains_json"] for r in subset
).most_common():
    print(chains, count)

print("\nLegacy mapping NB chain distribution:")

for chains, count in Counter(
    r["mapping_nb_chains_json"] for r in subset
).most_common():
    print(chains, count)

print("\nFirst 12 instances:")

for r in subset[:12]:
    print(
        r["instance"],
        "source:", r["source_nb_chains_json"],
        "mapping:", r["mapping_nb_chains_json"],
        "finding:", r["finding"],
    )


print("\n===== OTHER PDB BREAKDOWN =====")

for pdb in sorted({
    r["pdb_id"] for r in records
}):
    subset = [
        r for r in records
        if r["pdb_id"] == pdb
    ]

    print(
        pdb,
        dict(Counter(r["finding"] for r in subset))
    )


print("\nSAVED:", output_path)
