#!/usr/bin/env python3
"""QC-R3A: Cross-check mapping-chain provenance against mmCIF chains.

This is a chain-level audit, NOT residue-level validation.
No automatic chain reassignment or label approval.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
COORD = QC / "outputs/coordinate_qc"
SOURCE = ROOT / "data_curation"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def clean(v):
    return str(v or "").strip()


def to_int(v):
    try:
        return int(v)
    except (ValueError, TypeError):
        return 0


provenance = list(read(
    COORD / "07_chain_identity_provenance.csv"
))

coordinate = {
    (r["pdb_id"].lower(), r["label_chain"]): r
    for r in read(
        COORD / "03_priority_chain_coordinate_qc.csv"
    )
    if r["dataset"] == "SAbDab2"
}

targets = {r["instance"] for r in provenance}

# Retrieve source instance metadata, retaining its actual schema.
instance_path = (
    SOURCE / "processed/sabdab2/"
    "sabdab2_full_instance_mapping.csv"
)

instance_meta = defaultdict(list)
metadata_fields = set()

for r in read(instance_path):
    inst = clean(r.get("instance"))
    if inst not in targets:
        continue

    chain_fields = {
        k: clean(v)
        for k, v in r.items()
        if (
            "chain" in k.lower()
            or "asym" in k.lower()
            or "entity" in k.lower()
        )
        and clean(v)
    }

    metadata_fields.update(chain_fields)
    instance_meta[inst].append(chain_fields)


output = []

for r in provenance:
    inst = r["instance"]
    pdb = r["pdb_id"].lower()

    for role in ("nb", "ag"):
        mapping = json.loads(
            r[f"{role}_mapping_status_by_chain_json"]
        )

        if not mapping:
            output.append({
                "instance": inst,
                "pdb_id": pdb,
                "role": role.upper(),
                "mapping_chain": "",
                "mapping_statuses_json": "{}",
                "chain_exists": "NOT_ASSESSED",
                "finite_xyz_atoms": "",
                "legacy_strict_atoms": "",
                "occupancy_status": "",
                "finding": "NO_MAPPING_CHAIN_RECORD",
                "instance_metadata_json": json.dumps(
                    instance_meta[inst], ensure_ascii=False
                ),
                "chain_identity_approved": "FALSE",
                "residue_mapping_approved": "FALSE",
            })
            continue

        for chain, statuses in sorted(mapping.items()):
            if chain == "<EMPTY>":
                coord = None
                finding = "MAPPING_CHAIN_ID_EMPTY"
            else:
                coord = coordinate.get((pdb, chain))

                if coord is None:
                    finding = "MAPPING_CHAIN_NOT_IN_MMCIF"
                elif to_int(coord["finite_xyz_atoms"]) == 0:
                    finding = "CHAIN_PRESENT_NO_FINITE_XYZ"
                elif to_int(coord["legacy_strict_atoms"]) == 0:
                    finding = "FINITE_XYZ_STRICT_FILTER_EMPTY"
                elif statuses.get("MAPPED", 0) == 0:
                    finding = "CHAIN_PRESENT_MAPPING_UNRESOLVED"
                else:
                    finding = "CHAIN_PRESENT_MAPPED_KEYS_REPORTED"

            output.append({
                "instance": inst,
                "pdb_id": pdb,
                "role": role.upper(),
                "mapping_chain": chain,
                "mapping_statuses_json": json.dumps(
                    statuses, ensure_ascii=False
                ),
                "chain_exists": (
                    "TRUE" if coord else "FALSE"
                ),
                "finite_xyz_atoms": (
                    coord["finite_xyz_atoms"] if coord else ""
                ),
                "legacy_strict_atoms": (
                    coord["legacy_strict_atoms"] if coord else ""
                ),
                "occupancy_status": (
                    coord["occupancy_status"] if coord else ""
                ),
                "finding": finding,
                "instance_metadata_json": json.dumps(
                    instance_meta[inst], ensure_ascii=False
                ),
                "chain_identity_approved": "FALSE",
                "residue_mapping_approved": "FALSE",
            })


fields = [
    "instance", "pdb_id", "role",
    "mapping_chain", "mapping_statuses_json",
    "chain_exists", "finite_xyz_atoms",
    "legacy_strict_atoms", "occupancy_status",
    "finding", "instance_metadata_json",
    "chain_identity_approved",
    "residue_mapping_approved",
]

path = COORD / "08_mapping_chain_coordinate_crosscheck.csv"

with path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(output)


print("===== QC-R3A SUMMARY =====")
print("Exception instances:", len(provenance))
print("Chain evidence rows:", len(output))
print("Instance metadata chain fields:",
      sorted(metadata_fields))

print("\nFINDINGS:")
for finding, count in Counter(
    r["finding"] for r in output
).most_common():
    print(finding, count)


print("\nPDB BREAKDOWN:")

for pdb in sorted({r["pdb_id"] for r in output}):
    subset = [r for r in output if r["pdb_id"] == pdb]
    print(
        pdb,
        "rows:", len(subset),
        dict(Counter(r["finding"] for r in subset))
    )


print("\n9DC3 NANOBODY EXAMPLES:")

for r in [
    x for x in output
    if x["pdb_id"] == "9dc3" and x["role"] == "NB"
][:8]:
    print(
        r["instance"],
        "chain:", r["mapping_chain"],
        "finite:", r["finite_xyz_atoms"],
        "finding:", r["finding"]
    )


print("\n9AXW ANTIGEN EXAMPLES:")

for r in [
    x for x in output
    if x["pdb_id"] == "9axw" and x["role"] == "AG"
][:8]:
    print(
        r["instance"],
        "finding:", r["finding"]
    )

print("\nSAVED:", path)
