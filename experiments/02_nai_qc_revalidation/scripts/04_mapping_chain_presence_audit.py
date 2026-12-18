#!/usr/bin/env python3
"""QC-R2A-2: Pair-aware chain presence audit.

Source of pair identity:
    06_partner_geometry_pairs.csv

Source of legacy mapping statistics:
    07_legacy_geometry_mapping_exceptions.csv

Source of independently observed coordinates:
    03_priority_chain_coordinate_qc.csv

Diagnostic only; no label approval.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
INV = QC / "outputs/inventory"
COORD = QC / "outputs/coordinate_qc"
SOURCE = ROOT / "data_curation"


def load(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def clean(value):
    return str(value or "").strip()


def write(path, records, columns):
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(records)


# 1. Existing mapping exception statistics.
exceptions = [
    row
    for row in load(
        INV / "07_legacy_geometry_mapping_exceptions.csv"
    )
    if row["geometry_status"] == "MISSING_MAPPED_SIDE"
]

exception_by_instance = defaultdict(list)

for row in exceptions:
    exception_by_instance[row["instance"]].append(row)


# 2. Original geometry pair records.
geometry_path = (
    SOURCE
    / "reports/sabdab2/partner_geometry_qc/"
    "06_partner_geometry_pairs.csv"
)

geometry_by_instance = defaultdict(list)

for row in load(geometry_path):
    if row.get("status") == "MISSING_MAPPED_SIDE":
        geometry_by_instance[row["instance"]].append(row)


# 3. Independent coordinate inventory.
chain_qc = {}

for row in load(
    COORD / "03_priority_chain_coordinate_qc.csv"
):
    if row["dataset"] != "SAbDab2":
        continue

    key = (
        row["pdb_id"].lower(),
        row["label_chain"],
    )

    if key in chain_qc:
        raise ValueError(
            f"Duplicate coordinate chain: {key}"
        )

    chain_qc[key] = row


def chain_status(pdb, chain):
    if not chain:
        return {
            "status": "CHAIN_ID_NOT_AVAILABLE",
            "finite": 0,
            "strict": 0,
        }

    rec = chain_qc.get((pdb, chain))

    if rec is None:
        return {
            "status": "CHAIN_NOT_FOUND_IN_COORDINATE_QC",
            "finite": 0,
            "strict": 0,
        }

    finite = int(rec["finite_xyz_atoms"])
    strict = int(rec["legacy_strict_atoms"])

    if finite == 0:
        status = "NO_FINITE_COORDINATES"
    elif strict == 0:
        status = "FINITE_COORDINATES_STRICT_FILTER_EMPTY"
    else:
        status = "FINITE_COORDINATES_PRESENT"

    return {
        "status": status,
        "finite": finite,
        "strict": strict,
    }


results = []

for inst, exception_rows in sorted(
    exception_by_instance.items()
):
    candidates = geometry_by_instance.get(inst, [])

    # The previous inventory is instance-level.
    # Do not arbitrarily match it to one of multiple pairs.
    if (
        len(exception_rows) != 1
        or len(candidates) != 1
    ):
        for row in exception_rows:
            results.append({
                "instance": inst,
                "pdb_id": row["pdb_id"],
                "nb_chain": "",
                "ag_chain": "",
                "finding": "AMBIGUOUS_PAIR_LINKAGE",
                "matching_geometry_pairs": len(candidates),
                "mapping_status": row[
                    "mapping_side_diagnostic"
                ],
                "nb_coordinate_status": "NOT_ASSESSED",
                "ag_coordinate_status": "NOT_ASSESSED",
                "nb_finite_atoms": "",
                "ag_finite_atoms": "",
                "nb_strict_atoms": "",
                "ag_strict_atoms": "",
                "mapping_correctness_verified": "FALSE",
                "labels_approved": "FALSE",
            })
        continue

    exception = exception_rows[0]
    geometry = candidates[0]

    pdb = clean(geometry["pdb_id"]).lower()
    nb_chain = clean(geometry.get("nb_chain"))
    ag_chain = clean(geometry.get("ag_chain"))

    if pdb != clean(exception["pdb_id"]).lower():
        finding = "PDB_LINKAGE_MISMATCH"
        nb = {
            "status": "NOT_ASSESSED",
            "finite": 0, "strict": 0
        }
        ag = dict(nb)

    else:
        nb = chain_status(pdb, nb_chain)
        ag = chain_status(pdb, ag_chain)

        if not nb_chain or not ag_chain:
            finding = "CHAIN_ID_UNAVAILABLE"
        elif nb["status"] == "CHAIN_NOT_FOUND_IN_COORDINATE_QC" \
             or ag["status"] == "CHAIN_NOT_FOUND_IN_COORDINATE_QC":
            finding = "CHAIN_NOT_FOUND"
        elif not nb["finite"] or not ag["finite"]:
            finding = "NO_FINITE_COORDINATES"
        else:
            finding = "MAPPING_GAP_WITH_COORDINATES_PRESENT"

    results.append({
        "instance": inst,
        "pdb_id": pdb,
        "nb_chain": nb_chain,
        "ag_chain": ag_chain,
        "finding": finding,
        "matching_geometry_pairs": len(candidates),
        "mapping_status":
            exception["mapping_side_diagnostic"],
        "nb_coordinate_status": nb["status"],
        "ag_coordinate_status": ag["status"],
        "nb_finite_atoms": nb["finite"],
        "ag_finite_atoms": ag["finite"],
        "nb_strict_atoms": nb["strict"],
        "ag_strict_atoms": ag["strict"],
        "mapping_correctness_verified": "FALSE",
        "labels_approved": "FALSE",
    })


columns = [
    "instance",
    "pdb_id",
    "nb_chain",
    "ag_chain",
    "finding",
    "matching_geometry_pairs",
    "mapping_status",
    "nb_coordinate_status",
    "ag_coordinate_status",
    "nb_finite_atoms",
    "ag_finite_atoms",
    "nb_strict_atoms",
    "ag_strict_atoms",
    "mapping_correctness_verified",
    "labels_approved",
]

path = COORD / "05_missing_mapping_chain_presence.csv"
write(path, results, columns)

summary = {
    "exception_records": len(exceptions),
    "output_records": len(results),
    "unique_instances": len({
        r["instance"] for r in results
    }),
    "unique_pdb": len({
        r["pdb_id"] for r in results
    }),
    "findings": dict(Counter(
        r["finding"] for r in results
    )),
    "mapping_correctness_verified": False,
    "training_labels_approved": False,
}

summary_path = (
    COORD / "06_mapping_chain_presence_summary.json"
)

summary_path.write_text(
    json.dumps(
        summary, indent=2, ensure_ascii=False
    ),
    encoding="utf-8",
)

print("===== QC-R2A-2 CORRECTED SUMMARY =====")
print(json.dumps(
    summary, indent=2, ensure_ascii=False
))

print("\nPDB BREAKDOWN:")

for pdb in sorted({
    r["pdb_id"] for r in results
}):
    subset = [
        r for r in results
        if r["pdb_id"] == pdb
    ]

    print(
        pdb,
        len(subset),
        dict(Counter(
            r["finding"] for r in subset
        ))
    )

print("\nSAVED:", path)
print("SAVED:", summary_path)
