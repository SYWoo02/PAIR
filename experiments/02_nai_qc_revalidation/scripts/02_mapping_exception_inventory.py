#!/usr/bin/env python3
"""QC-R1C: Complete mapping-status inventory and exception linkage."""

import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data_curation"
OUT = ROOT / "experiments/02_nai_qc_revalidation/outputs/inventory"
OUT.mkdir(parents=True, exist_ok=True)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write(name, records, fields):
    path = OUT / name
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore"
        )
        w.writeheader()
        w.writerows(records)
    print("SAVED", path)


def clean(v):
    return str(v or "").strip()


def seqkey(v):
    try:
        return str(int(clean(v)))
    except (ValueError, TypeError):
        return None


base = SOURCE / "processed/sabdab2"

files = {
    "NB": base / "sabdab2_full_nanobody_residue_mapping.csv",
    "AG": base / "sabdab2_full_antigen_residue_mapping.csv",
}

# Complete scans, without a row limit.
status_counts = Counter()
instance_stats = defaultdict(Counter)
instance_status = defaultdict(Counter)
total_rows = Counter()

for role, path in files.items():
    print("SCANNING", path, flush=True)

    for row in rows(path):
        total_rows[role] += 1

        inst = clean(row.get("instance"))
        status = clean(row.get("mapping_status")) or "<EMPTY>"

        status_counts[(role, status)] += 1
        instance_stats[(inst, role)]["all_rows"] += 1
        instance_status[(inst, role)][status] += 1

        if status == "MAPPED":
            chain = clean(row.get("original_label_chain"))
            seq = seqkey(row.get("original_label_seq_id"))

            if chain and seq is not None:
                instance_stats[(inst, role)]["valid_mapped_keys"] += 1
            else:
                instance_stats[(inst, role)]["mapped_invalid_keys"] += 1

        if total_rows[role] % 200000 == 0:
            print(
                role, "SCANNED", total_rows[role],
                flush=True
            )


# Read legacy geometry rows exactly once.
geometry_path = (
    SOURCE / "reports/sabdab2/partner_geometry_qc/"
    "06_partner_geometry_pairs.csv"
)

geometry = list(rows(geometry_path))

exceptions = []

for row in geometry:
    status = clean(row.get("status"))
    if status not in {
        "MISSING_MAPPED_SIDE",
        "NO_COORDINATES_FOR_PAIR",
        "NEAR_5_TO_10A",
        "DISTANT_GT_10A",
    }:
        continue

    inst = clean(row.get("instance"))

    nb = instance_stats[(inst, "NB")]
    ag = instance_stats[(inst, "AG")]

    exceptions.append({
        "instance": inst,
        "pdb_id": clean(row.get("pdb_id")),
        "geometry_status": status,
        "nb_all_mapping_rows": nb["all_rows"],
        "ag_all_mapping_rows": ag["all_rows"],
        "nb_valid_mapped_key_rows": nb["valid_mapped_keys"],
        "ag_valid_mapped_key_rows": ag["valid_mapped_keys"],
        "nb_invalid_mapped_key_rows": nb["mapped_invalid_keys"],
        "ag_invalid_mapped_key_rows": ag["mapped_invalid_keys"],
        "nb_status_counts_json": json.dumps(
            dict(instance_status[(inst, "NB")]),
            ensure_ascii=False,
            sort_keys=True,
        ),
        "ag_status_counts_json": json.dumps(
            dict(instance_status[(inst, "AG")]),
            ensure_ascii=False,
            sort_keys=True,
        ),
        "mapping_side_diagnostic": (
            "NB_NO_VALID_MAPPED_KEYS"
            if not nb["valid_mapped_keys"] and ag["valid_mapped_keys"]
            else "AG_NO_VALID_MAPPED_KEYS"
            if nb["valid_mapped_keys"] and not ag["valid_mapped_keys"]
            else "BOTH_NO_VALID_MAPPED_KEYS"
            if not nb["valid_mapped_keys"] and not ag["valid_mapped_keys"]
            else "BOTH_HAVE_KEYS_REVIEW"
        ),
        "mapping_correctness_verified": "FALSE",
        "training_labels_approved": "FALSE",
    })


write(
    "06_full_mapping_status_counts.csv",
    [
        {
            "role": role,
            "mapping_status": status,
            "residue_rows": count,
        }
        for (role, status), count
        in sorted(status_counts.items())
    ],
    ["role", "mapping_status", "residue_rows"],
)

write(
    "07_legacy_geometry_mapping_exceptions.csv",
    exceptions,
    [
        "instance", "pdb_id", "geometry_status",
        "nb_all_mapping_rows", "ag_all_mapping_rows",
        "nb_valid_mapped_key_rows",
        "ag_valid_mapped_key_rows",
        "nb_invalid_mapped_key_rows",
        "ag_invalid_mapped_key_rows",
        "nb_status_counts_json", "ag_status_counts_json",
        "mapping_side_diagnostic",
        "mapping_correctness_verified",
        "training_labels_approved",
    ],
)

# Inspect DeepNano REVIEW records, retaining their original reasons.
deepnano_files = [
    SOURCE / "processed/deepnano/deepnano_interface_contact_qc.csv",
    SOURCE / "processed/deepnano/deepnano_integrated_qc.csv",
    SOURCE / "processed/deepnano/deepnano_structure_qc.csv",
]

deepnano_reviews = []

for path in deepnano_files:
    if not path.is_file():
        print("MISSING OPTIONAL FILE:", path)
        continue

    for row in rows(path):
        if not any(
            "REVIEW" in clean(row.get(col)).upper()
            for col in ("curation_status", "qc_status")
        ):
            continue

        deepnano_reviews.append({
            "source_file": str(path.relative_to(ROOT)),
            "sample_id": clean(row.get("sample_id")),
            "pdb_id": clean(row.get("pdb_id")),
            "curation_status": clean(row.get("curation_status")),
            "qc_status": clean(row.get("qc_status")),
            "previous_qc_status": clean(row.get("previous_qc_status")),
            "contact_status": clean(row.get("contact_status")),
            "error": clean(row.get("error")),
            "original_record_json": json.dumps(
                row, ensure_ascii=False
            ),
        })

write(
    "08_deepnano_review_records.csv",
    deepnano_reviews,
    [
        "source_file", "sample_id", "pdb_id",
        "curation_status", "qc_status",
        "previous_qc_status", "contact_status",
        "error", "original_record_json",
    ],
)

print("\n===== QC-R1C SUMMARY =====")
print("FULL MAPPING ROWS:", dict(total_rows))

print("\nMAPPING STATUS COUNTS:")
for (role, status), count in sorted(status_counts.items()):
    print(role, status, count)

print("\nLEGACY GEOMETRY EXCEPTIONS:")
print(dict(Counter(
    r["geometry_status"] for r in exceptions
)))

print("\nMAPPING SIDE DIAGNOSTIC:")
print(dict(Counter(
    r["mapping_side_diagnostic"] for r in exceptions
    if r["geometry_status"] == "MISSING_MAPPED_SIDE"
)))

print("\nDEEPNANO REVIEW ROWS BY FILE:")
print(dict(Counter(
    Path(r["source_file"]).name
    for r in deepnano_reviews
)))

print("\nDEEPNANO REVIEW PDB IDs:")
print(sorted({
    r["pdb_id"] for r in deepnano_reviews
    if r["pdb_id"]
}))
