import csv
import json
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_ppiref50k_structure_qc import (
    analyze, parse_structure
)

PROC = ROOT / "processed/ppiref"
REPORT = ROOT / "reports"

SOURCE = PROC / "ppiref50k_structure_qc.csv"
OUTPUT = PROC / "ppiref50k_structure_qc_v2.csv"
SUMMARY = REPORT / "ppiref50k_structure_qc_v2_summary.json"

CUTOFF = 6.0

def match_chain(expected, actual_chains):
    # Prefer exact ID, otherwise require a unique
    # case-insensitive match.
    if expected in actual_chains:
        return expected

    candidates = [
        chain for chain in actual_chains
        if chain.casefold() == expected.casefold()
    ]

    if len(candidates) == 1:
        return candidates[0]

    return None

counts = Counter()
reasons = Counter()
corrected = []
all_rows = []

with SOURCE.open(newline="") as f:
    reader = csv.DictReader(f)
    fields = list(reader.fieldnames)

    for row in reader:
        row = dict(row)
        original_status = row["structure_qc"]

        row["actual_chain_1"] = row["expected_chain_1"]
        row["actual_chain_2"] = row["expected_chain_2"]
        row["case_remap_status"] = "NOT_REQUIRED"

        if original_status != "STRUCTURE_QC_REVIEW":
            all_rows.append(row)
            counts[row["structure_qc"]] += 1
            continue

        ppi = row["ppi_id"]
        path = Path(row["structure_path"])
        expected_a = row["expected_chain_1"]
        expected_b = row["expected_chain_2"]

        if not path.is_file():
            row["case_remap_status"] = "FILE_MISSING"
            reasons["FILE_MISSING"] += 1
            all_rows.append(row)
            counts[row["structure_qc"]] += 1
            continue

        try:
            structure = parse_structure(path)

            # Only consider chains with protein residues.
            actual_chains = {
                name for name, data
                in structure["chains"].items()
                if data["residues"] > 0
            }

            actual_a = match_chain(
                expected_a, actual_chains
            )
            actual_b = match_chain(
                expected_b, actual_chains
            )

            if not actual_a or not actual_b:
                reason = "NO_UNIQUE_CASE_MATCH"

            elif actual_a == actual_b:
                reason = "CHAIN_COLLISION"

            elif (
                actual_a.casefold() != expected_a.casefold()
                or actual_b.casefold() != expected_b.casefold()
            ):
                reason = "NOT_CASE_EQUIVALENT"

            else:
                reason = None

            if reason:
                row["case_remap_status"] = reason
                reasons[reason] += 1
                all_rows.append(row)
                counts[row["structure_qc"]] += 1
                continue

            # Rerun the complete geometric QC using
            # the actual chain IDs in the structure file.
            pdb_id = ppi.rsplit("_", 2)[0]
            actual_ppi = (
                f"{pdb_id}_{actual_a}_{actual_b}"
            )

            recalculated = analyze(
                actual_ppi, path, CUTOFF
            )

            recalculated["ppi_id"] = ppi
            recalculated["expected_chain_1"] = expected_a
            recalculated["expected_chain_2"] = expected_b
            recalculated["actual_chain_1"] = actual_a
            recalculated["actual_chain_2"] = actual_b
            recalculated["case_remap_status"] = (
                "CASE_MATCH_GEOMETRY_RECHECKED"
            )

            if recalculated["structure_qc"] == (
                "STRUCTURE_QC_REVIEW"
            ):
                reasons["GEOMETRY_REVIEW"] += 1
            else:
                corrected.append(ppi)

            row = recalculated

        except Exception as exc:
            row["case_remap_status"] = (
                "RECHECK_ERROR:" + str(exc)[:100]
            )
            reasons["RECHECK_ERROR"] += 1

        all_rows.append(row)
        counts[row["structure_qc"]] += 1

fields += [
    "actual_chain_1",
    "actual_chain_2",
    "case_remap_status",
]

assert len(all_rows) == 51755
assert sum(counts.values()) == 51755

with OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=fields, extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(all_rows)

flag_counts = Counter()
for row in all_rows:
    for flag in row["flags"].split(";"):
        if flag:
            flag_counts[flag.split(":")[0]] += 1

summary = {
    "total_interfaces": len(all_rows),
    "original_review_interfaces": 364,
    "case_corrected_interfaces": len(corrected),
    "remaining_review_interfaces": counts[
        "STRUCTURE_QC_REVIEW"
    ],
    "status_counts": dict(counts),
    "flag_counts": dict(flag_counts),
    "recheck_reasons": dict(reasons),
    "original_files_modified": False,
}

SUMMARY.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("=== PPIREF50K STRUCTURE QC V2 ===")
print(json.dumps(summary, indent=2, ensure_ascii=False))
print("Saved:", OUTPUT)
print("Saved:", SUMMARY)
