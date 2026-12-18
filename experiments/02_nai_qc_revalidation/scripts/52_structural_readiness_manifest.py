#!/usr/bin/env python3
"""QC-R3M-23E-4: Structural readiness integration.

Scope: 1730 concordant candidates.
Read-only inputs. Does NOT approve partners or training.
Python 3.8 compatible.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = (
    ROOT / "experiments/02_nai_qc_revalidation/"
    "outputs/mapping_qc"
)


def read(name):
    path = BASE / name
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, records, fields):
    path = BASE / name
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    return path


def num(value):
    return int(value or 0)


def unique_index(records, label):
    result = {}
    for row in records:
        inst = row["instance"]
        if inst in result:
            raise ValueError(
                "Duplicate instance in {}: {}".format(label, inst)
            )
        result[inst] = row
    return result


full = unique_index(
    read("43_concordant_contact_geometry_full.csv"),
    "full geometry"
)
missing = unique_index(
    read("48_missingness_instance_summary.csv"),
    "missingness"
)
segments = read("51_missing_graph_context_summary.csv")
low = unique_index(
    read("45_low_contact_review.csv"),
    "low contact"
)

assert len(full) == 1730, len(full)
assert len(missing) == 12, len(missing)
assert len(segments) == 40, len(segments)
assert len(low) == 7, len(low)
assert set(missing).issubset(full)
assert set(low).issubset(full)

expected_zero = {
    inst for inst, r in full.items()
    if (
        num(r["nb_mapped_residues"]) >
        num(r["nb_observed_residues"])
        or num(r["ag_mapped_residues"]) >
        num(r["ag_observed_residues"])
    )
}

assert len(expected_zero) == 15
assert len(expected_zero - set(missing)) == 3

segment_by_instance = defaultdict(list)

for row in segments:
    inst = row["instance"]
    if inst not in missing:
        raise ValueError(
            "Segment without missingness record: " + inst
        )
    segment_by_instance[inst].append(row)

near_statuses = {
    "OBSERVED_ANCHOR_CONTACT_REVIEW",
    "OBSERVED_ANCHOR_NEAR_REVIEW",
}

near_instances = {
    inst for inst, rows in segment_by_instance.items()
    if any(
        r["graph_context_review"] in near_statuses
        for r in rows
    )
}

# Independently verify the earlier 3-instance finding.
assert len(near_instances) == 3, near_instances
assert near_instances == {
    "pdb_00006ey6-O",
    "pdb_00008g0w-G",
    "pdb_00008g0w-H",
}, near_instances

results = []

for inst, r in sorted(full.items()):
    status = r["geometry_status"]
    nb_gap = (
        num(r["nb_mapped_residues"])
        - num(r["nb_observed_residues"])
    )
    ag_gap = (
        num(r["ag_mapped_residues"])
        - num(r["ag_observed_residues"])
    )

    if nb_gap < 0 or ag_gap < 0:
        raise ValueError("Invalid coverage: " + inst)

    has_missing = nb_gap + ag_gap > 0
    has_near_missing = inst in near_instances
    is_low = inst in low

    if status == "NO_OBSERVED_ATOMS":
        readiness = "STRUCTURAL_HOLD"
    elif has_near_missing:
        readiness = "INTERFACE_MISSINGNESS_HOLD"
    elif has_missing:
        readiness = "MISSINGNESS_UNRESOLVED"
    elif is_low:
        readiness = "LOW_CONTACT_REVIEW"
    elif status == "CONTACT_FOUND_CANDIDATE":
        readiness = "GEOMETRY_CANDIDATE"
    else:
        readiness = "GEOMETRY_EXCEPTION_REVIEW"

    segment_rows = segment_by_instance.get(inst, [])

    results.append({
        "instance": inst,
        "pdb_id": r["pdb_id"],
        "geometry_status": status,
        "structural_readiness": readiness,
        "contact_pairs_4A": r["selected_pairs_4A"],
        "contact_pairs_5A": r["selected_pairs_5A"],
        "contact_pairs_6A": r["selected_pairs_6A"],
        "nb_mapped_residues": r["nb_mapped_residues"],
        "nb_observed_residues": r["nb_observed_residues"],
        "ag_mapped_residues": r["ag_mapped_residues"],
        "ag_observed_residues": r["ag_observed_residues"],
        "nb_zero_occ_missing_count": nb_gap,
        "ag_zero_occ_missing_count": ag_gap,
        "has_coordinate_gap": str(has_missing).upper(),
        "has_interface_near_missing":
            str(has_near_missing).upper(),
        "missing_segment_count": len(segment_rows),
        "observed_anchor_contact_segments": sum(
            x["graph_context_review"] ==
            "OBSERVED_ANCHOR_CONTACT_REVIEW"
            for x in segment_rows
        ),
        "observed_anchor_near_segments": sum(
            x["graph_context_review"] ==
            "OBSERVED_ANCHOR_NEAR_REVIEW"
            for x in segment_rows
        ),
        "low_contact_flag": str(is_low).upper(),
        "altloc_affected": str(
            num(r["interface_altloc_residues"]) > 0
        ).upper(),
        "altloc_contact_pairs_removed":
            r["removed_pairs_5A"],
        "altloc_nb_label_changes":
            r["changed_nb_labels_5A"],
        "altloc_ag_label_changes":
            r["changed_ag_labels_5A"],
        "biological_partner_final_approved": "FALSE",
        "residue_contact_final_approved": "FALSE",
        "training_eligible": "FALSE",
        "readiness_scope": "STRUCTURAL_QC_ONLY",
    })

fields = list(results[0].keys())

out = write(
    "52_structural_readiness_manifest.csv",
    results,
    fields
)

readiness_counts = Counter(
    r["structural_readiness"] for r in results
)

summary = {
    "audit": "QC-R3M-23E-4",
    "scope": "1730 concordant geometry candidates",
    "instances": len(results),
    "unique_pdb": len({
        r["pdb_id"] for r in results
    }),
    "readiness_counts": dict(readiness_counts),
    "coordinate_gap_instances": sum(
        r["has_coordinate_gap"] == "TRUE"
        for r in results
    ),
    "interface_near_missing_instances": len(near_instances),
    "low_contact_instances": len(low),
    "altloc_affected_instances": sum(
        r["altloc_affected"] == "TRUE"
        for r in results
    ),
    "partner_approved": 0,
    "training_eligible": 0,
}

summary_path = BASE / "52_structural_readiness_summary.json"
summary_path.write_text(
    json.dumps(
        summary, indent=2, ensure_ascii=False
    ),
    encoding="utf-8"
)

print("===== QC-R3M-23E-4 READINESS =====")
print("Instances:", len(results))
print("Unique PDB:", summary["unique_pdb"])

print("\nSTRUCTURAL READINESS:")
for name, count in readiness_counts.most_common():
    print(name, count)

print("\nOVERLAPPING FLAGS:")
print(
    "Coordinate gap instances:",
    summary["coordinate_gap_instances"]
)
print(
    "Interface near missing:",
    summary["interface_near_missing_instances"]
)
print(
    "Low contact:",
    summary["low_contact_instances"]
)
print(
    "Altloc affected:",
    summary["altloc_affected_instances"]
)

print("\nALL EXCEPTION INSTANCES:")
for r in results:
    if r["structural_readiness"] == "GEOMETRY_CANDIDATE":
        continue
    print(
        r["instance"],
        "|", r["structural_readiness"],
        "| 5A:", r["contact_pairs_5A"],
        "| missing NB/AG:",
        r["nb_zero_occ_missing_count"],
        r["ag_zero_occ_missing_count"],
        "| low:", r["low_contact_flag"]
    )

print("\nSAVED:", out)
print("SAVED:", summary_path)
print("TRAINING APPROVAL CHANGES: NONE")
