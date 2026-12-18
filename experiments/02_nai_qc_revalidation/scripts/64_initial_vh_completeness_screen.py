#!/usr/bin/env python3
"""
QC-R3M-25B-1
Initial Geometry Pool VH Completeness Screening

Scope:
  1730 existing geometry QC instances
  including 1708 provisional primary candidates.

Same screening criteria as QC-R3M-24B-2D.

Read-only. Python 3.8 compatible.
No changes to training approval or candidate gate.
"""

import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[3]

BASE = (
    ROOT
    / "experiments/02_nai_qc_revalidation"
    / "outputs/mapping_qc"
)

SRC = (
    ROOT
    / "data_curation/processed/sabdab2"
    / "sabdab2_full_nanobody_residue_mapping.csv"
)

THRESHOLD = 0.95


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)


def spans(indices):
    values = sorted(set(indices))
    if not values:
        return []

    runs = []
    first = last = values[0]

    for value in values[1:]:
        if value == last + 1:
            last = value
        else:
            runs.append((first, last))
            first = last = value

    runs.append((first, last))
    return runs


def longest(ranges):
    return max(
        (b - a + 1 for a, b in ranges),
        default=0
    )


def format_ranges(ranges):
    return "|".join(
        "{}-{}".format(a, b)
        for a, b in ranges
    )


gate_rows = read_csv(
    BASE / "63_primary_v1_candidate_gate.csv"
)

initial = {
    r["instance"]: r
    for r in gate_rows
    if r["source_group"] == "INITIAL_GEOMETRY_QC"
}

assert len(initial) == 1730

primary = {
    inst for inst, r in initial.items()
    if r["candidate_gate"] == "PROVISIONAL_PRIMARY_POOL"
}

assert len(primary) == 1708

residues = defaultdict(list)

with SRC.open(
    encoding="utf-8-sig", newline=""
) as f:

    for r in csv.DictReader(f):
        if r["instance"] in initial:
            residues[r["instance"]].append(r)

missing_instances = set(initial) - set(residues)

if missing_instances:
    raise RuntimeError(
        "Missing residue records: {}".format(
            sorted(missing_instances)[:20]
        )
    )

results = []

for inst in sorted(initial):

    rr = residues[inst]

    indices = [
        int(r["vh_sequence_index"])
        for r in rr
    ]

    if len(indices) != len(set(indices)):
        raise RuntimeError(
            "Duplicate VH indices: " + inst
        )

    total = len(rr)

    if set(indices) != set(range(1, total + 1)):
        raise RuntimeError(
            "Non-contiguous VH indices: " + inst
        )

    status = Counter(
        r["mapping_status"]
        for r in rr
    )

    mapped = status["MAPPED"]

    x_count = sum(
        str(r["vh_amino_acid"]).strip().upper() == "X"
        for r in rr
    )

    noncanonical = status[
        "NONCANONICAL_REFERENCE"
    ]

    unobserved = status["UNOBSERVED"]

    nonmapped_indices = [
        int(r["vh_sequence_index"])
        for r in rr
        if r["mapping_status"] != "MAPPED"
    ]

    unobserved_indices = [
        int(r["vh_sequence_index"])
        for r in rr
        if r["mapping_status"] == "UNOBSERVED"
    ]

    nonmapped_runs = spans(nonmapped_indices)
    unobserved_runs = spans(unobserved_indices)

    internal_unobserved = [
        (a, b)
        for a, b in unobserved_runs
        if a > 1 and b < total
    ]

    fraction = mapped / total

    flags = []

    if x_count:
        flags.append("VH_UNKNOWN_IDENTITY")

    if noncanonical:
        flags.append("NONCANONICAL_REFERENCE")

    if unobserved:
        flags.append("VH_UNOBSERVED")

    if internal_unobserved:
        flags.append("INTERNAL_UNOBSERVED")

    if fraction < THRESHOLD:
        flags.append("LOW_VH_MAPPING_FRACTION")

    if mapped == 0:
        flags.append("NO_MAPPED_VH_RESIDUES")

    if x_count or noncanonical:
        priority = "IDENTITY_REVIEW"
    elif fraction < THRESHOLD:
        priority = "COMPLETENESS_REVIEW"
    elif unobserved:
        priority = "OBSERVATION_FLAG"
    else:
        priority = "NO_MAPPING_EXCEPTION_DETECTED"

    gate = initial[inst]

    results.append({
        "instance": inst,
        "pdb_id": gate["pdb_id"],
        "candidate_gate_25A": gate["candidate_gate"],
        "geometry_status": gate["geometry_status"],
        "vh_total": total,
        "vh_mapped": mapped,
        "vh_mapped_fraction": round(fraction, 6),
        "vh_x_count": x_count,
        "noncanonical_count": noncanonical,
        "unobserved_count": unobserved,
        "other_nonmapped_count": (
            total - mapped - noncanonical - unobserved
        ),
        "longest_nonmapped_run":
            longest(nonmapped_runs),
        "longest_internal_unobserved_run":
            longest(internal_unobserved),
        "nonmapped_spans":
            format_ranges(nonmapped_runs),
        "unobserved_spans":
            format_ranges(unobserved_runs),
        "mapping_status_counts": json.dumps(
            dict(status),
            sort_keys=True
        ),
        "screening_priority": priority,
        "screening_flags": "|".join(flags),
        "mmcif_atom_validation": "NOT_PERFORMED",
        "candidate_gate_changed": "FALSE",
        "biological_partner_approved": "FALSE",
        "training_eligible": "FALSE",
    })


assert len(results) == 1730

primary_results = [
    r for r in results
    if r["instance"] in primary
]

priority_counts = Counter(
    r["screening_priority"]
    for r in results
)

primary_priority_counts = Counter(
    r["screening_priority"]
    for r in primary_results
)

summary = {
    "audit": "QC-R3M-25B-1",
    "total_instances": 1730,
    "primary_pool_instances": 1708,
    "unique_pdb": len({
        r["pdb_id"] for r in results
    }),
    "all_priorities": dict(priority_counts),
    "primary_priorities": dict(primary_priority_counts),
    "all_with_x": sum(
        r["vh_x_count"] > 0 for r in results
    ),
    "all_with_noncanonical": sum(
        r["noncanonical_count"] > 0
        for r in results
    ),
    "all_with_unobserved": sum(
        r["unobserved_count"] > 0
        for r in results
    ),
    "primary_with_x": sum(
        r["vh_x_count"] > 0
        for r in primary_results
    ),
    "primary_with_noncanonical": sum(
        r["noncanonical_count"] > 0
        for r in primary_results
    ),
    "primary_with_unobserved": sum(
        r["unobserved_count"] > 0
        for r in primary_results
    ),
    "primary_below_95_percent": sum(
        r["vh_mapped_fraction"] < THRESHOLD
        for r in primary_results
    ),
    "primary_below_50_percent": sum(
        r["vh_mapped_fraction"] < 0.50
        for r in primary_results
    ),
    "primary_no_mapped_ag_records": sum(
        int(initial[r["instance"]]
            ["antigen_mapped_residue_records"]) == 0
        for r in primary_results
    ),
    "training_approvals": 0,
}

out = BASE / "64_initial_vh_completeness_screen.csv"
summary_out = BASE / "64_initial_vh_screen_summary.json"

write_csv(
    out, results, list(results[0].keys())
)

summary_out.write_text(
    json.dumps(
        summary, indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print(
    "===== QC-R3M-25B-1 INITIAL VH COMPLETENESS ====="
)
print("Total instances:", len(results))
print("Primary pool:", len(primary_results))
print("Unique PDB:", summary["unique_pdb"])

print("\nALL SCREENING PRIORITIES:")
for k, n in priority_counts.most_common():
    print(k, n)

print("\nPRIMARY POOL SCREENING PRIORITIES:")
for k, n in primary_priority_counts.most_common():
    print(k, n)

print("\nPRIMARY RISK COUNTS:")
for name in (
    "primary_with_x",
    "primary_with_noncanonical",
    "primary_with_unobserved",
    "primary_below_95_percent",
    "primary_below_50_percent",
    "primary_no_mapped_ag_records",
):
    print(name, summary[name])

print("\nPRIMARY POOL LOWEST VH MAPPING:")
for r in sorted(
    primary_results,
    key=lambda r: (
        r["vh_mapped_fraction"],
        r["instance"]
    )
)[:20]:
    print(
        r["instance"],
        "VH:", r["vh_mapped"], "/", r["vh_total"],
        "X:", r["vh_x_count"],
        "UNOBSERVED:", r["unobserved_count"],
        "PRIORITY:", r["screening_priority"]
    )

print("\nSAVED:", out)
print("SAVED:", summary_out)
print("TRAINING APPROVAL CHANGES: NONE")
