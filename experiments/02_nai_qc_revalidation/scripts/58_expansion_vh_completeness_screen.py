#!/usr/bin/env python3
"""QC-R3M-24B-2D: Full VH mapping completeness screen.

Scope: 1584 expansion instances.
Uses existing residue mapping, not structure coordinates.
Python 3.8 compatible. No training approvals.
"""

import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[3]
BASE = (
    ROOT / "experiments/02_nai_qc_revalidation"
    / "outputs/mapping_qc"
)
SRC = (
    ROOT / "data_curation/processed/sabdab2"
    / "sabdab2_full_nanobody_residue_mapping.csv"
)

CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")
REVIEW_THRESHOLD = 0.95  # Screening only; not approval.


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def spans(indices):
    """Consecutive one-based sequence-index runs."""
    values = sorted(set(indices))
    if not values:
        return []

    result = []
    start = last = values[0]

    for value in values[1:]:
        if value == last + 1:
            last = value
        else:
            result.append((start, last))
            start = last = value

    result.append((start, last))
    return result


def longest(ranges):
    return max((end - start + 1 for start, end in ranges),
               default=0)


def format_ranges(ranges):
    return "|".join(
        "{}-{}".format(a, b)
        for a, b in ranges
    )


expansion_rows = read(
    BASE / "53_antigen_expansion_manifest.csv"
)

expansion = {}
for r in expansion_rows:
    inst = r["instance"]
    if inst in expansion:
        raise RuntimeError("Duplicate manifest instance: " + inst)
    expansion[inst] = r

assert len(expansion) == 1584, len(expansion)

residues = defaultdict(list)

with SRC.open(encoding="utf-8-sig", newline="") as f:
    for r in csv.DictReader(f):
        inst = r["instance"]
        if inst in expansion:
            residues[inst].append(r)

if set(residues) != set(expansion):
    raise RuntimeError(
        "Missing VH mapping records for expansion instances"
    )

results = []
flagged = []

for inst in sorted(expansion):
    rr = residues[inst]
    indices = [int(r["vh_sequence_index"]) for r in rr]

    if len(indices) != len(set(indices)):
        raise RuntimeError("Duplicate VH index: " + inst)

    total = len(rr)
    index_set = set(indices)

    # Ensure one row per sequence position and contiguous coverage.
    if index_set != set(range(1, total + 1)):
        raise RuntimeError(
            "Non-contiguous VH indices: " + inst
        )

    status = Counter(r["mapping_status"] for r in rr)

    mapped = status["MAPPED"]
    unknown = sum(
        str(r["vh_amino_acid"]).strip().upper() == "X"
        for r in rr
    )
    noncanonical = status["NONCANONICAL_REFERENCE"]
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

    # Internal here means neither sequence terminus is included.
    internal_unobserved = [
        (a, b) for a, b in unobserved_runs
        if a > 1 and b < total
    ]

    fraction = mapped / total

    # A low mapping fraction alone does not distinguish cause.
    flags = []
    if unknown:
        flags.append("VH_UNKNOWN_IDENTITY")
    if noncanonical:
        flags.append("NONCANONICAL_REFERENCE")
    if unobserved:
        flags.append("VH_UNOBSERVED")
    if internal_unobserved:
        flags.append("INTERNAL_UNOBSERVED")
    if fraction < REVIEW_THRESHOLD:
        flags.append("LOW_VH_MAPPING_FRACTION")
    if mapped == 0:
        flags.append("NO_MAPPED_VH_RESIDUES")

    if unknown or noncanonical:
        priority = "IDENTITY_REVIEW"
    elif fraction < REVIEW_THRESHOLD:
        priority = "COMPLETENESS_REVIEW"
    elif unobserved:
        priority = "OBSERVATION_FLAG"
    else:
        priority = "NO_MAPPING_EXCEPTION_DETECTED"

    m = expansion[inst]

    result = {
        "instance": inst,
        "pdb_id": m["pdb_id"],
        "qc_priority": m["qc_priority"],
        "vh_total": total,
        "vh_mapped": mapped,
        "vh_mapped_fraction": round(fraction, 6),
        "vh_x_count": unknown,
        "noncanonical_count": noncanonical,
        "unobserved_count": unobserved,
        "other_nonmapped_count": (
            total - mapped - noncanonical - unobserved
        ),
        "longest_nonmapped_run": longest(nonmapped_runs),
        "longest_internal_unobserved_run":
            longest(internal_unobserved),
        "nonmapped_spans": format_ranges(nonmapped_runs),
        "unobserved_spans": format_ranges(unobserved_runs),
        "mapping_status_counts": json.dumps(
            dict(status), ensure_ascii=False, sort_keys=True
        ),
        "screening_priority": priority,
        "screening_flags": "|".join(flags),
        "mmcif_atom_validation": "NOT_PERFORMED",
        "partner_approved": "FALSE",
        "training_eligible": "FALSE",
    }

    results.append(result)

    if flags:
        flagged.append(result)

# Pilot regression check for the known exceptional instance.
known = next(
    r for r in results
    if r["instance"] == "pdb_00006o2a-N"
)

assert (
    known["vh_total"] == 121
    and known["vh_mapped"] == 48
    and known["vh_x_count"] == 72
    and known["noncanonical_count"] == 72
), known

out = BASE / "58_expansion_vh_completeness_screen.csv"
flags_out = BASE / "58_expansion_vh_screening_flags.csv"
summary_out = BASE / "58_expansion_vh_screening_summary.json"

fields = list(results[0])
write(out, results, fields)
write(flags_out, flagged, fields)

group_summary = {}

for group in sorted(set(r["qc_priority"] for r in results)):
    subset = [r for r in results if r["qc_priority"] == group]

    group_summary[group] = {
        "instances": len(subset),
        "with_x": sum(r["vh_x_count"] > 0 for r in subset),
        "with_noncanonical": sum(
            r["noncanonical_count"] > 0 for r in subset
        ),
        "with_unobserved": sum(
            r["unobserved_count"] > 0 for r in subset
        ),
        "below_95_percent": sum(
            r["vh_mapped_fraction"] < REVIEW_THRESHOLD
            for r in subset
        ),
        "screening_priorities": dict(Counter(
            r["screening_priority"] for r in subset
        )),
    }

summary = {
    "audit": "QC-R3M-24B-2D",
    "instances": len(results),
    "unique_pdb": len({r["pdb_id"] for r in results}),
    "with_x": sum(r["vh_x_count"] > 0 for r in results),
    "with_noncanonical": sum(
        r["noncanonical_count"] > 0 for r in results
    ),
    "with_unobserved": sum(
        r["unobserved_count"] > 0 for r in results
    ),
    "below_95_percent": sum(
        r["vh_mapped_fraction"] < REVIEW_THRESHOLD
        for r in results
    ),
    "flagged_instances": len(flagged),
    "priorities": dict(Counter(
        r["screening_priority"] for r in results
    )),
    "groups": group_summary,
    "structure_files_parsed": 0,
    "training_eligible": 0,
}

summary_out.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("===== QC-R3M-24B-2D VH COMPLETENESS =====")
print("Instances:", len(results))
print("Unique PDB:", summary["unique_pdb"])
print("With X:", summary["with_x"])
print("With NONCANONICAL_REFERENCE:",
      summary["with_noncanonical"])
print("With UNOBSERVED:", summary["with_unobserved"])
print("VH mapping <95%:", summary["below_95_percent"])
print("With any screening flag:", len(flagged))

print("\nSCREENING PRIORITIES:")
for key, count in Counter(
    r["screening_priority"] for r in results
).most_common():
    print(key, count)

print("\nGROUP SUMMARY:")
for group, stats in group_summary.items():
    print(group, stats)

print("\nTOP 20 LOWEST VH MAPPING FRACTIONS:")
for r in sorted(
    results, key=lambda r: (
        r["vh_mapped_fraction"], r["instance"]
    )
)[:20]:
    print(
        r["instance"],
        r["qc_priority"],
        "VH:", r["vh_mapped"], "/", r["vh_total"],
        "X:", r["vh_x_count"],
        "NONCANONICAL:", r["noncanonical_count"],
        "UNOBSERVED:", r["unobserved_count"],
        "PRIORITY:", r["screening_priority"]
    )

print("\nSAVED:", out)
print("SAVED:", flags_out)
print("SAVED:", summary_out)
print("TRAINING APPROVAL CHANGES: NONE")
