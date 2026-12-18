#!/usr/bin/env python3
"""QC-R3M-23E-3A: NB missing residues to VH sequence.

Read only. No guessed CDR labels, coordinates, or approvals.
Python 3.8 compatible.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "data_curation/processed/sabdab2"
BASE = (
    ROOT / "experiments/02_nai_qc_revalidation/"
    "outputs/mapping_qc"
)

GAPS = BASE / "45_coordinate_gap_cause_audit.csv"
NBMAP = SRC / "sabdab2_full_nanobody_residue_mapping.csv"

OUT = BASE / "49_nb_missing_vh_position_audit.csv"
SUMMARY = BASE / "49_nb_missing_vh_position_summary.json"

TARGET = "8g0w"


def read_csv(path):
    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        yield from csv.DictReader(f)


def clean(value):
    value = str(value or "").strip()
    return "" if value in ("", ".", "?") else value


def normalize_pdb(value):
    value = clean(value).lower()
    return value[4:] if value.startswith("pdb_") else value


def integer_or_none(value):
    try:
        return int(clean(value))
    except (ValueError, TypeError):
        return None


# 1. Identify the exact NB missing residues.
missing = []

for r in read_csv(GAPS):
    if (
        normalize_pdb(r["pdb_id"]) == TARGET
        and r["side"].upper() == "NB"
    ):
        missing.append(r)

assert len(missing) == 5, (
    "Expected 5 missing NB residue records; "
    "found {}".format(len(missing))
)

instances = {r["instance"] for r in missing}

# 2. Load complete VH mappings for only these instances.
mapping = defaultdict(list)

for r in read_csv(NBMAP):
    if r["instance"] in instances:
        mapping[r["instance"]].append(r)

assert set(mapping) == instances, (
    "Some instances are missing from VH mapping"
)


def structural_key(r):
    return (
        clean(r["original_label_chain"]),
        clean(r["original_label_seq_id"])
    )


def vh_neighborhood(rows, center, radius=3):
    """Nearby VH indices, not inferred 3D neighbors."""
    neighbors = []

    for r in rows:
        index = integer_or_none(
            r["vh_sequence_index"]
        )
        if index is None or abs(index - center) > radius:
            continue

        neighbors.append({
            "vh_index": index,
            "amino_acid": clean(r["vh_amino_acid"]),
            "mapping_status": clean(r["mapping_status"]),
            "label_chain": clean(
                r["original_label_chain"]
            ),
            "label_seq_id": clean(
                r["original_label_seq_id"]
            ),
        })

    neighbors.sort(key=lambda x: x["vh_index"])
    return neighbors


result = []

for gap in sorted(
    missing,
    key=lambda r: (
        r["instance"],
        r["label_chain"],
        int(r["label_seq_id"])
    )
):
    inst = gap["instance"]
    key = (
        clean(gap["label_chain"]),
        clean(gap["label_seq_id"])
    )

    candidates = [
        r for r in mapping[inst]
        if structural_key(r) == key
    ]

    mapped_candidates = [
        r for r in candidates
        if clean(r["mapping_status"]) == "MAPPED"
    ]

    if len(mapped_candidates) == 1:
        hit = mapped_candidates[0]
        status = "UNIQUE_MAPPED_VH_RESIDUE"
    elif len(mapped_candidates) > 1:
        hit = None
        status = "AMBIGUOUS_VH_MAPPING"
    elif candidates:
        hit = None
        status = "ONLY_NONMAPPED_RECORDS"
    else:
        hit = None
        status = "NO_VH_MAPPING_MATCH"

    index = (
        integer_or_none(hit["vh_sequence_index"])
        if hit else None
    )

    neighborhood = (
        vh_neighborhood(mapping[inst], index)
        if index is not None else []
    )

    row = {
        "instance": inst,
        "pdb_id": gap["pdb_id"],
        "nb_label_chain": key[0],
        "nb_label_seq_id": key[1],
        "coordinate_gap_cause": gap["cause"],
        "vh_mapping_status": status,
        "matching_mapping_rows": len(candidates),
        "matching_mapped_rows": len(mapped_candidates),
        "vh_sequence_index":
            index if index is not None else "",
        "vh_amino_acid":
            clean(hit["vh_amino_acid"]) if hit else "",
        "original_reference_amino_acid":
            clean(hit["original_reference_amino_acid"])
            if hit else "",
        "original_observed_amino_acid":
            clean(hit["original_observed_amino_acid"])
            if hit else "",
        "original_auth_chain":
            clean(hit["original_auth_chain"]) if hit else "",
        "original_entity_id":
            clean(hit["original_entity_id"]) if hit else "",
        "vh_neighborhood_json": json.dumps(
            neighborhood, ensure_ascii=False
        ),
        # Cannot assign CDR from label_seq_id alone.
        "cdr_assignment": "CDR_UNASSIGNED",
        "cdr_numbering_scheme": "NOT_VERIFIED",
        "geometry_use": "MASKED",
        "contact_label": "UNKNOWN",
        "training_approved": "FALSE",
    }

    result.append(row)

with OUT.open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(result[0])
    )
    writer.writeheader()
    writer.writerows(result)

summary = {
    "audit": "QC-R3M-23E-3A",
    "instances": len(instances),
    "missing_nb_records": len(result),
    "mapping_status_counts": dict(Counter(
        r["vh_mapping_status"] for r in result
    )),
    "cdr_assignments_verified": 0,
    "training_approvals": 0,
}

SUMMARY.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("===== QC-R3M-23E-3A NB VH POSITION =====")

for row in result:
    print("\nINSTANCE:", row["instance"])
    print(
        "Structure:",
        row["nb_label_chain"],
        row["nb_label_seq_id"]
    )
    print("Mapping:", row["vh_mapping_status"])
    print(
        "VH index:", row["vh_sequence_index"],
        "AA:", row["vh_amino_acid"]
    )
    print(
        "Reference AA:",
        row["original_reference_amino_acid"],
        "Observed AA:",
        row["original_observed_amino_acid"]
    )
    print("CDR:", row["cdr_assignment"])
    print("VH sequence neighborhood:")

    for n in json.loads(row["vh_neighborhood_json"]):
        print(
            "  VH:", n["vh_index"],
            "AA:", n["amino_acid"],
            "Mapping:", n["mapping_status"],
            "Structure:",
            n["label_chain"],
            n["label_seq_id"]
        )

print("\n===== SUMMARY =====")
for key, value in summary.items():
    print(key, value)

print("\nSAVED:", OUT)
print("SAVED:", SUMMARY)
print("TRAINING APPROVAL CHANGES: NONE")
