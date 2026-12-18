import argparse
import csv
import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]

SABDAB = (
    ROOT / "processed/sabdab2/"
    "sabdab2_nai_metadata_candidates.csv"
)
OUT = (
    ROOT / "processed/sabdab2/"
    "sabdab2_deepnano_pdb_overlap.csv"
)
SUMMARY = (
    ROOT / "reports/sabdab2/"
    "deepnano_pdb_overlap_summary.json"
)

PDB_COLUMNS = (
    "pdb_id", "PDB", "pdb", "pdb_code",
    "structure_id", "original_pdb_id"
)

def normalize_pdb(value):
    value = str(value or "").strip().lower()

    if re.fullmatch(r"[a-z0-9]{4}", value):
        return value

    # SAbDab2 extended PDB identifier
    m = re.fullmatch(r"pdb_0000([a-z0-9]{4})", value)
    if m:
        return m.group(1)

    # Explicitly reject ambiguous identifiers.
    raise ValueError(f"Unrecognized PDB ID: {value!r}")

def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames or [], list(reader)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--deepnano", type=Path, required=True,
    help="DeepNano final chain-pair metadata CSV"
)
parser.add_argument(
    "--pdb-column", default=None,
    help="Override DeepNano PDB column"
)
args = parser.parse_args()

sab_fields, sab_rows = read_csv(SABDAB)
deep_fields, deep_rows = read_csv(args.deepnano)

deep_column = args.pdb_column

if deep_column is None:
    deep_column = next(
        (c for c in PDB_COLUMNS if c in deep_fields),
        None
    )

if deep_column is None:
    raise RuntimeError(
        "PDB column not found in DeepNano CSV. "
        f"Available columns: {deep_fields}. "
        "Use --pdb-column."
    )

deep_pdb_counts = Counter()
invalid_deep = []

for i, row in enumerate(deep_rows, 2):
    try:
        pdb = normalize_pdb(row[deep_column])
        deep_pdb_counts[pdb] += 1
    except ValueError as exc:
        invalid_deep.append((i, str(exc)))

if invalid_deep:
    raise RuntimeError(
        "Invalid DeepNano identifiers. "
        f"First examples: {invalid_deep[:10]}"
    )

sab_pdb_counts = Counter()
results = []

for row in sab_rows:
    pdb = normalize_pdb(row["PDB"])
    sab_pdb_counts[pdb] += 1

    record = dict(row)
    record["normalized_pdb_id"] = pdb
    record["deepnano_same_pdb"] = (
        "YES" if pdb in deep_pdb_counts else "NO"
    )
    record["deepnano_pdb_row_count"] = (
        deep_pdb_counts[pdb]
    )
    record["dedup_status"] = (
        "PDB_OVERLAP_CHAIN_CHECK_PENDING"
        if pdb in deep_pdb_counts
        else "NO_PDB_OVERLAP_SEQUENCE_CHECK_PENDING"
    )

    results.append(record)

output_fields = list(sab_fields) + [
    "normalized_pdb_id",
    "deepnano_same_pdb",
    "deepnano_pdb_row_count",
    "dedup_status",
]

OUT.parent.mkdir(parents=True, exist_ok=True)
SUMMARY.parent.mkdir(parents=True, exist_ok=True)

with OUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=output_fields)
    writer.writeheader()
    writer.writerows(results)

overlap_pdb = set(sab_pdb_counts) & set(deep_pdb_counts)
new_pdb = set(sab_pdb_counts) - set(deep_pdb_counts)

overlap_instances = sum(
    sab_pdb_counts[pdb] for pdb in overlap_pdb
)
nonoverlap_instances = sum(
    sab_pdb_counts[pdb] for pdb in new_pdb
)

summary = {
    "sabdab2_candidate_instances": len(sab_rows),
    "sabdab2_unique_pdb": len(sab_pdb_counts),
    "deepnano_rows": len(deep_rows),
    "deepnano_unique_pdb": len(deep_pdb_counts),
    "overlap_unique_pdb": len(overlap_pdb),
    "nonoverlap_unique_pdb": len(new_pdb),
    "overlap_instances": overlap_instances,
    "nonoverlap_instances": nonoverlap_instances,
    "chain_pair_dedup_completed": False,
    "sequence_dedup_completed": False,
}

SUMMARY.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("=== SABDAB2 vs DEEPNANO PDB OVERLAP ===")
for key, value in summary.items():
    print(f"{key}: {value}")

print("\nSaved:", OUT)
print("Saved:", SUMMARY)
