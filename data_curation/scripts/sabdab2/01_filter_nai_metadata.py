import csv
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "raw/sabdab2/metadata/"
    "sabdab_summary_all_single_domain.csv"
)
OUTPUT = (
    ROOT / "processed/sabdab2/"
    "sabdab2_nai_metadata_candidates.csv"
)
SUMMARY = (
    ROOT / "reports/sabdab2/"
    "nai_metadata_filter_summary.json"
)

ALLOWED_METHODS = {
    "XRAY",
    "ELECTRON_MICROSCOPY",
}

with SOURCE.open(encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    rows = list(reader)

counts = Counter()
counts["total"] = len(rows)

candidates = []

for row in rows:
    if row["type"].strip().upper() != "SD-H":
        continue
    counts["sd_h"] += 1

    # Use exact tokens, not substring matching.
    antigen_types = {
        s.strip().upper()
        for s in row["antigen_type"].split("|")
        if s.strip()
    }

    if "PROTEIN" not in antigen_types:
        continue

    counts["protein_antigen"] += 1

    method = row["method"].strip().upper()
    if method not in ALLOWED_METHODS:
        continue

    counts["experimental_method"] += 1

    try:
        resolution = float(row["resolution"])
    except (ValueError, TypeError):
        continue

    if not 0 < resolution <= 3.5:
        continue

    counts["resolution"] += 1

    if not row["Hchain"].strip():
        continue

    if not row["antigen_chain"].strip():
        continue

    counts["valid_chain_metadata"] += 1

    # One row per antibody instance.
    # Do NOT assign antigen types to individual chains yet.
    candidate = dict(row)
    candidate["candidate_id"] = row["INSTANCE"]
    candidate["nai_metadata_status"] = (
        "PROTEIN_ANTIGEN_CANDIDATE"
    )
    candidate["antigen_chain_resolution_status"] = (
        "PENDING_STRUCTURE_VERIFICATION"
    )

    candidates.append(candidate)

# Check unique identifiers.
instance_ids = [r["INSTANCE"] for r in candidates]

assert len(instance_ids) == len(set(instance_ids)), (
    "Duplicate INSTANCE IDs"
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
SUMMARY.parent.mkdir(parents=True, exist_ok=True)

output_fields = fields + [
    "candidate_id",
    "nai_metadata_status",
    "antigen_chain_resolution_status",
]

with OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=output_fields
    )
    writer.writeheader()
    writer.writerows(candidates)

summary = {
    "source_rows": len(rows),
    "filter_counts": dict(counts),
    "candidate_instances": len(candidates),
    "candidate_unique_pdb": len({
        r["PDB"] for r in candidates
    }),
    "candidate_unique_sabdab_ids": len({
        r["SABDAB_ID"] for r in candidates
    }),
    "antigen_chain_verified": False,
    "structure_qc_completed": False,
    "deepnano_dedup_completed": False,
}

SUMMARY.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("=== SABDAB2 NAI METADATA FILTER ===")
print("Source instances:", len(rows))

for step, count in counts.items():
    print(f"{step}: {count}")

print("\nNAI candidate instances:", len(candidates))
print(
    "Unique PDB:",
    summary["candidate_unique_pdb"]
)
print(
    "Unique SAbDab2 IDs:",
    summary["candidate_unique_sabdab_ids"]
)
print("\nSaved:", OUTPUT)
print("Saved:", SUMMARY)
