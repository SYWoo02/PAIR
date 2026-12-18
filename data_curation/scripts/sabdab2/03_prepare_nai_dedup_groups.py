import csv
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "processed/sabdab2/"
    "sabdab2_deepnano_pdb_overlap.csv"
)
OUT_DIR = ROOT / "processed/sabdab2"
REPORT = (
    ROOT / "reports/sabdab2/"
    "nai_dedup_groups_summary.json"
)

def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

with SOURCE.open(newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    rows = list(reader)

new_pdb = [
    r for r in rows
    if r["deepnano_same_pdb"] == "NO"
]
overlap_pdb = [
    r for r in rows
    if r["deepnano_same_pdb"] == "YES"
]

assert len(rows) == 3391
assert len(new_pdb) + len(overlap_pdb) == len(rows)

write_csv(
    OUT_DIR / "sabdab2_nai_new_pdb_candidates.csv",
    new_pdb, fields
)
write_csv(
    OUT_DIR / "sabdab2_nai_overlap_pdb_candidates.csv",
    overlap_pdb, fields
)

summary = {
    "total_candidate_instances": len(rows),
    "new_pdb_instances": len(new_pdb),
    "overlap_pdb_instances": len(overlap_pdb),
    "new_unique_pdb": len({
        r["normalized_pdb_id"] for r in new_pdb
    }),
    "overlap_unique_pdb": len({
        r["normalized_pdb_id"] for r in overlap_pdb
    }),
    "chain_pair_dedup_completed": False,
    "sequence_dedup_completed": False,
}

REPORT.write_text(json.dumps(
    summary, indent=2, ensure_ascii=False
))

print("=== SABDAB2 NAI DEDUP GROUPS ===")
for k, v in summary.items():
    print(f"{k}: {v}")

print("\n=== OVERLAP PDB EXAMPLES ===")
for r in overlap_pdb[:15]:
    print(
        "PDB=", r["PDB"],
        "INSTANCE=", r["INSTANCE"],
        "Hchain=", r["Hchain"],
        "antigen_chain=", r["antigen_chain"],
        "antigen_type=", r["antigen_type"]
    )

print("\nSaved candidate groups.")
