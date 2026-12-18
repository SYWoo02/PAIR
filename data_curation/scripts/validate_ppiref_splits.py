import csv
import json
from pathlib import Path

PPIREF = Path(__file__).resolve().parents[2] / "external" / "PPIRef"
SPLITS = PPIREF / "ppiref/data/splits"
PPI_DIR = PPIREF / "ppiref/data/ppiref/ppi_6A"

OUT = Path("processed/ppiref")
REPORTS = Path("reports")
OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

NAMES = [
    "ppiref_6A_raw",
    "ppiref_6A_filtered",
    "ppiref_6A_filtered_clustered_04",
]

def load_ids(name):
    data = json.loads(
        (SPLITS / f"{name}.json").read_text()
    )

    print(f"\n{name}")
    print("  source:", data["source"])

    folds = data["folds"]
    print("  fold names:", list(folds))

    ids = []
    for fold_name, entries in folds.items():
        print(f"  {fold_name}: {len(entries)}")
        ids.extend(entries)

    if len(ids) != len(set(ids)):
        print("  WARNING: repeated IDs across folds")

    return set(ids)

groups = {name: load_ids(name) for name in NAMES}

raw = groups[NAMES[0]]
filtered = groups[NAMES[1]]
clustered = groups[NAMES[2]]

print("\n=== SET RELATIONSHIPS ===")
print("Filtered subset of raw:", filtered <= raw)
print("Clustered subset of filtered:", clustered <= filtered)

# PPIRef extraction files are stored in sharded directories.
# Build a path index only for the local inventory.
paths = {}

for path in PPI_DIR.rglob("*.pdb"):
    if path.stem in clustered:
        paths[path.stem] = path

missing = sorted(clustered - set(paths))

print("\n=== LOCAL FILE MATCH ===")
print("Clustered IDs:", len(clustered))
print("Found PDBs:", len(paths))
print("Missing PDBs:", len(missing))
print("Missing examples:", missing[:20])

manifest_path = OUT / "ppiref_pretrain_candidates.csv"

with manifest_path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "ppi_id",
        "original_pdb_id",
        "interface_structure_path",
        "source_split",
        "file_exists",
    ])

    for ppi_id in sorted(clustered):
        path = paths.get(ppi_id)

        writer.writerow([
            ppi_id,
            ppi_id.split("_")[0],
            str(path.resolve()) if path else "",
            NAMES[2],
            bool(path),
        ])

summary = {
    "split_counts": {
        name: len(ids) for name, ids in groups.items()
    },
    "filtered_subset_of_raw": filtered <= raw,
    "clustered_subset_of_filtered": clustered <= filtered,
    "clustered_local_files_found": len(paths),
    "clustered_local_files_missing": len(missing),
    "missing_examples": missing[:20],
}

(REPORTS / "ppiref_split_validation.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nSaved:", manifest_path)
print("Saved: reports/ppiref_split_validation.json")
