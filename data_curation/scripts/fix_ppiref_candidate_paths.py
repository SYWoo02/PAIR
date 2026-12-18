import csv
import json
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(
    "./external/PPIRef"
)
DATA = ROOT / "ppiref/data/ppiref/ppi_6A"
SPLIT = ROOT / (
    "ppiref/data/splits/"
    "ppiref_6A_filtered_clustered_04.json"
)

OUT = Path("processed/ppiref")
REPORTS = Path("reports")
OUT.mkdir(parents=True, exist_ok=True)

ids = json.loads(SPLIT.read_text())["folds"]["whole"]

# Preserve original case and detect ambiguous matches.
exact = {}
casefold_index = defaultdict(list)

for path in DATA.rglob("*.pdb"):
    exact[path.stem] = path
    casefold_index[path.stem.casefold()].append(path)

records = []
status_counts = Counter()

for ppi_id in ids:
    if ppi_id in exact:
        matches = [exact[ppi_id]]
        status = "EXACT"
    else:
        matches = casefold_index.get(ppi_id.casefold(), [])
        status = (
            "CASE_MATCH" if len(matches) == 1
            else "AMBIGUOUS" if matches else "MISSING"
        )

    status_counts[status] += 1

    # Never select an arbitrary file from ambiguous matches.
    path = matches[0] if len(matches) == 1 else None

    records.append({
        "ppi_id": ppi_id,
        "original_pdb_id": ppi_id.split("_")[0],
        "local_file_id": path.stem if path else "",
        "interface_structure_path": str(path.resolve()) if path else "",
        "source_split": "ppiref_6A_filtered_clustered_04",
        "match_status": status,
        "file_exists": bool(path),
        "match_count": len(matches),
    })

assert len(records) == 51755
assert len({r["ppi_id"] for r in records}) == len(records)

output = OUT / "ppiref_pretrain_candidates.csv"

with output.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(records[0].keys())
    )
    writer.writeheader()
    writer.writerows(records)

summary = {
    "total": len(records),
    "match_status": dict(status_counts),
    "unresolved": [
        r["ppi_id"] for r in records
        if r["match_status"] in ("MISSING", "AMBIGUOUS")
    ],
}

(REPORTS / "ppiref_path_mapping_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("=== PPIREF PATH MAPPING ===")
print("Total:", len(records))

for status, count in sorted(status_counts.items()):
    print(f"{status}: {count}")

print("Unresolved:", len(summary["unresolved"]))
print("Saved:", output)
