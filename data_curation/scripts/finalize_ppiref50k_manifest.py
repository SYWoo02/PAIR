import csv
import json
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"
REPORT = ROOT / "reports"
REPORT.mkdir(parents=True, exist_ok=True)

def read_csv(filename):
    with (PROC / filename).open(newline="") as f:
        yield from csv.DictReader(f)

def residue_key(r):
    return (
        r["ppi_id"],
        r["interface_chain_id"],
        int(r["interface_residue_number"]),
        r["insertion_code"].strip(),
    )

metadata = list(read_csv("ppiref_interface_metadata.csv"))
meta_by_id = {r["ppi_id"]: r for r in metadata}
assert len(meta_by_id) == len(metadata), "Duplicate PPI IDs"

mapped_counts = Counter()
unmatched = defaultdict(set)
total_counts = Counter()
unexpected = Counter()

for r in read_csv("ppiref_residue_mapping.csv"):
    ppi = r["ppi_id"]
    total_counts[ppi] += 1

    if r["mapping_status"] in (
        "MAPPED", "MAPPED_DUPLICATE_ATOM"
    ):
        mapped_counts[ppi] += 1
    elif r["mapping_status"] == "UNMATCHED":
        unmatched[ppi].add(residue_key(r))
    else:
        unexpected[r["mapping_status"]] += 1

assert not unexpected, f"Unexpected mapping statuses: {unexpected}"

direct = defaultdict(set)

for r in read_csv("ppiref_sequence_recovery.csv"):
    if r["recovery_status"] == "SEQUENCE_VERIFIED":
        direct[r["ppi_id"]].add(residue_key(r))

manifest = []
counts = Counter()

for ppi in sorted(meta_by_id):
    total = total_counts[ppi]
    missing = unmatched[ppi]
    direct_recovered = missing & direct[ppi]

    if total == 0:
        status = "MAPPING_DATA_MISSING"
    elif mapped_counts[ppi] == total:
        status = "DIRECT_MAPPING_COMPLETE"
    elif (
        mapped_counts[ppi] + len(missing) == total
        and missing <= direct_recovered
    ):
        status = "SEQUENCE_RECOVERED_CANDIDATE"
    else:
        status = "MAPPING_REVIEW"

    counts[status] += 1

    manifest.append({
        "ppi_id": ppi,
        "original_pdb_id":
            meta_by_id[ppi]["original_pdb_id"],
        "interface_structure_path":
            meta_by_id[ppi]["interface_structure_path"],
        "interface_residues": total,
        "direct_mapped_residues": mapped_counts[ppi],
        "original_unmatched_residues": len(missing),
        "direct_recovered_residues": len(direct_recovered),
        "mapping_status": status,
        "final_sequence_qc": "NOT_YET_AUDITED",
        "structure_qc": "NOT_YET_AUDITED",
    })

out = PROC / "ppiref50k_curation_manifest.csv"

with out.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(manifest[0])
    )
    writer.writeheader()
    writer.writerows(manifest)

report = {
    "total_interfaces": len(manifest),
    "interface_residues": sum(total_counts.values()),
    "direct_mapped_residues": sum(mapped_counts.values()),
    "original_unmatched_residues": sum(
        len(v) for v in unmatched.values()
    ),
    "mapping_status_counts": dict(counts),
    "final_qc_completed": False,
}

report_path = REPORT / "ppiref50k_curation_closure_summary.json"
report_path.write_text(
    json.dumps(report, indent=2)
)

print("=== PPIREF50K CURATION MANIFEST ===")
print(json.dumps(report, indent=2))
print("Saved:", out)
print("Saved:", report_path)
