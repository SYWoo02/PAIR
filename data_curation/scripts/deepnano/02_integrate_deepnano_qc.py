import csv
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "processed/deepnano"
REPORT = ROOT / "reports/deepnano"

def load(name):
    with (DATA / name).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))

metadata = load("deepnano_curated_metadata.csv")
structure = load("deepnano_structure_qc.csv")
contacts = load("deepnano_interface_contact_qc.csv")

def index_unique(rows, name):
    result = {}
    for r in rows:
        key = r["sample_id"]
        if key in result:
            raise ValueError(
                f"Duplicate sample_id in {name}: {key}"
            )
        result[key] = r
    return result

structure_idx = index_unique(structure, "structure_qc")
contact_idx = index_unique(contacts, "contact_qc")
metadata_idx = index_unique(metadata, "metadata")

ids = set(metadata_idx)

if ids != set(structure_idx) or ids != set(contact_idx):
    raise RuntimeError(
        "Sample IDs do not match across datasets."
    )

print("=== INPUT QC STATUS DISTRIBUTIONS ===")

for name, rows, column in [
    ("Curation", metadata, "curation_status"),
    ("Structure", structure, "qc_status"),
    ("Contact", contacts, "contact_status"),
]:
    print(f"\n{name}:")
    for status, count in sorted(
        Counter(
            r.get(column, "").strip()
            for r in rows
        ).items()
    ):
        print(f"  {status or '<EMPTY>'}: {count}")

# Conservative rules: unknown statuses are REVIEW.
STRUCTURE_PASS = {"PASS", "QC_PASS"}
STRUCTURE_FLAGGED = {
    "CHECK", "PASS_WITH_FLAGS",
    "QC_PASS_WITH_FLAGS"
}

results = []
counts = Counter()

for row in metadata:
    sample = row["sample_id"]
    sq = structure_idx[sample]
    cq = contact_idx[sample]

    curation = row["curation_status"].strip().upper()
    structure_status = sq["qc_status"].strip().upper()
    contact_status = cq["contact_status"].strip()

    reasons = []

    if contact_status != "CONTACT_PASS_6A":
        reasons.append("CONTACT_NOT_PASS")

    if curation not in {"VERIFIED", "RECOVERED"}:
        reasons.append("CURATION_REVIEW")

    if structure_status not in (
        STRUCTURE_PASS | STRUCTURE_FLAGGED
    ):
        reasons.append("STRUCTURE_QC_REVIEW")

    if reasons:
        final = "REVIEW"
    elif (
        curation == "VERIFIED"
        and structure_status in STRUCTURE_PASS
    ):
        final = "READY"
    else:
        final = "READY_WITH_FLAGS"

    record = dict(row)

    record.update({
        "structure_qc_status": sq["qc_status"],
        "structure_qc_flags": sq.get("qc_flags", ""),
        "contact_status": contact_status,
        "contact_scope": cq.get("contact_scope", ""),
        "minimum_distance_A": cq.get(
            "minimum_distance_A", ""
        ),
        "heavy_atom_contact_pairs_6A": cq.get(
            "heavy_atom_contact_pairs_6A", ""
        ),
        "residue_contact_pairs_6A": cq.get(
            "residue_contact_pairs_6A", ""
        ),
        "nanobody_contact_residues": cq.get(
            "nanobody_contact_residues", ""
        ),
        "antigen_contact_residues": cq.get(
            "antigen_contact_residues", ""
        ),
        "integrated_qc_status": final,
        "integrated_qc_reasons": "|".join(reasons),
        "variable_domain_contact_verified": "NO",
        "graph_construction_verified": "NO",
    })

    results.append(record)
    counts[final] += 1

out = DATA / "deepnano_integrated_qc.csv"

with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )
    writer.writeheader()
    writer.writerows(results)

summary = {
    "total_samples": len(results),
    "integrated_status_counts": dict(counts),
    "contact_scope": "FULL_OBSERVED_CHAIN",
    "variable_domain_contact_verified": False,
    "graph_construction_verified": False,
    "notes": [
        "Existing curation and structure QC are preserved.",
        "Unknown structure QC statuses are REVIEW.",
        "READY is provisional until graph validation.",
        "No samples were deleted."
    ]
}

REPORT.mkdir(parents=True, exist_ok=True)

summary_path = REPORT / "deepnano_integrated_qc_summary.json"
summary_path.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n=== DEEPNANO INTEGRATED QC ===")
print("Total samples:", len(results))

for status, count in sorted(counts.items()):
    print(f"{status}: {count}")

print("\nSaved:", out)
print("Saved:", summary_path)
