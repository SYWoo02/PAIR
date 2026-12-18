import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"
REPORT = ROOT / "reports"

AUDIT = REPORT / "ppiref50k_all_polymer_sequence_audit.csv"
MAPPING = PROC / "ppiref_residue_mapping.csv"

OUT_CHAINS = REPORT / "ppiref50k_global_review_chains.csv"
OUT_PPI = REPORT / "ppiref50k_global_affected_interfaces.csv"
OUT_SUMMARY = REPORT / "ppiref50k_global_audit_impact_summary.json"

REVIEW_STATUSES = {
    "REVIEW_AA_MISMATCH",
    "REVIEW_LENGTH_MISMATCH",
    "REVIEW_NON_PROTEIN",
    "REVIEW_LENGTH_METADATA",
    "REVIEW_POSITION_GAP",
    "REVIEW_ENTITY_MISSING",
    "REVIEW_INVALID_ENTITY_INDEX",
    "REVIEW_CIF_READ_ERROR",
}
MAPPED = {"MAPPED", "MAPPED_DUPLICATE_ATOM"}

# 1. Find original chains referenced by mapped PPIRef residues.
chain_to_ppis = defaultdict(set)
mapped_rows = Counter()

with MAPPING.open(newline="") as f:
    for r in csv.DictReader(f):
        if r["mapping_status"] not in MAPPED:
            continue

        label = r["original_label_chain_id"]
        if not label:
            continue

        key = (r["pdb_id"].lower(), label)
        chain_to_ppis[key].add(r["ppi_id"])
        mapped_rows[key] += 1

# 2. Link global sequence QC with interface usage.
status_all = Counter()
status_used = Counter()
status_unused = Counter()
affected_ppis = defaultdict(set)
review_rows = []
used_chains = set()
all_chains = 0

with AUDIT.open(newline="") as f:
    for r in csv.DictReader(f):
        all_chains += 1
        key = (r["pdb_id"].lower(), r["label_chain_id"])
        status = r["status"]
        ppis = chain_to_ppis.get(key, set())

        status_all[status] += 1

        if ppis:
            used_chains.add(key)
            status_used[status] += 1
        else:
            status_unused[status] += 1

        if status not in REVIEW_STATUSES and not status.startswith("REVIEW_"):
            continue

        review_rows.append({
            "pdb_id": key[0],
            "label_chain_id": key[1],
            "status": status,
            "polymer_type": r["polymer_type"],
            "saved_length": r["saved_length"],
            "reference_length": r["reference_length"],
            "length_difference": r["length_difference"],
            "mismatched_positions": r["mismatched_positions"],
            "mismatch_examples": r["mismatch_examples"],
            "used_by_ppiref": int(bool(ppis)),
            "num_ppiref_interfaces": len(ppis),
            "mapped_interface_residues": mapped_rows[key],
        })

        for ppi in ppis:
            affected_ppis[ppi].add(status)

with OUT_CHAINS.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(review_rows[0]))
    writer.writeheader()
    writer.writerows(review_rows)

with OUT_PPI.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=["ppi_id", "global_review_statuses"]
    )
    writer.writeheader()

    for ppi, statuses in sorted(affected_ppis.items()):
        writer.writerow({
            "ppi_id": ppi,
            "global_review_statuses": ";".join(sorted(statuses))
        })

summary = {
    "total_audited_chains": all_chains,
    "chains_used_by_ppiref": len(used_chains),
    "chains_not_used_by_ppiref": all_chains - len(used_chains),
    "all_status_counts": dict(status_all),
    "used_status_counts": dict(status_used),
    "unused_status_counts": dict(status_unused),
    "total_review_chains": len(review_rows),
    "review_chains_used_by_ppiref": sum(
        r["used_by_ppiref"] for r in review_rows
    ),
    "review_chains_not_used_by_ppiref": sum(
        not r["used_by_ppiref"] for r in review_rows
    ),
    "affected_ppiref_interfaces": len(affected_ppis),
}

OUT_SUMMARY.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("=== GLOBAL SEQUENCE QC IMPACT ===")
print("Total audited chains:", all_chains)
print("Chains used by PPIRef:", len(used_chains))
print("Review chains:", len(review_rows))
print(
    "Review chains used by PPIRef:",
    summary["review_chains_used_by_ppiref"]
)
print(
    "Review chains not used by PPIRef:",
    summary["review_chains_not_used_by_ppiref"]
)
print(
    "Affected PPIRef interfaces:",
    len(affected_ppis)
)

print("\n=== QC STATUS: CHAINS USED BY PPIREF ===")
for status, n in sorted(status_used.items()):
    print(f"{status}: {n}")

print("\n=== QC STATUS: CHAINS NOT USED BY PPIREF ===")
for status, n in sorted(status_unused.items()):
    print(f"{status}: {n}")

print("\n=== TOP 20 REVIEW CHAINS USED BY PPIREF ===")
top = sorted(
    (r for r in review_rows if r["used_by_ppiref"]),
    key=lambda r: (
        -r["num_ppiref_interfaces"],
        -int(r["mismatched_positions"] or 0)
    )
)

for r in top[:20]:
    print(
        r["pdb_id"],
        r["label_chain_id"],
        r["status"],
        "interfaces=", r["num_ppiref_interfaces"],
        "mismatches=", r["mismatched_positions"],
        "examples=", r["mismatch_examples"]
    )

print("\nSaved:", OUT_CHAINS)
print("Saved:", OUT_PPI)
print("Saved:", OUT_SUMMARY)
