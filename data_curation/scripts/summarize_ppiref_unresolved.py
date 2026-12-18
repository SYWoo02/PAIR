import csv
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

source = PROC / "ppiref_recovery_decision_table.csv"

groups = defaultdict(list)
counts = Counter()

with source.open(newline="") as f:
    for r in csv.DictReader(f):
        counts[r["decision_status"]] += 1

        if r["decision_status"] != "UNRESOLVED":
            continue

        key = (r["ppi_id"], r["interface_chain_id"])
        groups[key].append(r)

out = REPORTS / "ppiref_unresolved_chains.csv"

with out.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "ppi_id",
        "interface_chain",
        "unresolved_count",
        "residue_numbers"
    ])

    for (ppi, chain), residues in sorted(
        groups.items(),
        key=lambda x: -len(x[1])
    ):
        numbers = [
            f"{r['interface_residue_number']}"
            f"{r['insertion_code']}"
            for r in residues
        ]

        writer.writerow([
            ppi,
            chain,
            len(residues),
            ",".join(numbers)
        ])

print("=== UNRESOLVED RESIDUE SUMMARY ===")
print("Unresolved residues:", counts["UNRESOLVED"])
print("Unresolved chains:", len(groups))
print("Unresolved interfaces:", len({
    ppi for ppi, chain in groups
}))

print("\n=== UNRESOLVED CHAINS ===")
for (ppi, chain), residues in sorted(
    groups.items(),
    key=lambda x: -len(x[1])
):
    print(
        f"{ppi:16s} "
        f"chain={chain:3s} "
        f"unresolved={len(residues):3d}"
    )

print("\nSaved:", out)
