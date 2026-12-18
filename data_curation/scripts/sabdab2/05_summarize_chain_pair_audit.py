import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "processed/sabdab2/"
    "sabdab2_deepnano_chain_pair_audit.csv"
)

with SOURCE.open(newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

groups = defaultdict(list)

for row in rows:
    groups[row["chain_pair_audit_status"]].append(row)

print("=== CHAIN PAIR AUDIT DIAGNOSTICS ===")

for status, subset in sorted(groups.items()):
    print(f"\n[{status}]")
    print("Instances:", len(subset))

    seq_counts = Counter()
    same_hchain = 0
    chain_pair_id_matches = 0

    for r in subset:
        checks = r["nanobody_sequence_checks"]
        if checks:
            for check in set(checks.split("|")):
                seq_counts[check] += 1
        else:
            seq_counts["NOT_EVALUATED"] += 1

        if int(r["same_hchain_deepnano_pairs"]) > 0:
            same_hchain += 1

        if int(r["matching_chain_pair_count"]) > 0:
            chain_pair_id_matches += 1

    print("Same Hchain ID:", same_hchain)
    print("Same Chain Pair ID:", chain_pair_id_matches)

    print("Sequence check counts:")
    for key, count in sorted(seq_counts.items()):
        print(f"  {key}: {count}")

print("\n=== PRIORITY REVIEW EXAMPLES ===")

priority = [
    r for r in rows
    if r["chain_pair_audit_status"]
       == "CHAIN_PAIR_MATCH_CANDIDATE"
    and "NOT_EXACT_OR_SUBSEQUENCE"
        in r["nanobody_sequence_checks"]
]

print("Chain ID match but sequence differs:", len(priority))

for r in priority[:20]:
    print(
        r["PDB"],
        r["INSTANCE"],
        "Hchain=", r["Hchain"],
        "Antigen=", r["antigen_chain"],
        "Sequence=", r["nanobody_sequence_checks"]
    )

print("\nNote: Sequence-check categories may overlap")
print("when multiple DeepNano comparisons exist.")
