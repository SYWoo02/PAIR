import csv
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def key(r):
    return (
        r["ppi_id"],
        r["interface_chain_id"],
        int(r["interface_residue_number"]),
        r["insertion_code"].strip()
    )

original = {
    key(r): r
    for r in read_csv(PROC / "ppiref_residue_mapping.csv")
    if r["mapping_status"] == "UNMATCHED"
}

direct = {
    key(r): r
    for r in read_csv(PROC / "ppiref_sequence_recovery.csv")
    if r["recovery_status"] == "SEQUENCE_VERIFIED"
}

offset = {
    key(r): r
    for r in read_csv(
        PROC / "ppiref_offset_recovery_proposals.csv"
    )
}

assert len(original) == 1250, "Unexpected original count"
assert len(direct) == 506, "Unexpected direct count"
assert len(offset) == 579, "Unexpected offset count"
assert set(direct) <= set(original)
assert set(offset) <= set(original)

# Chain-level evidence for coherent offset hypotheses.
chain_evidence = {
    (r["ppi_id"], r["chain_id"]): r
    for r in read_csv(
        REPORTS / "ppiref_offset_recovery_chains.csv"
    )
}

output = []
counts = Counter()

for k in sorted(original):
    d = direct.get(k)
    o = offset.get(k)

    di = int(d["full_sequence_index"]) if d else None
    oi = int(o["full_sequence_index"]) if o else None

    if d and o:
        if di == oi and d["amino_acid"] == o["amino_acid"]:
            status = "DIRECT_OFFSET_AGREE"
            preferred = di
        else:
            evidence = chain_evidence.get(k[:2], {})
            coherent = (
                evidence.get("status")
                == "SEQUENCE_INDEX_CONSISTENT"
            )

            if coherent:
                status = "OFFSET_PREFERRED_REVIEW"
            else:
                status = "CONFLICT_REVIEW"

            preferred = oi if coherent else None

    elif d:
        status = "DIRECT_ONLY"
        preferred = di
    elif o:
        status = "OFFSET_ONLY_PROPOSAL"
        preferred = oi
    else:
        status = "UNRESOLVED"
        preferred = None

    counts[status] += 1

    output.append({
        "ppi_id": k[0],
        "interface_chain_id": k[1],
        "interface_residue_number": k[2],
        "insertion_code": k[3],
        "direct_index": "" if di is None else di,
        "offset_index": "" if oi is None else oi,
        "preferred_index": (
            "" if preferred is None else preferred
        ),
        "direct_aa": d["amino_acid"] if d else "",
        "offset_aa": o["amino_acid"] if o else "",
        "candidate_labels": (
            o["candidate_labels"] if o else ""
        ),
        "decision_status": status,
    })

fields = [
    "ppi_id",
    "interface_chain_id",
    "interface_residue_number",
    "insertion_code",
    "direct_index",
    "offset_index",
    "preferred_index",
    "direct_aa",
    "offset_aa",
    "candidate_labels",
    "decision_status",
]

out = PROC / "ppiref_recovery_decision_table.csv"

with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(output)

print("=== RECOVERY DECISION SUMMARY ===")
for status, count in sorted(counts.items()):
    print(f"{status:28s}: {count}")

print("TOTAL:", len(output))
print("Saved:", out)
