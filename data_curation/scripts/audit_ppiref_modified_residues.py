import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

# Candidate positions identified from mmCIF diagnostics.
cases = [
    ("5ojo_A_C", "C", 14, "C", 3, "K", "HLY/SKH"),
    ("6xib_B_I", "I", 2, "C", 0, "C", "YRV"),
    ("6xic_B_I", "I", 2, "C", 0, "C", "Z9J"),
    ("6xid_B_I", "I", 2, "C", 0, "C", "ZLF"),
    ("7xn6_A_B", "A", 207, "A", 206, "R", "A1LTQ"),
]

sequences = {
    (r["pdb_id"].lower(), r["label_chain_id"]):
    r["full_sequence"]
    for r in read_csv(PROC / "ppiref_full_chain_sequences.csv")
}

output = []
counts = Counter()

for ppi, chain, residue, label, index, aa, component in cases:
    pdb = ppi.split("_")[0]
    sequence = sequences.get((pdb, label))

    if sequence is None or not 0 <= index < len(sequence):
        found = ""
        status = "INDEX_OR_SEQUENCE_REVIEW"
    else:
        found = sequence[index]

        if found == aa:
            status = "MODIFIED_RESIDUE_SEQUENCE_PROPOSAL"
        elif found == "X":
            status = "NONCANONICAL_X_REVIEW"
        else:
            status = "AA_MISMATCH_REVIEW"

    counts[status] += 1

    output.append({
        "ppi_id": ppi,
        "interface_chain_id": chain,
        "interface_residue_number": residue,
        "original_label_chain": label,
        "full_sequence_index": index,
        "ppi_aa": aa,
        "full_sequence_aa": found,
        "chemical_component": component,
        "status": status,
    })

    print(
        f"{ppi} {chain}:{residue} "
        f"component={component} "
        f"PPI={aa} Full={found} "
        f"index={index} status={status}"
    )

path = PROC / "ppiref_modified_residue_proposals.csv"

with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(output[0]))
    writer.writeheader()
    writer.writerows(output)

print("\n=== MODIFIED RESIDUE AUDIT ===")
print("Targets:", len(output))
print("Status:", dict(counts))
print("Saved:", path)
