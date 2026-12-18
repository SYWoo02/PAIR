import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"

def rows(filename):
    with (PROC / filename).open(newline="") as f:
        yield from csv.DictReader(f)

def key(r):
    return (
        r["ppi_id"],
        r["interface_chain_id"],
        int(r["interface_residue_number"]),
        r["insertion_code"].strip(),
    )

# Original unmatched residue inventory.
unmatched = {}
for r in rows("ppiref_residue_mapping.csv"):
    if r["mapping_status"] != "UNMATCHED":
        continue
    k = key(r)
    assert k not in unmatched, ("DUPLICATE_ORIGINAL", k)
    unmatched[k] = r

# Direct sequence recovery.
direct = {}
for r in rows("ppiref_sequence_recovery.csv"):
    if r["recovery_status"] != "SEQUENCE_VERIFIED":
        continue
    k = key(r)
    assert k not in direct, ("DUPLICATE_DIRECT", k)
    direct[k] = r

# Offset recovery proposals.
offset = {}
for r in rows("ppiref_offset_recovery_proposals.csv"):
    k = key(r)
    assert k not in offset, ("DUPLICATE_OFFSET", k)

    idx = int(r["full_sequence_index"])
    seq = r["full_sequence"]

    assert 0 <= idx < len(seq), ("INDEX_OUT_OF_RANGE", k)
    assert seq[idx] == r["amino_acid"], ("AA_MISMATCH", k)

    offset[k] = r

assert set(direct) <= set(unmatched), "DIRECT_NOT_IN_ORIGINAL"
assert set(offset) <= set(unmatched), "OFFSET_NOT_IN_ORIGINAL"

# Check overlapping recovery proposals.
overlap = set(direct) & set(offset)
consistent = []
conflicts = []

for k in sorted(overlap):
    d = direct[k]
    o = offset[k]

    same_index = (
        int(d["full_sequence_index"])
        == int(o["full_sequence_index"])
    )

    same_aa = d["amino_acid"] == o["amino_acid"]

    if same_index and same_aa:
        consistent.append(k)
    else:
        conflicts.append({
            "key": k,
            "direct_index": d["full_sequence_index"],
            "offset_index": o["full_sequence_index"],
            "direct_aa": d["amino_acid"],
            "offset_aa": o["amino_acid"],
        })

# Only conflict-free proposals should count as recovered.
conflict_keys = {c["key"] for c in conflicts}
recovered = (set(direct) | set(offset)) - conflict_keys
remaining = set(unmatched) - recovered

by_interface = Counter(k[0] for k in remaining)

print("=== RECOVERY AUDIT ===")
print("Original unmatched:", len(unmatched))
print("Direct sequence recovery:", len(direct))
print("Offset recovery proposals:", len(offset))
print("Overlap:", len(overlap))
print("Consistent overlaps:", len(consistent))
print("Conflicting overlaps:", len(conflicts))
print("Unique recovered/proposed:", len(recovered))
print("Remaining residues:", len(remaining))
print("Remaining interfaces:", len(by_interface))

print("\n=== OVERLAP CONFLICT EXAMPLES ===")
for item in conflicts[:20]:
    print(item)

print("\n=== TOP REMAINING INTERFACES ===")
for ppi, n in by_interface.most_common(25):
    print(ppi, n)

if conflicts:
    print("\nAUDIT: REVIEW_REQUIRED")
else:
    print("\nAUDIT: PASS")
