import csv
import json
import math
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"
REPORT = ROOT / "reports"
REPORT.mkdir(parents=True, exist_ok=True)

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
MAPPED = {"MAPPED", "MAPPED_DUPLICATE_ATOM"}

def read_csv(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)

manifest = {
    r["ppi_id"]: r
    for r in read_csv(
        PROC / "ppiref50k_curation_manifest.csv"
    )
}
assert len(manifest) == 51755

# Full-chain sequences indexed by PDB and label chain.
sequences = {}
sequence_metadata = {}
duplicate_sequence_keys = set()

for r in read_csv(
    PROC / "ppiref_full_chain_sequences_rebuilt_test.csv"
):
    key = (
        r["pdb_id"].lower(),
        r["label_chain_id"]
    )
    seq = r["full_sequence"].upper()

    if key in sequences:
        duplicate_sequence_keys.add(key)
    else:
        sequences[key] = seq
        sequence_metadata[key] = r

# Aggregate QC without holding every residue row.
qc = defaultdict(Counter)
used_chains = defaultdict(lambda: defaultdict(set))
bad_examples = defaultdict(list)

def flag(ppi, reason, detail):
    qc[ppi][reason] += 1
    if len(bad_examples[ppi]) < 5:
        bad_examples[ppi].append(
            f"{reason}:{detail}"
        )

for r in read_csv(
    PROC / "ppiref_residue_mapping.csv"
):
    ppi = r["ppi_id"]
    if ppi not in manifest:
        raise ValueError(f"Unknown PPI: {ppi}")

    q = qc[ppi]
    q["total"] += 1

    if r["mapping_status"] not in MAPPED:
        q["unmatched"] += 1
        continue

    q["mapped"] += 1

    pdb = r["pdb_id"].lower()
    label = r["original_label_chain_id"]
    chain = r["interface_chain_id"]
    aa = r["amino_acid"].upper()

    skey = (pdb, label)
    used_chains[ppi][chain].add(label)

    if skey in duplicate_sequence_keys:
        flag(ppi, "DUPLICATE_SEQUENCE_KEY", skey)
        continue

    sequence = sequences.get(skey)

    if sequence is None:
        flag(ppi, "SEQUENCE_NOT_FOUND", skey)
        continue

    meta = sequence_metadata[skey]

    if pdb != manifest[ppi]["original_pdb_id"].lower():
        flag(ppi, "PDB_ID_MISMATCH", chain)
        continue

    if meta["chain_mapping_status"] != "MAPPED":
        flag(ppi, "CHAIN_METADATA_REVIEW", chain)

    try:
        idx = int(r["full_sequence_index"])
    except (ValueError, TypeError):
        flag(ppi, "INVALID_INDEX", chain)
        continue

    if not (0 <= idx < len(sequence)):
        flag(ppi, "INDEX_OUT_OF_RANGE", f"{chain}:{idx}")
        continue

    if sequence[idx] != aa:
        flag(
            ppi,
            "AA_MISMATCH",
            f"{chain}:{idx}:{aa}!={sequence[idx]}"
        )
        continue

    q["aa_verified"] += 1

    if aa not in STANDARD_AA:
        flag(
            ppi,
            "NONSTANDARD_INTERFACE_AA",
            f"{chain}:{idx}:{aa}"
        )

    if any(x not in STANDARD_AA for x in sequence):
        q["noncanonical_sequence_rows"] += 1

    try:
        distance = float(r["ca_distance"])
        if not math.isfinite(distance) or distance >= 0.2:
            flag(
                ppi,
                "CA_DISTANCE_REVIEW",
                f"{chain}:{distance}"
            )
    except (ValueError, TypeError):
        flag(ppi, "INVALID_CA_DISTANCE", chain)

# Build interface-level results.
output = []
status_counts = Counter()
reason_counts = Counter()

for ppi in sorted(manifest):
    m = manifest[ppi]
    q = qc[ppi]

    # Distinct label chains for a single interface chain.
    chain_conflict = any(
        len(labels) > 1
        for labels in used_chains[ppi].values()
    )

    if chain_conflict:
        q["CHAIN_LABEL_INCONSISTENCY"] += 1

    expected_total = int(m["interface_residues"])

    if q["total"] != expected_total:
        q["ROW_COUNT_MISMATCH"] += 1

    if m["mapping_status"] != "DIRECT_MAPPING_COMPLETE":
        status = "RECOVERY_OR_MAPPING_REVIEW"

    elif (
        q["mapped"] != q["total"]
        or q["aa_verified"] != q["total"]
        or chain_conflict
        or any(
            q[reason] > 0
            for reason in (
                "DUPLICATE_SEQUENCE_KEY",
                "SEQUENCE_NOT_FOUND",
                "PDB_ID_MISMATCH",
                "CHAIN_METADATA_REVIEW",
                "INVALID_INDEX",
                "INDEX_OUT_OF_RANGE",
                "AA_MISMATCH",
                "NONSTANDARD_INTERFACE_AA",
                "CA_DISTANCE_REVIEW",
                "INVALID_CA_DISTANCE",
                "ROW_COUNT_MISMATCH",
            )
        )
    ):
        status = "SEQUENCE_QC_REVIEW"

    elif q["noncanonical_sequence_rows"] > 0:
        status = "SEQUENCE_QC_PASS_NONCANONICAL"

    else:
        status = "SEQUENCE_QC_PASS"

    status_counts[status] += 1

    for reason, count in q.items():
        if reason not in (
            "total",
            "mapped",
            "unmatched",
            "aa_verified",
            "noncanonical_sequence_rows",
        ):
            reason_counts[reason] += count

    output.append({
        "ppi_id": ppi,
        "mapping_status": m["mapping_status"],
        "total_residues": q["total"],
        "direct_mapped": q["mapped"],
        "aa_verified": q["aa_verified"],
        "aa_mismatch": q["AA_MISMATCH"],
        "index_out_of_range": q["INDEX_OUT_OF_RANGE"],
        "missing_sequence": q["SEQUENCE_NOT_FOUND"],
        "noncanonical_sequence_rows":
            q["noncanonical_sequence_rows"],
        "chain_label_inconsistency": int(chain_conflict),
        "final_sequence_qc": status,
        "qc_examples": ";".join(bad_examples[ppi]),
    })

out = PROC / "ppiref50k_rebuilt_test_sequence_qc.csv"

with out.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(output[0])
    )
    writer.writeheader()
    writer.writerows(output)

summary = {
    "total_interfaces": len(output),
    "total_residues": sum(
        q["total"] for q in qc.values()
    ),
    "direct_mapped_residues": sum(
        q["mapped"] for q in qc.values()
    ),
    "aa_verified_residues": sum(
        q["aa_verified"] for q in qc.values()
    ),
    "duplicate_sequence_keys": len(
        duplicate_sequence_keys
    ),
    "status_counts": dict(status_counts),
    "reason_counts": dict(reason_counts),
    "sequence_qc_completed": True,
    "structure_qc_completed": False,
}

summary_path = (
    REPORT / "ppiref50k_rebuilt_test_sequence_qc_summary.json"
)
summary_path.write_text(
    json.dumps(summary, indent=2)
)

print("=== PPIREF50K FINAL SEQUENCE QC ===")
print(json.dumps(summary, indent=2))
print("Saved:", out)
print("Saved:", summary_path)
