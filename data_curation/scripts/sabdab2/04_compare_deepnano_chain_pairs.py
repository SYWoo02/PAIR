import csv
import json
import re
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[2]
SABDAB = ROOT / "processed/sabdab2/sabdab2_nai_overlap_pdb_candidates.csv"
DEEPNANO = ROOT / "processed/deepnano/deepnano_curated_metadata.csv"

OUT = ROOT / "processed/sabdab2/sabdab2_deepnano_chain_pair_audit.csv"
SUMMARY = ROOT / "reports/sabdab2/deepnano_chain_pair_audit_summary.json"

def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def normalize_pdb(value):
    value = str(value).strip().lower()
    if re.fullmatch(r"pdb_0000[a-z0-9]{4}", value):
        return value[-4:]
    if re.fullmatch(r"[a-z0-9]{4}", value):
        return value
    raise ValueError(f"Invalid PDB ID: {value}")

def normalize_seq(value):
    return "".join(str(value or "").upper().split())

def sequence_match(vh, deepnano_seq):
    a, b = normalize_seq(vh), normalize_seq(deepnano_seq)
    if not a or not b:
        return "SEQUENCE_UNAVAILABLE"
    if a == b:
        return "EXACT"
    if a in b:
        return "VH_SUBSEQUENCE"
    if b in a:
        return "DEEPNANO_SUBSEQUENCE"
    return "NOT_EXACT_OR_SUBSEQUENCE"

deepnano = read_csv(DEEPNANO)
sabdab = read_csv(SABDAB)

deep_by_pdb = defaultdict(list)

for row in deepnano:
    pdb = normalize_pdb(row["pdb_id"])
    deep_by_pdb[pdb].append(row)

results = []
counts = Counter()

for row in sabdab:
    pdb = normalize_pdb(row["PDB"])
    hchain = row["Hchain"].strip()
    antigen_chains = [
        x.strip()
        for x in row["antigen_chain"].split("|")
        if x.strip()
    ]

    antigen_types = {
        x.strip().upper()
        for x in row["antigen_type"].split("|")
        if x.strip()
    }

    # Protein-only assignment is interpretable at
    # metadata level. Mixed types require structure review.
    protein_only = antigen_types == {"PROTEIN"}

    same_pdb_deep = deep_by_pdb[pdb]

    matching_hchain = [
        d for d in same_pdb_deep
        if d["nanobody_chain_auth"].strip() == hchain
    ]

    matching_pairs = [
        d for d in matching_hchain
        if d["antigen_chain_auth"].strip() in antigen_chains
    ]

    if not protein_only:
        status = "CHAIN_MAPPING_REVIEW"
    elif matching_pairs:
        status = "CHAIN_PAIR_MATCH_CANDIDATE"
    else:
        status = "CHAIN_PAIR_NOT_MATCHED"

    if matching_pairs:
        seq_checks = [
            sequence_match(row.get("VH"), d.get("seq_nanobody"))
            for d in matching_pairs
        ]
        matched_samples = sorted({
            d["sample_id"] for d in matching_pairs
        })
    else:
        seq_checks = [
            sequence_match(row.get("VH"), d.get("seq_nanobody"))
            for d in matching_hchain
        ]
        matched_samples = []

    record = dict(row)
    record.update({
        "chain_pair_audit_status": status,
        "protein_only_metadata": protein_only,
        "same_pdb_deepnano_pairs": len(same_pdb_deep),
        "same_hchain_deepnano_pairs": len(matching_hchain),
        "matching_chain_pair_count": len(matching_pairs),
        "matching_deepnano_sample_ids": "|".join(matched_samples),
        "nanobody_sequence_checks": "|".join(sorted(set(seq_checks))),
        "structure_verified": False,
    })

    results.append(record)
    counts[status] += 1

assert len(results) == len(sabdab)

fields = list(results[0].keys())

OUT.parent.mkdir(parents=True, exist_ok=True)

with OUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

summary = {
    "overlap_instances": len(sabdab),
    "status_counts": dict(counts),
    "unique_pdb": len({normalize_pdb(r["PDB"]) for r in results}),
    "confirmed_duplicate_pairs": 0,
    "structure_verification_completed": False,
    "notes": [
        "Chain IDs have not been mapped across original and processed structures.",
        "Mixed antigen types require molecular-type verification.",
        "No candidate was removed.",
    ],
}

SUMMARY.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("=== SABDAB2 vs DEEPNANO CHAIN PAIR AUDIT ===")
print("Overlap instances:", len(results))

for status, count in sorted(counts.items()):
    print(f"{status}: {count}")

print("\n=== MATCH CANDIDATE EXAMPLES ===")
matches = [
    r for r in results
    if r["chain_pair_audit_status"] == "CHAIN_PAIR_MATCH_CANDIDATE"
]

for r in matches[:10]:
    print(
        r["PDB"],
        r["INSTANCE"],
        "Hchain=", r["Hchain"],
        "Antigen=", r["antigen_chain"],
        "DeepNano=", r["matching_deepnano_sample_ids"],
        "Sequence=", r["nanobody_sequence_checks"],
    )

print("\nSaved:", OUT)
print("Saved:", SUMMARY)
