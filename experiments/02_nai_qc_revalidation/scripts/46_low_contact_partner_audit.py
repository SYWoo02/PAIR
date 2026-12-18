#!/usr/bin/env python3
"""QC-R3M-23C: Low-contact partner composition audit.

Read-only. No reassignment or training approval.
"""

import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"
SRC = ROOT / "data_curation/processed/sabdab2"

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)

low = list(read(BASE / "45_low_contact_review.csv"))
assert len(low) == 7

targets = {r["instance"] for r in low}

mapping = {
    r["instance"]: r
    for r in read(SRC / "sabdab2_full_instance_mapping.csv")
    if r["instance"] in targets
}

namespace = defaultdict(list)
for r in read(BASE / "15_antigen_namespace_all.csv"):
    if r["instance"] in targets:
        namespace[r["instance"]].append(r)

ag_chain_residues = defaultdict(lambda: defaultdict(set))
ag_token_chains = defaultdict(lambda: defaultdict(set))

for r in read(SRC / "sabdab2_full_antigen_residue_mapping.csv"):
    inst = r["instance"]
    if inst not in targets or r["mapping_status"] != "MAPPED":
        continue

    chain = r["original_label_chain"]
    seq = r["original_label_seq_id"]
    token = r["antigen_token"]

    ag_chain_residues[inst][chain].add(seq)
    ag_token_chains[inst][token].add(chain)

out_rows = []

for r in low:
    inst = r["instance"]
    m = mapping[inst]

    chain_counts = {
        chain: len(seqs)
        for chain, seqs in sorted(
            ag_chain_residues[inst].items()
        )
    }

    token_chains = {
        token: sorted(chains)
        for token, chains in sorted(
            ag_token_chains[inst].items()
        )
    }

    findings = Counter(
        x["namespace_finding"]
        for x in namespace[inst]
    )

    row = {
        "instance": inst,
        "pdb_id": r["pdb_id"],
        "nb_hchain": m["sabdab2_hchain"],
        "nb_label_chain": m["nanobody_label_chain"],
        "nb_auth_chain": m["nanobody_auth_chain"],
        "original_antigen_tokens": m["antigen_tokens"],
        "antigen_mapping_status": m["antigen_mapping_status"],
        "ag_mapped_chain_count": len(chain_counts),
        "ag_chain_residue_counts_json": json.dumps(
            chain_counts, ensure_ascii=False
        ),
        "ag_token_to_chain_json": json.dumps(
            token_chains, ensure_ascii=False
        ),
        "namespace_findings_json": json.dumps(
            dict(findings), ensure_ascii=False
        ),
        "contact_pairs_4A": r["contact_pairs_4A"],
        "contact_pairs_5A": r["contact_pairs_5A"],
        "contact_pairs_6A": r["contact_pairs_6A"],
        "review_status": "LOW_CONTACT_PARTNER_REVIEW",
        "partner_approved": "FALSE",
        "training_approved": "FALSE",
    }

    out_rows.append(row)

out = BASE / "46_low_contact_partner_audit.csv"

with out.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
    w.writeheader()
    w.writerows(out_rows)

print("===== QC-R3M-23C LOW CONTACT PARTNER AUDIT =====")
print("Instances:", len(out_rows))

for r in out_rows:
    print("\nINSTANCE:", r["instance"])
    print("PDB:", r["pdb_id"])
    print("NB:", r["nb_label_chain"], r["nb_auth_chain"])
    print("Original AG:", r["original_antigen_tokens"])
    print("AG mapping:", r["antigen_mapping_status"])
    print("Mapped AG chains:", r["ag_chain_residue_counts_json"])
    print("Token -> chain:", r["ag_token_to_chain_json"])
    print("Namespace:", r["namespace_findings_json"])
    print(
        "Contacts 4/5/6A:",
        r["contact_pairs_4A"],
        r["contact_pairs_5A"],
        r["contact_pairs_6A"]
    )

print("\nSAVED:", out)
print("TRAINING APPROVAL CHANGES: NONE")
