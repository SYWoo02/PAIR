#!/usr/bin/env python3
"""QC-R3M-22B: NB/AG residue mapping integrity audit.

Read-only source mapping.
Does not approve chains, residues, contacts or training data.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
BASE = QC / "outputs/mapping_qc"
SRC = ROOT / "data_curation/processed/sabdab2"

NB_FILE = SRC / "sabdab2_full_nanobody_residue_mapping.csv"
AG_FILE = SRC / "sabdab2_full_antigen_residue_mapping.csv"
V2_FILE = BASE / "09_chain_resolver_v2_adjudication.csv"
MANIFEST = BASE / "32_sabdab2_eligibility_manifest.csv"

OUT = BASE / "38_residue_mapping_integrity.csv"
SUMMARY = BASE / "38_residue_mapping_integrity_summary.json"


def stream_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def clean(value):
    return str(value or "").strip()


def mapped(status):
    return clean(status).upper() == "MAPPED"


def mapped_target(r):
    return (
        clean(r["original_label_chain"]),
        clean(r["original_label_seq_id"]),
    )


manifest = {
    r["instance"]: r
    for r in stream_csv(MANIFEST)
}
resolver = {
    r["instance"]: r
    for r in stream_csv(V2_FILE)
}

assert len(manifest) == 3391
assert len(resolver) == 3391
assert set(manifest) == set(resolver)

stats = defaultdict(lambda: {
    "nb_rows": 0,
    "ag_rows": 0,
    "nb_mapped": 0,
    "ag_mapped": 0,
    "nb_unobserved": 0,
    "ag_unobserved": 0,
    "nb_chain_mismatch": 0,
    "nb_missing_target": 0,
    "ag_missing_target": 0,
    "nb_index_conflict": 0,
    "ag_token_multichain": 0,
})

global_status = {
    "NB": Counter(),
    "AG": Counter(),
}

unknown_instances = Counter()
nb_index_targets = {}
ag_token_chains = defaultdict(set)
examples = []
MAX_EXAMPLES = 100


def record_example(kind, instance, detail):
    if len(examples) < MAX_EXAMPLES:
        examples.append({
            "kind": kind,
            "instance": instance,
            "detail": detail,
        })


print("===== QC-R3M-22B RESIDUE INTEGRITY =====",
      flush=True)

print("\nREADING NB RESIDUES...", flush=True)

for i, r in enumerate(stream_csv(NB_FILE), 1):
    inst = clean(r["instance"])

    if inst not in manifest:
        unknown_instances["NB"] += 1
        continue

    s = stats[inst]
    status = clean(r["mapping_status"]).upper()

    s["nb_rows"] += 1
    global_status["NB"][status] += 1

    if status == "UNOBSERVED":
        s["nb_unobserved"] += 1

    if not mapped(status):
        continue

    s["nb_mapped"] += 1

    label, seq_id = mapped_target(r)

    if not label or not seq_id:
        s["nb_missing_target"] += 1
        record_example(
            "NB_MISSING_TARGET", inst, mapped_target(r)
        )

    v2 = resolver[inst]
    selected = clean(v2["resolver_v2_chain"])

    # Only evaluate approved-for-comparison mapped candidates.
    # This is NOT a final copy-identity approval.
    if (
        v2["resolver_v2_status"] == "MAPPED_CANDIDATE"
        and selected
        and label != selected
    ):
        s["nb_chain_mismatch"] += 1
        record_example(
            "NB_CHAIN_MISMATCH",
            inst,
            f"resolver={selected} residue={label}"
        )

    vh_idx = clean(r["vh_sequence_index"])

    if vh_idx:
        key = (inst, vh_idx)
        target = (label, seq_id)

        previous = nb_index_targets.get(key)

        if previous is None:
            nb_index_targets[key] = target
        elif previous != target:
            s["nb_index_conflict"] += 1
            record_example(
                "NB_INDEX_CONFLICT",
                inst,
                f"vh={vh_idx}: {previous} vs {target}"
            )

    if i % 100000 == 0:
        print("NB rows:", i, flush=True)

print("\nREADING AG RESIDUES...", flush=True)

for i, r in enumerate(stream_csv(AG_FILE), 1):
    inst = clean(r["instance"])

    if inst not in manifest:
        unknown_instances["AG"] += 1
        continue

    s = stats[inst]
    status = clean(r["mapping_status"]).upper()

    s["ag_rows"] += 1
    global_status["AG"][status] += 1

    if status == "UNOBSERVED":
        s["ag_unobserved"] += 1

    if not mapped(status):
        continue

    s["ag_mapped"] += 1

    label, seq_id = mapped_target(r)

    if not label or not seq_id:
        s["ag_missing_target"] += 1
        record_example(
            "AG_MISSING_TARGET",
            inst,
            f"label={label} seq={seq_id}"
        )

    token = clean(r["antigen_token"])

    if token and label:
        ag_token_chains[(inst, token)].add(label)

    if i % 250000 == 0:
        print("AG rows:", i, flush=True)

# A token mapping to multiple observed protein chains
# is a review signal, not automatically an error.
for (inst, token), chains in ag_token_chains.items():
    if len(chains) > 1:
        stats[inst]["ag_token_multichain"] += 1
        record_example(
            "AG_TOKEN_MULTICHAIN",
            inst,
            f"{token}: {sorted(chains)}"
        )

rows = []

for inst in sorted(manifest):
    s = stats[inst]
    v2 = resolver[inst]
    m = manifest[inst]

    if s["nb_rows"] == 0 or s["ag_rows"] == 0:
        readiness = "MISSING_RESIDUE_RECORDS"
    elif (
        s["nb_chain_mismatch"]
        or s["nb_missing_target"]
        or s["ag_missing_target"]
        or s["nb_index_conflict"]
        or s["ag_token_multichain"]
    ):
        readiness = "RESIDUE_INTEGRITY_REVIEW"
    elif v2["resolver_v2_status"] != "MAPPED_CANDIDATE":
        readiness = "NB_IDENTITY_HOLD"
    elif not s["nb_mapped"] or not s["ag_mapped"]:
        readiness = "NO_MAPPED_RESIDUES"
    else:
        readiness = "RESIDUE_QC_CANDIDATE"

    rows.append({
        "instance": inst,
        "pdb_id": m["pdb_id"],
        "antigen_qc_priority": m["qc_priority"],
        "resolver_v2_status": v2["resolver_v2_status"],
        **s,
        "residue_qc_readiness": readiness,
        "partner_identity_verified": "FALSE",
        "observed_mask_verified": "FALSE",
        "contact_verified": "FALSE",
        "training_approved": "FALSE",
    })

with OUT.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

readiness_counts = Counter(
    r["residue_qc_readiness"] for r in rows
)

summary = {
    "instances": len(rows),
    "nb_mapping_statuses": dict(global_status["NB"]),
    "ag_mapping_statuses": dict(global_status["AG"]),
    "unknown_instances": dict(unknown_instances),
    "readiness_counts": dict(readiness_counts),
    "integrity_totals": {
        field: sum(r[field] for r in rows)
        for field in (
            "nb_chain_mismatch",
            "nb_missing_target",
            "ag_missing_target",
            "nb_index_conflict",
            "ag_token_multichain",
        )
    },
    "examples": examples,
    "training_approval_changed": False,
}

SUMMARY.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n===== NB MAPPING STATUS =====")
for status, count in global_status["NB"].most_common():
    print(status or "<EMPTY>", count)

print("\n===== AG MAPPING STATUS =====")
for status, count in global_status["AG"].most_common():
    print(status or "<EMPTY>", count)

print("\n===== INTEGRITY TOTALS =====")
for name, value in summary["integrity_totals"].items():
    print(name, value)

print("\n===== INSTANCE READINESS =====")
for name, count in readiness_counts.most_common():
    print(name, count)

print("\nUNKNOWN INSTANCES:", dict(unknown_instances))

print("\nFIRST 20 EXAMPLES:")
for e in examples[:20]:
    print(e)

print("\nSAVED:", OUT)
print("SAVED:", SUMMARY)
print("TRAINING APPROVAL CHANGES: NONE")
