#!/usr/bin/env python3
"""QC-R3M-24B-3B-2: Original AG token vs mmCIF auth/label.

Read-only. No partner or training approvals.
Python 3.8 compatible.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"
SRC = ROOT / "data_curation/processed/sabdab2"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def clean(value):
    x = str(value or "").strip()
    return "" if x in ("", ".", "?") else x


def split_pipe(value):
    return [clean(x) for x in str(value or "").split("|")
            if clean(x)]


inventory_rows = read(
    BASE / "59_namespace_instance_inventory.csv"
)
chain_rows = read(
    BASE / "59_namespace_mapped_chain_inventory.csv"
)
source_rows = read(
    SRC / "sabdab2_full_instance_mapping.csv"
)

inventory = {}
for r in inventory_rows:
    inst = r["instance"]
    if inst in inventory:
        raise RuntimeError("Duplicate inventory: " + inst)
    inventory[inst] = r

source = {}
for r in source_rows:
    inst = r["instance"]
    if inst in source:
        raise RuntimeError("Duplicate source: " + inst)
    source[inst] = r

assert len(inventory) == 683
assert len(source) == 3391

chains = defaultdict(list)
for r in chain_rows:
    if r["instance"] in inventory:
        chains[r["instance"]].append(r)

results = []
details = []

for inst in sorted(inventory):
    inv = inventory[inst]
    original = source[inst]

    if inv["pdb_id"] != original["pdb_id"]:
        raise RuntimeError("PDB mismatch: " + inst)

    raw_tokens = clean(original["antigen_tokens"])
    tokens = split_pipe(raw_tokens)

    expected_labels = split_pipe(
        inv["mapped_ag_label_chains"]
    )

    rows = chains.get(inst, [])
    labels = [clean(r["ag_label_chain"]) for r in rows]

    auth_to_labels = defaultdict(set)
    all_auths = []
    incomplete = False

    for r in rows:
        label = clean(r["ag_label_chain"])
        auths = split_pipe(r["ag_auth_chains"])

        if not label or len(auths) != 1:
            incomplete = True

        for auth in auths:
            auth_to_labels[auth].add(label)
            all_auths.append(auth)

        details.append({
            "instance": inst,
            "pdb_id": inv["pdb_id"],
            "label_chain": label,
            "auth_chains": "|".join(auths),
            "entity_id": r["cif_entity_id"],
            "token_matches_auth":
                str(any(a in tokens for a in auths)).upper(),
            "original_antigen_tokens": raw_tokens,
            "training_eligible": "FALSE",
        })

    # Reject missing, duplicate, or unsupported token syntax.
    token_issue = (
        not tokens
        or len(tokens) != len(set(tokens))
        or len(tokens) != len(raw_tokens.split("|"))
        or any(not t.isalnum() for t in tokens)
    )

    ambiguous_auth = any(
        len(v) > 1 for v in auth_to_labels.values()
    )

    structural_issue = (
        incomplete
        or len(labels) != len(set(labels))
        or set(labels) != set(expected_labels)
        or len(rows) != len(expected_labels)
    )

    token_set = set(tokens)
    auth_set = set(all_auths)

    if token_issue:
        status = "MISSING_OR_COMPLEX_TOKEN"
    elif structural_issue:
        status = "CHAIN_MAPPING_INCOMPLETE"
    elif ambiguous_auth:
        status = "DUPLICATE_AUTH_AMBIGUITY"
    elif token_set != auth_set:
        status = "AUTH_TOKEN_SET_MISMATCH"
    elif len(tokens) != len(rows):
        status = "CHAIN_MAPPING_INCOMPLETE"
    else:
        status = "EXACT_UNIQUE_AUTH_MATCH"

    entities = set(split_pipe(inv["cif_ag_entity_ids"]))

    results.append({
        "instance": inst,
        "pdb_id": inv["pdb_id"],
        "inventory_status": inv["namespace_inventory_status"],
        "original_antigen_tokens": raw_tokens,
        "mapped_label_chains": "|".join(expected_labels),
        "mapped_auth_chains": "|".join(sorted(auth_set)),
        "mapped_entity_ids": "|".join(sorted(entities)),
        "original_token_count": len(tokens),
        "mapped_chain_count": len(rows),
        "unmatched_original_tokens":
            "|".join(sorted(token_set - auth_set)),
        "unexpected_mapped_auths":
            "|".join(sorted(auth_set - token_set)),
        "same_entity_alternatives":
            inv["same_entity_other_label_chains"],
        "multiple_ag_entities": str(
            len(entities) > 1
        ).upper(),
        "token_reconciliation_status": status,
        "auth_label_relation_verified": str(
            status == "EXACT_UNIQUE_AUTH_MATCH"
        ).upper(),
        "biological_partner_approved": "FALSE",
        "training_eligible": "FALSE",
    })

assert len(results) == 683

status_counts = Counter(
    r["token_reconciliation_status"] for r in results
)

out = BASE / "60_namespace_token_reconciliation.csv"
detail_out = BASE / "60_namespace_token_chain_details.csv"
summary_out = BASE / "60_namespace_token_summary.json"

write(out, results, list(results[0].keys()))
write(detail_out, details, list(details[0].keys()))

summary = {
    "audit": "QC-R3M-24B-3B-2",
    "instances": len(results),
    "unique_pdb": len({r["pdb_id"] for r in results}),
    "status_counts": dict(status_counts),
    "multiple_ag_entities": sum(
        r["multiple_ag_entities"] == "TRUE" for r in results
    ),
    "same_entity_alternative_instances": sum(
        bool(r["same_entity_alternatives"]) for r in results
    ),
    "auth_label_relation_verified": status_counts[
        "EXACT_UNIQUE_AUTH_MATCH"
    ],
    "biological_partner_approved": 0,
    "training_eligible": 0,
}

summary_out.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("===== QC-R3M-24B-3B-2 TOKEN RECONCILIATION =====")
print("Instances:", len(results))
print("Unique PDB:", summary["unique_pdb"])

print("\nRECONCILIATION STATUS:")
for key, count in status_counts.most_common():
    print(key, count)

print("\nMULTICHAIN / COPY CONTEXT:")
print(
    "Multiple AG entities:",
    summary["multiple_ag_entities"]
)
print(
    "Same-entity alternative:",
    summary["same_entity_alternative_instances"]
)

print("\nNON-EXACT INSTANCES (FIRST 30):")
exceptions = [
    r for r in results
    if r["token_reconciliation_status"]
    != "EXACT_UNIQUE_AUTH_MATCH"
]

for r in exceptions[:30]:
    print(
        r["instance"],
        r["token_reconciliation_status"],
        "token:", r["original_antigen_tokens"],
        "auth:", r["mapped_auth_chains"],
        "missing:", r["unmatched_original_tokens"],
        "unexpected:", r["unexpected_mapped_auths"]
    )

print("\nNon-exact instances:", len(exceptions))
print("SAVED:", out)
print("SAVED:", detail_out)
print("SAVED:", summary_out)
print("TRAINING APPROVAL CHANGES: NONE")
