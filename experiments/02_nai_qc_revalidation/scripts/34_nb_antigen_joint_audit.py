#!/usr/bin/env python3
"""QC-R3M-21A: NB x antigen QC cross-tabulation.

Uses existing original mapping and QC manifest.
This script is read-only for data_curation.
No training approvals are issued.
"""

import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "data_curation/processed/sabdab2"
BASE = (
    ROOT / "experiments/02_nai_qc_revalidation/"
    "outputs/mapping_qc"
)

INPUT_MAPPING = SRC / "sabdab2_full_instance_mapping.csv"
INPUT_MANIFEST = BASE / "32_sabdab2_eligibility_manifest.csv"
INPUT_FLAGS = BASE / "33_sabdab2_qc_overlap_flags.csv"

OUT = BASE / "34_nb_antigen_joint_audit.csv"
SUMMARY = BASE / "34_nb_antigen_joint_summary.json"


def read(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def index_unique(rows):
    out = {}
    for r in rows:
        key = r["instance"]
        if key in out:
            raise ValueError("Duplicate instance: " + key)
        out[key] = r
    return out


mapping = read(INPUT_MAPPING)
manifest = read(INPUT_MANIFEST)
flags = read(INPUT_FLAGS)

assert len(mapping) == 3391
assert len(manifest) == 3391
assert len(flags) == 3391

m_by_id = index_unique(mapping)
p_by_id = index_unique(manifest)
f_by_id = index_unique(flags)

assert set(m_by_id) == set(p_by_id) == set(f_by_id)

nb_fields = [
    "sabdab2_hchain",
    "nanobody_label_chain",
    "nanobody_auth_chain",
    "nanobody_mapping_status",
]

for field in nb_fields:
    if field not in mapping[0]:
        raise KeyError("Missing required field: " + field)

status_counts = Counter()
joint_counts = Counter()
nb_by_priority = defaultdict(Counter)

output = []

for inst in sorted(m_by_id):
    m = m_by_id[inst]
    p = p_by_id[inst]
    f = f_by_id[inst]

    nb_status = (
        m["nanobody_mapping_status"].strip()
        or "<EMPTY>"
    )

    priority = p["qc_priority"]

    status_counts[nb_status] += 1
    joint_counts[(priority, nb_status)] += 1
    nb_by_priority[priority][nb_status] += 1

    hchain = m["sabdab2_hchain"].strip()
    nb_label = m["nanobody_label_chain"].strip()
    nb_auth = m["nanobody_auth_chain"].strip()

    output.append({
        "instance": inst,
        "pdb_id": p["pdb_id"],
        "sabdab2_hchain": hchain,
        "nanobody_label_chain": nb_label,
        "nanobody_auth_chain": nb_auth,
        "original_nb_mapping_status": nb_status,
        "antigen_qc_priority": priority,
        "antigen_flags_json": json.dumps({
            k: v for k, v in f.items()
            if k.startswith("has_") or k == "is_9dc3"
        }, sort_keys=True),
        "nb_hchain_auth_string_equal":
            str(bool(hchain) and hchain == nb_auth).upper(),
        "nb_hchain_label_string_equal":
            str(bool(hchain) and hchain == nb_label).upper(),
        "nb_resolver_v2_status": "NOT_JOINED",
        "nb_copy_identity_verified": "FALSE",
        "protein_partner_verified": "FALSE",
        "residue_mapping_verified": "FALSE",
        "contact_labels_verified": "FALSE",
        "training_approved": "FALSE",
    })

with OUT.open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(output[0])
    )
    writer.writeheader()
    writer.writerows(output)

summary = {
    "instances": len(output),
    "unique_pdb": len({
        r["pdb_id"] for r in output
    }),
    "original_nb_status_counts": dict(status_counts),
    "priority_by_nb_status": {
        priority: dict(counts)
        for priority, counts in sorted(
            nb_by_priority.items()
        )
    },
    "training_approved": 0,
}

SUMMARY.write_text(
    json.dumps(
        summary, ensure_ascii=False, indent=2
    ),
    encoding="utf-8"
)

print("===== QC-R3M-21A NB x ANTIGEN AUDIT =====")
print("Instances:", len(output))
print("Unique PDB:", summary["unique_pdb"])

print("\nORIGINAL NB MAPPING STATUS:")
for status, n in status_counts.most_common():
    print(status, n)

print("\nANTIGEN PRIORITY x NB STATUS:")
for (priority, status), n in sorted(
    joint_counts.items()
):
    print(f"{priority:40} {status:32} {n}")

print("\nHCHAIN IDENTIFIER STRING COMPARISON:")
print("Hchain == NB auth:", sum(
    r["nb_hchain_auth_string_equal"] == "TRUE"
    for r in output
))
print("Hchain == NB label:", sum(
    r["nb_hchain_label_string_equal"] == "TRUE"
    for r in output
))

print("\n9DC3 ORIGINAL NB STATUS:")
for status, n in Counter(
    r["original_nb_mapping_status"]
    for r in output
    if r["pdb_id"] == "9dc3"
).most_common():
    print(status, n)

print("\nTRAINING APPROVED: 0")
print("SAVED:", OUT)
print("SAVED:", SUMMARY)
