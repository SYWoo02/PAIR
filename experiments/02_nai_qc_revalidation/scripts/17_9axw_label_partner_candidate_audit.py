#!/usr/bin/env python3
"""QC-R3M-3: 9AXW label-chain antigen candidate validation.

Diagnostic only; no biological partner or epitope approval.
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
MAP = QC / "outputs/mapping_qc"
COORD = QC / "outputs/coordinate_qc"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def integer(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return 0


triage = read(MAP / "10_9axw_antigen_mapping_triage.csv")
namespace = read(MAP / "11_9axw_antigen_namespace_audit.csv")
chain_qc = read(COORD / "03_priority_chain_coordinate_qc.csv")

chain_index = {
    r["label_chain"]: r
    for r in chain_qc
    if r["dataset"] == "SAbDab2"
    and r["pdb_id"].lower() == "9axw"
}

token_index = {}
for r in namespace:
    token_index.setdefault(r["token"], []).append(r)

assert len(triage) == 8, len(triage)

output = []

for item in triage:
    tokens = list(dict.fromkeys(
        t for t in re.split(
            r"[|,;\s]+", item["antigen_tokens"]
        ) if t
    ))

    nb = item["nanobody_label_chain"]
    candidates = []
    details = []

    for token in tokens:
        matches = [
            r for r in token_index.get(token, [])
            if r["label_match"] == "TRUE"
            and r["candidate_label_chain"] == token
        ]

        if len(matches) != 1:
            details.append({
                "token": token,
                "status": "LABEL_NOT_UNIQUE_OR_MISSING",
            })
            continue

        record = matches[0]
        label = record["candidate_label_chain"]
        coordinates = chain_index.get(label)

        protein = (
            record["entity_poly_type"] == "polypeptide(L)"
        )
        finite = (
            coordinates is not None
            and integer(coordinates["finite_xyz_atoms"]) > 0
        )

        role_distinct = label != nb

        if not protein:
            status = "NOT_PROTEIN"
        elif not finite:
            status = "NO_FINITE_COORDINATES"
        elif not role_distinct:
            status = "NB_AG_CHAIN_OVERLAP"
        else:
            status = "STRUCTURAL_CANDIDATE"

        if status == "STRUCTURAL_CANDIDATE":
            candidates.append(label)

        details.append({
            "token": token,
            "label": label,
            "auth_chains": json.loads(
                record["candidate_auth_chains_json"]
            ),
            "entity_id": record["entity_id"],
            "status": status,
        })

    if len(candidates) == len(tokens):
        finding = "ALL_LABEL_CANDIDATES_PRESENT"
    elif candidates:
        finding = "PARTIAL_LABEL_CANDIDATES"
    else:
        finding = "NO_VALID_LABEL_CANDIDATES"

    output.append({
        "instance": item["instance"],
        "pdb_id": "9axw",
        "nb_label_chain": nb,
        "original_antigen_tokens": item["antigen_tokens"],
        "candidate_antigen_chains": "|".join(candidates),
        "token_count": len(tokens),
        "candidate_count": len(candidates),
        "details_json": json.dumps(
            details, ensure_ascii=False
        ),
        "finding": finding,
        "token_namespace_provenance_verified": "FALSE",
        "biological_partner_verified": "FALSE",
        "residue_mapping_verified": "FALSE",
        "epitope_labels_approved": "FALSE",
    })

path = MAP / "12_9axw_label_partner_candidates.csv"

with path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(output[0]))
    writer.writeheader()
    writer.writerows(output)

print("===== QC-R3M-3 SUMMARY =====")
print("Instances:", len(output))

print("FINDINGS:")
for k, v in Counter(
    r["finding"] for r in output
).most_common():
    print(k, v)

print("\nINSTANCE CANDIDATES:")
for r in output:
    print(
        r["instance"],
        "NB:", r["nb_label_chain"],
        "AG:", r["candidate_antigen_chains"] or "-",
        "finding:", r["finding"]
    )

print("\nSAVED:", path)
