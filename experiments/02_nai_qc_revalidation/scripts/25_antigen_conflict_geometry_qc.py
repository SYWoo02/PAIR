#!/usr/bin/env python3
"""QC-R3M-10C: Geometry classification and missing CIF path audit."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
BASE = QC / "outputs/mapping_qc"
RAW = ROOT / "data_curation/raw/sabdab2"

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

rows = read(BASE / "23_antigen_conflict_geometry_comparison.csv")
targets = read(BASE / "22_antigen_conflict_provenance_targets.csv")

grouped = defaultdict(dict)

for r in rows:
    key = (r["instance"], r["antigen_token"])
    grouped[key][r["candidate_namespace"]] = r

output = []
counts = Counter()

for key, pair in sorted(grouped.items()):
    label = pair.get("LABEL")
    auth = pair.get("AUTH")

    if label is None or auth is None:
        finding = "INCOMPLETE_COMPARISON"
    elif label["nb_label_chain"] == label["ag_label_chain"]:
        finding = "LABEL_SELF_CHAIN_ARTIFACT"
    elif auth["nb_label_chain"] == auth["ag_label_chain"]:
        finding = "AUTH_SELF_CHAIN_ARTIFACT"
    elif (
        auth["status"] == "CONTACT_5A"
        and label["status"] == "NO_CONTACT_5A"
    ):
        finding = "AUTH_ONLY_CONTACT"
    elif (
        auth["status"] == "NO_CONTACT_5A"
        and label["status"] == "CONTACT_5A"
    ):
        finding = "LABEL_ONLY_CONTACT"
    elif (
        auth["status"] == "CONTACT_5A"
        and label["status"] == "CONTACT_5A"
    ):
        finding = "BOTH_CONTACT"
    else:
        finding = "NEITHER_CONTACT"

    counts[finding] += 1

    output.append({
        "instance": key[0],
        "token": key[1],
        "pdb_id": (auth or label)["pdb_id"],
        "nb_label_chain": (auth or label)["nb_label_chain"],
        "label_candidate": label["ag_label_chain"] if label else "",
        "auth_candidate": auth["ag_label_chain"] if auth else "",
        "label_min_A": label["min_distance_A"] if label else "",
        "auth_min_A": auth["min_distance_A"] if auth else "",
        "finding": finding,
        "namespace_provenance_verified": "FALSE",
        "partner_approved": "FALSE",
    })

write(BASE / "24_antigen_conflict_geometry_adjudication.csv", output)

missing = sorted(
    {r["pdb_id"] for r in targets}
    - {r["pdb_id"] for r in rows}
)

print("===== QC-R3M-10C =====")
print("Evaluated conflict records:", len(output))
print("Classification:", dict(counts))
print("Missing PDB:", len(missing))

print("\nMISSING STRUCTURE PATH DISCOVERY:")

for pdb in missing:
    found = []
    for candidate in (
        RAW / "original_cif" / f"{pdb}.cif.gz",
        RAW / "original_cif" / f"{pdb}.cif",
        RAW / "original_cif" / f"{pdb}.mmcif",
        RAW / "original_cif" / f"{pdb.upper()}.cif.gz",
        RAW / "original_cif" / f"{pdb.upper()}.cif",
    ):
        if candidate.is_file():
            found.append(str(candidate))

    print(pdb, "FOUND:", found if found else "NOT_IN_STANDARD_PATHS")

print("\nSAVED:", BASE / "24_antigen_conflict_geometry_adjudication.csv")
