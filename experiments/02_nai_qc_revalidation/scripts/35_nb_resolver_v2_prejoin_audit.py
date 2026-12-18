#!/usr/bin/env python3
"""QC-R3M-21B: NB exception audit and resolver-v2 discovery.

No source mapping modifications or approval decisions.
"""

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
BASE = QC / "outputs/mapping_qc"

INPUT = BASE / "34_nb_antigen_joint_audit.csv"
OUT = BASE / "35_nb_mapping_exception_inventory.csv"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


rows = read(INPUT)
assert len(rows) == 3391
assert len({r["instance"] for r in rows}) == 3391

print("===== QC-R3M-21B NB EXCEPTION AUDIT =====")

print("\nNB STATUS x HCHAIN/AUTH STRING EQUALITY:")
cross = Counter(
    (
        r["original_nb_mapping_status"],
        r["nb_hchain_auth_string_equal"],
    )
    for r in rows
)

for (status, equal), count in sorted(cross.items()):
    print(status, equal, count)

review = [
    r for r in rows
    if r["original_nb_mapping_status"]
    == "NO_AUTH_MATCH_REVIEW"
]

non9dc3 = [
    r for r in review
    if r["pdb_id"] != "9dc3"
]

mapped_mismatch = [
    r for r in rows
    if r["original_nb_mapping_status"] == "MAPPED"
    and r["nb_hchain_auth_string_equal"] != "TRUE"
]

print("\n===== NB REVIEW OUTSIDE 9DC3 =====")
print("Records:", len(non9dc3))

for r in non9dc3:
    print(
        r["instance"],
        "PDB:", r["pdb_id"],
        "Hchain:", repr(r["sabdab2_hchain"]),
        "NB label:", repr(r["nanobody_label_chain"]),
        "NB auth:", repr(r["nanobody_auth_chain"]),
        "AG priority:", r["antigen_qc_priority"],
    )

print("\n===== MAPPED BUT HCHAIN != AUTH =====")
print("Records:", len(mapped_mismatch))

for r in mapped_mismatch:
    print(
        r["instance"],
        "PDB:", r["pdb_id"],
        "Hchain:", repr(r["sabdab2_hchain"]),
        "NB label:", repr(r["nanobody_label_chain"]),
        "NB auth:", repr(r["nanobody_auth_chain"]),
        "AG priority:", r["antigen_qc_priority"],
    )

exceptions = {
    r["instance"]: r
    for r in non9dc3 + mapped_mismatch
}

if exceptions:
    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(
            exceptions[k] for k in sorted(exceptions)
        )

print("\n===== RESOLVER V2 CSV DISCOVERY =====")

# Search only the existing QC workspace.
# Inspect filenames and CSV headers, not full large files.
candidates = []

for path in QC.rglob("*.csv"):
    if path.resolve() in (INPUT.resolve(), OUT.resolve()):
        continue

    name = path.name.lower()
    if not any(
        key in name
        for key in (
            "resolver", "nb_chain",
            "nanobody", "copy_tie", "nb_mapping"
        )
    ):
        continue

    try:
        with path.open(
            encoding="utf-8-sig", newline=""
        ) as f:
            columns = next(csv.reader(f), [])
    except Exception:
        continue

    relevant = [
        c for c in columns
        if any(
            key in c.lower()
            for key in (
                "instance", "status", "decision",
                "label_chain", "auth_chain",
                "selected", "copy"
            )
        )
    ]

    candidates.append((str(path), relevant))

print("Candidate files:", len(candidates))

for path, columns in sorted(candidates)[:40]:
    print("\nFILE:", path)
    print("COLUMNS:", columns)

print("\nSAVED:", OUT if exceptions else "No exceptions")
print("TRAINING APPROVAL CHANGES: NONE")
