#!/usr/bin/env python3
"""QC-R3M-23A: Full contact geometry exception audit."""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"

FULL = BASE / "43_concordant_contact_geometry_full.csv"
CHANGES = BASE / "43_concordant_contact_geometry_full_changed_pairs.json"
OUT = BASE / "44_contact_full_exception_audit.csv"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


rows = read_csv(FULL)
changes = json.loads(CHANGES.read_text(encoding="utf-8"))

assert len(rows) == 1730
assert len({r["instance"] for r in rows}) == 1730

by_id = {r["instance"]: r for r in rows}

for r in rows:
    for side in ("nb", "ag"):
        mapped = int(r[f"{side}_mapped_residues"])
        observed = int(r[f"{side}_observed_residues"])
        if observed > mapped:
            raise ValueError(f"Coverage inconsistency: {r['instance']}")

    p4 = int(r["selected_pairs_4A"])
    p5 = int(r["selected_pairs_5A"])
    p6 = int(r["selected_pairs_6A"])

    if not (p4 <= p5 <= p6):
        raise ValueError(f"Contact cutoff inconsistency: {r['instance']}")

print("===== QC-R3M-23A CONTACT EXCEPTIONS =====")

print("\nNO_OBSERVED_ATOMS:")
for r in rows:
    if r["geometry_status"] == "NO_OBSERVED_ATOMS":
        print(
            r["instance"],
            "NB:", r["nb_observed_residues"],
            "/", r["nb_mapped_residues"],
            "AG:", r["ag_observed_residues"],
            "/", r["ag_mapped_residues"],
            "source:", r["source_path"]
        )

missing = []

for r in rows:
    nb_gap = (
        int(r["nb_mapped_residues"])
        - int(r["nb_observed_residues"])
    )
    ag_gap = (
        int(r["ag_mapped_residues"])
        - int(r["ag_observed_residues"])
    )

    if nb_gap or ag_gap:
        missing.append({
            "instance": r["instance"],
            "pdb_id": r["pdb_id"],
            "nb_missing": nb_gap,
            "ag_missing": ag_gap,
            "geometry_status": r["geometry_status"],
            "source_path": r["source_path"],
        })

missing.sort(
    key=lambda r: (
        -(r["nb_missing"] + r["ag_missing"]),
        r["instance"]
    )
)

print("\nCOORDINATE COVERAGE GAPS:")
print("Affected instances:", len(missing))
print("Affected PDB:", len({r["pdb_id"] for r in missing}))
print("Total NB missing:", sum(r["nb_missing"] for r in missing))
print("Total AG missing:", sum(r["ag_missing"] for r in missing))

print("\nTOP 30 INSTANCES WITH COVERAGE GAPS:")
for r in missing[:30]:
    print(
        r["instance"],
        "NB missing:", r["nb_missing"],
        "AG missing:", r["ag_missing"],
        "status:", r["geometry_status"]
    )

print("\nALTLOC CHANGED PAIR AUDIT:")
print("Changed instances:", len(changes))

nb_flip_total = 0
ag_flip_total = 0
removed_total = 0
added_total = 0

for change in changes:
    inst = change["instance"]
    assert inst in by_id

    removed = len(change["removed_pairs"])
    added = len(change["added_pairs"])
    nb_flip = len(change["changed_nb_labels"])
    ag_flip = len(change["changed_ag_labels"])

    assert removed == int(by_id[inst]["removed_pairs_5A"])
    assert added == int(by_id[inst]["added_pairs_5A"])
    assert nb_flip == int(by_id[inst]["changed_nb_labels_5A"])
    assert ag_flip == int(by_id[inst]["changed_ag_labels_5A"])

    removed_total += removed
    added_total += added
    nb_flip_total += nb_flip
    ag_flip_total += ag_flip

print("Removed contact pairs:", removed_total)
print("Added contact pairs:", added_total)
print("Total NB residue label flips:", nb_flip_total)
print("Total AG residue label flips:", ag_flip_total)

print("\nINSTANCES WITH LABEL CHANGES:")
for change in changes:
    if not (
        change["changed_nb_labels"]
        or change["changed_ag_labels"]
    ):
        continue

    print(
        change["instance"],
        "NB label flips:",
        change["changed_nb_labels"],
        "AG label flips:",
        change["changed_ag_labels"],
    )

print("\nCONTACT PAIR DISTRIBUTION:")
positive = [
    int(r["selected_pairs_5A"])
    for r in rows
    if r["geometry_status"] == "CONTACT_FOUND_CANDIDATE"
]

positive.sort()

print("Positive instances:", len(positive))
print("Minimum:", min(positive))
print("Median:", positive[len(positive) // 2])
print("Maximum:", max(positive))

print("\nGEOMETRY STATUS:")
for status, n in Counter(
    r["geometry_status"] for r in rows
).most_common():
    print(status, n)

with OUT.open("w", encoding="utf-8", newline="") as f:
    fields = [
        "instance", "pdb_id",
        "nb_missing", "ag_missing",
        "geometry_status", "source_path"
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(missing)

print("\nSAVED:", OUT)
print("TRAINING APPROVAL CHANGES: NONE")
