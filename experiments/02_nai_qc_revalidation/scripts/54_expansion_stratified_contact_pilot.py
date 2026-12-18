#!/usr/bin/env python3
"""QC-R3M-24B: Stratified antigen expansion contact pilot.

- 10 instances per eligibility priority
- Globally distinct PDB where possible
- Reuses QC-R3M-22F contact/altloc functions
- No chain reassignment or biological approval
"""

import csv
import json
import random
import importlib.util
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
BASE = QC / "outputs/mapping_qc"
SRC = ROOT / "data_curation/processed/sabdab2"

GROUPS = [
    "NAMESPACE_CONFLICT_REVIEW",
    "NONPROTEIN_EXPLAINED_CANDIDATE",
    "AUTH_PROVENANCE_REVIEW",
    "COMPONENT_PROVENANCE_HOLD",
    "LABEL_RECOVERY_REVIEW",
]

SEED = 24024
PER_GROUP = 10

# Import the previously validated geometry implementation.
previous = QC / "scripts/42_contact_pair_identity_and_full.py"
spec = importlib.util.spec_from_file_location(
    "qc22f_geometry", str(previous)
)
geometry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write_csv(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def clean(v):
    v = str(v or "").strip()
    return "" if v in ("", ".", "?") else v


expansion = list(
    read_csv(BASE / "53_antigen_expansion_manifest.csv")
)
assert len(expansion) == 1584

by_group = defaultdict(list)
for r in expansion:
    if r["geometry_execution_status"] != "GEOMETRY_RUN_CANDIDATE":
        continue
    by_group[r["qc_priority"]].append(r)

assert set(by_group) == set(GROUPS)

rng = random.Random(SEED)
used_pdb = set()
selected = []

for group in GROUPS:
    candidates = sorted(
        by_group[group], key=lambda x: x["instance"]
    )
    rng.shuffle(candidates)

    chosen = []
    for row in candidates:
        if row["pdb_id"] in used_pdb:
            continue
        chosen.append(row)
        used_pdb.add(row["pdb_id"])
        if len(chosen) == PER_GROUP:
            break

    if len(chosen) != PER_GROUP:
        raise RuntimeError(
            "Not enough distinct PDB for {}".format(group)
        )

    selected.extend(chosen)

assert len(selected) == 50
assert len({r["instance"] for r in selected}) == 50
assert len({r["pdb_id"] for r in selected}) == 50

selected_by_id = {r["instance"]: r for r in selected}

nb = defaultdict(set)
ag = defaultdict(set)

for side, filename, destination in (
    ("NB", "sabdab2_full_nanobody_residue_mapping.csv", nb),
    ("AG", "sabdab2_full_antigen_residue_mapping.csv", ag),
):
    for r in read_csv(SRC / filename):
        inst = r["instance"]
        if inst not in selected_by_id:
            continue
        if r["mapping_status"] != "MAPPED":
            continue

        key = (
            clean(r["original_label_chain"]),
            clean(r["original_label_seq_id"]),
        )

        if not all(key):
            raise ValueError(
                "Invalid mapped residue key: {} {}".format(
                    inst, side
                )
            )

        destination[inst].add(key)

by_path = defaultdict(list)
for r in selected:
    path = Path(r["source_structure_path"])
    if not path.is_absolute():
        path = ROOT / path
    by_path[path].append(r["instance"])

results = []

for path, instances in sorted(by_path.items()):
    needed = set()
    for inst in instances:
        needed |= nb[inst] | ag[inst]

    error = ""
    try:
        records = geometry.atom_records(
            geometry.load_cif(path), needed
        )
        all_coords, chosen_coords, altloc_keys = (
            geometry.select_coordinates(records)
        )
    except Exception as exc:
        error = "{}: {}".format(
            type(exc).__name__, str(exc)
        )[:300]
        all_coords = {}
        chosen_coords = {}
        altloc_keys = set()

    for inst in sorted(instances):
        item = selected_by_id[inst]
        nb_keys, ag_keys = nb[inst], ag[inst]

        nb_obs = sum(k in chosen_coords for k in nb_keys)
        ag_obs = sum(k in chosen_coords for k in ag_keys)

        row = {
            "instance": inst,
            "pdb_id": item["pdb_id"],
            "qc_priority": item["qc_priority"],
            "source_structure_path": str(path),
            "nb_mapped_residues": len(nb_keys),
            "ag_mapped_residues": len(ag_keys),
            "nb_observed_residues": nb_obs,
            "ag_observed_residues": ag_obs,
            "interface_altloc_residues": len(
                (nb_keys | ag_keys) & altloc_keys
            ),
            "all_pairs_5A": 0,
            "selected_pairs_4A": 0,
            "selected_pairs_5A": 0,
            "selected_pairs_6A": 0,
            "removed_pairs_5A": 0,
            "added_pairs_5A": 0,
            "nb_contact_residues_5A": 0,
            "ag_contact_residues_5A": 0,
            "geometry_status": "",
            "error": error,
            "mapping_provenance_final_approved": "FALSE",
            "partner_approved": "FALSE",
            "training_eligible": "FALSE",
        }

        if error:
            status = "STRUCTURE_ERROR"
        elif not nb_keys or not ag_keys:
            status = "NO_MAPPED_RESIDUES"
        elif {k[0] for k in nb_keys} & {k[0] for k in ag_keys}:
            status = "SELF_CHAIN_REVIEW"
        elif nb_obs == 0 or ag_obs == 0:
            status = "NO_OBSERVED_ATOMS"
        else:
            a, aid = geometry.flatten(
                all_coords, nb_keys
            )
            b, bid = geometry.flatten(
                all_coords, ag_keys
            )
            sa, said = geometry.flatten(
                chosen_coords, nb_keys
            )
            sb, sbid = geometry.flatten(
                chosen_coords, ag_keys
            )

            old = geometry.pair_set(
                a, aid, b, bid, 5.0
            )
            p4 = geometry.pair_set(
                sa, said, sb, sbid, 4.0
            )
            p5 = geometry.pair_set(
                sa, said, sb, sbid, 5.0
            )
            p6 = geometry.pair_set(
                sa, said, sb, sbid, 6.0
            )

            if not (p4 <= p5 <= p6):
                raise RuntimeError(
                    "Nonmonotonic contact sets: " + inst
                )

            removed = old - p5
            added = p5 - old

            if added:
                raise RuntimeError(
                    "Selected altloc introduced contacts: "
                    + inst
                )

            row.update({
                "all_pairs_5A": len(old),
                "selected_pairs_4A": len(p4),
                "selected_pairs_5A": len(p5),
                "selected_pairs_6A": len(p6),
                "removed_pairs_5A": len(removed),
                "added_pairs_5A": len(added),
                "nb_contact_residues_5A":
                    len({p[0] for p in p5}),
                "ag_contact_residues_5A":
                    len({p[1] for p in p5}),
            })
            status = (
                "CONTACT_FOUND_CANDIDATE"
                if p5 else "NO_5A_CONTACT_REVIEW"
            )

        row["geometry_status"] = status
        results.append(row)

        print(
            item["qc_priority"],
            inst,
            status,
            "5A:", row["selected_pairs_5A"],
            "NB observed:", nb_obs, "/", len(nb_keys),
            "AG observed:", ag_obs, "/", len(ag_keys),
            flush=True
        )

results.sort(
    key=lambda r: (
        GROUPS.index(r["qc_priority"]),
        r["instance"]
    )
)

out = BASE / "54_expansion_stratified_contact_pilot.csv"
summary_out = (
    BASE / "54_expansion_stratified_contact_pilot_summary.json"
)

write_csv(out, results, list(results[0]))

group_summary = {}
for group in GROUPS:
    subset = [r for r in results if r["qc_priority"] == group]
    group_summary[group] = {
        "instances": len(subset),
        "geometry_status": dict(Counter(
            r["geometry_status"] for r in subset
        )),
        "nb_missing_residues": sum(
            r["nb_mapped_residues"]
            - r["nb_observed_residues"]
            for r in subset
        ),
        "ag_missing_residues": sum(
            r["ag_mapped_residues"]
            - r["ag_observed_residues"]
            for r in subset
        ),
        "altloc_affected_instances": sum(
            r["interface_altloc_residues"] > 0
            for r in subset
        ),
    }

summary = {
    "audit": "QC-R3M-24B",
    "seed": SEED,
    "instances": len(results),
    "unique_pdb": len({r["pdb_id"] for r in results}),
    "geometry_status": dict(Counter(
        r["geometry_status"] for r in results
    )),
    "groups": group_summary,
    "training_eligible": 0,
}

summary_out.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n===== QC-R3M-24B STRATIFIED PILOT =====")
print("Instances:", summary["instances"])
print("Unique PDB:", summary["unique_pdb"])
print("Overall status:", summary["geometry_status"])

for group, stats in group_summary.items():
    print(
        group,
        stats["geometry_status"],
        "NB missing:", stats["nb_missing_residues"],
        "AG missing:", stats["ag_missing_residues"],
        "Altloc affected:",
        stats["altloc_affected_instances"]
    )

print("\nSAVED:", out)
print("SAVED:", summary_out)
print("TRAINING APPROVAL CHANGES: NONE")
