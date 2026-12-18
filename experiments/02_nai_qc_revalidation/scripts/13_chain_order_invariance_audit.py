#!/usr/bin/env python3
"""QC-R3J: Permutation sensitivity audit of original SAbDab2 mapper.

Read-only original inputs. Output only in experiments/.
"""

import argparse
import csv
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "data_curation"
QC = ROOT / "experiments/02_nai_qc_revalidation"
OUT = QC / "outputs/mapping_qc"
OUT.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mapper = load_module(
    "sabdab2_mapper_qcr3j",
    SRC / "scripts/sabdab2/15_map_sabdab2_full_residues.py"
)
helper = mapper.import_pilot()

parser = argparse.ArgumentParser()
parser.add_argument(
    "--scope", choices=("exceptions", "all"),
    default="exceptions"
)
args = parser.parse_args()

manifest = read_csv(
    SRC / "processed/sabdab2/"
    "sabdab2_nai_structure_source_manifest.csv"
)

legacy_rows = read_csv(
    SRC / "processed/sabdab2/"
    "sabdab2_full_instance_mapping.csv"
)

legacy = {}
for r in legacy_rows:
    inst = r["instance"]
    if inst in legacy:
        raise ValueError("Duplicate instance: " + inst)
    legacy[inst] = r

if args.scope == "exceptions":
    exception_rows = read_csv(
        QC / "outputs/inventory/"
        "07_legacy_geometry_mapping_exceptions.csv"
    )
    targets = {
        r["instance"]
        for r in exception_rows
        if r["geometry_status"] == "MISSING_MAPPED_SIDE"
    }
else:
    targets = set(legacy)

selected_rows = []
for r in manifest:
    inst = mapper.clean(
        r.get("INSTANCE") or r.get("candidate_id")
    )
    if inst in targets:
        selected_rows.append((inst, r))

if len(selected_rows) != len(targets):
    raise ValueError(
        "Target/manifest count mismatch: "
        f"{len(targets)} vs {len(selected_rows)}"
    )

selected_rows.sort(
    key=lambda x: (
        mapper.pdb_id(x[1]["PDB"]),
        x[0]
    )
)

structure_cache = {}
alignment_cache = {}
records = []


def rank_key(a):
    return (
        a["score"],
        a["coverage"],
        a["identity"]
    )


def evaluate_ranked(ranked, has_preferred):
    ranked = sorted(
        ranked, key=rank_key, reverse=True
    )

    best = ranked[0]

    unique = (
        len(ranked) == 1
        or best["score"] - ranked[1]["score"] > 0.01
    )

    if not has_preferred:
        status = "NO_AUTH_MATCH_REVIEW"
    elif not unique:
        status = "AMBIGUOUS_NB_REVIEW"
    elif (
        best["coverage"] < 0.80
        or best["identity"] < 0.90
    ):
        status = "LOW_ALIGNMENT_REVIEW"
    else:
        status = "MAPPED"

    return best, status


for idx, (inst, row) in enumerate(selected_rows, 1):
    vh = "".join(
        mapper.clean(row.get("VH")).upper().split()
    )
    hchain = mapper.clean(row.get("Hchain"))
    path = mapper.structure_path(
        row.get("source_structure_path")
    )
    pdb = mapper.pdb_id(row["PDB"])

    if not vh:
        records.append({
            "instance": inst,
            "pdb_id": pdb,
            "finding": "INVALID_VH",
        })
        continue

    if not path.is_file():
        records.append({
            "instance": inst,
            "pdb_id": pdb,
            "finding": "STRUCTURE_MISSING",
        })
        continue

    path_key = str(path)

    # One-structure cache: release previous PDB before loading next.
    if path_key not in structure_cache:
        structure_cache.clear()
        alignment_cache.clear()
        structure_cache[path_key] = (
            mapper.read_any_structure(path, helper)
        )

    chains = structure_cache[path_key]
    ordered = list(chains.values())

    exact = [
        c for c in ordered if c["auth"] == hchain
    ]

    base = re.sub(r"\d+$", "", hchain)
    stripped = (
        [
            c for c in ordered
            if c["auth"] == base
        ]
        if base != hchain else []
    )

    preferred = exact if exact else stripped
    pool = preferred or ordered

    if not pool:
        records.append({
            "instance": inst,
            "pdb_id": pdb,
            "finding": "NO_PROTEIN_CHAIN",
        })
        continue

    aligned = []

    for c in pool:
        cache_key = (path_key, vh, c["label"])

        if cache_key not in alignment_cache:
            alignment_cache[cache_key] = (
                helper.align_vh(vh, c)
            )

        aligned.append(alignment_cache[cache_key])

    forward, status_f = evaluate_ranked(
        aligned, bool(preferred)
    )
    reverse, status_r = evaluate_ranked(
        list(reversed(aligned)), bool(preferred)
    )

    best_key = rank_key(forward)

    exact_top = sorted({
        a["chain"]["label"]
        for a in aligned
        if rank_key(a) == best_key
    })

    near_top = sorted({
        a["chain"]["label"]
        for a in aligned
        if best_key[0] - a["score"] <= 0.01
    })

    forward_label = forward["chain"]["label"]
    reverse_label = reverse["chain"]["label"]

    legacy_row = legacy[inst]

    if status_f != status_r:
        finding = "QC_STATUS_ORDER_SENSITIVE"
    elif forward_label != reverse_label:
        finding = "SELECTED_CHAIN_ORDER_SENSITIVE"
    elif len(exact_top) > 1:
        finding = "AMBIGUOUS_TOP_SET_ORDER_STABLE"
    else:
        finding = "NO_DETECTED_ORDER_SENSITIVITY"

    records.append({
        "instance": inst,
        "pdb_id": pdb,
        "original_hchain": hchain,
        "legacy_chain": legacy_row[
            "nanobody_label_chain"
        ],
        "legacy_status": legacy_row[
            "nanobody_mapping_status"
        ],
        "candidate_count": len(pool),
        "preferred_count": len(preferred),
        "best_score": forward["score"],
        "exact_top_count": len(exact_top),
        "near_top_count": len(near_top),
        "exact_top_labels_json": json.dumps(
            exact_top
        ),
        "forward_chain": forward_label,
        "reverse_chain": reverse_label,
        "forward_status": status_f,
        "reverse_status": status_r,
        "forward_matches_legacy": str(
            forward_label == legacy_row[
                "nanobody_label_chain"
            ]
        ).upper(),
        "forward_status_matches_legacy": str(
            status_f == legacy_row[
                "nanobody_mapping_status"
            ]
        ).upper(),
        "finding": finding,
        "chain_identity_approved": "FALSE",
        "training_labels_approved": "FALSE",
    })

    if idx % 10 == 0:
        print(
            f"AUDITED {idx}/{len(selected_rows)}",
            "structure_cache:", len(structure_cache),
            "alignment_cache:", len(alignment_cache),
            flush=True,
        )


output = OUT / (
    f"08_chain_order_invariance_{args.scope}.csv"
)

fields = [
    "instance", "pdb_id", "original_hchain",
    "legacy_chain", "legacy_status",
    "candidate_count", "preferred_count",
    "best_score", "exact_top_count",
    "near_top_count", "exact_top_labels_json",
    "forward_chain", "reverse_chain",
    "forward_status", "reverse_status",
    "forward_matches_legacy",
    "forward_status_matches_legacy",
    "finding", "chain_identity_approved",
    "training_labels_approved",
]

with output.open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=fields,
        extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(records)

print("\n===== QC-R3J SUMMARY =====")
print("Scope:", args.scope)
print("Records:", len(records))

print("\nFINDINGS:")
for finding, count in Counter(
    r["finding"] for r in records
).most_common():
    print(finding, count)

print("\nLEGACY APPROVED MAPPING WITH TIES:")
approved_ties = [
    r for r in records
    if r.get("legacy_status") == "MAPPED"
    and int(r.get("exact_top_count", 0)) > 1
]

print("Count:", len(approved_ties))
for r in approved_ties[:20]:
    print(
        r["instance"],
        r["pdb_id"],
        "top:", r["exact_top_count"],
        "selected:", r["forward_chain"]
    )

print("\nFORWARD REPRODUCTION DISCREPANCIES:")
discrepancies = [
    r for r in records
    if r.get("forward_matches_legacy") == "FALSE"
    or r.get("forward_status_matches_legacy") == "FALSE"
]

print("Count:", len(discrepancies))
for r in discrepancies[:20]:
    print(r["instance"], r["finding"])

print("\nSAVED:", output)
