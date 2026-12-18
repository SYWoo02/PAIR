#!/usr/bin/env python3
"""QC-R3H: Reproduce 9DC3 alignment candidate ranking.

Original mapper/helper are imported read-only.
No data_curation writes, chain reassignment, or label approval.
"""

import csv
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
SRC = ROOT / "data_curation"
OUT = QC / "outputs/mapping_qc"
OUT.mkdir(parents=True, exist_ok=True)


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def clean(x):
    return str(x or "").strip()


def import_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mapper = import_module(
    "sabdab2_full_mapper_audit",
    SRC / "scripts/sabdab2/15_map_sabdab2_full_residues.py"
)
helper = mapper.import_pilot()

manifest = load(
    SRC / "processed/sabdab2/"
    "sabdab2_nai_structure_source_manifest.csv"
)

target_rows = [
    r for r in manifest
    if mapper.pdb_id(r["PDB"]) == "9dc3"
]

legacy = {
    r["instance"]: r
    for r in load(
        SRC / "processed/sabdab2/"
        "sabdab2_full_instance_mapping.csv"
    )
    if r["pdb_id"].lower() == "9dc3"
}

assert len(target_rows) == 60, len(target_rows)
assert len(legacy) == 60, len(legacy)

source_paths = {
    str(mapper.structure_path(r["source_structure_path"]))
    for r in target_rows
}
assert len(source_paths) == 1, source_paths

path = Path(next(iter(source_paths)))
assert path.is_file(), path

print("READING STRUCTURE:", path, flush=True)
chains = mapper.read_any_structure(path, helper)

print("PROTEIN CHAIN CANDIDATES:", len(chains), flush=True)

# Cache ranking results for identical VH sequences and H-chain IDs.
cache = {}
records = []

for idx, row in enumerate(target_rows, 1):
    instance = clean(row.get("INSTANCE") or row.get("candidate_id"))
    hchain = clean(row.get("Hchain"))
    vh = "".join(clean(row.get("VH")).upper().split())

    if instance not in legacy:
        raise ValueError(f"Missing legacy instance: {instance}")

    key = (vh, hchain)

    if key not in cache:
        exact = [
            c for c in chains.values()
            if c["auth"] == hchain
        ]

        base = re.sub(r"\d+$", "", hchain)
        stripped = [
            c for c in chains.values()
            if c["auth"] == base
        ] if base != hchain else []

        preferred = exact if exact else stripped
        pool = preferred or list(chains.values())

        ranked = sorted(
            (helper.align_vh(vh, c) for c in pool),
            key=lambda a: (
                a["score"], a["coverage"], a["identity"]
            ),
            reverse=True,
        )

        if not ranked:
            raise ValueError(f"No candidates: {instance}")

        best = ranked[0]

        near = [
            a for a in ranked
            if best["score"] - a["score"] <= 0.01
        ]

        exact_top = [
            a for a in ranked
            if (
                a["score"], a["coverage"], a["identity"]
            ) == (
                best["score"],
                best["coverage"],
                best["identity"],
            )
        ]

        selected, selection, status = mapper.choose_nb(
            chains, hchain, vh, helper
        )

        cache[key] = {
            "pool_count": len(pool),
            "preferred_count": len(preferred),
            "best_score": best["score"],
            "best_identity": best["identity"],
            "best_coverage": best["coverage"],
            "near_best_count": len(near),
            "exact_top_count": len(exact_top),
            "near_best_labels": sorted({
                a["chain"]["label"] for a in near
            }),
            "exact_top_labels": sorted({
                a["chain"]["label"] for a in exact_top
            }),
            "selected_label": selected["label"],
            "selection_status": status,
        }

    result = cache[key]
    previous = legacy[instance]

    records.append({
        "instance": instance,
        "original_hchain": hchain,
        "vh_length": len(vh),
        "preferred_count": result["preferred_count"],
        "candidate_chain_count": result["pool_count"],
        "best_score": result["best_score"],
        "best_identity": result["best_identity"],
        "best_coverage": result["best_coverage"],
        "near_best_count": result["near_best_count"],
        "exact_top_count": result["exact_top_count"],
        "near_best_labels_json": json.dumps(
            result["near_best_labels"]
        ),
        "exact_top_labels_json": json.dumps(
            result["exact_top_labels"]
        ),
        "selected_chain": result["selected_label"],
        "selected_status": result["selection_status"],
        "legacy_selected_chain":
            previous["nanobody_label_chain"],
        "selected_matches_legacy": str(
            result["selected_label"]
            == previous["nanobody_label_chain"]
        ).upper(),
        "copy_identity_approved": "FALSE",
        "training_labels_approved": "FALSE",
    })

    if idx % 10 == 0:
        print(
            "AUDITED",
            idx, "/", len(target_rows),
            "unique rank calculations:", len(cache),
            flush=True,
        )


output = OUT / "07_9dc3_alignment_tie_audit.csv"

with output.open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(records[0])
    )
    writer.writeheader()
    writer.writerows(records)


print("\n===== QC-R3H SUMMARY =====")
print("Instances:", len(records))
print("Unique ranking calculations:", len(cache))

for field in (
    "preferred_count",
    "candidate_chain_count",
    "near_best_count",
    "exact_top_count",
    "selected_chain",
    "selected_status",
    "selected_matches_legacy",
):
    print(
        field,
        dict(Counter(r[field] for r in records))
    )

print("\nFIRST 10 INSTANCES:")
for r in records[:10]:
    print(
        r["instance"],
        "selected:", r["selected_chain"],
        "near_best:", r["near_best_count"],
        "exact_top:", r["exact_top_count"],
        "status:", r["selected_status"],
    )

print("\nFIRST INSTANCE TOP CANDIDATES:")
print(records[0]["near_best_labels_json"])

print("\nSAVED:", output)
