#!/usr/bin/env python3
"""QC-R2A-3: Chain identity provenance for 77 exceptions.

Only reports candidate chain identifiers with their evidence.
Never selects a biological partner or repairs mapping automatically.
"""

import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data_curation"
QC = ROOT / "experiments/02_nai_qc_revalidation"
INV = QC / "outputs/inventory"
OUT = QC / "outputs/coordinate_qc"
OUT.mkdir(parents=True, exist_ok=True)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def clean(value):
    return str(value or "").strip()


def compact_chain_fields(row):
    """Return chain-related fields without assuming a schema."""
    return {
        key: value
        for key, value in row.items()
        if (
            "chain" in key.lower()
            or "asym" in key.lower()
            or key.lower() in ("instance", "pdb_id")
        )
        and clean(value)
    }


exceptions = [
    r for r in read(
        INV / "07_legacy_geometry_mapping_exceptions.csv"
    )
    if r["geometry_status"] == "MISSING_MAPPED_SIDE"
]

instances = {r["instance"] for r in exceptions}

# Instance-level source metadata.
instance_path = (
    SOURCE / "processed/sabdab2/"
    "sabdab2_full_instance_mapping.csv"
)

instance_metadata = defaultdict(list)

for r in read(instance_path):
    if clean(r.get("instance")) in instances:
        instance_metadata[r["instance"]].append(
            compact_chain_fields(r)
        )

# Pair-level source metadata.
manifest_path = (
    SOURCE / "reports/sabdab2/multimodal_qc/"
    "step9c/09c_nai_pair_manifest.csv"
)

pair_metadata = defaultdict(list)

for r in read(manifest_path):
    if clean(r.get("instance")) in instances:
        pair_metadata[r["instance"]].append(
            {
                "nb_label_chain": clean(
                    r.get("nb_label_chain")
                ),
                "ag_label_chain": clean(
                    r.get("ag_label_chain")
                ),
                "geometry_status": clean(
                    r.get("geometry_status")
                ),
                "partner_qc_status": clean(
                    r.get("partner_qc_status")
                ),
            }
        )

# Non-MAPPED rows are intentionally retained.
mapping_counts = defaultdict(Counter)

for role, filename in (
    ("NB", "sabdab2_full_nanobody_residue_mapping.csv"),
    ("AG", "sabdab2_full_antigen_residue_mapping.csv"),
):
    path = SOURCE / "processed/sabdab2" / filename
    print("SCANNING", role, flush=True)

    for r in read(path):
        inst = clean(r.get("instance"))
        if inst not in instances:
            continue

        chain = clean(r.get("original_label_chain"))
        status = clean(r.get("mapping_status"))

        mapping_counts[(inst, role)][
            (chain or "<EMPTY>", status or "<EMPTY>")
        ] += 1


def summarize_mapping(inst, role):
    counts = mapping_counts[(inst, role)]

    by_chain = defaultdict(Counter)

    for (chain, status), count in counts.items():
        by_chain[chain][status] += count

    return {
        chain: dict(statuses)
        for chain, statuses in sorted(by_chain.items())
    }


def manifest_candidates(inst, role):
    field = (
        "nb_label_chain"
        if role == "NB"
        else "ag_label_chain"
    )

    return sorted({
        r[field]
        for r in pair_metadata[inst]
        if r[field]
    })


results = []

for e in exceptions:
    inst = e["instance"]

    nb_map = summarize_mapping(inst, "NB")
    ag_map = summarize_mapping(inst, "AG")

    nb_manifest = manifest_candidates(inst, "NB")
    ag_manifest = manifest_candidates(inst, "AG")

    nb_mapping_chains = sorted(
        c for c in nb_map if c != "<EMPTY>"
    )
    ag_mapping_chains = sorted(
        c for c in ag_map if c != "<EMPTY>"
    )

    results.append({
        "instance": inst,
        "pdb_id": e["pdb_id"],
        "mapping_side_diagnostic":
            e["mapping_side_diagnostic"],
        "instance_source_rows":
            len(instance_metadata[inst]),
        "pair_manifest_rows":
            len(pair_metadata[inst]),
        "instance_chain_fields_json":
            json.dumps(
                instance_metadata[inst],
                ensure_ascii=False,
            ),
        "pair_chain_fields_json":
            json.dumps(
                pair_metadata[inst],
                ensure_ascii=False,
            ),
        "nb_mapping_chains_json":
            json.dumps(nb_mapping_chains),
        "ag_mapping_chains_json":
            json.dumps(ag_mapping_chains),
        "nb_manifest_chains_json":
            json.dumps(nb_manifest),
        "ag_manifest_chains_json":
            json.dumps(ag_manifest),
        "nb_mapping_status_by_chain_json":
            json.dumps(nb_map, ensure_ascii=False),
        "ag_mapping_status_by_chain_json":
            json.dumps(ag_map, ensure_ascii=False),
        "nb_chain_identity_approved": "FALSE",
        "ag_chain_identity_approved": "FALSE",
        "residue_mapping_approved": "FALSE",
        "training_labels_approved": "FALSE",
    })


fields = list(results[0])
path = OUT / "07_chain_identity_provenance.csv"

with path.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(results)


print("\n===== QC-R2A-3 SUMMARY =====")

print("Exception instances:", len(results))

for role in ("nb", "ag"):
    with_mapping_chain = sum(
        bool(json.loads(
            r[f"{role}_mapping_chains_json"]
        ))
        for r in results
    )

    with_manifest_chain = sum(
        bool(json.loads(
            r[f"{role}_manifest_chains_json"]
        ))
        for r in results
    )

    print(
        role.upper(),
        "mapping-chain evidence:",
        with_mapping_chain,
        "manifest-chain evidence:",
        with_manifest_chain,
    )

print("\n===== PER-PDB CHAIN EVIDENCE =====")

for pdb in sorted({r["pdb_id"] for r in results}):
    subset = [r for r in results if r["pdb_id"] == pdb]

    for role in ("nb", "ag"):
        mapping = sorted({
            chain
            for r in subset
            for chain in json.loads(
                r[f"{role}_mapping_chains_json"]
            )
        })

        manifest = sorted({
            chain
            for r in subset
            for chain in json.loads(
                r[f"{role}_manifest_chains_json"]
            )
        })

        print(
            pdb,
            "instances:", len(subset),
            role.upper(),
            "mapping:", ",".join(mapping) or "-",
            "manifest:", ",".join(manifest) or "-",
        )

print("\n===== FIRST 8 EXCEPTIONS =====")

for r in results[:8]:
    print(
        r["instance"],
        r["mapping_side_diagnostic"],
        "NB:", r["nb_mapping_status_by_chain_json"],
        "AG:", r["ag_mapping_status_by_chain_json"],
    )

print("\nSAVED:", path)
