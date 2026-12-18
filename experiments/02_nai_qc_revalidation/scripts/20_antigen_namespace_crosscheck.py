#!/usr/bin/env python3
"""QC-R3M-6: SAbDab2 antigen namespace crosscheck.

Read-only data_curation. Per-PDB incremental output.
No automatic partner selection or label approval.
"""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "data_curation"
QC = ROOT / "experiments/02_nai_qc_revalidation"
OUT = QC / "outputs/mapping_qc"

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)

def clean(v):
    v = str(v or "").strip()
    return "" if v in ("?", ".") else v

def col(d, key, n=None, default=""):
    v = d.get(key, [])

    if not isinstance(v, list):
        v = [v]

    if n is not None and not v:
        return [default] * n

    if n is not None and len(v) != n:
        raise ValueError(
            "Bad column length: " + key
        )

    return v

def load_cif(path):
    with path.open("rb") as f:
        is_gzip = f.read(2) == b"\x1f\x8b"
    if is_gzip:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))

def structure_index(path):
    d = load_cif(path)

    ids = col(d, "_entity_poly.entity_id")
    types = col(d, "_entity_poly.type", len(ids))
    protein_entities = {
        clean(e)
        for e, t in zip(ids, types)
        if clean(t) == "polypeptide(L)"
    }

    asym = col(d, "_struct_asym.id")
    entities = col(d, "_struct_asym.entity_id", len(asym))
    entity_by_label = dict(zip(asym, entities))

    protein_labels = {
        label
        for label, entity in entity_by_label.items()
        if entity in protein_entities
    }

    labels = col(d, "_atom_site.label_asym_id")
    n = len(labels)
    auths = col(d, "_atom_site.auth_asym_id", n)
    seqids = col(d, "_atom_site.label_seq_id", n)
    models = col(d, "_atom_site.pdbx_PDB_model_num", n, "1")

    first = next(
        (clean(m) for m in models if clean(m)), "1"
    )

    auth_to_labels = defaultdict(set)
    observed_labels = set()

    for label, auth, seq, model in zip(
        labels, auths, seqids, models
    ):
        if clean(model) != first:
            continue

        label = clean(label)
        auth = clean(auth)

        if label not in protein_labels:
            continue

        try:
            int(clean(seq))
        except (ValueError, TypeError):
            continue

        observed_labels.add(label)
        if auth:
            auth_to_labels[auth].add(label)

    return protein_labels, observed_labels, auth_to_labels, entity_by_label

ap = argparse.ArgumentParser()
ap.add_argument(
    "--scope", choices=["affected", "all"],
    default="affected"
)
ap.add_argument(
    "--pdb", default="",
    help="Optional single PDB ID for smoke testing"
)
args = ap.parse_args()

instance_rows = list(read(
    SRC / "processed/sabdab2/"
    "sabdab2_full_instance_mapping.csv"
))

metadata = {r["instance"]: r for r in instance_rows}

if len(metadata) != len(instance_rows):
    raise ValueError("Duplicate instance metadata")

tokens_by_pdb = defaultdict(list)

for r in read(
    SRC / "reports/sabdab2/"
    "sabdab2_full_antigen_token_audit.csv"
):
    inst = r["instance"]
    if inst not in metadata:
        raise ValueError("Unknown token instance: " + inst)
    pdb = clean(metadata[inst]["pdb_id"]).lower()
    tokens_by_pdb[pdb].append(r)

global_qc = list(read(
    OUT / "14_global_antigen_token_resolution.csv"
))

affected_pdbs = {
    r["pdb_id"]
    for r in global_qc
    if r["finding"] != "ALL_TOKENS_AUTH_EXACT"
}

pdbs = sorted(
    affected_pdbs if args.scope == "affected"
    else tokens_by_pdb.keys()
)

if args.pdb:
    pdbs = [
        pdb for pdb in pdbs
        if pdb == args.pdb.lower()
    ]

    if not pdbs:
        raise ValueError(
            f"PDB not in selected scope: {args.pdb}"
        )

structure_paths = defaultdict(set)
for r in instance_rows:
    pdb = clean(r["pdb_id"]).lower()
    path = clean(r.get("source_structure_path"))
    if path:
        structure_paths[pdb].add(path)

fields = [
    "instance", "pdb_id", "token",
    "legacy_resolution_status",
    "legacy_label_chain",
    "label_protein_hits_json",
    "auth_protein_hits_json",
    "label_observed", "label_entity_id",
    "namespace_finding", "audit_error",
    "partner_approved", "epitope_approved",
]

output_suffix = (
    f"{args.scope}_{args.pdb.lower()}"
    if args.pdb else args.scope
)

dest = OUT / (
    f"15_antigen_namespace_{output_suffix}.csv"
)

counts = Counter()
pdb_errors = Counter()

with dest.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for idx, pdb in enumerate(pdbs, 1):
        paths = structure_paths.get(pdb, set())
        error = ""
        index = None

        if len(paths) != 1:
            error = "STRUCTURE_PATH_NOT_UNIQUE_OR_MISSING"
        else:
            path = Path(next(iter(paths)))
            if not path.is_absolute():
                path = ROOT / path

            if not path.is_file():
                error = "STRUCTURE_FILE_NOT_FOUND"
            else:
                try:
                    index = structure_index(path)
                except Exception as exc:
                    error = (
                        type(exc).__name__ + ": " + str(exc)
                    )[:300]

        if error:
            pdb_errors[error] += 1

        for token_row in tokens_by_pdb[pdb]:
            token = clean(token_row.get("antigen_token"))
            label_hits = []
            auth_hits = []
            observed = False
            entity_id = ""

            if error:
                finding = "STRUCTURE_AUDIT_ERROR"
            else:
                protein, observed_set, auth_map, entities = index

                if token in protein:
                    label_hits = [token]

                auth_hits = sorted(
                    auth_map.get(token, set())
                )

                observed = token in observed_set
                entity_id = entities.get(token, "")

                ls = set(label_hits)
                aus = set(auth_hits)

                if ls and aus:
                    if ls == aus:
                        finding = "BOTH_SAME"
                    else:
                        finding = "NAMESPACE_CONFLICT"
                elif ls:
                    finding = "LABEL_ONLY"
                elif aus:
                    finding = "AUTH_ONLY"
                else:
                    finding = "NO_PROTEIN_NAMESPACE_MATCH"

            counts[finding] += 1

            writer.writerow({
                "instance": token_row["instance"],
                "pdb_id": pdb,
                "token": token,
                "legacy_resolution_status":
                    token_row.get("resolution_status", ""),
                "legacy_label_chain":
                    token_row.get("original_label_chain", ""),
                "label_protein_hits_json":
                    json.dumps(label_hits),
                "auth_protein_hits_json":
                    json.dumps(auth_hits),
                "label_observed": str(observed).upper(),
                "label_entity_id": entity_id,
                "namespace_finding": finding,
                "audit_error": error,
                "partner_approved": "FALSE",
                "epitope_approved": "FALSE",
            })

        f.flush()

        if idx % 25 == 0 or idx == len(pdbs):
            print(
                f"AUDITED_PDB {idx}/{len(pdbs)}",
                dict(counts),
                flush=True
            )

summary = {
    "scope": args.scope,
    "pdb_target_count": len(pdbs),
    "token_finding_counts": dict(counts),
    "pdb_error_counts": dict(pdb_errors),
    "partner_labels_approved": False,
}

summary_path = OUT / (
    f"16_antigen_namespace_{output_suffix}_summary.json"
)

summary_path.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n===== QC-R3M-6 SUMMARY =====")
print(json.dumps(summary, indent=2, ensure_ascii=False))
print("SAVED:", dest)
print("SAVED:", summary_path)
