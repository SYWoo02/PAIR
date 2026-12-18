#!/usr/bin/env python3
"""QC-R3M-18: Inspect unresolved tokens across mmCIF ID fields."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"

PILOTS = ["7rth", "7d30", "9lme", "28je", "8en5"]

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def load_cif(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))

summary = {
    r["pdb_id"]: r
    for r in read(BASE / "29_unresolved_component_pdb_summary.csv")
}

provenance = {
    r["pdb_id"]: r
    for r in read(BASE / "30_unresolved_structure_provenance.csv")
}

entity_rows = read(BASE / "26_mixed_antigen_entity_audit.csv")

results = []

for pdb in PILOTS:
    target = summary[pdb]
    tokens = json.loads(target["tokens_json"])

    paths = json.loads(provenance[pdb]["source_paths_json"])
    assert len(paths) == 1
    assert paths[0]["exists"] is True

    path = Path(paths[0]["path"])
    d = load_cif(path)

    id_fields = {
        key: set(
            str(v).strip() for v in
            (values if isinstance(values, list) else [values])
        )
        for key, values in d.items()
        if (
            key.startswith("_")
            and (
                "asym_id" in key.lower()
                or "strand_id" in key.lower()
                or "chain_id" in key.lower()
            )
        )
    }

    print(f"\n===== {pdb.upper()} =====")
    print("FILE:", path)
    print("TOKENS:", tokens)

    for token in tokens:
        matched_fields = sorted(
            field for field, values in id_fields.items()
            if token in values
        )

        if any(
            field.startswith("_atom_site.")
            or field.startswith("_struct_asym.")
            or field.startswith("_pdbx_nonpoly_scheme.")
            or field.startswith("_pdbx_poly_seq_scheme.")
            for field in matched_fields
        ):
            finding = "PRIMARY_OR_SCHEME_FIELD_MATCH"
        elif matched_fields:
            finding = "REFERENCE_FIELD_ONLY_MATCH"
        else:
            finding = "NO_IDENTIFIER_FIELD_MATCH"

        print(
            repr(token),
            finding,
            matched_fields,
        )

        results.append({
            "pdb_id": pdb,
            "token": token,
            "identifier_field_finding": finding,
            "matched_fields_json": json.dumps(matched_fields),
            "source_path": str(path),
            "provenance_verified": "FALSE",
            "partner_approved": "FALSE",
        })

out = BASE / "31_unresolved_cif_identifier_probe.csv"

with out.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0]))
    w.writeheader()
    w.writerows(results)

print("\n===== QC-R3M-18 SUMMARY =====")
from collections import Counter

for finding, n in Counter(
    r["identifier_field_finding"] for r in results
).most_common():
    print(finding, n)

print("Unique unresolved tokens probed:", len(results))
print("SAVED:", out)
