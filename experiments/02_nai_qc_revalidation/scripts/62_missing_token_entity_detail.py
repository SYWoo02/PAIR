#!/usr/bin/env python3
"""QC-R3M-24B-3C-2: Missing-token entity details.
Read-only. Python 3.8 compatible.
"""

import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"

def clean(x):
    x = str(x or "").strip()
    return "" if x in ("?", ".") else x

def col(d, key):
    v = d.get(key, [])
    return v if isinstance(v, list) else [v]

def rows(d, prefix, columns):
    vals = [col(d, prefix + "." + c) for c in columns]
    if not vals or not vals[0]:
        return []
    if len(set(map(len, vals))) != 1:
        raise ValueError("Column length mismatch: " + prefix)
    return [dict(zip(columns, map(clean, record)))
            for record in zip(*vals)]

def load(path):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))

def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

issues = read(BASE / "61_missing_antigen_token_provenance.csv")
manifest = {
    r["instance"]: r
    for r in read(BASE / "53_antigen_expansion_manifest.csv")
}

by_pdb = defaultdict(list)
for r in issues:
    by_pdb[r["pdb_id"]].append(r)

assert len(issues) == 13
assert len(by_pdb) == 7

for pdb, records in sorted(by_pdb.items()):
    path = Path(manifest[records[0]["instance"]]
                ["source_structure_path"])
    if not path.is_absolute():
        path = ROOT / path

    d = load(path)

    entities = {
        r["id"]: r
        for r in rows(d, "_entity",
                      ["id", "type", "pdbx_description"])
    }
    asym = {
        r["id"]: r["entity_id"]
        for r in rows(d, "_struct_asym",
                      ["id", "entity_id"])
    }

    poly = {
        r["entity_id"]: r["type"]
        for r in rows(d, "_entity_poly",
                      ["entity_id", "type"])
    }

    atom_components = defaultdict(Counter)
    for r in rows(d, "_atom_site",
                  ["label_asym_id", "label_comp_id"]):
        atom_components[r["label_asym_id"]][
            r["label_comp_id"]] += 1

    schemes = {}
    for prefix in (
        "_pdbx_poly_seq_scheme",
        "_pdbx_nonpoly_scheme",
        "_pdbx_branch_scheme",
    ):
        keys = sorted(
            k for k in d
            if k.startswith(prefix + ".")
        )
        schemes[prefix] = keys

    print("\n===== {} =====".format(pdb.upper()))

    for rec in records:
        token = rec["missing_original_auth_token"]
        labels = [
            x for x in
            rec["candidate_label_chains"].split("|") if x
        ]

        print("\nInstance:", rec["instance"],
              "missing auth token:", token)

        for label in labels:
            entity = asym.get(label, "")
            info = entities.get(entity, {})
            print(
                "  label:", label,
                "entity:", entity,
                "entity_type:", info.get("type", ""),
                "description:", info.get(
                    "pdbx_description", ""
                )[:150],
                "polymer_type:", poly.get(entity, ""),
                "components:",
                atom_components[label].most_common(8),
            )

        # Inspect every relevant scheme using whichever
        # chain-ID fields are actually present in the CIF.
        found = False

        for prefix, keys in schemes.items():
            id_fields = [
                k for k in keys
                if any(t in k.lower() for t in
                       ("strand", "asym", "auth"))
            ]
            if not id_fields:
                continue

            vectors = {k: col(d, k) for k in id_fields}
            sizes = {len(v) for v in vectors.values()}
            if len(sizes) != 1:
                print("  SCHEME_LENGTH_MISMATCH", prefix)
                continue

            for i in range(next(iter(sizes))):
                matches = [
                    k for k in id_fields
                    if clean(vectors[k][i]) == token
                ]
                if matches:
                    found = True
                    context = {
                        k.split(".")[-1]:
                        clean(vectors[k][i])
                        for k in id_fields
                    }
                    print("  SCHEME_MATCH",
                          prefix, context)
                    break

        if not found:
            print("  NO_SCHEME_MATCH_FOR_TOKEN")

print("\nTRAINING APPROVAL CHANGES: NONE")
