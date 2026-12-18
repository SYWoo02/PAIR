#!/usr/bin/env python3
"""QC-R3M-14: Mixed-antigen unresolved token entity audit.

Reads original mmCIF and existing QC tables.
Does not reassign partners or approve training labels.
"""

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
BASE = QC / "outputs/mapping_qc"
SRC = ROOT / "data_curation"

TYPE_CSV = BASE / "25_antigen_type_namespace_crosscheck.csv"
INSTANCE_CSV = (
    SRC / "processed/sabdab2/"
    "sabdab2_full_instance_mapping.csv"
)

OUT = BASE / "26_mixed_antigen_entity_audit.csv"
SUMMARY = BASE / "27_mixed_antigen_entity_summary.json"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def clean(value):
    s = str(value or "").strip()
    return "" if s in ("?", ".") else s


def column(d, key, n=None, default=""):
    values = d.get(key, [])
    if not isinstance(values, list):
        values = [values]
    if n is not None and not values:
        return [default] * n
    if n is not None and len(values) != n:
        raise ValueError(f"Column length mismatch: {key}")
    return values


def load_cif(path):
    with path.open("rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    if gz:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def entity_class(entity_type, poly_type):
    e = clean(entity_type).lower()
    p = clean(poly_type).lower()

    if e == "polymer":
        if p.startswith("polypeptide"):
            return "PROTEIN_POLYMER"
        return "OTHER_POLYMER"
    if e == "non-polymer":
        return "NONPOLYMER"
    if e == "branched":
        return "BRANCHED"
    if e == "water":
        return "WATER"
    return "UNKNOWN_ENTITY"


def make_index(path):
    d = load_cif(path)

    eids = column(d, "_entity.id")
    etypes = column(d, "_entity.type", len(eids))
    entity_types = dict(zip(eids, etypes))

    peids = column(d, "_entity_poly.entity_id")
    ptypes = column(d, "_entity_poly.type", len(peids))
    poly_types = dict(zip(peids, ptypes))

    labels = column(d, "_struct_asym.id")
    asym_eids = column(d, "_struct_asym.entity_id", len(labels))

    chain_entity = dict(zip(labels, asym_eids))

    # Each candidate is a structure label chain.
    candidates = {}

    def ensure(label):
        label = clean(label)
        if not label:
            return None
        if label not in candidates:
            eid = clean(chain_entity.get(label))
            candidates[label] = {
                "label": label,
                "entity_id": eid,
                "entity_type": clean(entity_types.get(eid)),
                "poly_type": clean(poly_types.get(eid)),
                "auth_ids": set(),
                "scheme_ids": set(),
                "observed_heavy_atoms": 0,
            }
        return candidates[label]

    for label in labels:
        ensure(label)

    atom_labels = column(d, "_atom_site.label_asym_id")
    n = len(atom_labels)

    atom_auth = column(d, "_atom_site.auth_asym_id", n)
    elements = column(d, "_atom_site.type_symbol", n)
    models = column(
        d, "_atom_site.pdbx_PDB_model_num", n, "1"
    )
    occs = column(d, "_atom_site.occupancy", n, "1")
    xs = column(d, "_atom_site.Cartn_x", n)
    ys = column(d, "_atom_site.Cartn_y", n)
    zs = column(d, "_atom_site.Cartn_z", n)

    first_model = next(
        (clean(m) for m in models if clean(m)), "1"
    )

    for i in range(n):
        if clean(models[i]) != first_model:
            continue

        c = ensure(atom_labels[i])
        if c is None:
            continue

        auth = clean(atom_auth[i])
        if auth:
            c["auth_ids"].add(auth)

        if clean(elements[i]).upper() in ("H", "D"):
            continue

        try:
            occ = float(occs[i])
            xyz = (
                float(xs[i]), float(ys[i]), float(zs[i])
            )
        except (ValueError, TypeError):
            continue

        if occ <= 0 or not all(map(math.isfinite, xyz)):
            continue

        c["observed_heavy_atoms"] += 1

    # Polymer scheme and non-polymer scheme.
    schemes = [
        (
            "_pdbx_poly_seq_scheme.asym_id",
            "_pdbx_poly_seq_scheme.pdb_strand_id",
        ),
        (
            "_pdbx_nonpoly_scheme.asym_id",
            "_pdbx_nonpoly_scheme.pdb_strand_id",
        ),
        (
            "_pdbx_branch_scheme.asym_id",
            "_pdbx_branch_scheme.pdb_asym_id",
        ),
    ]

    for label_key, auth_key in schemes:
        scheme_labels = column(d, label_key)
        scheme_auths = column(
            d, auth_key, len(scheme_labels)
        )

        for label, auth in zip(
            scheme_labels, scheme_auths
        ):
            c = ensure(label)
            if c is not None and clean(auth):
                c["scheme_ids"].add(clean(auth))

    return candidates


def classify(hits):
    if not hits:
        return "NO_ENTITY_MATCH"

    observed = [
        h for h in hits
        if h["observed_heavy_atoms"] > 0
    ]

    if not observed:
        return "METADATA_ONLY_MATCH"

    classes = {h["entity_class"] for h in observed}
    protein = "PROTEIN_POLYMER" in classes
    other = any(c != "PROTEIN_POLYMER" for c in classes)

    if protein and other:
        return "MIXED_ENTITY_MATCH"
    if protein:
        return "PROTEIN_ONLY_MATCH"
    return "NONPROTEIN_ONLY"


def serialize_hits(hits):
    return json.dumps(hits, ensure_ascii=False)


metadata = {
    r["instance"]: r
    for r in read_csv(INSTANCE_CSV)
}

all_type_rows = read_csv(TYPE_CSV)

targets = [
    r for r in all_type_rows
    if r["type_group"] == "PROTEIN_MIXED"
    and r["namespace_finding"]
        == "NO_PROTEIN_NAMESPACE_MATCH"
]

assert len(targets) == 1023, len(targets)

by_pdb = defaultdict(list)

for r in targets:
    assert r["instance"] in metadata
    by_pdb[r["pdb_id"]].append(r)

output = []
counts = Counter()
errors = {}

for index, (pdb, rows) in enumerate(
    sorted(by_pdb.items()), 1
):
    paths = {
        clean(metadata[r["instance"]].get(
            "source_structure_path"
        ))
        for r in rows
    }
    paths.discard("")

    candidates = None
    error = ""

    if len(paths) != 1:
        error = "STRUCTURE_PATH_NOT_UNIQUE_OR_MISSING"
    else:
        path = Path(next(iter(paths)))
        if not path.is_absolute():
            path = ROOT / path

        if not path.is_file():
            error = "STRUCTURE_NOT_FOUND"
        else:
            try:
                candidates = make_index(path)
            except Exception as exc:
                error = (
                    type(exc).__name__ + ": " + str(exc)
                )[:300]

    if error:
        errors[pdb] = error

    for r in rows:
        token = clean(r["antigen_token"])
        matches = []

        if candidates is not None:
            for c in candidates.values():
                sources = []

                if c["label"] == token:
                    sources.append("LABEL_EXACT")
                if token in c["auth_ids"]:
                    sources.append("AUTH_EXACT")
                if token in c["scheme_ids"]:
                    sources.append("SCHEME_EXACT")

                if not sources:
                    continue

                record = {
                    "label": c["label"],
                    "entity_id": c["entity_id"],
                    "entity_class": entity_class(
                        c["entity_type"], c["poly_type"]
                    ),
                    "entity_type": c["entity_type"],
                    "poly_type": c["poly_type"],
                    "auth_ids": sorted(c["auth_ids"]),
                    "scheme_ids": sorted(c["scheme_ids"]),
                    "match_sources": sources,
                    "observed_heavy_atoms":
                        c["observed_heavy_atoms"],
                }

                matches.append(record)

        if error:
            finding = "STRUCTURE_AUDIT_ERROR"
        else:
            finding = classify(matches)

        counts[finding] += 1

        output.append({
            "instance": r["instance"],
            "pdb_id": pdb,
            "antigen_token": token,
            "original_antigen_type":
                r["original_antigen_type"],
            "entity_finding": finding,
            "candidate_count": len(matches),
            "candidate_details_json":
                serialize_hits(matches),
            "audit_error": error,
            "token_entity_identity_verified": "FALSE",
            "biological_partner_verified": "FALSE",
            "epitope_labels_approved": "FALSE",
        })

    if index % 25 == 0 or index == len(by_pdb):
        print(
            f"AUDITED_PDB {index}/{len(by_pdb)}",
            dict(counts),
            flush=True
        )

assert len(output) == 1023

with OUT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(output[0])
    )
    writer.writeheader()
    writer.writerows(output)

summary = {
    "target_token_records": len(output),
    "target_instances": len({
        r["instance"] for r in output
    }),
    "target_pdb": len(by_pdb),
    "entity_finding_counts": dict(counts),
    "pdb_errors": errors,
    "approved_labels": False,
}

SUMMARY.write_text(
    json.dumps(
        summary, ensure_ascii=False, indent=2
    ),
    encoding="utf-8"
)

print("\n===== QC-R3M-14 MIXED ANTIGEN ENTITY AUDIT =====")
print("Target Token records:", len(output))
print("Instances:", summary["target_instances"])
print("PDB:", summary["target_pdb"])

print("\nENTITY FINDINGS:")
for name, count in counts.most_common():
    print(name, count)

print("\nPDB ERRORS:")
print(json.dumps(errors, ensure_ascii=False, indent=2))

print("\nNONPROTEIN EXAMPLES:")
shown = 0
for r in output:
    if r["entity_finding"] != "NONPROTEIN_ONLY":
        continue
    print(
        r["instance"],
        "token:", r["antigen_token"],
        "type:", r["original_antigen_type"],
        "candidates:", r["candidate_details_json"][:500]
    )
    shown += 1
    if shown >= 10:
        break

print("\nSAVED:", OUT)
print("SAVED:", SUMMARY)
