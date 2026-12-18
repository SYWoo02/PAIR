#!/usr/bin/env python3
"""QC-R3M-24B-3C: Missing antigen token provenance audit.

Read-only; no chain reassignment or approval.
Python 3.8 compatible.
"""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"
SRC = ROOT / "data_curation/processed/sabdab2"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def clean(x):
    x = str(x or "").strip()
    return "" if x in ("?", ".") else x


def col(d, name):
    value = d.get(name, [])
    return value if isinstance(value, list) else [value]


def load_cif(path):
    if path.name.lower().endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def pair_columns(d, a, b):
    aa, bb = col(d, a), col(d, b)
    if len(aa) != len(bb):
        raise ValueError("CIF column mismatch: {} / {}".format(a, b))
    return zip(aa, bb)


reconciliation = [
    r for r in read(
        BASE / "60_namespace_token_reconciliation.csv"
    )
    if r["token_reconciliation_status"]
    == "AUTH_TOKEN_SET_MISMATCH"
]
assert len(reconciliation) == 12

manifest = {
    r["instance"]: r
    for r in read(BASE / "53_antigen_expansion_manifest.csv")
}

ag_mapping = defaultdict(lambda: defaultdict(Counter))
for r in read(SRC / "sabdab2_full_antigen_residue_mapping.csv"):
    if r["instance"] in {
        x["instance"] for x in reconciliation
    }:
        ag_mapping[r["instance"]][
            clean(r["original_auth_chain"])
        ][clean(r["mapping_status"])] += 1

by_path = defaultdict(list)
for r in reconciliation:
    path = Path(manifest[r["instance"]]["source_structure_path"])
    if not path.is_absolute():
        path = ROOT / path
    by_path[path].append(r)

results = []
errors = []

for path, instances in sorted(by_path.items()):
    try:
        d = load_cif(path)

        label_entity = {
            clean(a): clean(e)
            for a, e in pair_columns(
                d, "_struct_asym.id",
                "_struct_asym.entity_id"
            )
        }

        entity_types = {
            clean(e): clean(t)
            for e, t in pair_columns(
                d, "_entity.id", "_entity.type"
            )
        }

        polymer_types = {
            clean(e): clean(t)
            for e, t in pair_columns(
                d, "_entity_poly.entity_id",
                "_entity_poly.type"
            )
        }

        atom_auth_to_label = defaultdict(set)
        atom_counts = Counter()

        for label, auth in pair_columns(
            d, "_atom_site.label_asym_id",
            "_atom_site.auth_asym_id"
        ):
            label, auth = clean(label), clean(auth)
            if label and auth:
                atom_auth_to_label[auth].add(label)
                atom_counts[label] += 1

        # Supplement atom-site auth/label with polymer
        # scheme, useful when a polymer chain has
        # missing or incomplete atom coordinates.
        scheme_auth_to_label = defaultdict(set)

        scheme_asym = col(
            d, "_pdbx_poly_seq_scheme.asym_id"
        )
        scheme_auth = col(
            d, "_pdbx_poly_seq_scheme.pdb_strand_id"
        )

        if scheme_asym and scheme_auth:
            if len(scheme_asym) != len(scheme_auth):
                raise ValueError("Polymer scheme length mismatch")

            for label, auth in zip(scheme_asym, scheme_auth):
                label, auth = clean(label), clean(auth)
                if label and auth:
                    scheme_auth_to_label[auth].add(label)

        for record in instances:
            inst = record["instance"]
            missing_tokens = [
                x for x in record[
                    "unmatched_original_tokens"
                ].split("|") if x
            ]

            for token in missing_tokens:
                atom_labels = atom_auth_to_label.get(token, set())
                scheme_labels = scheme_auth_to_label.get(token, set())

                labels = atom_labels | scheme_labels
                entities = {
                    label_entity[l]
                    for l in labels
                    if l in label_entity
                }

                type_values = {
                    polymer_types.get(e, "")
                    for e in entities
                }

                if not labels:
                    finding = "AUTH_TOKEN_NOT_LOCATED"
                elif len(labels) > 1:
                    finding = "MULTIPLE_LABEL_CHAIN_REVIEW"
                elif any(
                    t.lower().startswith("polypeptide")
                    for t in type_values
                ):
                    finding = "PROTEIN_COMPONENT_MISSING"
                elif any(
                    entity_types.get(e, "") == "non-polymer"
                    for e in entities
                ):
                    finding = "NONPOLYMER_COMPONENT_REVIEW"
                elif type_values:
                    finding = "OTHER_POLYMER_OR_ENTITY_REVIEW"
                else:
                    finding = "ENTITY_TYPE_UNRESOLVED"

                results.append({
                    "instance": inst,
                    "pdb_id": record["pdb_id"],
                    "missing_original_auth_token": token,
                    "label_chains_from_atom_site":
                        "|".join(sorted(atom_labels)),
                    "label_chains_from_poly_scheme":
                        "|".join(sorted(scheme_labels)),
                    "candidate_label_chains":
                        "|".join(sorted(labels)),
                    "entity_ids":
                        "|".join(sorted(entities)),
                    "entity_types":
                        "|".join(sorted(
                            entity_types.get(e, "")
                            for e in entities
                        )),
                    "polymer_types":
                        "|".join(sorted(type_values)),
                    "atom_site_record_count": sum(
                        atom_counts[l] for l in labels
                    ),
                    "mapping_statuses_for_auth_token":
                        json.dumps(
                            dict(ag_mapping[inst].get(token, {})),
                            sort_keys=True
                        ),
                    "provenance_finding": finding,
                    "token_restored": "FALSE",
                    "partner_approved": "FALSE",
                    "training_eligible": "FALSE",
                })

    except Exception as exc:
        for r in instances:
            errors.append({
                "instance": r["instance"],
                "pdb_id": r["pdb_id"],
                "path": str(path),
                "error": "{}: {}".format(
                    type(exc).__name__, str(exc)
                )[:500],
            })

assert len(results) + len(errors) >= 12

out = BASE / "61_missing_antigen_token_provenance.csv"
err_out = BASE / "61_missing_antigen_token_errors.csv"
summary_out = BASE / "61_missing_antigen_token_summary.json"

fields = [
    "instance", "pdb_id", "missing_original_auth_token",
    "label_chains_from_atom_site",
    "label_chains_from_poly_scheme",
    "candidate_label_chains", "entity_ids",
    "entity_types", "polymer_types",
    "atom_site_record_count",
    "mapping_statuses_for_auth_token",
    "provenance_finding",
    "token_restored", "partner_approved",
    "training_eligible",
]

write(out, results, fields)
write(err_out, errors, ["instance", "pdb_id", "path", "error"])

counts = Counter(r["provenance_finding"] for r in results)

summary = {
    "audit": "QC-R3M-24B-3C",
    "target_instances": 12,
    "target_unique_pdb": len({
        r["pdb_id"] for r in reconciliation
    }),
    "missing_token_records": len(results),
    "error_instances": len(errors),
    "findings": dict(counts),
    "training_eligible": 0,
}

summary_out.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("===== QC-R3M-24B-3C MISSING TOKEN AUDIT =====")
print("Target instances:", 12)
print("Unique PDB:", summary["target_unique_pdb"])
print("Missing token records:", len(results))
print("Errors:", len(errors))

print("\nPROVENANCE FINDINGS:")
for key, n in counts.most_common():
    print(key, n)

print("\nTOKEN DETAILS:")
for r in results:
    print(
        r["instance"],
        "missing:", r["missing_original_auth_token"],
        "labels:", r["candidate_label_chains"],
        "entities:", r["entity_ids"],
        "types:", r["polymer_types"],
        "atoms:", r["atom_site_record_count"],
        "finding:", r["provenance_finding"]
    )

print("\nSAVED:", out)
print("SAVED:", err_out)
print("SAVED:", summary_out)
print("TRAINING APPROVAL CHANGES: NONE")
