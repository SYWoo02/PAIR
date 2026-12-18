#!/usr/bin/env python3
"""QC-R3M-24B-3A: Namespace Chain/Entity inventory.

Scope: 683 NAMESPACE_CONFLICT_REVIEW instances.
No contact calculation, chain reassignment, or approvals.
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
GROUP = "NAMESPACE_CONFLICT_REVIEW"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def clean(value):
    x = str(value or "").strip()
    return "" if x in ("?", ".") else x


def values(d, name):
    v = d.get(name, [])
    return v if isinstance(v, list) else [v]


def load_cif(path):
    if path.name.lower().endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def path_for(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


manifest_rows = [
    r for r in read(BASE / "53_antigen_expansion_manifest.csv")
    if r["qc_priority"] == GROUP
]
manifest = {r["instance"]: r for r in manifest_rows}

assert len(manifest_rows) == 683
assert len(manifest) == 683

# Read only mapped antigen residues for selected instances.
ag_mapping = defaultdict(list)
mapping_status = defaultdict(Counter)

with (SRC / "sabdab2_full_antigen_residue_mapping.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    for r in csv.DictReader(f):
        inst = r["instance"]
        if inst not in manifest:
            continue

        status = clean(r["mapping_status"])
        mapping_status[inst][status] += 1

        if status == "MAPPED":
            ag_mapping[inst].append(r)

# Original per-instance annotation is retained as evidence.
source_info = {
    r["instance"]: r
    for r in read(SRC / "sabdab2_full_instance_mapping.csv")
    if r["instance"] in manifest
}

by_path = defaultdict(list)
for inst, row in manifest.items():
    by_path[path_for(row["source_structure_path"])].append(inst)

instance_results = []
chain_results = []
errors = []

for path, instances in sorted(
    by_path.items(), key=lambda x: str(x[0])
):
    try:
        cif = load_cif(path)

        # Authoritative label chain -> entity relation.
        asym_ids = values(cif, "_struct_asym.id")
        entity_ids = values(cif, "_struct_asym.entity_id")

        if len(asym_ids) != len(entity_ids):
            raise ValueError("struct_asym column mismatch")

        label_entity = {
            clean(a): clean(e)
            for a, e in zip(asym_ids, entity_ids)
        }

        # Polymer entity identity; distinguish proteins.
        poly_entities = values(cif, "_entity_poly.entity_id")
        poly_types = values(cif, "_entity_poly.type")

        if len(poly_entities) != len(poly_types):
            raise ValueError("entity_poly column mismatch")

        entity_type = {
            clean(e): clean(t)
            for e, t in zip(poly_entities, poly_types)
        }

        # Atom-site relation: label chain -> author chain IDs.
        atom_labels = values(cif, "_atom_site.label_asym_id")
        atom_auths = values(cif, "_atom_site.auth_asym_id")

        if len(atom_labels) != len(atom_auths):
            raise ValueError("atom_site column mismatch")

        label_auth = defaultdict(set)
        atom_count = Counter()

        for label, auth in zip(atom_labels, atom_auths):
            label = clean(label)
            auth = clean(auth)
            if label:
                atom_count[label] += 1
                if auth:
                    label_auth[label].add(auth)

        # Protein polymer label chains only.
        protein_labels = {
            label for label, entity in label_entity.items()
            if entity_type.get(entity, "").lower().startswith(
                "polypeptide"
            )
        }

        entity_copies = defaultdict(set)
        auth_copies = defaultdict(set)

        for label in protein_labels:
            entity_copies[label_entity[label]].add(label)
            for auth in label_auth.get(label, set()):
                auth_copies[auth].add(label)

        for inst in sorted(instances):
            mapped_rows = ag_mapping.get(inst, [])
            mapped_labels = {
                clean(r["original_label_chain"])
                for r in mapped_rows
                if clean(r["original_label_chain"])
            }

            mapped_entities = {
                clean(r["original_entity_id"])
                for r in mapped_rows
                if clean(r["original_entity_id"])
            }

            missing_labels = mapped_labels - set(label_entity)
            nonprotein_labels = mapped_labels - protein_labels

            inconsistent_entities = {
                l for l in mapped_labels
                if l in label_entity and mapped_entities
                and label_entity[l] not in mapped_entities
            }

            same_entity = set()
            same_auth = set()
            mapped_auths = set()

            for label in mapped_labels:
                entity = label_entity.get(label, "")
                auths = label_auth.get(label, set())
                mapped_auths.update(auths)

                if entity:
                    same_entity.update(
                        entity_copies.get(entity, set())
                    )
                for auth in auths:
                    same_auth.update(
                        auth_copies.get(auth, set())
                    )

            same_entity -= mapped_labels
            same_auth -= mapped_labels

            # Structural evidence triage, not partner approval.
            if not mapped_labels:
                status = "NO_MAPPED_AG_LABEL"
            elif missing_labels:
                status = "MAPPED_LABEL_ABSENT_FROM_CIF"
            elif nonprotein_labels:
                status = "NONPROTEIN_OR_UNKNOWN_ENTITY_REVIEW"
            elif inconsistent_entities:
                status = "MAPPING_ENTITY_DISAGREEMENT_REVIEW"
            elif len(mapped_labels) > 1:
                status = "MULTICHAIN_AG_PROVENANCE_REVIEW"
            elif same_auth:
                status = "SHARED_AUTH_LABEL_AMBIGUITY_REVIEW"
            elif same_entity:
                status = "SAME_ENTITY_COPY_REVIEW"
            else:
                status = "NO_ALTERNATIVE_DETECTED_REVIEW"

            src = source_info.get(inst, {})

            instance_results.append({
                "instance": inst,
                "pdb_id": manifest[inst]["pdb_id"],
                "mapped_ag_label_chains":
                    "|".join(sorted(mapped_labels)),
                "mapped_ag_auth_chains":
                    "|".join(sorted(mapped_auths)),
                "mapped_ag_entity_ids":
                    "|".join(sorted(mapped_entities)),
                "cif_ag_entity_ids": "|".join(sorted(
                    label_entity[l] for l in mapped_labels
                    if l in label_entity
                )),
                "same_entity_other_label_chains":
                    "|".join(sorted(same_entity)),
                "same_auth_other_label_chains":
                    "|".join(sorted(same_auth)),
                "mapped_ag_residue_records": len(mapped_rows),
                "all_ag_mapping_status_counts": json.dumps(
                    dict(mapping_status[inst]),
                    sort_keys=True
                ),
                "original_antigen_tokens":
                    src.get("antigen_tokens", ""),
                "original_antigen_mapping_status":
                    src.get("antigen_mapping_status", ""),
                "namespace_inventory_status": status,
                "auth_label_conflict_resolved": "FALSE",
                "biological_partner_approved": "FALSE",
                "training_eligible": "FALSE",
            })

            for label in sorted(mapped_labels):
                entity = label_entity.get(label, "")
                auths = label_auth.get(label, set())

                chain_results.append({
                    "instance": inst,
                    "pdb_id": manifest[inst]["pdb_id"],
                    "ag_label_chain": label,
                    "ag_auth_chains": "|".join(sorted(auths)),
                    "mapping_entity_ids":
                        "|".join(sorted(mapped_entities)),
                    "cif_entity_id": entity,
                    "cif_polymer_type":
                        entity_type.get(entity, ""),
                    "atom_site_record_count":
                        atom_count.get(label, 0),
                    "other_labels_same_entity":
                        "|".join(sorted(
                            entity_copies.get(entity, set())
                            - {label}
                        )),
                    "other_labels_shared_auth":
                        "|".join(sorted(
                            set().union(*[
                                auth_copies.get(a, set())
                                for a in auths
                            ]) - {label}
                        )) if auths else "",
                })

    except Exception as exc:
        for inst in instances:
            errors.append({
                "instance": inst,
                "pdb_id": manifest[inst]["pdb_id"],
                "source_structure_path": str(path),
                "error": "{}: {}".format(
                    type(exc).__name__, str(exc)
                )[:500],
            })

out1 = BASE / "59_namespace_instance_inventory.csv"
out2 = BASE / "59_namespace_mapped_chain_inventory.csv"
out3 = BASE / "59_namespace_inventory_errors.csv"
out4 = BASE / "59_namespace_inventory_summary.json"

instance_fields = [
    "instance", "pdb_id", "mapped_ag_label_chains",
    "mapped_ag_auth_chains", "mapped_ag_entity_ids",
    "cif_ag_entity_ids", "same_entity_other_label_chains",
    "same_auth_other_label_chains",
    "mapped_ag_residue_records",
    "all_ag_mapping_status_counts",
    "original_antigen_tokens",
    "original_antigen_mapping_status",
    "namespace_inventory_status",
    "auth_label_conflict_resolved",
    "biological_partner_approved",
    "training_eligible",
]
chain_fields = [
    "instance", "pdb_id", "ag_label_chain",
    "ag_auth_chains", "mapping_entity_ids",
    "cif_entity_id", "cif_polymer_type",
    "atom_site_record_count",
    "other_labels_same_entity",
    "other_labels_shared_auth",
]
error_fields = [
    "instance", "pdb_id", "source_structure_path",
    "error",
]

write(out1, instance_results, instance_fields)
write(out2, chain_results, chain_fields)
write(out3, errors, error_fields)

counts = Counter(
    r["namespace_inventory_status"] for r in instance_results
)

summary = {
    "audit": "QC-R3M-24B-3A",
    "target_instances": 683,
    "target_unique_pdb": len({
        r["pdb_id"] for r in manifest.values()
    }),
    "processed_instances": len(instance_results),
    "error_instances": len(errors),
    "inventory_status": dict(counts),
    "instances_with_same_entity_alternative": sum(
        bool(r["same_entity_other_label_chains"])
        for r in instance_results
    ),
    "instances_with_shared_auth_alternative": sum(
        bool(r["same_auth_other_label_chains"])
        for r in instance_results
    ),
    "contact_calculated": False,
    "training_approved": 0,
}

out4.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("===== QC-R3M-24B-3A NAMESPACE INVENTORY =====")
print("Target instances:", 683)
print("Unique PDB:", summary["target_unique_pdb"])
print("Processed instances:", len(instance_results))
print("Errors:", len(errors))

print("\nINVENTORY STATUS:")
for status, n in counts.most_common():
    print(status, n)

print("\nOVERLAPPING ALTERNATIVES:")
print(
    "Same entity alternative:",
    summary["instances_with_same_entity_alternative"]
)
print(
    "Shared auth alternative:",
    summary["instances_with_shared_auth_alternative"]
)

print("\nEXAMPLE REVIEW INSTANCES:")
for r in instance_results:
    if r["namespace_inventory_status"] in (
        "SHARED_AUTH_LABEL_AMBIGUITY_REVIEW",
        "MAPPING_ENTITY_DISAGREEMENT_REVIEW",
        "MULTICHAIN_AG_PROVENANCE_REVIEW",
        "MAPPED_LABEL_ABSENT_FROM_CIF",
    ):
        print(
            r["instance"],
            r["namespace_inventory_status"],
            "label:", r["mapped_ag_label_chains"],
            "auth:", r["mapped_ag_auth_chains"],
            "entity:", r["cif_ag_entity_ids"],
            "other-auth:", r["same_auth_other_label_chains"]
        )

print("\nSAVED:", out1)
print("SAVED:", out2)
print("SAVED:", out3)
print("SAVED:", out4)
print("TRAINING APPROVAL CHANGES: NONE")
