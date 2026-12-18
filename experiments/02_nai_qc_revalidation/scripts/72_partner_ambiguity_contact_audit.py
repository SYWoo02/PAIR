#!/usr/bin/env python3
"""
QC-R3M-25E-2B: Partner ambiguity contact audit.

605 partner-ambiguous instances.
Compare mapped AG chains with same-entity alternative
protein chains using 5 A heavy-atom residue contacts.

No automatic partner switching or biological approval.
Python 3.8; data_curation read-only.
"""
import csv
import gzip
import json
import math
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"
SRC = ROOT / "data_curation/processed/sabdab2"

def clean(x):
    s = str(x if x is not None else "").strip()
    return "" if s in ("", ".", "?") else s

def read(name):
    with (BASE / name).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))

def col(data, key, n=None, default=""):
    values = data.get(key, [])
    if not isinstance(values, list):
        values = [values]
    if n is not None:
        if not values:
            return [default] * n
        if len(values) != n:
            raise ValueError("Column length mismatch: " + key)
    return values

def cif_load(path):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))

def mapped_keys(filename, targets):
    result = defaultdict(set)
    with (SRC / filename).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        for r in csv.DictReader(f):
            inst = r["instance"]
            if inst not in targets:
                continue
            if clean(r["mapping_status"]) != "MAPPED":
                continue
            label = clean(r["original_label_chain"])
            seq = clean(r["original_label_seq_id"])
            if not label or not seq:
                raise ValueError("Empty MAPPED key: " + inst)
            result[inst].add((label, seq))
    return result

def cif_atoms_and_entities(data):
    asym = col(data, "_struct_asym.id")
    entity = col(data, "_struct_asym.entity_id")
    if len(asym) != len(entity):
        raise ValueError("struct_asym mismatch")

    entity_of = {
        clean(a): clean(e)
        for a, e in zip(asym, entity)
        if clean(a) and clean(e)
    }

    poly_ids = col(data, "_entity_poly.entity_id")
    poly_types = col(data, "_entity_poly.type")
    if len(poly_ids) != len(poly_types):
        raise ValueError("entity_poly ID/type mismatch")
    protein_entities = {
        clean(entity_id)
        for entity_id, poly_type in zip(poly_ids, poly_types)
        if clean(poly_type).lower().startswith("polypeptide")
    }

    keys = [
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.label_atom_id",
        "_atom_site.type_symbol",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
    ]
    arr = [col(data, k) for k in keys]
    if len({len(x) for x in arr}) != 1:
        raise ValueError("atom_site lengths differ")

    n = len(arr[0])
    model = col(data, "_atom_site.pdbx_PDB_model_num", n, "1")
    alt = col(data, "_atom_site.label_alt_id", n, ".")
    first = clean(model[0]) if n else "1"

    raw = defaultdict(list)

    for i in range(n):
        if clean(model[i]) != first:
            continue

        label = clean(arr[0][i])
        seq = clean(arr[1][i])
        atom = clean(arr[2][i])
        element = clean(arr[3][i]).upper()

        if not label or not seq or not atom:
            continue
        if element in ("", "H", "D"):
            continue

        try:
            xyz = np.array(
                [float(arr[4][i]), float(arr[5][i]),
                 float(arr[6][i])], dtype=np.float64
            )
            occ = float(arr[7][i])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(xyz).all():
            continue
        if not math.isfinite(occ) or occ <= 0:
            continue

        raw[(label, seq)].append(
            (atom, clean(alt[i]), occ, xyz)
        )

    atoms = {}
    for key, rows in raw.items():
        scores = defaultdict(float)
        for atom, alt_id, occ, xyz in rows:
            if alt_id:
                scores[alt_id] += occ

        best = (
            sorted(scores, key=lambda a: (-scores[a], a))[0]
            if scores else ""
        )

        chosen = {}
        for atom, alt_id, occ, xyz in rows:
            if alt_id and alt_id != best:
                continue
            priority = (int(bool(alt_id)), occ)
            if (
                atom not in chosen
                or priority > chosen[atom][0]
            ):
                chosen[atom] = (priority, xyz)

        if chosen:
            atoms[key] = np.stack([
                v[1] for v in chosen.values()
            ])

    return entity_of, protein_entities, atoms

def pack(keys, atoms):
    observed = sorted(set(keys).intersection(atoms))
    if not observed:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0,), dtype=np.int32),
        )
    coords = []
    residue_ids = []
    for i, key in enumerate(observed):
        xyz = atoms[key]
        coords.append(xyz)
        residue_ids.extend([i] * len(xyz))
    return (
        np.concatenate(coords, axis=0),
        np.asarray(residue_ids, dtype=np.int32),
    )

def contact_count(n_xyz, n_ids, a_xyz, a_ids):
    if not len(n_xyz) or not len(a_xyz):
        return 0

    nt = cKDTree(n_xyz)
    at = cKDTree(a_xyz)
    neighbors = nt.query_ball_tree(at, r=5.0)

    pairs = set()
    for i, js in enumerate(neighbors):
        for j in js:
            pairs.add((int(n_ids[i]), int(a_ids[j])))
    return len(pairs)

screen = {
    r["instance"]: r for r in
    read("70_full_partner_provenance_screen.csv")
}
source = {
    r["instance"]: r for r in
    read("71_independent_partner_source_audit.csv")
}

targets = {
    inst for inst, r in source.items()
    if r["remaining_partner_ambiguity"] == "TRUE"
}
if len(targets) != 605:
    raise RuntimeError(
        "Expected 605 ambiguous instances, got {}".format(
            len(targets)
        )
    )

nb_map = mapped_keys(
    "sabdab2_full_nanobody_residue_mapping.csv",
    targets
)
ag_map = mapped_keys(
    "sabdab2_full_antigen_residue_mapping.csv",
    targets
)

by_path = defaultdict(list)
for inst in targets:
    p = Path(screen[inst]["source_structure_path"])
    if not p.is_absolute():
        p = ROOT / p
    by_path[p].append(inst)

DETAIL_FIELDS = [
    "instance", "pdb_id", "ag_label_chain",
    "entity_id", "candidate_role",
    "mapped_residue_count", "observed_residue_count",
    "contact_pairs_5A",
]
SUMMARY_FIELDS = [
    "instance", "pdb_id", "prior_partner_class",
    "token_reconciliation_status",
    "selected_ag_chains",
    "selected_total_contact_pairs_5A",
    "same_entity_alternative_count",
    "contacting_same_entity_alternatives",
    "max_alternative_contact_pairs_5A",
    "resolution_class",
    "biological_partner_approved",
    "training_eligible", "error",
]

details = []
summary = []
processed = 0

for path, instances in sorted(
    by_path.items(), key=lambda x: str(x[0])
):
    try:
        entity_of, protein_entities, atoms = (
            cif_atoms_and_entities(cif_load(path))
        )
        load_error = ""
    except Exception as exc:
        entity_of, protein_entities, atoms = {}, set(), {}
        load_error = "{}: {}".format(
            type(exc).__name__, exc
        )[:500]

    for inst in sorted(instances):
        row = screen[inst]
        selected_keys = ag_map.get(inst, set())
        selected_chains = {k[0] for k in selected_keys}
        nb_keys = nb_map.get(inst, set())
        local = []

        error = load_error
        if not error:
            try:
                n_xyz, n_ids = pack(nb_keys, atoms)

                # The selected AG is counted using its
                # mapped residue set, as in the QC audit.
                for chain in sorted(selected_chains):
                    keys = {
                        key for key in selected_keys
                        if key[0] == chain
                    }
                    a_xyz, a_ids = pack(keys, atoms)
                    c = contact_count(
                        n_xyz, n_ids, a_xyz, a_ids
                    )
                    local.append({
                        "instance": inst,
                        "pdb_id": row["pdb_id"],
                        "ag_label_chain": chain,
                        "entity_id": entity_of.get(chain, ""),
                        "candidate_role": "SELECTED_MAPPED_AG",
                        "mapped_residue_count": len(keys),
                        "observed_residue_count": sum(
                            k in atoms for k in keys
                        ),
                        "contact_pairs_5A": c,
                    })

                selected_entities = {
                    entity_of[ch] for ch in selected_chains
                    if ch in entity_of
                }

                alternatives = [
                    chain for chain, ent in entity_of.items()
                    if chain not in selected_chains
                    and ent in selected_entities
                    and ent in protein_entities
                ]

                for chain in sorted(alternatives):
                    keys = {
                        k for k in atoms if k[0] == chain
                    }
                    a_xyz, a_ids = pack(keys, atoms)
                    c = contact_count(
                        n_xyz, n_ids, a_xyz, a_ids
                    )
                    local.append({
                        "instance": inst,
                        "pdb_id": row["pdb_id"],
                        "ag_label_chain": chain,
                        "entity_id": entity_of.get(chain, ""),
                        "candidate_role":
                            "SAME_ENTITY_ALTERNATIVE",
                        "mapped_residue_count": "",
                        "observed_residue_count": len(keys),
                        "contact_pairs_5A": c,
                    })

                details.extend(local)

            except Exception as exc:
                error = "{}: {}".format(
                    type(exc).__name__, exc
                )[:500]
                local = []

        selected = [
            x for x in local
            if x["candidate_role"] == "SELECTED_MAPPED_AG"
        ]
        alternatives = [
            x for x in local
            if x["candidate_role"] == "SAME_ENTITY_ALTERNATIVE"
        ]

        selected_contacts = sum(
            x["contact_pairs_5A"] for x in selected
        )
        contacting_alts = sum(
            x["contact_pairs_5A"] > 0 for x in alternatives
        )
        max_alt = max(
            (x["contact_pairs_5A"] for x in alternatives),
            default=0
        )

        if error or not nb_keys or not selected_keys:
            resolution = "AUDIT_UNRESOLVED"
        elif row["partner_provenance_class"] == (
            "TOKEN_NAMESPACE_REVIEW"
        ):
            resolution = "TOKEN_NAMESPACE_UNRESOLVED"
        elif selected_contacts == 0 and max_alt > 0:
            resolution = "ALTERNATIVE_ONLY_CONTACT_REVIEW"
        elif contacting_alts > 0:
            resolution = "MULTIPLE_CONTACTING_COPIES_REVIEW"
        elif len(selected_chains) > 1:
            resolution = "MULTICHAIN_SELECTED_PARTNER_REVIEW"
        elif alternatives:
            resolution = "SELECTED_CONTACT_ONLY_AMONG_COPIES"
        else:
            resolution = "NO_SAME_ENTITY_ALTERNATIVE"

        summary.append({
            "instance": inst,
            "pdb_id": row["pdb_id"],
            "prior_partner_class":
                row["partner_provenance_class"],
            "token_reconciliation_status":
                row["token_reconciliation_status"],
            "selected_ag_chains":
                "|".join(sorted(selected_chains)),
            "selected_total_contact_pairs_5A":
                selected_contacts,
            "same_entity_alternative_count":
                len(alternatives),
            "contacting_same_entity_alternatives":
                contacting_alts,
            "max_alternative_contact_pairs_5A":
                max_alt,
            "resolution_class": resolution,
            "biological_partner_approved": "FALSE",
            "training_eligible": "FALSE",
            "error": error,
        })
        processed += 1

    if processed % 100 < len(instances):
        print("AUDITED", processed, "/ 605", flush=True)

if len(summary) != 605:
    raise RuntimeError("Incomplete partner audit")

out_details = BASE / "72_partner_copy_contact_details.csv"
out_summary = BASE / "72_partner_ambiguity_resolution.csv"
out_json = BASE / "72_partner_ambiguity_summary.json"

for path, rows, fields in (
    (out_details, details, DETAIL_FIELDS),
    (out_summary, summary, SUMMARY_FIELDS),
):
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

classes = Counter(
    row["resolution_class"] for row in summary
)
errors = sum(bool(row["error"]) for row in summary)

report = {
    "audit": "QC-R3M-25E-2B",
    "target_instances": 605,
    "completed_rows": len(summary),
    "errors": errors,
    "resolution_classes": dict(classes),
    "biological_partner_approvals": 0,
    "training_approvals": 0,
    "note": (
        "Contacts are structural evidence, not automatic "
        "biological partner approval."
    ),
}

out_json.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n===== QC-R3M-25E-2B PARTNER AMBIGUITY =====")
print("Target instances:", 605)
print("Completed:", len(summary))
print("Errors:", errors)

print("\nRESOLUTION CLASSES:")
for key, value in classes.most_common():
    print(key, value)

print("\nSAVED:", out_details)
print("SAVED:", out_summary)
print("SAVED:", out_json)
print("BIOLOGICAL PARTNER APPROVAL CHANGES: NONE")
print("TRAINING APPROVAL CHANGES: NONE")
