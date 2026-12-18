#!/usr/bin/env python3
"""
QC-R3M-25C: Full expansion geometry QC.

1584 expansion instances, 938 unique PDB.
First model; mmCIF label namespace;
positive-occupancy finite heavy atoms;
one selected altloc per residue.

Distances: 4, 5, 6 Angstrom.

This is a geometry candidate audit, NOT partner approval.
Python 3.8 compatible. data_curation is read-only.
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

MANIFEST = BASE / "53_antigen_expansion_manifest.csv"

NB_MAPPING = SRC / "sabdab2_full_nanobody_residue_mapping.csv"
AG_MAPPING = SRC / "sabdab2_full_antigen_residue_mapping.csv"

OUT_SUMMARY = BASE / "67_expansion_geometry_summary.csv"
OUT_PAIRS = BASE / "67_expansion_contact_pairs_5A.csv"
OUT_AUDIT = BASE / "67_expansion_geometry_audit.json"
OUT_ERRORS = BASE / "67_expansion_geometry_errors.csv"

THRESHOLDS = (4.0, 5.0, 6.0)

SUMMARY_FIELDS = [
    "instance", "pdb_id", "expansion_qc_group",
    "source_structure_path",
    "nb_mapped_keys", "ag_mapped_keys",
    "nb_observed_keys", "ag_observed_keys",
    "nb_missing_mapped_keys", "ag_missing_mapped_keys",
    "nb_coordinate_coverage", "ag_coordinate_coverage",
    "nb_selected_heavy_atoms", "ag_selected_heavy_atoms",
    "nb_altloc_residues", "ag_altloc_residues",
    "contact_pairs_4A", "contact_pairs_5A", "contact_pairs_6A",
    "nb_contact_residues_5A", "ag_contact_residues_5A",
    "min_interatomic_distance",
    "geometry_status",
    "mapping_policy", "geometry_policy",
    "biological_partner_approved", "training_eligible",
]

PAIR_FIELDS = [
    "instance", "pdb_id",
    "nb_label_chain", "nb_label_seq_id",
    "ag_label_chain", "ag_label_seq_id",
    "min_heavy_atom_distance_A",
    "contact_threshold_A",
]


def clean(x):
    x = str(x if x is not None else "").strip()
    return "" if x in ("", ".", "?") else x


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def col(d, key, n=None, default=""):
    value = d.get(key, [])
    if not isinstance(value, list):
        value = [value]
    if n is not None:
        if not value:
            return [default] * n
        if len(value) != n:
            raise ValueError(
                "Length mismatch {}: {} != {}".format(
                    key, len(value), n
                )
            )
    return value


def load_cif(path):
    if str(path).lower().endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def structure_path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def mapping_keys(path, instances):
    """Keep only explicitly MAPPED residue coordinate keys."""
    result = defaultdict(set)
    status_counts = defaultdict(Counter)

    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            inst = r["instance"]
            if inst not in instances:
                continue

            status = clean(r["mapping_status"])
            status_counts[inst][status] += 1

            if status != "MAPPED":
                continue

            label = clean(r["original_label_chain"])
            seq = clean(r["original_label_seq_id"])

            # Keep malformed MAPPED records as failures,
            # rather than silently losing them.
            if not label or not seq:
                raise RuntimeError(
                    "MAPPED residue missing coordinate key: "
                    + inst
                )

            result[inst].add((label, seq))

    return result, status_counts


def atom_index(d):
    """
    Index valid heavy atoms in the first model by
    (label_asym_id, label_seq_id).

    Select one nonblank altloc per residue according to
    summed occupancy; keep blank-altloc atoms.

    Note: an independent implementation of the QC
    selection policy, not a byte-identical reproduction
    of the earlier geometry script.
    """
    mandatory = [
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.label_atom_id",
        "_atom_site.type_symbol",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
    ]

    arrays = [col(d, k) for k in mandatory]
    lengths = {len(v) for v in arrays}

    if len(lengths) != 1:
        raise ValueError("Mandatory atom_site column mismatch")

    n = len(arrays[0])

    labels, seqs, atomnames, elements = arrays[:4]
    xx, yy, zz, occs = arrays[4:]

    models = col(
        d, "_atom_site.pdbx_PDB_model_num", n, "1"
    )
    alts = col(
        d, "_atom_site.label_alt_id", n, "."
    )

    first_model = clean(models[0]) if n else "1"

    candidates = defaultdict(list)

    for i in range(n):
        if clean(models[i]) != first_model:
            continue

        label = clean(labels[i])
        seq = clean(seqs[i])
        name = clean(atomnames[i])
        element = clean(elements[i]).upper()

        if not label or not seq or not name:
            continue

        if element in ("H", "D", ""):
            continue

        try:
            xyz = np.array([
                float(xx[i]), float(yy[i]), float(zz[i])
            ], dtype=np.float64)
            occupancy = float(occs[i])
        except (ValueError, TypeError):
            continue

        if not np.isfinite(xyz).all():
            continue

        if not math.isfinite(occupancy) or occupancy <= 0:
            continue

        alt = clean(alts[i])

        candidates[(label, seq)].append(
            (name, alt, occupancy, xyz)
        )

    positions = {}
    altloc_keys = set()

    for key, rows in candidates.items():
        scores = defaultdict(float)

        for name, alt, occupancy, xyz in rows:
            if alt:
                scores[alt] += occupancy

        if scores:
            altloc_keys.add(key)
            best_alt = sorted(
                scores,
                key=lambda a: (-scores[a], a)
            )[0]
        else:
            best_alt = ""

        # Avoid duplicate atom names across blank and
        # selected-alt records.
        selected = {}

        for name, alt, occupancy, xyz in rows:
            if alt and alt != best_alt:
                continue

            old = selected.get(name)

            # Prioritize a selected named conformer over
            # a blank duplicate; use occupancy as tiebreak.
            priority = (
                int(bool(alt)),
                occupancy
            )

            if old is None or priority > old[0]:
                selected[name] = (priority, xyz)

        if selected:
            positions[key] = np.stack([
                item[1] for item in selected.values()
            ])

    return positions, altloc_keys


def prepare(keys, positions):
    observed = sorted(keys.intersection(positions))
    missing = sorted(keys - set(positions))

    blocks = []
    residue_ids = []

    for residue_id, key in enumerate(observed):
        xyz = positions[key]
        blocks.append(xyz)
        residue_ids.extend([residue_id] * len(xyz))

    if blocks:
        coords = np.concatenate(blocks, axis=0)
        ids = np.asarray(residue_ids, dtype=np.int32)
    else:
        coords = np.empty((0, 3), dtype=np.float64)
        ids = np.empty((0,), dtype=np.int32)

    return observed, missing, coords, ids


def calculate_contacts(nb_xyz, nb_ids, ag_xyz, ag_ids):
    """
    Residue pair -> minimum valid heavy-atom distance.
    Search up to 6 A and derive 4/5/6 A counts.
    """
    if len(nb_xyz) == 0 or len(ag_xyz) == 0:
        return {}, None

    nb_tree = cKDTree(nb_xyz)
    ag_tree = cKDTree(ag_xyz)

    neighbors = nb_tree.query_ball_tree(
        ag_tree, r=6.0
    )

    pair_min = {}

    for ni, matches in enumerate(neighbors):
        if not matches:
            continue

        nres = int(nb_ids[ni])

        for ai in matches:
            ares = int(ag_ids[ai])
            pair = (nres, ares)

            diff = nb_xyz[ni] - ag_xyz[ai]
            distance = float(np.sqrt(np.dot(diff, diff)))

            if pair not in pair_min or distance < pair_min[pair]:
                pair_min[pair] = distance

    # True minimum distance regardless of the 6 A cutoff.
    nearest, _ = ag_tree.query(nb_xyz, k=1)
    global_min = float(np.min(nearest))

    return pair_min, global_min


manifest_rows = read_csv(MANIFEST)

manifest = {}
for r in manifest_rows:
    inst = r["instance"]
    if inst in manifest:
        raise RuntimeError("Duplicate instance: " + inst)
    manifest[inst] = r

assert len(manifest) == 1584, len(manifest)

target = set(manifest)

nb_keys, nb_status = mapping_keys(NB_MAPPING, target)
ag_keys, ag_status = mapping_keys(AG_MAPPING, target)

by_path = defaultdict(list)

for inst, row in manifest.items():
    if "source_structure_path" not in row:
        raise RuntimeError(
            "Missing source_structure_path column"
        )

    path = structure_path(row["source_structure_path"])
    by_path[path].append(inst)


status_counter = Counter()
errors = []
completed = set()

total_contacts_5a = 0

with OUT_SUMMARY.open("w", encoding="utf-8", newline="") as sf, \
     OUT_PAIRS.open("w", encoding="utf-8", newline="") as pf:
    summary_writer = csv.DictWriter(
        sf, fieldnames=SUMMARY_FIELDS
    )
    pair_writer = csv.DictWriter(
        pf, fieldnames=PAIR_FIELDS
    )

    summary_writer.writeheader()
    pair_writer.writeheader()

    for path, instances in sorted(
        by_path.items(), key=lambda x: str(x[0])
    ):
        try:
            d = load_cif(path)
            positions, altloc_keys = atom_index(d)

        except Exception as exc:
            for inst in instances:
                errors.append({
                    "instance": inst,
                    "pdb_id": manifest[inst]["pdb_id"],
                    "stage": "STRUCTURE_LOAD",
                    "error": "{}: {}".format(
                        type(exc).__name__, exc
                    )[:500],
                })
            continue

        for inst in sorted(instances):
            try:
                nk = nb_keys.get(inst, set())
                ak = ag_keys.get(inst, set())

                nobs, nmiss, nxyz, nids = prepare(
                    nk, positions
                )
                aobs, amiss, axyz, aids = prepare(
                    ak, positions
                )

                pair_min, global_min = calculate_contacts(
                    nxyz, nids, axyz, aids
                )

                counts = {
                    threshold: sum(
                        dist <= threshold
                        for dist in pair_min.values()
                    )
                    for threshold in THRESHOLDS
                }

                contacts_5a = {
                    pair: dist
                    for pair, dist in pair_min.items()
                    if dist <= 5.0
                }

                if not nk:
                    status = "NO_MAPPED_NB_KEYS"
                elif not ak:
                    status = "NO_MAPPED_AG_KEYS"
                elif not nobs:
                    status = "NO_VALID_NB_ATOMS"
                elif not aobs:
                    status = "NO_VALID_AG_ATOMS"
                elif nmiss or amiss:
                    status = "MAPPED_COORDINATE_GAP_REVIEW"
                elif counts[5.0] == 0:
                    status = "NO_5A_CONTACT_REVIEW"
                else:
                    status = "CONTACT_FOUND_CANDIDATE"

                for (ni, ai), dist in sorted(
                    contacts_5a.items()
                ):
                    nl, ns = nobs[ni]
                    al, ass = aobs[ai]

                    pair_writer.writerow({
                        "instance": inst,
                        "pdb_id": manifest[inst]["pdb_id"],
                        "nb_label_chain": nl,
                        "nb_label_seq_id": ns,
                        "ag_label_chain": al,
                        "ag_label_seq_id": ass,
                        "min_heavy_atom_distance_A":
                            round(dist, 6),
                        "contact_threshold_A": 5.0,
                    })

                group = manifest[inst].get(
                    "qc_priority", ""
                )

                summary_writer.writerow({
                    "instance": inst,
                    "pdb_id": manifest[inst]["pdb_id"],
                    "expansion_qc_group": group,
                    "source_structure_path": str(path),
                    "nb_mapped_keys": len(nk),
                    "ag_mapped_keys": len(ak),
                    "nb_observed_keys": len(nobs),
                    "ag_observed_keys": len(aobs),
                    "nb_missing_mapped_keys": len(nmiss),
                    "ag_missing_mapped_keys": len(amiss),
                    "nb_coordinate_coverage":
                        round(len(nobs) / len(nk), 6)
                        if nk else 0,
                    "ag_coordinate_coverage":
                        round(len(aobs) / len(ak), 6)
                        if ak else 0,
                    "nb_selected_heavy_atoms": len(nxyz),
                    "ag_selected_heavy_atoms": len(axyz),
                    "nb_altloc_residues":
                        len(set(nobs) & altloc_keys),
                    "ag_altloc_residues":
                        len(set(aobs) & altloc_keys),
                    "contact_pairs_4A": counts[4.0],
                    "contact_pairs_5A": counts[5.0],
                    "contact_pairs_6A": counts[6.0],
                    "nb_contact_residues_5A": len({
                        p[0] for p in contacts_5a
                    }),
                    "ag_contact_residues_5A": len({
                        p[1] for p in contacts_5a
                    }),
                    "min_interatomic_distance":
                        round(global_min, 6)
                        if global_min is not None else "",
                    "geometry_status": status,
                    "mapping_policy": "MAPPED_ONLY",
                    "geometry_policy":
                        "FIRST_MODEL_POSITIVE_OCC_HEAVY_ALTLOC_SELECTED",
                    "biological_partner_approved": "FALSE",
                    "training_eligible": "FALSE",
                })

                status_counter[status] += 1
                total_contacts_5a += len(contacts_5a)
                completed.add(inst)

            except Exception as exc:
                errors.append({
                    "instance": inst,
                    "pdb_id": manifest[inst]["pdb_id"],
                    "stage": "INSTANCE_GEOMETRY",
                    "error": "{}: {}".format(
                        type(exc).__name__, exc
                    )[:500],
                })

        if len(completed) and (
            len(completed) % 100 < len(instances)
        ):
            print(
                "PROCESSED",
                len(completed), "/", len(manifest),
                "ERRORS", len(errors),
                flush=True
            )

error_fields = ["instance", "pdb_id", "stage", "error"]

with OUT_ERRORS.open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=error_fields
    )
    writer.writeheader()
    writer.writerows(errors)

if len(completed) + len(errors) != 1584:
    raise RuntimeError(
        "Accounting mismatch: completed={} errors={}"
        .format(len(completed), len(errors))
    )

audit = {
    "audit": "QC-R3M-25C",
    "target_instances": 1584,
    "target_unique_pdb": len({
        r["pdb_id"] for r in manifest.values()
    }),
    "completed_instances": len(completed),
    "error_instances": len(errors),
    "geometry_status_counts": dict(status_counter),
    "total_contact_pairs_5A": total_contacts_5a,
    "mapping_policy": "MAPPED_ONLY",
    "component_identity_recovery": False,
    "independent_geometry_policy_regression":
        "PENDING",
    "biological_partner_approvals": 0,
    "training_approvals": 0,
}

OUT_AUDIT.write_text(
    json.dumps(audit, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n===== QC-R3M-25C EXPANSION FULL GEOMETRY =====")
print("Target instances:", 1584)
print("Unique PDB:", audit["target_unique_pdb"])
print("Completed:", len(completed))
print("Errors:", len(errors))

print("\nGEOMETRY STATUS:")
for key, count in status_counter.most_common():
    print(key, count)

print("\nTotal 5A residue contact pairs:", total_contacts_5a)

print("\nSAVED:", OUT_SUMMARY)
print("SAVED:", OUT_PAIRS)
print("SAVED:", OUT_AUDIT)
print("SAVED:", OUT_ERRORS)
print("TRAINING APPROVAL CHANGES: NONE")
