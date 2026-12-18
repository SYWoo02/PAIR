#!/usr/bin/env python3
"""PAIR-3D 03a: provisional contact and distance annotations.

Inputs:
  02d_02_canonical_residues.csv
  02d_02_canonical_atoms.csv
  02d_02_export_qc.csv
  02c_assembly_geometry_qc.csv

Outputs:
  03a_residue_distances.csv
  03a_contact_pairs_10A.csv
  03a_instance_qc.csv
  03a_summary.json

No biological partner confirmation or training label approval.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "experiments/01_nai_interface_pilot"
SOURCE = PILOT / "outputs/structure_resolution"
OUT = PILOT / "outputs/contacts"

CUTOFFS = (4.0, 5.0, 6.0, 10.0)
TOL = 1e-8


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns):
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def is_true(value):
    return str(value).upper() == "TRUE"


def group_by_pid(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["pilot_id"]].append(row)
    return result


def coordinates(rows):
    if not rows:
        raise ValueError("Empty atom set")

    xyz = np.array([
        [float(a["x_A"]),
         float(a["y_A"]),
         float(a["z_A"])]
        for a in rows
    ], dtype=np.float64)

    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite coordinates")

    return xyz


def validate_mapping(residues, atoms):
    """Prevent silent residue/atom mapping corruption."""

    index = {}
    counts = Counter()
    seen_atoms = set()

    for r in residues:
        uid = r["residue_uid"]
        if uid in index:
            raise ValueError(
                "Duplicate residue_uid: " + uid
            )
        index[uid] = r

    for a in atoms:
        uid = a["residue_uid"]

        if uid not in index:
            raise ValueError(
                "Orphan atom: " + uid
            )

        r = index[uid]

        for field in (
            "pilot_id", "role",
            "sequence_index_0base",
            "label_asym_id", "label_seq_id"
        ):
            if str(a[field]) != str(r[field]):
                raise ValueError(
                    "Atom/residue mismatch: "
                    + uid + " " + field
                )

        atom_key = (
            uid,
            a["atom_name"],
            a["auth_seq_id"],
            a["ins_code"],
        )

        if atom_key in seen_atoms:
            raise ValueError(
                "Duplicate atom identity: "
                + str(atom_key)
            )

        seen_atoms.add(atom_key)
        counts[uid] += 1

    for uid, r in index.items():
        expected = int(r["heavy_atom_count"])
        observed = counts[uid]
        mask = is_true(r["coordinate_mask"])

        if expected != observed:
            raise ValueError(
                "Atom count mismatch: " + uid
            )

        if mask != (observed > 0):
            raise ValueError(
                "Coordinate mask mismatch: " + uid
            )

    return index


def nearest_residue_distances(
    source_atoms, target_atoms
):
    """Exact minimum from each source residue to partner."""

    target_xyz = coordinates(target_atoms)
    source_xyz = coordinates(source_atoms)

    tree = cKDTree(target_xyz)

    distances, _ = tree.query(
        source_xyz, k=1, eps=0
    )

    result = {}

    for atom, distance in zip(
        source_atoms, distances
    ):
        uid = atom["residue_uid"]
        distance = float(distance)

        result[uid] = min(
            result.get(uid, float("inf")),
            distance,
        )

    return result


def enumerate_close_residue_pairs(
    nb_atoms, ag_atoms, radius=10.0
):
    """Exact min for residue pairs with any atoms <= radius."""

    nb_xyz = coordinates(nb_atoms)
    ag_xyz = coordinates(ag_atoms)

    ag_tree = cKDTree(ag_xyz)
    neighbors = ag_tree.query_ball_point(
        nb_xyz, r=radius + TOL
    )

    minimum = {}

    for i, matches in enumerate(neighbors):
        if not matches:
            continue

        uid_nb = nb_atoms[i]["residue_uid"]

        for j in matches:
            uid_ag = ag_atoms[j]["residue_uid"]

            key = (uid_nb, uid_ag)

            d = float(np.linalg.norm(
                nb_xyz[i] - ag_xyz[j]
            ))

            if key not in minimum or d < minimum[key]:
                minimum[key] = d

    return minimum


def independent_minimum(
    nb_atoms, ag_atoms, batch=128
):
    """Independent brute-force global minimum for QC."""

    A = coordinates(nb_atoms)
    B = coordinates(ag_atoms)

    minimum = float("inf")

    for start in range(0, len(A), batch):
        block = A[start:start + batch]

        squared = np.sum(
            (block[:, None, :] - B[None, :, :]) ** 2,
            axis=2,
        )

        minimum = min(
            minimum,
            float(np.sqrt(np.min(squared))),
        )

    return minimum


def fmt(value):
    if value is None:
        return ""
    return "{:.6f}".format(float(value))


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    residues = read_csv(
        SOURCE / "02d_02_canonical_residues.csv"
    )
    atoms = read_csv(
        SOURCE / "02d_02_canonical_atoms.csv"
    )
    export_qc = read_csv(
        SOURCE / "02d_02_export_qc.csv"
    )
    geometry = read_csv(
        SOURCE / "02c_assembly_geometry_qc.csv"
    )

    validate_mapping(residues, atoms)

    residues_by_pid = group_by_pid(residues)
    atoms_by_pid = group_by_pid(atoms)
    geometry_by_pid = group_by_pid(geometry)

    residue_output = []
    pair_output = []
    qc_output = []

    for export in export_qc:
        pid = export["pilot_id"]

        qc = {
            "pilot_id": pid,
            "source_dataset": export["source_dataset"],
            "status": "NOT_COMPUTED",
            "label_valid": "FALSE",
            "biological_partner_confirmed":
                "NOT_ASSESSED",
        }

        if export["export_status"] != (
            "EXPORTED_PROVISIONAL"
        ):
            qc["status"] = "SOURCE_EXPORT_REVIEW"
            qc_output.append(qc)
            print(pid, qc["status"])
            continue

        local_residue_rows = []
        local_pair_rows = []

        try:
            rr = residues_by_pid[pid]
            aa = atoms_by_pid[pid]

            if not rr or not aa:
                raise ValueError(
                    "Missing canonical records"
                )

            nb_residues = [
                r for r in rr if r["role"] == "NB"
            ]
            ag_residues = [
                r for r in rr if r["role"] == "AG"
            ]

            nb_atoms = [
                a for a in aa if a["role"] == "NB"
            ]
            ag_atoms = [
                a for a in aa if a["role"] == "AG"
            ]

            if (
                not nb_residues
                or not ag_residues
                or not nb_atoms
                or not ag_atoms
            ):
                raise ValueError(
                    "Missing NB/AG partner"
                )

            # Global nearest partner distance for every
            # residue that has coordinates.
            nb_distance = nearest_residue_distances(
                nb_atoms, ag_atoms
            )
            ag_distance = nearest_residue_distances(
                ag_atoms, nb_atoms
            )

            distances = {
                **nb_distance,
                **ag_distance,
            }

            # Exact pair minima for all residue pairs
            # with at least one heavy-atom distance <= 10A.
            close_pairs = enumerate_close_residue_pairs(
                nb_atoms, ag_atoms, radius=10.0
            )

            contact_count = {
                cutoff: Counter()
                for cutoff in CUTOFFS
            }

            pair_totals = Counter()

            for (nb_uid, ag_uid), distance in sorted(
                close_pairs.items()
            ):
                flags = {
                    c: int(distance <= c)
                    for c in CUTOFFS
                }

                for cutoff, flag in flags.items():
                    if flag:
                        contact_count[cutoff][nb_uid] += 1
                        contact_count[cutoff][ag_uid] += 1
                        pair_totals[cutoff] += 1

                local_pair_rows.append({
                    "pilot_id": pid,
                    "nb_residue_uid": nb_uid,
                    "ag_residue_uid": ag_uid,
                    "min_heavy_distance_A": fmt(distance),
                    "contact_4a": flags[4.0],
                    "contact_5a": flags[5.0],
                    "contact_6a": flags[6.0],
                    "proximity_10a": flags[10.0],
                    "annotation_status":
                        "PROVISIONAL_GEOMETRY",
                    "label_valid": "FALSE",
                })

            for residue in rr:
                uid = residue["residue_uid"]
                present = is_true(
                    residue["coordinate_mask"]
                )

                distance = distances.get(uid)

                if present and distance is None:
                    raise ValueError(
                        "No partner distance: " + uid
                    )

                if not present and distance is not None:
                    raise ValueError(
                        "Missing residue has distance"
                    )

                local_residue_rows.append({
                    "pilot_id": pid,
                    "residue_uid": uid,
                    "role": residue["role"],
                    "sequence_index_0base":
                        residue["sequence_index_0base"],
                    "amino_acid": residue["amino_acid"],
                    "coordinate_mask":
                        residue["coordinate_mask"],
                    "min_partner_distance_A":
                        fmt(distance),
                    "contact_pairs_4a": (
                        contact_count[4.0][uid]
                        if present else ""
                    ),
                    "contact_pairs_5a": (
                        contact_count[5.0][uid]
                        if present else ""
                    ),
                    "contact_pairs_6a": (
                        contact_count[6.0][uid]
                        if present else ""
                    ),
                    "partner_pairs_10a": (
                        contact_count[10.0][uid]
                        if present else ""
                    ),
                    "provisional_interface_5a": (
                        int(distance <= 5.0)
                        if present else ""
                    ),
                    "annotation_status": (
                        "PROVISIONAL_GEOMETRY"
                        if present else
                        "NOT_OBSERVED"
                    ),
                    "label_valid": "FALSE",
                })

            kd_min = min(nb_distance.values())
            brute_min = independent_minimum(
                nb_atoms, ag_atoms
            )
            difference = abs(kd_min - brute_min)

            if difference > 1e-5:
                raise ValueError(
                    "KDTree/brute-force disagreement "
                    + fmt(difference)
                )

            if close_pairs:
                close_min = min(close_pairs.values())
                if abs(close_min - kd_min) > 1e-5:
                    raise ValueError(
                        "Pair/global distance mismatch"
                    )
            elif kd_min <= 10.0:
                raise ValueError(
                    "Missing pair within 10A"
                )

            qc.update({
                "nb_residues": len(nb_residues),
                "ag_residues": len(ag_residues),
                "nb_heavy_atoms": len(nb_atoms),
                "ag_heavy_atoms": len(ag_atoms),
                "observed_nb_residues":
                    len(nb_distance),
                "observed_ag_residues":
                    len(ag_distance),
                "global_min_distance_A":
                    fmt(kd_min),
                "bruteforce_min_distance_A":
                    fmt(brute_min),
                "kd_bruteforce_abs_diff_A":
                    fmt(difference),
                "contact_pairs_4a":
                    pair_totals[4.0],
                "contact_pairs_5a":
                    pair_totals[5.0],
                "contact_pairs_6a":
                    pair_totals[6.0],
                "partner_pairs_10a":
                    pair_totals[10.0],
                "nb_interface_residues_5a":
                    sum(
                        contact_count[5.0][
                            r["residue_uid"]
                        ] > 0
                        for r in nb_residues
                    ),
                "ag_interface_residues_5a":
                    sum(
                        contact_count[5.0][
                            r["residue_uid"]
                        ] > 0
                        for r in ag_residues
                    ),
            })

            original = geometry_by_pid.get(pid, [])

            if len(original) != 1:
                raise ValueError(
                    "Missing/ambiguous geometry QC"
                )

            ref = original[0].get(
                "assembly_min_distance_A", ""
            )

            if ref:
                ref = float(ref)
                diff = abs(ref - kd_min)

                # Earlier geometry used full observed
                # chains, whereas canonical export excludes
                # out-of-scope residues.
                excluded = (
                    int(export.get(
                        "nb_extra_excluded") or 0)
                    + int(export.get(
                        "ag_extra_excluded") or 0)
                )

                qc["previous_assembly_min_A"] = fmt(ref)
                qc["previous_abs_diff_A"] = fmt(diff)
                qc["excluded_extra_residues"] = excluded

                if diff <= 0.01:
                    qc["previous_geometry_comparison"] = (
                        "WITHIN_0.01A"
                    )
                elif excluded > 0:
                    qc["previous_geometry_comparison"] = (
                        "DIFFERENT_RESIDUE_SCOPE_REVIEW"
                    )
                else:
                    qc["previous_geometry_comparison"] = (
                        "DISTANCE_MISMATCH_REVIEW"
                    )

            qc["status"] = (
                "CONTACT_BOUNDARY_REVIEW"
                if pair_totals[5.0] == 0
                else "ANNOTATED_PROVISIONAL"
            )

            residue_output.extend(local_residue_rows)
            pair_output.extend(local_pair_rows)

        except Exception as exc:
            qc["status"] = "ERROR"
            qc["error"] = (
                type(exc).__name__ + ": " + str(exc)
            )

        qc_output.append(qc)

        print(
            pid,
            qc["status"],
            "min=", qc.get(
                "global_min_distance_A", "-"
            ),
            "pairs5=", qc.get(
                "contact_pairs_5a", "-"
            ),
            "QC=", qc.get(
                "previous_geometry_comparison", "-"
            ),
        )

    write_csv(
        OUT / "03a_residue_distances.csv",
        residue_output,
        [
            "pilot_id", "residue_uid", "role",
            "sequence_index_0base", "amino_acid",
            "coordinate_mask", "min_partner_distance_A",
            "contact_pairs_4a", "contact_pairs_5a",
            "contact_pairs_6a", "partner_pairs_10a",
            "provisional_interface_5a",
            "annotation_status", "label_valid",
        ],
    )

    write_csv(
        OUT / "03a_contact_pairs_10A.csv",
        pair_output,
        [
            "pilot_id", "nb_residue_uid", "ag_residue_uid",
            "min_heavy_distance_A",
            "contact_4a", "contact_5a",
            "contact_6a", "proximity_10a",
            "annotation_status", "label_valid",
        ],
    )

    qc_fields = [
        "pilot_id", "source_dataset", "status",
        "nb_residues", "ag_residues",
        "nb_heavy_atoms", "ag_heavy_atoms",
        "observed_nb_residues",
        "observed_ag_residues",
        "global_min_distance_A",
        "bruteforce_min_distance_A",
        "kd_bruteforce_abs_diff_A",
        "contact_pairs_4a", "contact_pairs_5a",
        "contact_pairs_6a", "partner_pairs_10a",
        "nb_interface_residues_5a",
        "ag_interface_residues_5a",
        "previous_assembly_min_A",
        "previous_abs_diff_A",
        "excluded_extra_residues",
        "previous_geometry_comparison",
        "label_valid",
        "biological_partner_confirmed",
        "error",
    ]

    write_csv(
        OUT / "03a_instance_qc.csv",
        qc_output, qc_fields,
    )

    summary = {
        "instances": len(qc_output),
        "status_counts": dict(Counter(
            q["status"] for q in qc_output
        )),
        "residue_rows": len(residue_output),
        "contact_pair_rows_within_10A":
            len(pair_output),
        "primary_cutoff_A": 5.0,
        "sensitivity_cutoffs_A": [4.0, 6.0],
        "proximity_radius_A": 10.0,
        "contact_labels_approved": False,
        "biological_partner_approved": False,
        "note": (
            "Provisional geometry annotations only. "
            "No training eligibility implied."
        ),
    }

    (OUT / "03a_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n===== 03A SUMMARY =====")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
