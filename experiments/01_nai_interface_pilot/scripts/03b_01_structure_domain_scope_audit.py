#!/usr/bin/env python3
"""PAIR-3D 03b-1: Structure / domain scope audit.

Read-only analysis of original mmCIF and canonical coordinates.
Does NOT infer domain identity or approve contact labels.

Requires: numpy, scipy, biopython
"""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1


ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "experiments/01_nai_interface_pilot"
RES = PILOT / "outputs/structure_resolution"
OUT = PILOT / "outputs/validation"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, records, columns):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=columns, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)


def column(cif, key):
    result = cif.get(key, [])
    return result if isinstance(result, list) else (
        [result] if result is not None else []
    )


def first(cif, key):
    values = column(cif, key)
    return str(values[0]) if values else ""


def load_cif(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def valid(x):
    return str(x).strip() not in ("", ".", "?", "None")


def amino(x):
    if not valid(x):
        return "X"
    return seq1(
        str(x).upper(),
        custom_map={"MSE": "M"},
        undef_code="X",
    )


def polymer_info(cif, chain):
    asym = dict(zip(
        column(cif, "_struct_asym.id"),
        column(cif, "_struct_asym.entity_id"),
    ))
    entity = asym.get(chain)
    if entity is None:
        raise ValueError("Missing struct_asym: " + chain)

    entity_names = dict(zip(
        column(cif, "_entity.id"),
        column(cif, "_entity.pdbx_description"),
    ))

    eids = column(cif, "_entity_poly_seq.entity_id")
    nums = column(cif, "_entity_poly_seq.num")
    monomers = column(cif, "_entity_poly_seq.mon_id")

    if not (
        len(eids) == len(nums) == len(monomers)
    ):
        raise ValueError("Invalid entity_poly_seq")

    sequence = {}
    for eid, pos, mon in zip(eids, nums, monomers):
        if eid != entity:
            continue
        aa = amino(mon)
        if pos in sequence and sequence[pos] != aa:
            raise ValueError("Conflicting polymer position")
        sequence[pos] = aa

    if not sequence:
        raise ValueError("Empty polymer sequence")

    return entity, entity_names.get(entity, ""), sequence


def get_operators(cif):
    ids = column(cif, "_pdbx_struct_oper_list.id")
    if not ids:
        raise ValueError("Missing operator table")

    result = {}
    prefix = "_pdbx_struct_oper_list."

    for i, oid in enumerate(ids):
        R = np.array([
            float(column(
                cif, prefix + "matrix[{}][{}]".format(a, b)
            )[i])
            for a in range(1, 4)
            for b in range(1, 4)
        ]).reshape(3, 3)

        t = np.array([
            float(column(
                cif, prefix + "vector[{}]".format(a)
            )[i])
            for a in range(1, 4)
        ])

        if (
            not np.isfinite(R).all()
            or not np.isfinite(t).all()
            or np.max(np.abs(R.T @ R - np.eye(3))) > 1e-4
            or abs(abs(np.linalg.det(R)) - 1.0) > 1e-4
        ):
            raise ValueError("Invalid rigid operator " + oid)

        result[oid] = (R, t)

    return result


def transform(xyz, operator_ids, operators):
    xyz = np.asarray(xyz, dtype=float)
    for oid in reversed(operator_ids):
        if oid not in operators:
            raise ValueError("Unknown operator " + oid)
        R, t = operators[oid]
        xyz = xyz @ R.T + t
    return xyz


def selected_atoms(cif, model, chains):
    """Match the provisional atom-wise altloc policy of 02d-2."""

    mandatory = [
        "label_asym_id", "label_seq_id",
        "label_comp_id", "label_atom_id",
        "type_symbol", "Cartn_x", "Cartn_y", "Cartn_z",
    ]
    c = {
        k: column(cif, "_atom_site." + k)
        for k in mandatory
    }
    n = len(c["label_asym_id"])
    if not n or any(len(v) != n for v in c.values()):
        raise ValueError("Invalid atom_site")

    optional = {
        "pdbx_PDB_model_num": "1",
        "label_alt_id": ".",
        "occupancy": "1",
        "auth_seq_id": "?",
        "pdbx_PDB_ins_code": "?",
    }
    for key, default in optional.items():
        v = column(cif, "_atom_site." + key)
        if v and len(v) != n:
            raise ValueError("Invalid atom_site " + key)
        c[key] = v if v else [default] * n

    chosen = {}
    altloc_rows = Counter()

    for i in range(n):
        ch = c["label_asym_id"][i]
        pos = c["label_seq_id"][i]

        if (
            ch not in chains
            or not valid(pos)
            or c["pdbx_PDB_model_num"][i] != model
            or c["type_symbol"][i].upper() in ("H", "D")
        ):
            continue

        alt = c["label_alt_id"][i]
        occ = (
            float(c["occupancy"][i])
            if valid(c["occupancy"][i]) else 0.0
        )
        if valid(alt):
            altloc_rows[ch] += 1

        key = (
            ch, pos, c["label_comp_id"][i],
            c["label_atom_id"][i],
            c["auth_seq_id"][i],
            c["pdbx_PDB_ins_code"][i],
        )
        rank = (
            occ, int(not valid(alt)), int(alt == "A"),
            str(alt),
        )
        xyz = np.array([
            float(c[k][i])
            for k in ("Cartn_x", "Cartn_y", "Cartn_z")
        ])
        if not np.isfinite(xyz).all():
            raise ValueError("Nonfinite coordinates")

        atom = {
            "chain": ch,
            "pos": pos,
            "resname": c["label_comp_id"][i],
            "atom": c["label_atom_id"][i],
            "element": c["type_symbol"][i].upper(),
            "xyz": xyz,
        }
        if key not in chosen or rank > chosen[key][0]:
            chosen[key] = (rank, atom)

    atoms = defaultdict(list)
    for _, atom in chosen.values():
        atoms[atom["chain"]].append(atom)

    for ch in chains:
        if not atoms[ch]:
            raise ValueError("No atoms in chain " + ch)

    return atoms, altloc_rows


def min_contact(left, right):
    if not left or not right:
        return None

    A = np.array([a["xyz"] for a in left])
    B = np.array([b["xyz"] for b in right])

    distances, indices = cKDTree(B).query(
        A, k=1, eps=0
    )
    i = int(np.argmin(distances))
    j = int(indices[i])

    a = left[i]
    b = right[j]

    return {
        "distance_A": float(distances[i]),
        "left_residue": a["pos"],
        "left_resname": a["resname"],
        "left_atom": a["atom"],
        "right_residue": b["pos"],
        "right_resname": b["resname"],
        "right_atom": b["atom"],
    }


def position_runs(positions):
    values = sorted(set(map(int, positions)))
    if not values:
        return []

    runs = []
    start = prev = values[0]

    for pos in values[1:]:
        if pos != prev + 1:
            runs.append((start, prev))
            start = pos
        prev = pos

    runs.append((start, prev))
    return runs


def run_text(runs):
    return ";".join(
        str(a) if a == b else "{}-{}".format(a, b)
        for a, b in runs
    )


def seq_text(positions, polymer):
    return "".join(
        polymer.get(str(i), "X")
        for i in positions
    )


def canonical_xyz(rows):
    return np.array([
        [float(r["x_A"]),
         float(r["y_A"]),
         float(r["z_A"])]
        for r in rows
    ])


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    manifest = read_csv(
        PILOT / "outputs/selection/pilot_20_manifest.csv"
    )
    candidates = defaultdict(list)
    geometry = defaultdict(list)
    canon_res = defaultdict(list)
    canon_atoms = defaultdict(list)

    for row in read_csv(RES / "02c_assembly_candidates.csv"):
        candidates[row["pilot_id"]].append(row)

    for row in read_csv(RES / "02c_assembly_geometry_qc.csv"):
        geometry[row["pilot_id"]].append(row)

    for row in read_csv(RES / "02d_02_canonical_residues.csv"):
        canon_res[row["pilot_id"]].append(row)

    for row in read_csv(RES / "02d_02_canonical_atoms.csv"):
        canon_atoms[row["pilot_id"]].append(row)

    summaries = []
    regions = []
    distances_out = []
    focus = []

    for item in manifest:
        pid = item["pilot_id"]
        summary = {
            "pilot_id": pid,
            "pdb_id": item["pdb_id"],
            "source_dataset": item["source_dataset"],
            "scope_status": "REVIEW",
            "domain_identity": "NOT_ASSESSED",
            "label_valid": "FALSE",
        }

        if (
            len(candidates[pid]) != 1
            or len(geometry[pid]) != 1
            or geometry[pid][0].get("geometry_status")
               != "GEOMETRY_VALIDATED"
        ):
            summary["scope_status"] = "ASSEMBLY_REVIEW"
            summaries.append(summary)
            print(pid, "ASSEMBLY_REVIEW")
            continue

        try:
            cand = candidates[pid][0]
            cif = load_cif(item["structure_path"])
            ops = get_operators(cif)
            chain_ids = {
                "NB": item["nb_chain"],
                "AG": item["ag_chain"],
            }

            source_atoms, alt_rows = selected_atoms(
                cif, cand["model_id"], set(chain_ids.values())
            )

            if any(
                r["pilot_id"] != pid
                for r in canon_res[pid]
            ):
                raise ValueError("Residue pilot mismatch")

            mapped = {
                role: {
                    r["label_seq_id"]
                    for r in canon_res[pid]
                    if r["role"] == role
                }
                for role in ("NB", "AG")
            }

            if not mapped["NB"] or not mapped["AG"]:
                raise ValueError("Missing canonical residue mapping")

            groups = defaultdict(list)

            for role, chain in chain_ids.items():
                entity_id, description, polymer = polymer_info(
                    cif, chain
                )
                seq_positions = set(polymer)
                observed_positions = {
                    a["pos"] for a in source_atoms[chain]
                }

                extra = observed_positions - mapped[role]
                missing = mapped[role] - observed_positions

                if any(pos not in seq_positions for pos in mapped[role]):
                    raise ValueError(
                        "Mapped residue outside polymer: " + role
                    )

                # Analyze observed extras separately from
                # polymer positions without coordinates.
                run_list = position_runs(extra)

                ops_list = json.loads(
                    cand[
                        "{}_operator_sequence_json".format(
                            role.lower()
                        )
                    ]
                )
                for atom in source_atoms[chain]:
                    a = dict(atom)
                    a["xyz"] = transform(
                        atom["xyz"], ops_list, ops
                    )
                    scope = (
                        "MAPPED"
                        if atom["pos"] in mapped[role]
                        else "EXTRA"
                    )
                    groups[(role, scope)].append(a)

                canon_role = [
                    a for a in canon_atoms[pid]
                    if a["role"] == role
                ]

                # Coordinate equivalence: compare multisets of
                # (residue, atom name, 3D position), not row order.
                transformed_mapped = groups[(role, "MAPPED")]

                def atom_key(a):
                    return (
                        str(a["pos"]),
                        str(a["atom"]),
                        str(a["resname"]),
                    )

                def canon_key(a):
                    return (
                        str(a["label_seq_id"]),
                        str(a["atom_name"]),
                        str(a["resname"]),
                    )

                index = defaultdict(list)
                for atom in transformed_mapped:
                    index[atom_key(atom)].append(atom["xyz"])

                cindex = defaultdict(list)
                for atom in canon_role:
                    cindex[canon_key(atom)].append(np.array([
                        float(atom["x_A"]),
                        float(atom["y_A"]),
                        float(atom["z_A"]),
                    ]))

                if set(index) != set(cindex):
                    raise ValueError(
                        "Canonical/source atom keys differ: " + role
                    )

                max_error = 0.0

                for key in index:
                    x = index[key]
                    y = cindex[key]

                    if len(x) != len(y):
                        raise ValueError(
                            "Canonical/source atom counts differ"
                        )
                    if len(x) != 1:
                        raise ValueError(
                            "Ambiguous atom identity: " + str(key)
                        )

                    max_error = max(
                        max_error,
                        float(np.linalg.norm(x[0] - y[0]))
                    )

                if max_error > 0.00001:
                    raise ValueError(
                        "Canonical coordinate discrepancy: "
                        + str(max_error)
                    )

                summary[role.lower() + "_entity_id"] = entity_id
                summary[role.lower() + "_entity_description"] = description
                summary[role.lower() + "_polymer_length"] = len(polymer)
                summary[role.lower() + "_mapped_positions"] = len(mapped[role])
                summary[role.lower() + "_observed_extra"] = len(extra)
                summary[role.lower() + "_missing"] = len(missing)
                summary[role.lower() + "_extra_ranges"] = run_text(run_list)
                summary[role.lower() + "_coordinate_max_error_A"] = (
                    round(max_error, 8)
                )
                summary[role.lower() + "_altloc_rows"] = alt_rows[chain]

                # Record every contiguous extra region.
                for a, b in run_list:
                    positions = list(range(a, b + 1))
                    regions.append({
                        "pilot_id": pid,
                        "role": role,
                        "label_asym_id": chain,
                        "entity_id": entity_id,
                        "start_label_seq_id": a,
                        "end_label_seq_id": b,
                        "length": len(positions),
                        "polymer_sequence": seq_text(
                            positions, polymer
                        ),
                        "entity_description": description,
                        "domain_identity": "NOT_ASSESSED",
                    })

            NB = groups[("NB", "MAPPED")]
            NX = groups[("NB", "EXTRA")]
            AG = groups[("AG", "MAPPED")]
            AX = groups[("AG", "EXTRA")]

            combinations = [
                ("MAPPED_NB_MAPPED_AG", NB, AG),
                ("EXTRA_NB_MAPPED_AG", NX, AG),
                ("MAPPED_NB_EXTRA_AG", NB, AX),
                ("EXTRA_NB_EXTRA_AG", NX, AX),
                ("FULL_NB_FULL_AG", NB + NX, AG + AX),
            ]

            found = {}

            for name, left, right in combinations:
                hit = min_contact(left, right)

                if hit is None:
                    continue

                found[name] = hit["distance_A"]

                distances_out.append({
                    "pilot_id": pid,
                    "comparison": name,
                    **hit,
                    "contact_5a": int(hit["distance_A"] <= 5.0),
                    "contact_6a": int(hit["distance_A"] <= 6.0),
                    "label_valid": "FALSE",
                })

            if "MAPPED_NB_MAPPED_AG" not in found:
                raise ValueError("No mapped NB-AG geometry")

            mapped_min = found["MAPPED_NB_MAPPED_AG"]
            extra_min = found.get(
                "EXTRA_NB_MAPPED_AG", float("inf")
            )

            # Excluded NB regions touch mapped antigen but
            # the mapped VHH does not.
            if mapped_min > 5.0 and extra_min <= 5.0:
                status = "EXTRA_DOMAIN_CONTACT_REVIEW"
            elif mapped_min > 5.0:
                status = "NO_MAPPED_CONTACT_REVIEW"
            elif extra_min <= 5.0:
                status = "MAPPED_AND_EXTRA_CONTACT_REVIEW"
            else:
                status = "MAPPED_CONTACT_OBSERVED"

            summary.update({
                "structure_title": first(
                    cif, "_struct.title"
                ),
                "scope_status": status,
                "mapped_nb_ag_min_A": round(mapped_min, 6),
                "extra_nb_ag_min_A": (
                    round(extra_min, 6)
                    if np.isfinite(extra_min) else ""
                ),
                "full_nb_ag_min_A": round(
                    found["FULL_NB_FULL_AG"], 6
                ),
            })

            if pid == "NAI_PILOT_018" or status.endswith(
                "_REVIEW"
            ):
                focus.append({
                    "pilot_id": pid,
                    "pdb_id": item["pdb_id"],
                    "structure_title": summary["structure_title"],
                    "nb_entity_description": summary[
                        "nb_entity_description"
                    ],
                    "nb_extra_ranges": summary[
                        "nb_extra_ranges"
                    ],
                    "scope_status": status,
                    "mapped_nb_ag_min_A": mapped_min,
                    "extra_nb_ag_min_A": (
                        extra_min if np.isfinite(extra_min) else ""
                    ),
                })

        except Exception as exc:
            summary["scope_status"] = "ERROR"
            summary["error"] = (
                type(exc).__name__ + ": " + str(exc)
            )

        summaries.append(summary)
        print(
            pid,
            summary["scope_status"],
            "VHH_AG=",
            summary.get("mapped_nb_ag_min_A", "-"),
            "Extra_AG=",
            summary.get("extra_nb_ag_min_A", "-"),
            "Extra=",
            summary.get("nb_extra_ranges", "-"),
        )

    write_csv(
        OUT / "03b_01_structure_scope_summary.csv",
        summaries,
        sorted({k for r in summaries for k in r}),
    )
    write_csv(
        OUT / "03b_01_extra_regions.csv",
        regions,
        [
            "pilot_id", "role", "label_asym_id", "entity_id",
            "start_label_seq_id", "end_label_seq_id",
            "length", "polymer_sequence",
            "entity_description", "domain_identity",
        ],
    )
    write_csv(
        OUT / "03b_01_scope_distances.csv",
        distances_out,
        [
            "pilot_id", "comparison", "distance_A",
            "left_residue", "left_resname", "left_atom",
            "right_residue", "right_resname", "right_atom",
            "contact_5a", "contact_6a", "label_valid",
        ],
    )
    write_csv(
        OUT / "03b_01_structure_review_cases.csv",
        focus,
        [
            "pilot_id", "pdb_id", "structure_title",
            "nb_entity_description", "nb_extra_ranges",
            "scope_status", "mapped_nb_ag_min_A",
            "extra_nb_ag_min_A",
        ],
    )

    summary = {
        "instances": len(summaries),
        "status_counts": dict(Counter(
            r["scope_status"] for r in summaries
        )),
        "extra_region_rows": len(regions),
        "distance_comparisons": len(distances_out),
        "review_case_rows": len(focus),
        "domain_identity_inferred": False,
        "label_eligibility_approved": False,
    }

    (OUT / "03b_01_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\n===== 03B-1 SUMMARY =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
