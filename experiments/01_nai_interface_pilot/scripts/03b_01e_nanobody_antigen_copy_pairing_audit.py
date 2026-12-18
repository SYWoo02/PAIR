#!/usr/bin/env python3
"""PAIR-3D 03b-1E: NB-copy / AG-copy pairing geometry audit.

Scope:
  - Selected NB polymer entity copies
  - Selected AG polymer entity copies
  - Existing canonical sequence-position scope
  - Additional sequence-homology domain candidates (diagnostic)

Does NOT:
  - Confirm biological binding partners
  - Automatically reassign curated pairs
  - Approve residue labels
  - Modify data_curation/
"""

import csv
import json
import runpy
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "experiments/01_nai_interface_pilot"
VALID = PILOT / "outputs/validation"

CONTACT_A = 5.0


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore"
        )
        w.writeheader()
        w.writerows(records)


def group_by_pid(records):
    out = defaultdict(list)
    for row in records:
        out[row["pilot_id"]].append(row)
    return out


def copy_key(chain, ops):
    return chain + "|" + json.dumps(
        list(ops), separators=(",", ":")
    )


def parse_copy(row):
    return (
        row["label_asym_id"],
        tuple(json.loads(row["operator_sequence_json"]))
    )


def atom_subset(
    original,
    chain,
    positions,
    ops,
    operator_table,
    transform,
):
    atoms = []

    for seqid, residue_atoms in original.get(
        chain, {}
    ).items():
        if (
            positions is not None
            and str(seqid) not in positions
        ):
            continue

        for atom in residue_atoms:
            xyz = np.asarray(
                transform(
                    atom["xyz"], ops, operator_table
                ),
                dtype=np.float64
            )

            atoms.append((xyz, str(seqid)))

    return atoms


def geometry(left, right):
    """Exact 5-A residue contacts from heavy-atom coordinates."""

    if not left or not right:
        return {
            "min_distance_A": "",
            "contact_pairs_5A": 0,
            "nb_contact_residues_5A": 0,
            "ag_contact_residues_5A": 0,
            "nb_contact_seqids_json": "[]",
            "ag_contact_seqids_json": "[]",
            "geometry_observed": "FALSE",
            "contact_observed": "NOT_ASSESSED",
        }

    A = np.stack([x[0] for x in left])
    B = np.stack([x[0] for x in right])

    tree = cKDTree(B)

    distances, _ = tree.query(A, k=1, eps=0)
    minimum = float(np.min(distances))

    hits = tree.query_ball_point(
        A, r=CONTACT_A + 1e-8
    )

    pairs = set()

    for i, neighbors in enumerate(hits):
        for j in neighbors:
            if (
                np.linalg.norm(A[i] - B[j])
                <= CONTACT_A + 1e-8
            ):
                pairs.add((left[i][1], right[j][1]))

    nb_ids = sorted(
        {p[0] for p in pairs},
        key=lambda x: int(x)
    )

    ag_ids = sorted(
        {p[1] for p in pairs},
        key=lambda x: int(x)
    )

    return {
        "min_distance_A": round(minimum, 6),
        "contact_pairs_5A": len(pairs),
        "nb_contact_residues_5A": len(nb_ids),
        "ag_contact_residues_5A": len(ag_ids),
        "nb_contact_seqids_json": json.dumps(nb_ids),
        "ag_contact_seqids_json": json.dumps(ag_ids),
        "geometry_observed": "TRUE",
        "contact_observed":
            "TRUE" if pairs else "FALSE",
    }


def main():
    VALID.mkdir(parents=True, exist_ok=True)

    canon = runpy.run_path(str(
        PILOT / "scripts/"
        "02d_02_export_canonical_coordinates.py"
    ))

    cif_read = canon["cif_read"]
    structure_atoms = canon["structure_atoms"]
    operators = canon["operators"]
    transform = canon["transform"]

    manifest = read_csv(
        PILOT / "outputs/selection/"
        "pilot_20_manifest.csv"
    )

    candidates = group_by_pid(read_csv(
        PILOT / "outputs/structure_resolution/"
        "02c_assembly_candidates.csv"
    ))

    assembly_qc = group_by_pid(read_csv(
        PILOT / "outputs/structure_resolution/"
        "02c_assembly_geometry_qc.csv"
    ))

    inventory = group_by_pid(read_csv(
        VALID / "03b_01d_assembly_chain_inventory.csv"
    ))

    canonical = group_by_pid(read_csv(
        PILOT / "outputs/structure_resolution/"
        "02d_02_canonical_residues.csv"
    ))

    domains = group_by_pid(read_csv(
        VALID / "03b_01b_domain_inventory.csv"
    ))

    output = []
    qc_rows = []

    for sample in manifest:
        pid = sample["pilot_id"]

        report = {
            "pilot_id": pid,
            "pdb_id": sample["pdb_id"],
            "status": "REVIEW",
            "biological_partner_confirmed": "FALSE",
            "training_labels_approved": "FALSE",
            "error": "",
        }

        local_output = []

        try:
            if (
                len(candidates[pid]) != 1
                or len(assembly_qc[pid]) != 1
                or assembly_qc[pid][0].get(
                    "geometry_status"
                ) != "GEOMETRY_VALIDATED"
            ):
                report["status"] = "ASSEMBLY_REVIEW"
                continue

            candidate = candidates[pid][0]

            if (
                candidate["candidate_id"]
                != assembly_qc[pid][0].get(
                    "candidate_id"
                )
            ):
                raise ValueError(
                    "Candidate / geometry QC mismatch"
                )

            chain_rows = inventory[pid]

            nb_copies = [
                r for r in chain_rows
                if r["provisional_role"] in (
                    "SELECTED_VHH_CHAIN_COPY",
                    "SAME_VHH_ENTITY_OTHER_COPY",
                )
            ]

            ag_copies = [
                r for r in chain_rows
                if r["provisional_role"] in (
                    "SELECTED_AG_CHAIN_COPY",
                    "SAME_AG_ENTITY_OTHER_COPY",
                )
            ]

            if not nb_copies or not ag_copies:
                raise ValueError(
                    "Missing NB/AG entity copies"
                )

            selected_nb = [
                r for r in nb_copies
                if r["provisional_role"]
                == "SELECTED_VHH_CHAIN_COPY"
            ]

            selected_ag = [
                r for r in ag_copies
                if r["provisional_role"]
                == "SELECTED_AG_CHAIN_COPY"
            ]

            if len(selected_nb) != 1 or len(selected_ag) != 1:
                raise ValueError(
                    "Selected NB/AG copy not unique"
                )

            nb_pos = {
                str(r["label_seq_id"])
                for r in canonical[pid]
                if r["role"] == "NB"
            }

            ag_pos = {
                str(r["label_seq_id"])
                for r in canonical[pid]
                if r["role"] == "AG"
            }

            if not nb_pos or not ag_pos:
                raise ValueError(
                    "Missing canonical position scope"
                )

            domain_scopes = [
                ("CURATED_VHH", nb_pos, "CURATED_MAPPING")
            ]

            for row in domains[pid]:
                name = row["region_id"]

                if not name.startswith(
                    "HOMOLOGY_CANDIDATE_"
                ):
                    continue

                start = int(row["start"])
                end = int(row["end"])

                domain_scopes.append((
                    name,
                    {str(i) for i in range(start, end + 1)},
                    "HOMOLOGY_CANDIDATE_ONLY",
                ))

            cif = cif_read(
                sample["structure_path"]
            )

            all_chains = {
                r["label_asym_id"]
                for r in nb_copies + ag_copies
            }

            original, _ = structure_atoms(
                cif,
                candidate["model_id"],
                all_chains,
            )

            op_table = operators(cif)

            nb_atom_cache = {}
            ag_atom_cache = {}

            for n in nb_copies:
                chain, ops = parse_copy(n)
                key = n["chain_copy_id"]

                for name, positions, evidence in domain_scopes:
                    nb_atom_cache[(key, name)] = atom_subset(
                        original,
                        chain,
                        positions,
                        ops,
                        op_table,
                        transform,
                    )

            for a in ag_copies:
                chain, ops = parse_copy(a)
                key = a["chain_copy_id"]

                ag_atom_cache[key] = atom_subset(
                    original,
                    chain,
                    ag_pos,
                    ops,
                    op_table,
                    transform,
                )

            for n in nb_copies:
                nb_key = n["chain_copy_id"]

                for name, positions, evidence in domain_scopes:
                    left = nb_atom_cache[(nb_key, name)]

                    for a in ag_copies:
                        ag_key = a["chain_copy_id"]
                        right = ag_atom_cache[ag_key]

                        stats = geometry(left, right)

                        local_output.append({
                            "pilot_id": pid,
                            "pdb_id": sample["pdb_id"],
                            "assembly_id":
                                candidate["assembly_id"],
                            "domain_region": name,
                            "domain_evidence": evidence,
                            "nb_chain_copy_id": nb_key,
                            "ag_chain_copy_id": ag_key,
                            "selected_nb_copy": str(
                                n["provisional_role"]
                                == "SELECTED_VHH_CHAIN_COPY"
                            ).upper(),
                            "selected_ag_copy": str(
                                a["provisional_role"]
                                == "SELECTED_AG_CHAIN_COPY"
                            ).upper(),
                            "nb_heavy_atom_count":
                                len(left),
                            "ag_heavy_atom_count":
                                len(right),
                            "partner_status":
                                "GEOMETRY_ONLY",
                            "labels_approved": "FALSE",
                            **stats,
                        })

            curated = [
                r for r in local_output
                if (
                    r["domain_region"] == "CURATED_VHH"
                    and r["selected_nb_copy"] == "TRUE"
                )
            ]

            selected = [
                r for r in curated
                if r["selected_ag_copy"] == "TRUE"
            ]

            if len(selected) != 1:
                raise ValueError(
                    "Curated selected pair not unique"
                )

            other_contacts = [
                r for r in curated
                if (
                    r["selected_ag_copy"] == "FALSE"
                    and r["contact_observed"] == "TRUE"
                )
            ]

            report.update({
                "status": "COPY_PAIRING_DIAGNOSTIC_COMPLETE",
                "nb_copy_count": len(nb_copies),
                "ag_copy_count": len(ag_copies),
                "domain_scope_count": len(domain_scopes),
                "pairing_records": len(local_output),
                "selected_pair_contact_5A":
                    selected[0]["contact_observed"],
                "selected_pair_min_distance_A":
                    selected[0]["min_distance_A"],
                "other_ag_contact_copy_count":
                    len(other_contacts),
                "selected_nb_contacts_other_ag":
                    str(bool(other_contacts)).upper(),
                "pairing_decision": "NOT_ADJUDICATED",
            })

            output.extend(local_output)

        except Exception as exc:
            report["status"] = "ERROR"
            report["error"] = (
                type(exc).__name__ + ": " + str(exc)
            )

        finally:
            qc_rows.append(report)

            print(
                pid,
                report["status"],
                "NB:", report.get(
                    "nb_copy_count", "-"
                ),
                "AG:", report.get(
                    "ag_copy_count", "-"
                ),
                "selected_contact:",
                report.get(
                    "selected_pair_contact_5A", "-"
                ),
                "other_AG_contacts:",
                report.get(
                    "other_ag_contact_copy_count", "-"
                ),
                "error:", report["error"],
            )

    write_csv(
        VALID / "03b_01e_copy_pairing_geometry.csv",
        output,
        [
            "pilot_id", "pdb_id", "assembly_id",
            "domain_region", "domain_evidence",
            "nb_chain_copy_id", "ag_chain_copy_id",
            "selected_nb_copy", "selected_ag_copy",
            "nb_heavy_atom_count", "ag_heavy_atom_count",
            "geometry_observed", "min_distance_A",
            "contact_observed", "contact_pairs_5A",
            "nb_contact_residues_5A",
            "ag_contact_residues_5A",
            "nb_contact_seqids_json",
            "ag_contact_seqids_json",
            "partner_status", "labels_approved",
        ],
    )

    write_csv(
        VALID / "03b_01e_copy_pairing_qc.csv",
        qc_rows,
        [
            "pilot_id", "pdb_id", "status",
            "nb_copy_count", "ag_copy_count",
            "domain_scope_count", "pairing_records",
            "selected_pair_min_distance_A",
            "selected_pair_contact_5A",
            "other_ag_contact_copy_count",
            "selected_nb_contacts_other_ag",
            "pairing_decision",
            "biological_partner_confirmed",
            "training_labels_approved",
            "error",
        ],
    )

    summary = {
        "instances": len(qc_rows),
        "statuses": dict(Counter(
            r["status"] for r in qc_rows
        )),
        "copy_pairing_records": len(output),
        "biological_partner_confirmed": False,
        "training_labels_approved": False,
    }

    (
        VALID / "03b_01e_summary.json"
    ).write_text(
        json.dumps(
            summary, indent=2, ensure_ascii=False
        ),
        encoding="utf-8",
    )

    print("\n===== 03B-1E SUMMARY =====")
    print(json.dumps(
        summary, indent=2, ensure_ascii=False
    ))


if __name__ == "__main__":
    main()
