#!/usr/bin/env python3
"""PAIR-3D 03b-1B: metadata-first multi-domain/partner audit.

Uses existing 02c-1 and 02d-2 helpers for consistent
mmCIF operator parsing and heavy-atom selection.

Diagnostic only:
- No new NAI record creation
- No automatic domain reassignment
- No biological partner confirmation
- No training label approval

Requires Python >= 3.8, numpy, scipy, biopython.
"""

import argparse
import csv
import json
import runpy
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "experiments/01_nai_interface_pilot"
SRC = PILOT / "outputs/structure_resolution"
OUT = PILOT / "outputs/validation"


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def save_csv(path, records, preferred):
    keys = preferred + sorted(
        {k for r in records for k in r} - set(preferred)
    )

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=keys,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(records)


def as_index(rows):
    result = defaultdict(list)

    for row in rows:
        result[row["pilot_id"]].append(row)

    return result


def get_polymer_entity(cif, chain, column):
    chain_entity = dict(zip(
        column(cif, "_struct_asym.id"),
        column(cif, "_struct_asym.entity_id"),
    ))

    return chain_entity.get(chain)


def protein_entity_ids(cif, column):
    ids = column(
        cif, "_entity_poly.entity_id"
    )

    types = column(
        cif, "_entity_poly.type"
    )

    if len(ids) != len(types):
        raise ValueError("Malformed entity_poly table")

    return {
        entity_id
        for entity_id, polymer_type in zip(ids, types)
        if "polypeptide" in polymer_type.lower()
    }


def assembly_copies(
    cif, assembly_id, parse_expression, column
):
    aids = column(
        cif, "_pdbx_struct_assembly_gen.assembly_id"
    )

    chains = column(
        cif, "_pdbx_struct_assembly_gen.asym_id_list"
    )

    expressions = column(
        cif, "_pdbx_struct_assembly_gen.oper_expression"
    )

    if not (
        len(aids) == len(chains) == len(expressions)
    ):
        raise ValueError(
            "Malformed assembly generation table"
        )

    copies = set()

    for aid, members, expression in zip(
        aids, chains, expressions
    ):
        if aid != assembly_id:
            continue

        operator_sequences = parse_expression(
            expression
        )

        for chain in members.split(","):
            chain = chain.strip()

            for operators in operator_sequences:
                copies.add((
                    chain,
                    tuple(operators),
                ))

    return sorted(copies)


def segment_candidates(
    polymer,
    mapped,
    minimum_similarity=0.65,
):
    """Find sequence-similar, nonoverlapping regions.

    This is a candidate search, NOT VHH domain
    annotation. SequenceMatcher ratio is a screening
    score, not evolutionary sequence identity.
    """

    keys = sorted(polymer, key=int)
    ref_keys = sorted(mapped, key=int)

    if not ref_keys:
        return []

    reference = "".join(
        polymer[k] for k in ref_keys
    )

    if len(reference) < 70:
        return []

    # Do not bridge missing polymer position numbers.
    runs = []
    current = []

    for key in keys:
        if (
            current
            and int(key) != int(current[-1]) + 1
        ):
            runs.append(current)
            current = []

        current.append(key)

    if current:
        runs.append(current)

    proposals = []

    for run in runs:
        minimum_length = max(
            80, len(reference) - 12
        )
        maximum_length = len(reference) + 12

        for length in range(
            minimum_length,
            maximum_length + 1,
        ):
            if length > len(run):
                continue

            for start in range(
                len(run) - length + 1
            ):
                window = run[start:start + length]

                if any(
                    key in mapped for key in window
                ):
                    continue

                sequence = "".join(
                    polymer[key] for key in window
                )

                similarity = SequenceMatcher(
                    None,
                    reference,
                    sequence,
                    autojunk=False,
                ).ratio()

                if similarity >= minimum_similarity:
                    proposals.append((
                        similarity,
                        window,
                    ))

    proposals.sort(
        key=lambda item: (
            -item[0],
            int(item[1][0]),
            len(item[1]),
        )
    )

    selected = []
    occupied = set()

    for similarity, window in proposals:
        if occupied.intersection(window):
            continue

        selected.append({
            "start": int(window[0]),
            "end": int(window[-1]),
            "length": len(window),
            "similarity": round(
                similarity, 4
            ),
        })

        occupied.update(window)

        if len(selected) >= 5:
            break

    return sorted(
        selected,
        key=lambda item: item["start"],
    )


def make_atoms(
    source_atoms,
    chain,
    positions,
    operator_ids,
    transforms,
    transform,
):
    selected = []

    for pos, atoms in source_atoms.get(
        chain, {}
    ).items():
        if pos not in positions:
            continue

        for atom in atoms:
            xyz = transform(
                atom["xyz"],
                operator_ids,
                transforms,
            )

            selected.append((
                np.asarray(
                    xyz, dtype=np.float64
                ),
                pos,
                atom["resname"],
                atom["atom_name"],
            ))

    return selected


def nearest(left, right):
    if not left or not right:
        return None

    xyz_left = np.stack([
        item[0] for item in left
    ])

    xyz_right = np.stack([
        item[0] for item in right
    ])

    tree = cKDTree(xyz_right)

    distances, indices = tree.query(
        xyz_left,
        k=1,
        eps=0,
    )

    i = int(np.argmin(distances))
    j = int(indices[i])

    return {
        "distance_A": round(
            float(distances[i]), 6
        ),
        "left_label_seq_id": left[i][1],
        "left_aa3": left[i][2],
        "right_label_seq_id": right[j][1],
        "right_aa3": right[j][2],
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--only",
        nargs="*",
        default=[],
        help="Pilot IDs or PDB IDs",
    )

    args = parser.parse_args()

    OUT.mkdir(
        parents=True, exist_ok=True
    )

    # Reuse the exact functions from earlier stages.
    enumeration_module = runpy.run_path(
        str(
            PILOT / "scripts/"
            "02c_enumerate_assembly_candidates.py"
        )
    )

    canonical_module = runpy.run_path(
        str(
            PILOT / "scripts/"
            "02d_02_export_canonical_coordinates.py"
        )
    )

    column = enumeration_module["column"]
    parse_expression = enumeration_module[
        "parse_expression"
    ]

    load_cif = canonical_module["cif_read"]
    structure_atoms = canonical_module[
        "structure_atoms"
    ]
    polymer_map = canonical_module["polymer_map"]
    get_operators = canonical_module["operators"]
    transform = canonical_module["transform"]

    manifest = read_csv(
        PILOT / "outputs/selection/"
        "pilot_20_manifest.csv"
    )

    candidates = as_index(read_csv(
        SRC / "02c_assembly_candidates.csv"
    ))

    geometry = as_index(read_csv(
        SRC / "02c_assembly_geometry_qc.csv"
    ))

    canonical = as_index(read_csv(
        SRC / "02d_02_canonical_residues.csv"
    ))

    domains = []
    partners = []
    distances = []
    audits = []

    for sample in manifest:
        pid = sample["pilot_id"]

        if args.only and not any(
            token in (pid, sample["pdb_id"])
            for token in args.only
        ):
            continue

        report = {
            "pilot_id": pid,
            "pdb_id": sample["pdb_id"],
            "audit_status": "REVIEW",
            "recovery_approved": "FALSE",
            "labels_approved": "FALSE",
        }

        try:
            valid_candidate = (
                len(candidates[pid]) == 1
                and len(geometry[pid]) == 1
                and geometry[pid][0].get(
                    "geometry_status"
                ) == "GEOMETRY_VALIDATED"
            )

            if not valid_candidate:
                report["audit_status"] = (
                    "ASSEMBLY_REVIEW"
                )
                continue

            candidate = candidates[pid][0]

            if (
                candidate["candidate_id"]
                != geometry[pid][0].get(
                    "candidate_id"
                )
            ):
                raise ValueError(
                    "Candidate/geometry mismatch"
                )

            cif = load_cif(
                sample["structure_path"]
            )

            model = candidate["model_id"]
            assembly_id = candidate["assembly_id"]

            nb = sample["nb_chain"]
            ag = sample["ag_chain"]

            nb_entity = get_polymer_entity(
                cif, nb, column
            )
            ag_entity = get_polymer_entity(
                cif, ag, column
            )

            protein_entities = protein_entity_ids(
                cif, column
            )

            if (
                nb_entity not in protein_entities
                or ag_entity not in protein_entities
            ):
                raise ValueError(
                    "Selected chain is not protein polymer"
                )

            selected = [
                row for row in canonical[pid]
                if row["role"] == "NB"
            ]

            if not selected:
                raise ValueError(
                    "No canonical NB mapping"
                )

            mapped = {
                row["label_seq_id"]
                for row in selected
            }

            polymer = polymer_map(
                cif, nb
            )

            if not mapped.issubset(polymer):
                raise ValueError(
                    "Canonical mapping outside NB polymer"
                )

            alternatives = segment_candidates(
                polymer, mapped
            )

            nb_ops = tuple(json.loads(
                candidate["nb_operator_sequence_json"]
            ))

            ag_ops = tuple(json.loads(
                candidate["ag_operator_sequence_json"]
            ))

            copies = assembly_copies(
                cif,
                assembly_id,
                parse_expression,
                column,
            )

            if (
                (nb, nb_ops) not in copies
                or (ag, ag_ops) not in copies
            ):
                raise ValueError(
                    "Selected copies absent from assembly"
                )

            same_entity_copies = [
                (chain, ops)
                for chain, ops in copies
                if get_polymer_entity(
                    cif, chain, column
                ) == ag_entity
            ]

            # Inventory all other protein copies.
            # Only same-antigen-entity copies are
            # used in this stage's distance analysis.
            other_proteins = [
                (chain, ops)
                for chain, ops in copies
                if (
                    get_polymer_entity(
                        cif, chain, column
                    ) in protein_entities
                    and chain != nb
                )
            ]

            needed_chains = (
                {nb}
                | {
                    chain
                    for chain, _ in other_proteins
                }
            )

            original, _ = structure_atoms(
                cif,
                model,
                needed_chains,
            )

            transforms = get_operators(cif)

            observed_nb = set(
                original[nb]
            )

            regions = [
                (
                    "CURATED_VHH",
                    mapped,
                    "CURATED_MAPPING",
                )
            ]

            for n, alternative in enumerate(
                alternatives, 1
            ):
                positions = {
                    str(i)
                    for i in range(
                        alternative["start"],
                        alternative["end"] + 1,
                    )
                }

                regions.append((
                    "HOMOLOGY_CANDIDATE_{}".format(n),
                    positions,
                    "SEQUENCE_SIMILARITY_ONLY",
                ))

            # This is a scope, not a domain.
            regions.append((
                "UNMAPPED_OBSERVED",
                observed_nb - mapped,
                "SCOPE_ONLY",
            ))

            for region_name, positions, evidence in regions:
                observed = observed_nb & positions

                info = next((
                    entry
                    for n, entry in enumerate(
                        alternatives, 1
                    )
                    if region_name == (
                        "HOMOLOGY_CANDIDATE_{}"
                        .format(n)
                    )
                ), None)

                domains.append({
                    "pilot_id": pid,
                    "pdb_id": sample["pdb_id"],
                    "chain": nb,
                    "region_id": region_name,
                    "evidence": evidence,
                    "start": (
                        min(map(int, positions))
                        if positions else ""
                    ),
                    "end": (
                        max(map(int, positions))
                        if positions else ""
                    ),
                    "polymer_positions": len(positions),
                    "observed_positions": len(observed),
                    "sequence_similarity": (
                        info["similarity"]
                        if info else ""
                    ),
                    "domain_identity": "NOT_CONFIRMED",
                })

            nb_coordinates = {
                name: make_atoms(
                    original,
                    nb,
                    positions,
                    nb_ops,
                    transforms,
                    transform,
                )
                for name, positions, _ in regions
            }

            for chain, ops in other_proteins:
                entity = get_polymer_entity(
                    cif, chain, column
                )

                same = entity == ag_entity
                is_selected = (
                    chain == ag
                    and ops == ag_ops
                )

                partners.append({
                    "pilot_id": pid,
                    "assembly_id": assembly_id,
                    "label_asym_id": chain,
                    "operator_sequence_json":
                        json.dumps(ops),
                    "entity_id": entity,
                    "same_entity_as_curated_ag":
                        str(same).upper(),
                    "is_selected_ag_copy":
                        str(is_selected).upper(),
                    "biological_partner_confirmed":
                        "NOT_ASSESSED",
                })

                if not same:
                    continue

                antigen_atoms = make_atoms(
                    original,
                    chain,
                    set(original[chain]),
                    ops,
                    transforms,
                    transform,
                )

                for name, _, evidence in regions:
                    hit = nearest(
                        nb_coordinates[name],
                        antigen_atoms,
                    )

                    distances.append({
                        "pilot_id": pid,
                        "pdb_id": sample["pdb_id"],
                        "domain_region": name,
                        "ag_label_asym_id": chain,
                        "ag_operator_sequence_json":
                            json.dumps(ops),
                        "is_selected_ag_copy":
                            str(is_selected).upper(),
                        "region_evidence": evidence,
                        "distance_A": (
                            hit["distance_A"]
                            if hit else ""
                        ),
                        "contact_5a": (
                            int(hit["distance_A"] <= 5)
                            if hit else ""
                        ),
                        "left_label_seq_id": (
                            hit["left_label_seq_id"]
                            if hit else ""
                        ),
                        "left_aa3": (
                            hit["left_aa3"]
                            if hit else ""
                        ),
                        "right_label_seq_id": (
                            hit["right_label_seq_id"]
                            if hit else ""
                        ),
                        "right_aa3": (
                            hit["right_aa3"]
                            if hit else ""
                        ),
                        "label_valid": "FALSE",
                    })

            report.update({
                "audit_status": "DIAGNOSTIC_COMPLETE",
                "nb_entity_id": nb_entity,
                "ag_entity_id": ag_entity,
                "nb_polymer_length": len(polymer),
                "curated_vhh_positions": len(mapped),
                "unmapped_nb_observed_positions":
                    len(observed_nb - mapped),
                "homologous_domain_candidates":
                    len(alternatives),
                "same_ag_entity_assembly_copies":
                    len(same_entity_copies),
                "recovery_decision":
                    "MANUAL_EVIDENCE_REQUIRED",
            })

        except Exception as exc:
            report["audit_status"] = "ERROR"
            report["error"] = (
                type(exc).__name__
                + ": " + str(exc)
            )

        finally:
            audits.append(report)

            print(
                pid,
                report["audit_status"],
                "homology=",
                report.get(
                    "homologous_domain_candidates", "-"
                ),
                "antigen_copies=",
                report.get(
                    "same_ag_entity_assembly_copies", "-"
                ),
                report.get("error", ""),
            )

    save_csv(
        OUT / "03b_01b_domain_inventory.csv",
        domains,
        [
            "pilot_id", "pdb_id", "chain", "region_id",
            "evidence", "start", "end",
            "polymer_positions", "observed_positions",
            "sequence_similarity", "domain_identity",
        ],
    )

    save_csv(
        OUT / "03b_01b_partner_chain_inventory.csv",
        partners,
        [
            "pilot_id", "assembly_id", "label_asym_id",
            "operator_sequence_json", "entity_id",
            "same_entity_as_curated_ag",
            "is_selected_ag_copy",
            "biological_partner_confirmed",
        ],
    )

    save_csv(
        OUT / "03b_01b_domain_partner_geometry.csv",
        distances,
        [
            "pilot_id", "pdb_id", "domain_region",
            "ag_label_asym_id",
            "ag_operator_sequence_json",
            "is_selected_ag_copy", "region_evidence",
            "distance_A", "contact_5a",
            "left_label_seq_id", "left_aa3",
            "right_label_seq_id", "right_aa3",
            "label_valid",
        ],
    )

    save_csv(
        OUT / "03b_01b_mapping_recovery_audit.csv",
        audits,
        [
            "pilot_id", "pdb_id", "audit_status",
            "nb_entity_id", "ag_entity_id",
            "nb_polymer_length", "curated_vhh_positions",
            "unmapped_nb_observed_positions",
            "homologous_domain_candidates",
            "same_ag_entity_assembly_copies",
            "recovery_decision",
            "recovery_approved", "labels_approved",
            "error",
        ],
    )

    summary = {
        "instances": len(audits),
        "statuses": dict(Counter(
            r["audit_status"] for r in audits
        )),
        "domain_rows": len(domains),
        "partner_copy_rows": len(partners),
        "domain_partner_distance_rows":
            len(distances),
        "recovery_approved": False,
        "contact_labels_approved": False,
    }

    (
        OUT / "03b_01b_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n===== 03B-1B SUMMARY =====")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
