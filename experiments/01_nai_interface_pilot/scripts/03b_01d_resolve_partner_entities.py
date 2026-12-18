#!/usr/bin/env python3
"""PAIR-3D 03b-1D: entity-aware biological-assembly inventory.

Diagnostic only. No biological partner or contact label is approved.
"""

import csv
import gzip
import json
import runpy
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict


ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "experiments/01_nai_interface_pilot"
OUT = PILOT / "outputs/validation"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)


def column(cif, name):
    value = cif.get(name, [])
    if isinstance(value, list):
        return value
    return [value] if value is not None else []


def mapping(cif, left, right):
    a = column(cif, left)
    b = column(cif, right)

    if len(a) != len(b):
        raise ValueError(
            f"Unmatched mmCIF columns: {left} / {right}"
        )

    return dict(zip(a, b))


def read_cif(path):
    path = Path(path)

    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)

    return MMCIF2Dict(str(path))


def copy_id(chain, operators):
    return chain + "|" + json.dumps(
        list(operators), separators=(",", ":")
    )


def assembly_chain_copies(
    cif, assembly_id, parse_expression
):
    ids = column(
        cif, "_pdbx_struct_assembly_gen.assembly_id"
    )
    chains = column(
        cif, "_pdbx_struct_assembly_gen.asym_id_list"
    )
    expressions = column(
        cif, "_pdbx_struct_assembly_gen.oper_expression"
    )

    if (
        not ids
        or len(ids) != len(chains)
        or len(ids) != len(expressions)
    ):
        raise ValueError(
            "Missing or malformed assembly generator"
        )

    result = set()

    for aid, chain_list, expression in zip(
        ids, chains, expressions
    ):
        if aid != str(assembly_id):
            continue

        for operators in parse_expression(expression):
            for chain in chain_list.split(","):
                chain = chain.strip()
                if chain:
                    result.add(
                        (chain, tuple(operators))
                    )

    if not result:
        raise ValueError(
            "No copies found for selected assembly"
        )

    return sorted(result)


def assembly_metadata(cif, assembly_id):
    ids = column(
        cif, "_pdbx_struct_assembly.id"
    )

    names = {
        "details": "_pdbx_struct_assembly.details",
        "oligomeric_details":
            "_pdbx_struct_assembly.oligomeric_details",
        "oligomeric_count":
            "_pdbx_struct_assembly.oligomeric_count",
    }

    values = {
        key: column(cif, field)
        for key, field in names.items()
    }

    for i, aid in enumerate(ids):
        if aid == str(assembly_id):
            return {
                key: (
                    arr[i] if i < len(arr) else ""
                )
                for key, arr in values.items()
            }

    return {
        key: "" for key in names
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # Reuse the exact assembly-expression parser
    # from the earlier audited stage.
    parser_script = (
        PILOT / "scripts/"
        "02c_enumerate_assembly_candidates.py"
    )

    parse_expression = runpy.run_path(
        str(parser_script)
    )["parse_expression"]

    manifest = read_csv(
        PILOT / "outputs/selection/"
        "pilot_20_manifest.csv"
    )

    candidate_rows = read_csv(
        PILOT / "outputs/structure_resolution/"
        "02c_assembly_candidates.csv"
    )

    geometry_rows = read_csv(
        PILOT / "outputs/structure_resolution/"
        "02c_assembly_geometry_qc.csv"
    )

    candidates = defaultdict(list)
    geometry = defaultdict(list)

    for row in candidate_rows:
        candidates[row["pilot_id"]].append(row)

    for row in geometry_rows:
        geometry[row["pilot_id"]].append(row)

    inventory = []
    entities = []
    adjudication = []
    qc = []

    for record in manifest:
        pid = record["pilot_id"]

        status = {
            "pilot_id": pid,
            "pdb_id": record["pdb_id"],
            "status": "REVIEW",
            "biological_partner_confirmed": "FALSE",
            "training_labels_approved": "FALSE",
            "error": "",
        }

        local_inventory = []
        local_entities = []
        local_adjudication = []

        try:
            if (
                len(candidates[pid]) != 1
                or len(geometry[pid]) != 1
                or geometry[pid][0].get(
                    "geometry_status"
                ) != "GEOMETRY_VALIDATED"
            ):
                status["status"] = "ASSEMBLY_REVIEW"
                continue

            candidate = candidates[pid][0]

            if (
                candidate["candidate_id"]
                != geometry[pid][0].get("candidate_id")
            ):
                raise ValueError(
                    "Candidate and geometry QC mismatch"
                )

            cif = read_cif(
                record["structure_path"]
            )

            assembly_id = candidate["assembly_id"]

            metadata = assembly_metadata(
                cif, assembly_id
            )

            chain_entity = mapping(
                cif,
                "_struct_asym.id",
                "_struct_asym.entity_id",
            )

            descriptions = mapping(
                cif,
                "_entity.id",
                "_entity.pdbx_description",
            )

            polymer_types = mapping(
                cif,
                "_entity_poly.entity_id",
                "_entity_poly.type",
            )

            copies = assembly_chain_copies(
                cif, assembly_id, parse_expression
            )

            nb_chain = record["nb_chain"]
            ag_chain = record["ag_chain"]

            nb_entity = chain_entity[nb_chain]
            ag_entity = chain_entity[ag_chain]

            nb_ops = tuple(json.loads(
                candidate[
                    "nb_operator_sequence_json"
                ]
            ))

            ag_ops = tuple(json.loads(
                candidate[
                    "ag_operator_sequence_json"
                ]
            ))

            if (
                (nb_chain, nb_ops) not in copies
                or (ag_chain, ag_ops) not in copies
            ):
                raise ValueError(
                    "Selected NB or AG copy absent "
                    "from selected assembly"
                )

            protein_copies = []
            nonprotein_count = 0

            for chain, ops in copies:
                entity = chain_entity.get(chain)

                if entity is None:
                    raise ValueError(
                        f"Unknown assembly chain: {chain}"
                    )

                polymer_type = polymer_types.get(
                    entity, ""
                )

                if not polymer_type.lower().startswith(
                    "polypeptide"
                ):
                    nonprotein_count += 1
                    continue

                protein_copies.append(
                    (chain, ops, entity)
                )

                is_selected_nb = (
                    chain == nb_chain
                    and ops == nb_ops
                )

                is_selected_ag = (
                    chain == ag_chain
                    and ops == ag_ops
                )

                if is_selected_nb:
                    role = "SELECTED_VHH_CHAIN_COPY"
                elif is_selected_ag:
                    role = "SELECTED_AG_CHAIN_COPY"
                elif entity == nb_entity:
                    role = "SAME_VHH_ENTITY_OTHER_COPY"
                elif entity == ag_entity:
                    role = "SAME_AG_ENTITY_OTHER_COPY"
                else:
                    role = "OTHER_PROTEIN_ENTITY_REVIEW"

                local_inventory.append({
                    "pilot_id": pid,
                    "pdb_id": record["pdb_id"],
                    "assembly_id": assembly_id,
                    "chain_copy_id":
                        copy_id(chain, ops),
                    "label_asym_id": chain,
                    "operator_sequence_json":
                        json.dumps(list(ops)),
                    "entity_id": entity,
                    "entity_description":
                        descriptions.get(entity, ""),
                    "polymer_type": polymer_type,
                    "provisional_role": role,
                    "included_in_antigen_partner":
                        "NOT_ASSESSED",
                    "biological_role_confirmed":
                        "FALSE",
                    "evidence":
                        "MMCIF_ASSEMBLY_MEMBERSHIP_ONLY",
                })

            by_entity = defaultdict(list)

            for row in local_inventory:
                by_entity[row["entity_id"]].append(
                    row
                )

            for entity, members in sorted(
                by_entity.items()
            ):
                if entity == ag_entity:
                    relation = "CURATED_AG_ENTITY"
                elif entity == nb_entity:
                    relation = "CURATED_NB_ENTITY"
                else:
                    relation = "OTHER_ENTITY_REVIEW"

                base = {
                    "pilot_id": pid,
                    "pdb_id": record["pdb_id"],
                    "assembly_id": assembly_id,
                    "entity_id": entity,
                    "entity_description":
                        descriptions.get(entity, ""),
                    "polymer_type":
                        polymer_types.get(entity, ""),
                    "copy_count": len(members),
                    "chain_copy_ids_json": json.dumps(
                        [
                            r["chain_copy_id"]
                            for r in members
                        ]
                    ),
                    "entity_relation_to_curated_pair":
                        relation,
                }

                local_entities.append({
                    **base,
                    "suggested_action":
                        "REVIEW_PARTNER_MEMBERSHIP",
                    "entity_role_confirmed": "FALSE",
                })

                local_adjudication.append({
                    **base,
                    "decision": "UNASSESSED",
                    "partner_group_id": "",
                    "evidence_reference": "",
                    "reviewer_notes": "",
                    "reviewed_by": "",
                    "review_date": "",
                })

            reported_count = metadata[
                "oligomeric_count"
            ]

            if reported_count.isdigit():
                count_match = str(
                    len(protein_copies) == int(reported_count)
                ).upper()
            else:
                count_match = "NOT_ASSESSED"

            status.update({
                "status":
                    "ENTITY_INVENTORY_COMPLETE_REVIEW_REQUIRED",
                "assembly_id": assembly_id,
                "assembly_details":
                    metadata["details"],
                "oligomeric_details":
                    metadata["oligomeric_details"],
                "oligomeric_count": reported_count,
                "expanded_polymer_copy_count":
                    len(copies),
                "protein_copy_count":
                    len(protein_copies),
                "nonprotein_polymer_copy_count":
                    nonprotein_count,
                "protein_entity_count":
                    len(by_entity),
                "selected_ag_entity_copy_count":
                    len(by_entity.get(ag_entity, [])),
                "assembly_count_matches_expanded_copies":
                    count_match,
                "needs_heteromeric_partner_review":
                    str(
                        len(by_entity) > 2
                    ).upper(),
                "partner_group_resolution":
                    "NOT_ASSESSED",
            })

            # Commit only if the instance succeeded.
            inventory.extend(local_inventory)
            entities.extend(local_entities)
            adjudication.extend(
                local_adjudication
            )

        except Exception as exc:
            status["status"] = "ERROR"
            status["error"] = (
                type(exc).__name__ + ": " + str(exc)
            )

        finally:
            qc.append(status)

            print(
                pid,
                status["status"],
                "proteins=",
                status.get(
                    "protein_copy_count", "-"
                ),
                "entities=",
                status.get(
                    "protein_entity_count", "-"
                ),
                "error=",
                status["error"],
            )

    write_csv(
        OUT / "03b_01d_assembly_chain_inventory.csv",
        inventory,
        [
            "pilot_id", "pdb_id", "assembly_id",
            "chain_copy_id", "label_asym_id",
            "operator_sequence_json", "entity_id",
            "entity_description", "polymer_type",
            "provisional_role",
            "included_in_antigen_partner",
            "biological_role_confirmed", "evidence",
        ],
    )

    write_csv(
        OUT / "03b_01d_entity_role_review.csv",
        entities,
        [
            "pilot_id", "pdb_id", "assembly_id",
            "entity_id", "entity_description",
            "polymer_type", "copy_count",
            "chain_copy_ids_json",
            "entity_relation_to_curated_pair",
            "suggested_action",
            "entity_role_confirmed",
        ],
    )

    write_csv(
        OUT / "03b_01d_partner_adjudication_template.csv",
        adjudication,
        [
            "pilot_id", "pdb_id", "assembly_id",
            "entity_id", "entity_description",
            "polymer_type", "copy_count",
            "chain_copy_ids_json",
            "entity_relation_to_curated_pair",
            "decision", "partner_group_id",
            "evidence_reference", "reviewer_notes",
            "reviewed_by", "review_date",
        ],
    )

    write_csv(
        OUT / "03b_01d_resolution_qc.csv",
        qc,
        [
            "pilot_id", "pdb_id", "status",
            "assembly_id", "assembly_details",
            "oligomeric_details", "oligomeric_count",
            "expanded_polymer_copy_count",
            "protein_copy_count",
            "nonprotein_polymer_copy_count",
            "protein_entity_count",
            "selected_ag_entity_copy_count",
            "assembly_count_matches_expanded_copies",
            "needs_heteromeric_partner_review",
            "partner_group_resolution",
            "biological_partner_confirmed",
            "training_labels_approved", "error",
        ],
    )

    summary = {
        "instances": len(qc),
        "statuses": dict(Counter(
            row["status"] for row in qc
        )),
        "chain_copy_records": len(inventory),
        "entity_records": len(entities),
        "biological_partner_confirmed": False,
        "training_labels_approved": False,
    }

    (
        OUT / "03b_01d_summary.json"
    ).write_text(
        json.dumps(
            summary, indent=2, ensure_ascii=False
        ),
        encoding="utf-8",
    )

    print("\n===== 03B-1D SUMMARY =====")
    print(json.dumps(
        summary, indent=2, ensure_ascii=False
    ))


if __name__ == "__main__":
    main()
