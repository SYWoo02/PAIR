#!/usr/bin/env python3
"""PAIR-3D 03b-1C: Antigen component and domain scope audit.

Diagnostic only:
- Antigen components are geometry-derived candidates.
- No automatic biological partner confirmation.
- No label approval or curated mapping modification.

Requires numpy, scipy, biopython.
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
SRC = PILOT / "outputs/structure_resolution"
PREV = PILOT / "outputs/validation"
OUT = PREV

# Antigen-chain graph threshold: diagnostic only.
AG_LINK_A = 8.0

# Actual interface definition remains 5 A.
INTERFACE_A = 5.0


def rows(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def save(path, data, preferred):
    fields = preferred + sorted(
        {key for row in data for key in row}
        - set(preferred)
    )

    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(data)


def index_by_pid(items):
    result = defaultdict(list)

    for item in items:
        result[item["pilot_id"]].append(item)

    return result


def col(cif, key):
    value = cif.get(key, [])

    return (
        value
        if isinstance(value, list)
        else [value] if value is not None else []
    )


def entity_map(cif):
    chains = col(cif, "_struct_asym.id")
    ids = col(cif, "_struct_asym.entity_id")

    if not chains or len(chains) != len(ids):
        raise ValueError("Malformed _struct_asym")

    return dict(zip(chains, ids))


def assembly_copies(
    cif, assembly_id, parse_expression
):
    aids = col(
        cif, "_pdbx_struct_assembly_gen.assembly_id"
    )
    asym = col(
        cif, "_pdbx_struct_assembly_gen.asym_id_list"
    )
    expressions = col(
        cif, "_pdbx_struct_assembly_gen.oper_expression"
    )

    if (
        not aids
        or len(aids) != len(asym)
        or len(aids) != len(expressions)
    ):
        raise ValueError(
            "Malformed _pdbx_struct_assembly_gen"
        )

    pairs = set()

    for aid, members, expression in zip(
        aids, asym, expressions
    ):
        if aid != assembly_id:
            continue

        for operator_sequence in parse_expression(
            expression
        ):
            for chain in members.split(","):
                chain = chain.strip()

                if chain:
                    pairs.add((
                        chain,
                        tuple(operator_sequence),
                    ))

    return sorted(pairs)


def uid(chain, ops):
    return (
        chain
        + "|"
        + json.dumps(
            list(ops), separators=(",", ":")
        )
    )


def extract_atoms(
    original,
    chain,
    positions,
    opids,
    transforms,
    transform,
):
    result = []

    for pos, site_atoms in original.get(
        chain, {}
    ).items():
        if positions is not None and pos not in positions:
            continue

        for atom in site_atoms:
            xyz = transform(
                atom["xyz"], opids, transforms
            )

            result.append((
                np.asarray(
                    xyz, dtype=np.float64
                ),
                str(pos),
                atom["resname"],
            ))

    return result


def min_distance(left, right):
    if not left or not right:
        return None

    A = np.stack([x[0] for x in left])
    B = np.stack([x[0] for x in right])

    distances, _ = cKDTree(B).query(
        A, k=1, eps=0
    )

    return float(np.min(distances))


def contact_counts(
    left,
    chain_atom_groups,
    radius=INTERFACE_A,
):
    """Unique residue pairs, preserving chain-copy identity."""

    if not left:
        return 0, 0, 0, {}

    A = np.stack([a[0] for a in left])
    pairs = set()
    per_chain = {}

    for chain_copy, right in chain_atom_groups.items():
        if not right:
            per_chain[chain_copy] = 0
            continue

        B = np.stack([a[0] for a in right])

        matches = cKDTree(B).query_ball_point(
            A, r=radius + 1e-8
        )

        local = {
            (
                left[i][1],
                chain_copy,
                right[j][1],
            )
            for i, js in enumerate(matches)
            for j in js
            if np.linalg.norm(
                A[i] - B[j]
            ) <= radius + 1e-8
        }

        pairs |= local
        per_chain[chain_copy] = len(local)

    nb_count = len({
        x[0] for x in pairs
    })

    ag_count = len({
        (x[1], x[2]) for x in pairs
    })

    return (
        len(pairs),
        nb_count,
        ag_count,
        per_chain,
    )


def components(copy_ids, edges):
    parents = {
        key: key for key in copy_ids
    }

    def find(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)

        if ra != rb:
            parents[rb] = ra

    groups = defaultdict(list)

    for key in copy_ids:
        groups[find(key)].append(key)

    return sorted(
        (
            sorted(values)
            for values in groups.values()
        ),
        key=lambda values: values[0],
    )


def main():
    OUT.mkdir(
        parents=True, exist_ok=True
    )

    # Reuse validated earlier-stage functions.
    enum = runpy.run_path(str(
        PILOT / "scripts/"
        "02c_enumerate_assembly_candidates.py"
    ))

    canon = runpy.run_path(str(
        PILOT / "scripts/"
        "02d_02_export_canonical_coordinates.py"
    ))

    parse_expression = enum["parse_expression"]

    cif_read = canon["cif_read"]
    structure_atoms = canon["structure_atoms"]
    get_operators = canon["operators"]
    transform = canon["transform"]

    manifest = rows(
        PILOT / "outputs/selection/"
        "pilot_20_manifest.csv"
    )

    candidates = index_by_pid(rows(
        SRC / "02c_assembly_candidates.csv"
    ))

    geometry = index_by_pid(rows(
        SRC / "02c_assembly_geometry_qc.csv"
    ))

    canonical_residues = index_by_pid(rows(
        SRC / "02d_02_canonical_residues.csv"
    ))

    domain_inventory = index_by_pid(rows(
        PREV / "03b_01b_domain_inventory.csv"
    ))

    old_contacts = index_by_pid(rows(
        PILOT / "outputs/contacts/"
        "03a_instance_qc.csv"
    ))

    graph_edges = []
    component_rows = []
    contact_rows = []
    audits = []

    for sample in manifest:
        pid = sample["pilot_id"]

        report = {
            "pilot_id": pid,
            "pdb_id": sample["pdb_id"],
            "status": "REVIEW",
            "biological_partner_confirmed": "NOT_ASSESSED",
            "contact_labels_approved": "FALSE",
        }

        local_edges = []
        local_components = []
        local_contacts = []

        try:
            if (
                len(candidates[pid]) != 1
                or len(geometry[pid]) != 1
                or geometry[pid][0].get(
                    "geometry_status"
                ) != "GEOMETRY_VALIDATED"
            ):
                report["status"] = "ASSEMBLY_REVIEW"
                continue

            candidate = candidates[pid][0]

            if (
                candidate["candidate_id"]
                != geometry[pid][0].get("candidate_id")
            ):
                raise ValueError(
                    "02c candidate/geometry ID mismatch"
                )

            cif = cif_read(
                sample["structure_path"]
            )

            entity = entity_map(cif)

            nb = sample["nb_chain"]
            ag = sample["ag_chain"]

            if nb not in entity or ag not in entity:
                raise ValueError(
                    "Selected chain missing struct_asym entity"
                )

            nb_ops = tuple(json.loads(
                candidate["nb_operator_sequence_json"]
            ))

            ag_ops = tuple(json.loads(
                candidate["ag_operator_sequence_json"]
            ))

            nb_copy = (nb, nb_ops)
            selected_ag = uid(ag, ag_ops)

            copies = assembly_copies(
                cif,
                candidate["assembly_id"],
                parse_expression,
            )

            if (
                nb_copy not in copies
                or (ag, ag_ops) not in copies
            ):
                raise ValueError(
                    "Selected NB/AG copy absent from assembly"
                )

            # Same antigen polymer entity only.
            same_ag = [
                (chain, op)
                for chain, op in copies
                if entity.get(chain) == entity[ag]
            ]

            if not same_ag:
                raise ValueError(
                    "No same-entity antigen copies"
                )

            all_chains = (
                {nb}
                | {chain for chain, op in same_ag}
            )

            original, _ = structure_atoms(
                cif,
                candidate["model_id"],
                all_chains,
            )

            transforms = get_operators(cif)

            ag_positions = {
                r["label_seq_id"]
                for r in canonical_residues[pid]
                if r["role"] == "AG"
            }

            nb_positions = {
                r["label_seq_id"]
                for r in canonical_residues[pid]
                if r["role"] == "NB"
            }

            if not ag_positions or not nb_positions:
                raise ValueError(
                    "Missing canonical NB/AG positions"
                )

            full_ag_atoms = {}
            mapped_ag_atoms = {}

            for chain, op in same_ag:
                key = uid(chain, op)

                full_ag_atoms[key] = extract_atoms(
                    original, chain, None,
                    op, transforms, transform,
                )

                mapped_ag_atoms[key] = extract_atoms(
                    original, chain, ag_positions,
                    op, transforms, transform,
                )

                if not full_ag_atoms[key]:
                    raise ValueError(
                        "Antigen copy has no coordinates: "
                        + key
                    )

            if not mapped_ag_atoms[selected_ag]:
                raise ValueError(
                    "Selected mapped antigen has no coordinates"
                )

            # Antigen-only graph.
            # Does not use any VHH contact information.
            keys = sorted(full_ag_atoms)
            linked = []

            for i, a in enumerate(keys):
                for b in keys[i + 1:]:
                    distance = min_distance(
                        full_ag_atoms[a],
                        full_ag_atoms[b],
                    )

                    local_edges.append({
                        "pilot_id": pid,
                        "copy_a": a,
                        "copy_b": b,
                        "min_full_chain_distance_A":
                            round(distance, 6),
                        "linked_8A":
                            str(distance <= AG_LINK_A).upper(),
                        "linked_10A":
                            str(distance <= 10.0).upper(),
                    })

                    if distance <= AG_LINK_A:
                        linked.append((a, b))

            comp_groups = components(
                keys, linked
            )

            comp_map = {
                key: "COMP_{:02d}".format(i)
                for i, group in enumerate(
                    comp_groups, 1
                )
                for key in group
            }

            for i, group in enumerate(
                comp_groups, 1
            ):
                local_components.append({
                    "pilot_id": pid,
                    "component_id":
                        "COMP_{:02d}".format(i),
                    "assembly_id":
                        candidate["assembly_id"],
                    "antigen_entity_id": entity[ag],
                    "chain_copy_ids_json":
                        json.dumps(group),
                    "copy_count": len(group),
                    "contains_selected_ag":
                        str(
                            selected_ag in group
                        ).upper(),
                    "basis":
                        "SAME_ENTITY_PLUS_8A_FULL_CHAIN_GEOMETRY",
                    "biological_component_confirmed":
                        "FALSE",
                })

            # Domains are independently proposed by 03b-1B.
            # Homology candidates are not confirmed VHHs.
            domains = [
                (
                    "CURATED_VHH",
                    nb_positions,
                    "CURATED_MAPPING",
                )
            ]

            for row in domain_inventory[pid]:
                if not row["region_id"].startswith(
                    "HOMOLOGY_CANDIDATE_"
                ):
                    continue

                start = int(row["start"])
                end = int(row["end"])

                domains.append((
                    row["region_id"],
                    {
                        str(x)
                        for x in range(start, end + 1)
                    },
                    "SEQUENCE_SIMILARITY_ONLY",
                ))

            per_domain = defaultdict(dict)

            for name, region, evidence in domains:
                vhh_atoms = extract_atoms(
                    original, nb, region,
                    nb_ops, transforms, transform,
                )

                # Per-antigen-chain-copy geometry.
                for key in keys:
                    right = mapped_ag_atoms[key]

                    distance = min_distance(
                        vhh_atoms, right
                    )

                    (
                        pair_count,
                        nb_count,
                        ag_count,
                        _,
                    ) = contact_counts(
                        vhh_atoms,
                        {key: right},
                    )

                    per_domain[name][key] = distance

                    local_contacts.append({
                        "pilot_id": pid,
                        "domain_region": name,
                        "region_evidence": evidence,
                        "component_id": comp_map[key],
                        "ag_chain_copy_id": key,
                        "selected_ag_copy":
                            str(key == selected_ag).upper(),
                        "nb_observed_atoms": len(vhh_atoms),
                        "ag_mapped_atoms": len(right),
                        "min_distance_A": (
                            ""
                            if distance is None
                            else round(distance, 6)
                        ),
                        "contact_pairs_5A": pair_count,
                        "nb_interface_residues_5A":
                            nb_count,
                        "ag_interface_residues_5A":
                            ag_count,
                        "label_valid": "FALSE",
                    })

                # Aggregate each antigen component,
                # preserving chain-copy-residue identity.
                for comp in local_components:
                    group = json.loads(
                        comp["chain_copy_ids_json"]
                    )

                    ag_group = {
                        key: mapped_ag_atoms[key]
                        for key in group
                    }

                    (
                        pair_count,
                        nb_count,
                        ag_count,
                        _,
                    ) = contact_counts(
                        vhh_atoms, ag_group
                    )

                    values = [
                        per_domain[name][key]
                        for key in group
                        if per_domain[name][key] is not None
                    ]

                    local_contacts.append({
                        "pilot_id": pid,
                        "domain_region": name,
                        "region_evidence": evidence,
                        "component_id":
                            comp["component_id"],
                        "ag_chain_copy_id":
                            "COMPONENT_ALL",
                        "selected_ag_copy":
                            comp["contains_selected_ag"],
                        "nb_observed_atoms": len(vhh_atoms),
                        "ag_mapped_atoms": sum(
                            len(v)
                            for v in ag_group.values()
                        ),
                        "min_distance_A": (
                            ""
                            if not values
                            else round(min(values), 6)
                        ),
                        "contact_pairs_5A": pair_count,
                        "nb_interface_residues_5A":
                            nb_count,
                        "ag_interface_residues_5A":
                            ag_count,
                        "label_valid": "FALSE",
                    })

            curated_selected = (
                per_domain["CURATED_VHH"][selected_ag]
            )

            # Independent cross-check with 03a.
            if len(old_contacts[pid]) == 1:
                original_min = old_contacts[
                    pid
                ][0].get("global_min_distance_A", "")

                if (
                    original_min
                    and curated_selected is not None
                ):
                    difference = abs(
                        float(original_min)
                        - curated_selected
                    )

                    report[
                        "03a_selected_chain_abs_diff_A"
                    ] = round(difference, 6)

                    if difference > 0.01:
                        raise ValueError(
                            "03a selected-chain mismatch: "
                            + str(difference)
                        )

            other_curated = [
                distance
                for key, distance
                in per_domain["CURATED_VHH"].items()
                if (
                    key != selected_ag
                    and distance is not None
                )
            ]

            report.update({
                "status":
                    "COMPONENT_CANDIDATES_GENERATED",
                "antigen_same_entity_copies": len(keys),
                "antigen_component_candidates":
                    len(comp_groups),
                "selected_ag_component":
                    comp_map[selected_ag],
                "curated_selected_ag_min_A":
                    round(curated_selected, 6),
                "curated_other_ag_min_A": (
                    ""
                    if not other_curated
                    else round(min(other_curated), 6)
                ),
                "component_scope":
                    "GEOMETRY_CANDIDATE_ONLY",
                "component_selection":
                    "NOT_ADJUDICATED",
            })

            if len(comp_groups) > 1:
                report["review_reason"] = (
                    "MULTIPLE_AG_COMPONENT_CANDIDATES"
                )
            elif (
                curated_selected > 5.0
                and other_curated
                and min(other_curated) <= 5.0
            ):
                report["review_reason"] = (
                    "SELECTED_AG_CHAIN_MISSES_OTHER_CHAIN_CONTACT"
                )
            else:
                report["review_reason"] = (
                    "COMPONENT_BIOLOGICAL_EVIDENCE_REQUIRED"
                )

            # Commit only if the complete instance succeeded.
            graph_edges.extend(local_edges)
            component_rows.extend(local_components)
            contact_rows.extend(local_contacts)

        except Exception as exc:
            report["status"] = "ERROR"
            report["error"] = (
                type(exc).__name__
                + ": "
                + str(exc)
            )

        finally:
            audits.append(report)

            print(
                pid,
                report["status"],
                "copies=",
                report.get(
                    "antigen_same_entity_copies", "-"
                ),
                "components=",
                report.get(
                    "antigen_component_candidates", "-"
                ),
                "reason=",
                report.get(
                    "review_reason",
                    report.get("error", "-"),
                ),
            )

    save(
        OUT / "03b_01c_antigen_chain_edges.csv",
        graph_edges,
        [
            "pilot_id",
            "copy_a",
            "copy_b",
            "min_full_chain_distance_A",
            "linked_8A",
            "linked_10A",
        ],
    )

    save(
        OUT / "03b_01c_partner_components.csv",
        component_rows,
        [
            "pilot_id",
            "component_id",
            "assembly_id",
            "antigen_entity_id",
            "chain_copy_ids_json",
            "copy_count",
            "contains_selected_ag",
            "basis",
            "biological_component_confirmed",
        ],
    )

    save(
        OUT / "03b_01c_domain_partner_contacts.csv",
        contact_rows,
        [
            "pilot_id",
            "domain_region",
            "region_evidence",
            "component_id",
            "ag_chain_copy_id",
            "selected_ag_copy",
            "nb_observed_atoms",
            "ag_mapped_atoms",
            "min_distance_A",
            "contact_pairs_5A",
            "nb_interface_residues_5A",
            "ag_interface_residues_5A",
            "label_valid",
        ],
    )

    save(
        OUT / "03b_01c_partner_resolution_qc.csv",
        audits,
        [
            "pilot_id",
            "pdb_id",
            "status",
            "antigen_same_entity_copies",
            "antigen_component_candidates",
            "selected_ag_component",
            "curated_selected_ag_min_A",
            "curated_other_ag_min_A",
            "03a_selected_chain_abs_diff_A",
            "review_reason",
            "component_scope",
            "component_selection",
            "biological_partner_confirmed",
            "contact_labels_approved",
            "error",
        ],
    )

    summary = {
        "instances": len(audits),
        "statuses": dict(Counter(
            r["status"] for r in audits
        )),
        "components": len(component_rows),
        "antigen_edges": len(graph_edges),
        "domain_partner_records": len(contact_rows),
        "component_threshold_A": AG_LINK_A,
        "contact_threshold_A": INTERFACE_A,
        "biological_partner_approved": False,
        "training_labels_approved": False,
    }

    (
        OUT / "03b_01c_summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== 03B-1C SUMMARY =====")
    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
