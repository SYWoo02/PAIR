#!/usr/bin/env python3
"""PAIR-3D Pilot 02c-2: Assembly coordinate validation.

Read-only:
- Apply mmCIF assembly operators to NB/AG chain copies.
- Validate rigid-body geometry and minimum heavy-atom distance.
- Compare previous QC where appropriate.
- Never approve biological partners or contact labels automatically.

Requires: Python >= 3.8, numpy, scipy, biopython.
"""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def col(cif, name):
    value = cif.get(name, [])
    if isinstance(value, list):
        return value
    return [value] if value is not None else []


def valid(value):
    return str(value).strip() not in ("", ".", "?", "None")


def load_cif(path):
    path = Path(path)

    if path.suffix == ".gz":
        with gzip.open(str(path), "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)

    return MMCIF2Dict(str(path))


def get_operators(cif):
    prefix = "_pdbx_struct_oper_list."

    names = ["id"]
    names += [
        "matrix[{}][{}]".format(i, j)
        for i in range(1, 4)
        for j in range(1, 4)
    ]
    names += [
        "vector[{}]".format(i)
        for i in range(1, 4)
    ]

    values = [col(cif, prefix + name) for name in names]

    if not values[0]:
        raise ValueError("Missing assembly operator table")

    if any(len(v) != len(values[0]) for v in values):
        raise ValueError("Inconsistent operator table")

    operators = {}

    for items in zip(*values):
        operator_id = items[0]
        numbers = [float(x) for x in items[1:]]

        R = np.array(
            numbers[:9], dtype=np.float64
        ).reshape(3, 3)

        t = np.array(
            numbers[9:], dtype=np.float64
        )

        if not (
            np.isfinite(R).all()
            and np.isfinite(t).all()
        ):
            raise ValueError(
                "Nonfinite operator: " + operator_id
            )

        orth_error = np.max(
            np.abs(R.T @ R - np.eye(3))
        )
        determinant = np.linalg.det(R)

        if (
            orth_error > 1e-4
            or abs(abs(determinant) - 1.0) > 1e-4
        ):
            raise ValueError(
                "Nonrigid operator: " + operator_id
            )

        if operator_id in operators:
            raise ValueError(
                "Duplicate operator: " + operator_id
            )

        operators[operator_id] = (R, t)

    return operators


def get_chain_atoms(cif, model_id, selected_chains):
    required = [
        "_atom_site.label_asym_id",
        "_atom_site.type_symbol",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_seq_id",
        "_atom_site.auth_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
    ]

    columns = {
        name: col(cif, name)
        for name in required
    }

    n = len(columns["_atom_site.label_asym_id"])

    if n == 0:
        raise ValueError("No atom_site records")

    for name, values in columns.items():
        if len(values) != n:
            raise ValueError(
                "Missing/inconsistent column: " + name
            )

    models = col(
        cif, "_atom_site.pdbx_PDB_model_num"
    )
    altlocs = col(
        cif, "_atom_site.label_alt_id"
    )
    occupancies = col(
        cif, "_atom_site.occupancy"
    )

    if not models:
        models = ["1"] * n

    if not altlocs:
        altlocs = ["."] * n

    if not occupancies:
        occupancies = ["1"] * n

    if any(
        len(v) != n
        for v in (models, altlocs, occupancies)
    ):
        raise ValueError("Invalid optional atom_site columns")

    # key -> (selection_priority, xyz)
    # Temporary atom-wise altloc policy.
    atoms = defaultdict(dict)
    altloc_count = 0

    xyz_columns = (
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
    )

    for i in range(n):
        chain = columns["_atom_site.label_asym_id"][i]

        if chain not in selected_chains:
            continue

        if models[i] != model_id:
            continue

        element = columns["_atom_site.type_symbol"][i]

        if element.upper() in ("H", "D"):
            continue

        xyz = np.array(
            [float(columns[k][i]) for k in xyz_columns],
            dtype=np.float64,
        )

        if not np.isfinite(xyz).all():
            raise ValueError(
                "Nonfinite atom coordinate at row {}".format(i)
            )

        alt = altlocs[i]

        if alt not in ("", ".", "?"):
            altloc_count += 1

        occupancy = (
            float(occupancies[i])
            if valid(occupancies[i])
            else 0.0
        )

        atom_key = (
            columns["_atom_site.label_seq_id"][i],
            columns["_atom_site.auth_seq_id"][i],
            columns["_atom_site.pdbx_PDB_ins_code"][i],
            columns["_atom_site.label_comp_id"][i],
            columns["_atom_site.label_atom_id"][i],
        )

        priority = (
            occupancy,
            int(alt in ("", ".", "?")),
            int(alt == "A"),
            str(alt),
        )

        previous = atoms[chain].get(atom_key)

        if previous is None or priority > previous[0]:
            atoms[chain][atom_key] = (
                priority, xyz
            )

    result = {}

    for chain in selected_chains:
        points = [
            entry[1]
            for entry in atoms[chain].values()
        ]

        if not points:
            raise ValueError(
                "No heavy atoms for chain {}".format(chain)
            )

        result[chain] = np.stack(points)

    return result, altloc_count


def apply_operators(xyz, operator_ids, operators):
    """Apply operator expression right-to-left."""

    transformed = xyz.copy()

    for operator_id in reversed(operator_ids):
        if operator_id not in operators:
            raise ValueError(
                "Unknown operator: " + operator_id
            )

        R, t = operators[operator_id]

        # Row-vector representation of R*x + t
        transformed = transformed @ R.T + t

    return transformed


def minimum_distance(xyz_a, xyz_b):
    tree = cKDTree(xyz_b)

    distances, _ = tree.query(
        xyz_a, k=1, eps=0.0
    )

    return float(np.min(distances))


def internal_geometry_error(original, transformed):
    """Compare selected pairwise intrachain distances."""

    n = len(original)

    if n < 2:
        return 0.0

    indices = sorted(set([
        0, n // 4, n // 2, 3 * n // 4, n - 1
    ]))

    max_error = 0.0

    for i in range(len(indices)):
        for j in range(i + 1, len(indices)):
            a = indices[i]
            b = indices[j]

            d_before = np.linalg.norm(
                original[a] - original[b]
            )
            d_after = np.linalg.norm(
                transformed[a] - transformed[b]
            )

            max_error = max(
                max_error,
                abs(d_before - d_after)
            )

    return float(max_error)


def load_previous_qc(data_root):
    sab_path = data_root / (
        "reports/sabdab2/multimodal_qc/step9c/"
        "09c_nai_pair_manifest.csv"
    )

    deepnano_path = data_root / (
        "processed/deepnano/"
        "deepnano_interface_contact_qc.csv"
    )

    sab = {}

    for row in read_csv(sab_path):
        key = (
            row.get("instance", ""),
            row.get("nb_label_chain", ""),
            row.get("ag_label_chain", ""),
        )
        sab[key] = row

    deepnano = {
        row.get("sample_id", ""): row
        for row in read_csv(deepnano_path)
    }

    return sab, deepnano


def compare_existing_qc(manifest, candidate, qc,
                        asu_distance, assembly_distance):

    if manifest["source_dataset"] == "DeepNano":
        old = qc[1].get(
            manifest["source_record_id"], {}
        )

        reference = old.get(
            "minimum_distance_A", ""
        ).strip()

        scope = "DEEPNANO_FULL_OBSERVED_CHAIN_VS_ASU"
        observed = asu_distance

    else:
        key = (
            manifest["instance"],
            manifest["nb_chain"],
            manifest["ag_chain"],
        )

        old = qc[0].get(key, {})

        if not old:
            return "", "", "", "NO_PRIOR_QC_ROW"

        prior_assembly = old.get(
            "assembly_id", ""
        ).strip()

        prior_assembly_distance = old.get(
            "assembly_min_distance_A", ""
        ).strip()

        if (
            valid(prior_assembly_distance)
            and prior_assembly == candidate["assembly_id"]
            and valid(old.get("nb_operator_sequence", ""))
            and valid(old.get("ag_operator_sequence", ""))
        ):
            # Operator sequence equivalence still requires review.
            reference = prior_assembly_distance
            observed = assembly_distance
            scope = "ASSEMBLY_QC_OPERATOR_REVIEW_REQUIRED"

        else:
            reference = old.get(
                "min_heavy_distance_A", ""
            ).strip()
            observed = asu_distance
            scope = "SABDAB2_ASU_QC_VS_ASU"

    try:
        reference_value = float(reference)
    except (ValueError, TypeError):
        return scope, "", "", "REFERENCE_UNAVAILABLE"

    difference = abs(reference_value - observed)

    status = (
        "WITHIN_0.01A"
        if difference <= 0.01
        else "DIFFERENCE_REVIEW"
    )

    return (
        scope,
        reference_value,
        round(difference, 6),
        status,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project-root", type=Path, default=None
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None
    )

    args = parser.parse_args()

    root = (
        args.project_root
        or Path(__file__).resolve().parents[3]
    ).resolve()

    pilot = root / "experiments/01_nai_interface_pilot"

    output = (
        args.output_dir
        or pilot / "outputs/structure_resolution"
    )

    output.mkdir(parents=True, exist_ok=True)

    manifest = read_csv(
        pilot / "outputs/selection/pilot_20_manifest.csv"
    )

    candidates = read_csv(
        output / "02c_assembly_candidates.csv"
    )

    enumeration = read_csv(
        output / "02c_assembly_enumeration_per_instance.csv"
    )

    enumeration_index = {
        row["pilot_id"]: row
        for row in enumeration
    }

    candidate_index = defaultdict(list)

    for candidate in candidates:
        candidate_index[candidate["pilot_id"]].append(
            candidate
        )

    qc = load_previous_qc(root / "data_curation")

    results = []

    for sample in manifest:
        pilot_id = sample["pilot_id"]
        group = sample["selection_group"]

        sample_candidates = candidate_index.get(
            pilot_id, []
        )

        if not sample_candidates:
            status = enumeration_index.get(
                pilot_id, {}
            ).get("status", "NO_ENUMERATION_RECORD")

            results.append({
                "pilot_id": pilot_id,
                "selection_group": group,
                "geometry_status": "NOT_COMPUTED",
                "resolution_status": status,
                "contact_extraction_allowed": "FALSE",
            })

            print(
                "{:<15} {:<22} {}".format(
                    pilot_id, group, status
                )
            )
            continue

        try:
            cif = load_cif(
                Path(sample["structure_path"])
            )

            model_id = sample_candidates[0]["model_id"]

            if any(
                c["model_id"] != model_id
                for c in sample_candidates
            ):
                raise ValueError(
                    "Inconsistent candidate model IDs"
                )

            atoms, altloc_count = get_chain_atoms(
                cif,
                model_id,
                {
                    sample["nb_chain"],
                    sample["ag_chain"],
                },
            )

            operators = get_operators(cif)

            original_nb = atoms[sample["nb_chain"]]
            original_ag = atoms[sample["ag_chain"]]

            asu_distance = minimum_distance(
                original_nb, original_ag
            )

            for candidate in sample_candidates:
                result = {
                    "pilot_id": pilot_id,
                    "selection_group": group,
                    "source_dataset": sample["source_dataset"],
                    "pdb_id": sample["pdb_id"],
                    "candidate_id": candidate["candidate_id"],
                    "model_id": model_id,
                    "assembly_id": candidate["assembly_id"],
                    "nb_operator_sequence_json":
                        candidate["nb_operator_sequence_json"],
                    "ag_operator_sequence_json":
                        candidate["ag_operator_sequence_json"],
                    "nb_heavy_atoms": len(original_nb),
                    "ag_heavy_atoms": len(original_ag),
                    "altloc_rows": altloc_count,
                    "asu_min_distance_A": round(
                        asu_distance, 6
                    ),
                    "contact_extraction_allowed": "FALSE",
                    "biological_partner_confirmed":
                        "NOT_ASSESSED",
                }

                try:
                    nb_ops = json.loads(
                        candidate["nb_operator_sequence_json"]
                    )
                    ag_ops = json.loads(
                        candidate["ag_operator_sequence_json"]
                    )

                    transformed_nb = apply_operators(
                        original_nb, nb_ops, operators
                    )
                    transformed_ag = apply_operators(
                        original_ag, ag_ops, operators
                    )

                    nb_error = internal_geometry_error(
                        original_nb, transformed_nb
                    )
                    ag_error = internal_geometry_error(
                        original_ag, transformed_ag
                    )

                    assembly_distance = minimum_distance(
                        transformed_nb,
                        transformed_ag,
                    )

                    (
                        qc_scope,
                        qc_reference,
                        qc_difference,
                        qc_status,
                    ) = compare_existing_qc(
                        sample,
                        candidate,
                        qc,
                        asu_distance,
                        assembly_distance,
                    )

                    rigid_ok = max(
                        nb_error, ag_error
                    ) <= 1e-5

                    result.update({
                        "assembly_min_distance_A": round(
                            assembly_distance, 6
                        ),
                        "nb_internal_distance_max_error_A":
                            round(nb_error, 10),
                        "ag_internal_distance_max_error_A":
                            round(ag_error, 10),
                        "existing_qc_comparison_scope":
                            qc_scope,
                        "existing_qc_distance_A":
                            qc_reference,
                        "existing_qc_abs_diff_A":
                            qc_difference,
                        "existing_qc_status":
                            qc_status,
                        "geometry_status": (
                            "GEOMETRY_VALIDATED"
                            if rigid_ok
                            else "RIGIDITY_ERROR"
                        ),
                        "resolution_status": (
                            "GEOMETRY_VALIDATED_METADATA_ONLY"
                            if rigid_ok
                            else "FAILED"
                        ),
                    })

                except Exception as exc:
                    result["geometry_status"] = "ERROR"
                    result["resolution_status"] = "FAILED"
                    result["error"] = "{}: {}".format(
                        type(exc).__name__, exc
                    )

                results.append(result)

                print(
                    "{:<15} {:<22} {:<29} "
                    "ASU={} ASM={} QC={}".format(
                        pilot_id,
                        group,
                        result["geometry_status"],
                        result.get("asu_min_distance_A", "-"),
                        result.get("assembly_min_distance_A", "-"),
                        result.get("existing_qc_status", "-"),
                    )
                )

        except Exception as exc:
            results.append({
                "pilot_id": pilot_id,
                "selection_group": group,
                "geometry_status": "ERROR",
                "resolution_status": "FAILED",
                "error": "{}: {}".format(
                    type(exc).__name__, exc
                ),
                "contact_extraction_allowed": "FALSE",
            })

            print(
                "{} ERROR: {}".format(pilot_id, exc)
            )

    fields = sorted({
        key
        for result in results
        for key in result
    })

    csv_path = output / "02c_assembly_geometry_qc.csv"

    with csv_path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "instances": len(manifest),
        "result_rows": len(results),
        "geometry_status_counts": dict(Counter(
            r["geometry_status"]
            for r in results
        )),
        "resolution_status_counts": dict(Counter(
            r["resolution_status"]
            for r in results
        )),
        "automatic_contact_label_approval": False,
        "coordinate_arrays_saved": False,
        "note": (
            "Geometry validation only. "
            "Biological partner and label eligibility "
            "require separate adjudication."
        ),
    }

    summary_path = (
        output / "02c_assembly_geometry_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary, indent=2, ensure_ascii=False
        ),
        encoding="utf-8",
    )

    print("\n===== ASSEMBLY GEOMETRY SUMMARY =====")
    print(json.dumps(summary, indent=2))
    print("\nCSV:", csv_path)
    print("Source structures were not modified.")


if __name__ == "__main__":
    main()
