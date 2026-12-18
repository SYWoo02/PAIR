#!/usr/bin/env python3
"""PAIR-3D 03b-2C: DeepNano residue annotation concordance.

Compare DeepNano source binding-site labels with the 5-A
contact residues of the originally selected NB/AG chain copies.

Diagnostic only. No index-base, partner, or label approval.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "experiments/01_nai_interface_pilot"
VALID = PILOT / "outputs/validation"
STRUCT = PILOT / "outputs/structure_resolution"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, records, preferred):
    fields = preferred + sorted(
        {key for row in records for key in row}
        - set(preferred)
    )

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)


def group_by_pid(records):
    out = defaultdict(list)

    for row in records:
        out[row["pilot_id"]].append(row)

    return out


def observed(value):
    return str(value).strip().lower() in (
        "true", "1", "yes"
    )


def parse_seqids(value):
    data = json.loads(value)
    if not isinstance(data, list):
        raise ValueError("Contact sequence ID field is not a list")
    return {str(x) for x in data}


def metrics(source_sites, predicted, universe):
    """Prediction=structure; reference=original annotation."""
    source_sites = source_sites & universe
    predicted = predicted & universe

    tp = len(source_sites & predicted)
    fp = len(predicted - source_sites)
    fn = len(source_sites - predicted)
    tn = len(universe - (source_sites | predicted))

    precision = (
        tp / (tp + fp) if tp + fp else None
    )
    recall = (
        tp / (tp + fn) if tp + fn else None
    )
    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else None
    )
    jaccard = (
        tp / (tp + fp + fn)
        if tp + fp + fn else None
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "jaccard": jaccard,
    }


def main():
    VALID.mkdir(parents=True, exist_ok=True)

    source_qc = group_by_pid(read_csv(
        VALID / "03b_02a_original_annotation_link_audit.csv"
    ))

    sequence_qc = group_by_pid(read_csv(
        VALID / "03b_02b_sequence_mapping_qc.csv"
    ))

    site_mapping = group_by_pid(read_csv(
        VALID / "03b_02b_site_index_mapping.csv"
    ))

    pairing = group_by_pid(read_csv(
        VALID / "03b_01e_copy_pairing_geometry.csv"
    ))

    canonical = group_by_pid(read_csv(
        STRUCT / "02d_02_canonical_residues.csv"
    ))

    results = []
    qc_results = []

    deepnano_pids = sorted(
        pid
        for pid, rows in source_qc.items()
        if (
            len(rows) == 1
            and rows[0]["source_dataset"].lower()
                == "deepnano"
        )
    )

    for pid in deepnano_pids:
        report = {
            "pilot_id": pid,
            "status": "REVIEW",
            "index_base_confirmed": "FALSE",
            "biological_partner_confirmed": "FALSE",
            "training_labels_approved": "FALSE",
            "error": "",
        }

        local = []

        try:
            if len(sequence_qc[pid]) != 1:
                raise ValueError(
                    "Sequence mapping QC not unique"
                )

            sq = sequence_qc[pid][0]

            if (
                sq["status"]
                != "SEQUENCE_MAPPING_DIAGNOSTIC_COMPLETE"
            ):
                raise ValueError(
                    "Sequence mapping QC not complete"
                )

            selected = [
                row for row in pairing[pid]
                if (
                    row["domain_region"] == "CURATED_VHH"
                    and row["selected_nb_copy"] == "TRUE"
                    and row["selected_ag_copy"] == "TRUE"
                )
            ]

            if len(selected) != 1:
                raise ValueError(
                    "Expected exactly one selected "
                    "NB/AG geometry record"
                )

            selected = selected[0]

            if selected["geometry_observed"] != "TRUE":
                raise ValueError(
                    "Selected pair has no observable geometry"
                )

            scopes = {}

            for role in ("NB", "AG"):
                items = [
                    row for row in canonical[pid]
                    if row["role"] == role
                ]

                ids = [
                    str(row["label_seq_id"])
                    for row in items
                ]

                if len(ids) != len(set(ids)):
                    raise ValueError(
                        f"Duplicate canonical {role} residue"
                    )

                universe = {
                    str(row["label_seq_id"])
                    for row in items
                    if observed(row["coordinate_mask"])
                }

                if not universe:
                    raise ValueError(
                        f"Empty observed scope: {role}"
                    )

                scopes[role] = universe

            for role, field in (
                ("NB", "nb_contact_seqids_json"),
                ("AG", "ag_contact_seqids_json"),
            ):
                universe = scopes[role]
                raw_geometry = parse_seqids(
                    selected[field]
                )

                if not raw_geometry <= universe:
                    raise ValueError(
                        f"{role} geometry contains "
                        "residues outside observed scope"
                    )

                role_mappings = [
                    row for row in site_mapping[pid]
                    if row["role"] == role
                ]

                for base in (0, 1):
                    hypothesis = f"{base}-BASED"
                    sites = [
                        row for row in role_mappings
                        if row["hypothesis"] == hypothesis
                    ]

                    if not sites:
                        raise ValueError(
                            f"No site mappings for {role} "
                            + hypothesis
                        )

                    counts = Counter(
                        row["site_status"]
                        for row in sites
                    )

                    invalid = len(sites) - (
                        counts["MAPPED_OBSERVED"]
                        + counts["MAPPED_NO_COORDINATE"]
                    )

                    mapped = {
                        row["label_seq_id"]
                        for row in sites
                        if row["site_status"]
                            == "MAPPED_OBSERVED"
                    }

                    if not mapped <= universe:
                        raise ValueError(
                            "Mapped site outside observed scope"
                        )

                    # Never score an incomplete index
                    # hypothesis as though it were valid.
                    scoring_valid = invalid == 0

                    row_out = {
                        "pilot_id": pid,
                        "role": role,
                        "index_hypothesis": hypothesis,
                        "original_site_count": len(sites),
                        "mapped_observed_sites": len(mapped),
                        "original_sites_missing_coordinates":
                            counts["MAPPED_NO_COORDINATE"],
                        "unmapped_or_invalid_sites": invalid,
                        "observed_residue_universe":
                            len(universe),
                        "structure_contact_residues":
                            len(raw_geometry),
                        "scoring_valid": str(
                            scoring_valid
                        ).upper(),
                        "scoring_status": (
                            "VALID_DIAGNOSTIC"
                            if scoring_valid
                            else "INVALID_INDEX_HYPOTHESIS"
                        ),
                        "ground_truth_approved": "FALSE",
                    }

                    if scoring_valid:
                        values = metrics(
                            mapped, raw_geometry, universe
                        )

                        row_out.update(values)

                        row_out["shared_residue_ids_json"] = (
                            json.dumps(
                                sorted(
                                    mapped & raw_geometry,
                                    key=int,
                                )
                            )
                        )

                        row_out["source_only_ids_json"] = (
                            json.dumps(
                                sorted(
                                    mapped - raw_geometry,
                                    key=int,
                                )
                            )
                        )

                        row_out["geometry_only_ids_json"] = (
                            json.dumps(
                                sorted(
                                    raw_geometry - mapped,
                                    key=int,
                                )
                            )
                        )

                    local.append(row_out)

            report["status"] = "CONCORDANCE_DIAGNOSTIC_COMPLETE"
            report["comparison_records"] = len(local)
            report["selected_min_distance_A"] = (
                selected["min_distance_A"]
            )
            report["selected_contact_pairs_5A"] = (
                selected["contact_pairs_5A"]
            )

            results.extend(local)

        except Exception as exc:
            report["status"] = "ERROR"
            report["error"] = (
                type(exc).__name__ + ": " + str(exc)
            )

        finally:
            qc_results.append(report)

            print(
                pid,
                report["status"],
                "comparisons:",
                report.get("comparison_records", "-"),
                "error:",
                report["error"],
            )

    write_csv(
        VALID / "03b_02c_contact_concordance.csv",
        results,
        [
            "pilot_id", "role", "index_hypothesis",
            "original_site_count",
            "mapped_observed_sites",
            "original_sites_missing_coordinates",
            "unmapped_or_invalid_sites",
            "observed_residue_universe",
            "structure_contact_residues",
            "scoring_valid", "scoring_status",
            "TP", "FP", "FN", "TN",
            "precision", "recall", "f1", "jaccard",
            "shared_residue_ids_json",
            "source_only_ids_json",
            "geometry_only_ids_json",
            "ground_truth_approved",
        ],
    )

    write_csv(
        VALID / "03b_02c_concordance_qc.csv",
        qc_results,
        [
            "pilot_id", "status",
            "comparison_records",
            "selected_min_distance_A",
            "selected_contact_pairs_5A",
            "index_base_confirmed",
            "biological_partner_confirmed",
            "training_labels_approved",
            "error",
        ],
    )

    summary = {
        "deepnano_instances": len(qc_results),
        "statuses": dict(Counter(
            row["status"] for row in qc_results
        )),
        "comparison_records": len(results),
        "scorable_comparisons": sum(
            row["scoring_valid"] == "TRUE"
            for row in results
        ),
        "index_base_confirmed": False,
        "training_labels_approved": False,
    }

    (
        VALID / "03b_02c_summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== 03B-2C SUMMARY =====")
    print(json.dumps(
        summary,
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
