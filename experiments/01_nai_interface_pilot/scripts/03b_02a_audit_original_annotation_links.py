#!/usr/bin/env python3
"""PAIR-3D 03b-2A: source annotation and index audit.

Read-only source auditing.
Does not approve contacts or infer biological partners.
"""

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "experiments/01_nai_interface_pilot"
OUT = PILOT / "outputs/validation"

DEEPNANO_RAW = (
    ROOT / "data_curation/raw/deepnano/"
    "DeepNano-data/all_binding_site_data_5A.csv"
)
DEEPNANO_QC = (
    ROOT / "data_curation/processed/deepnano/"
    "deepnano_interface_contact_qc.csv"
)
SABDAB_QC = (
    ROOT / "data_curation/reports/sabdab2/"
    "multimodal_qc/step9c/"
    "09c_nai_pair_manifest.csv"
)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore"
        )
        w.writeheader()
        w.writerows(records)


def norm_pdb(value):
    value = (value or "").strip().lower()
    if value.startswith("pdb_"):
        value = value[4:]
    return value


def parse_sites(text, length):
    text = (text or "").strip()

    if text.lower() in ("", "none", "nan", "null"):
        return {
            "status": "MISSING",
            "indices": [],
            "zero_based_in_range": False,
            "one_based_in_range": False,
            "has_zero": False,
            "has_sequence_length_index": False,
            "duplicate_count": 0,
        }

    try:
        indices = [
            int(token.strip())
            for token in text.split(",")
            if token.strip()
        ]
    except ValueError:
        return {
            "status": "NONINTEGER",
            "indices": [],
            "zero_based_in_range": False,
            "one_based_in_range": False,
            "has_zero": False,
            "has_sequence_length_index": False,
            "duplicate_count": 0,
        }

    if not indices:
        return {
            "status": "EMPTY",
            "indices": [],
            "zero_based_in_range": False,
            "one_based_in_range": False,
            "has_zero": False,
            "has_sequence_length_index": False,
            "duplicate_count": 0,
        }

    return {
        "status": "PARSED",
        "indices": indices,
        "zero_based_in_range":
            all(0 <= x < length for x in indices),
        "one_based_in_range":
            all(1 <= x <= length for x in indices),
        "has_zero": 0 in indices,
        "has_sequence_length_index": length in indices,
        "duplicate_count":
            len(indices) - len(set(indices)),
    }


def sample_number(sample_id):
    match = re.fullmatch(
        r"deepnano_(\d+)",
        (sample_id or "").strip(),
        flags=re.IGNORECASE,
    )
    return int(match.group(1)) if match else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    manifest = read(
        PILOT / "outputs/selection/"
        "pilot_20_manifest.csv"
    )
    raw = read(DEEPNANO_RAW)
    deep_qc = read(DEEPNANO_QC)
    sab_qc = read(SABDAB_QC)

    qc_by_id = defaultdict(list)
    qc_by_pdb = defaultdict(list)

    for r in deep_qc:
        qc_by_id[r["sample_id"]].append(r)
        qc_by_pdb[norm_pdb(r["pdb_id"])].append(r)

    sab_by_instance = defaultdict(list)
    for r in sab_qc:
        sab_by_instance[r["instance"]].append(r)

    output = []

    for pilot in manifest:
        pid = pilot["pilot_id"]
        pdb = norm_pdb(pilot["pdb_id"])
        source = pilot["source_dataset"]
        source_id = pilot.get("source_record_id", "")

        result = {
            "pilot_id": pid,
            "pdb_id": pdb,
            "source_dataset": source,
            "source_record_id": source_id,
            "status": "REVIEW",
            "source_link_verified": "FALSE",
            "residue_index_mapping_verified": "FALSE",
            "contact_labels_approved": "FALSE",
            "error": "",
        }

        try:
            if source.lower() == "deepnano":
                candidates = qc_by_id.get(source_id, [])

                if not candidates:
                    candidates = qc_by_pdb.get(pdb, [])

                # Source identity must be unique, not a guess.
                verified = []

                for q in candidates:
                    if norm_pdb(q["pdb_id"]) != pdb:
                        continue

                    idx = sample_number(q["sample_id"])

                    # The raw-row association is a hypothesis
                    # that must be checked by auth chains.
                    if idx is None or not (0 <= idx < len(raw)):
                        continue

                    r = raw[idx]

                    if (
                        norm_pdb(r["pdb"]) == pdb
                        and r["nanobody_chain"]
                            == q["nanobody_chain_auth"]
                        and r["antigen_chain"]
                            == q["antigen_chain_auth"]
                    ):
                        verified.append((q, r, idx))

                if len(verified) != 1:
                    raise ValueError(
                        "Expected one independently chain-matched "
                        "DeepNano raw/QC record; found "
                        + str(len(verified))
                    )

                q, r, raw_idx = verified[0]

                # Do not accept a different source ID silently.
                if (
                    source_id
                    and sample_number(source_id) is not None
                    and source_id != q["sample_id"]
                ):
                    raise ValueError(
                        "Source record ID disagrees with "
                        "matched DeepNano QC sample ID"
                    )

                # Pilot chain IDs use mmCIF label_asym_id.
                if (
                    pilot["nb_chain"]
                        != q["nanobody_chain_label"]
                    or pilot["ag_chain"]
                        != q["antigen_chain_label"]
                ):
                    raise ValueError(
                        "Pilot label chains differ from "
                        "DeepNano QC label chains"
                    )

                nb_seq = r["seq_nanobody"].strip()
                ag_seq = r["seq_antigen"].strip()

                nb = parse_sites(
                    r["binding_site_nanobody"],
                    len(nb_seq),
                )
                ag = parse_sites(
                    r["binding_site_antigen"],
                    len(ag_seq),
                )

                result.update({
                    "deepnano_qc_sample_id": q["sample_id"],
                    "deepnano_raw_row_0base": raw_idx,
                    "nb_auth_chain":
                        q["nanobody_chain_auth"],
                    "ag_auth_chain":
                        q["antigen_chain_auth"],
                    "nb_label_chain":
                        q["nanobody_chain_label"],
                    "ag_label_chain":
                        q["antigen_chain_label"],
                    "nb_sequence_length": len(nb_seq),
                    "ag_sequence_length": len(ag_seq),
                    "nb_site_count": len(nb["indices"]),
                    "ag_site_count": len(ag["indices"]),
                    "nb_has_zero": str(
                        nb["has_zero"]
                    ).upper(),
                    "ag_has_zero": str(
                        ag["has_zero"]
                    ).upper(),
                    "nb_zero_based_in_range": str(
                        nb["zero_based_in_range"]
                    ).upper(),
                    "ag_zero_based_in_range": str(
                        ag["zero_based_in_range"]
                    ).upper(),
                    "nb_one_based_in_range": str(
                        nb["one_based_in_range"]
                    ).upper(),
                    "ag_one_based_in_range": str(
                        ag["one_based_in_range"]
                    ).upper(),
                    "nb_site_duplicates":
                        nb["duplicate_count"],
                    "ag_site_duplicates":
                        ag["duplicate_count"],
                    "nb_site_max": (
                        max(nb["indices"])
                        if nb["indices"] else ""
                    ),
                    "ag_site_max": (
                        max(ag["indices"])
                        if ag["indices"] else ""
                    ),
                    "original_contact_cutoff_A": 5,
                    "prior_qc_contact_cutoff_A": 6,
                    "prior_qc_contact_scope":
                        q["contact_scope"],
                    "prior_qc_status":
                        q["contact_status"],
                    "prior_qc_min_distance_A":
                        q["minimum_distance_A"],
                    "prior_qc_residue_pairs_6A":
                        q["residue_contact_pairs_6A"],
                    "raw_index_association":
                        "QC_SAMPLE_NUMBER_PLUS_AUTH_CHAIN",
                    "source_link_verified": "TRUE",
                })

                if (
                    nb["status"] != "PARSED"
                    or ag["status"] != "PARSED"
                    or nb["duplicate_count"]
                    or ag["duplicate_count"]
                    or not nb["zero_based_in_range"]
                    or not ag["zero_based_in_range"]
                ):
                    result["status"] = "INDEX_REVIEW"
                else:
                    result["status"] = (
                        "SOURCE_LINKED_INDEX_RANGE_VALID"
                    )

            elif source.lower() == "sabdab2":
                matches = sab_by_instance.get(
                    pilot["instance"], []
                )

                matches = [
                    q for q in matches
                    if norm_pdb(q["pdb_id"]) == pdb
                    and q["nb_label_chain"]
                        == pilot["nb_chain"]
                    and q["ag_label_chain"]
                        == pilot["ag_chain"]
                ]

                if len(matches) != 1:
                    raise ValueError(
                        "SAbDab2 instance/chain mapping "
                        "not uniquely matched: "
                        + str(len(matches))
                    )

                q = matches[0]

                result.update({
                    "source_link_verified": "TRUE",
                    "status": "SOURCE_LINKED_GEOMETRY_ONLY",
                    "original_geometry_status":
                        q["geometry_status"],
                    "original_min_distance_A":
                        q["min_heavy_distance_A"],
                    "original_evidence_level":
                        q["evidence_level"],
                    "original_partner_qc_status":
                        q["partner_qc_status"],
                    "original_eligible_for_labeling":
                        q["eligible_for_labeling"],
                    "original_ag_chain_qc_status":
                        q["ag_chain_qc_status"],
                    "original_pair_integration_status":
                        q["pair_integration_status"],
                    "original_contact_cutoff_A": 5,
                    "original_annotation_type":
                        "GEOMETRY_QC_NOT_RESIDUE_LABEL",
                })

            else:
                raise ValueError(
                    "Unexpected source_dataset: " + source
                )

        except Exception as exc:
            result["status"] = "ERROR"
            result["error"] = (
                type(exc).__name__ + ": " + str(exc)
            )

        output.append(result)

        print(
            pid,
            source,
            result["status"],
            "linked=",
            result["source_link_verified"],
            "error=",
            result["error"],
        )

    preferred = [
        "pilot_id",
        "pdb_id",
        "source_dataset",
        "source_record_id",
        "status",
        "source_link_verified",
        "residue_index_mapping_verified",
        "contact_labels_approved",
        "error",
    ]

    fields = preferred + sorted(
        {key for r in output for key in r}
        - set(preferred)
    )

    write(
        OUT / "03b_02a_original_annotation_link_audit.csv",
        output, fields
    )

    summary = {
        "instances": len(output),
        "statuses": dict(Counter(
            r["status"] for r in output
        )),
        "deepnano": sum(
            r["source_dataset"].lower() == "deepnano"
            for r in output
        ),
        "sabdab2": sum(
            r["source_dataset"].lower() == "sabdab2"
            for r in output
        ),
        "source_links_verified": sum(
            r["source_link_verified"] == "TRUE"
            for r in output
        ),
        "residue_index_mapping_verified": False,
        "training_labels_approved": False,
    }

    (
        OUT / "03b_02a_summary.json"
    ).write_text(
        json.dumps(
            summary, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )

    print("\n===== 03B-2A SUMMARY =====")
    print(json.dumps(
        summary, ensure_ascii=False, indent=2
    ))


if __name__ == "__main__":
    main()
