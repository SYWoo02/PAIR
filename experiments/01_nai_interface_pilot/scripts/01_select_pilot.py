#!/usr/bin/env python3
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data_curation"
OUT = ROOT / "experiments/01_nai_interface_pilot/outputs/selection"

SAB_PAIRS = DATA / (
    "reports/sabdab2/multimodal_qc/step9c/"
    "09c_nai_pair_manifest.csv"
)
SAB_MAPPING = DATA / (
    "processed/sabdab2/sabdab2_full_instance_mapping.csv"
)
DEEPNANO_QC = DATA / (
    "processed/deepnano/deepnano_interface_contact_qc.csv"
)
UNIFIED = DATA / (
    "reports/combined/step10c/"
    "10c_unified_nai_pair_manifest.csv"
)

QUOTAS = {
    "normal_deepnano": 4,
    "normal_sabdab2": 4,
    "assembly_exception": 4,
    "mapping_exception": 4,
    "contact_boundary": 4,
}

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def value(row, key):
    return (row.get(key) or "").strip()

def rank(row):
    key = (
        row["source_dataset"] + "|" +
        row["source_record_id"]
    )
    return hashlib.sha256(
        ("PAIR3D_PILOT_V1_42|" + key).encode()
    ).hexdigest()

def resolve_path(raw, pdb_id, source):
    candidates = []

    if raw:
        p = Path(raw)
        candidates.append(p if p.is_absolute() else DATA / p)

    if source == "DeepNano" and pdb_id:
        for suffix in (".cif", ".cif.gz"):
            candidates.append(
                DATA / "raw/deepnano/pdb" / (pdb_id + suffix)
            )

    for p in candidates:
        if p.is_file():
            return str(p.resolve())

    return ""

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    unified = read_csv(UNIFIED)
    mappings = read_csv(SAB_MAPPING)
    sab_pairs = read_csv(SAB_PAIRS)
    dn_qc = read_csv(DEEPNANO_QC)

    mapping_by_instance = {
        value(r, "instance"): r for r in mappings
    }

    unified_by_source = {
        (value(r, "source_dataset"),
         value(r, "source_record_id")): r
        for r in unified
    }

    # SAbDab2의 source_record_id는 일반적으로
    # instance|nb_chain|ag_chain 형태이다.
    sab_unified_index = {}
    for r in unified:
        if value(r, "source_dataset") != "SAbDab2":
            continue
        sid = value(r, "source_record_id")
        sab_unified_index[sid] = r

    candidates = []

    for r in sab_pairs:
        instance = value(r, "instance")
        nb = value(r, "nb_label_chain")
        ag = value(r, "ag_label_chain")
        pdb_id = value(r, "pdb_id").lower()

        source_id = "{}|{}|{}".format(instance, nb, ag)
        u = sab_unified_index.get(source_id, {})
        m = mapping_by_instance.get(instance, {})

        raw_path = (
            value(r, "source_structure_path")
            or value(m, "source_structure_path")
        )

        path = resolve_path(raw_path, pdb_id, "SAbDab2")

        if not path:
            continue

        geometry = value(r, "geometry_status")
        partner = value(r, "partner_qc_status")
        assembly = value(r, "assembly_geometry_status")
        nbmap = value(m, "nanobody_mapping_status")
        agmap = value(m, "antigen_mapping_status")

        base = {
            "source_dataset": "SAbDab2",
            "source_record_id": source_id,
            "unified_record_id": value(u, "unified_record_id"),
            "unified_join_status": (
                "MATCHED" if u else "UNRESOLVED"
            ),
            "instance": instance,
            "pdb_id": pdb_id,
            "nb_chain": nb,
            "ag_chain": ag,
            "structure_path": path,
            "geometry_status": geometry,
            "partner_qc_status": partner,
            "assembly_geometry_status": assembly,
            "assembly_id": value(r, "assembly_id"),
            "nb_operator_sequence": value(
                r, "nb_operator_sequence"
            ),
            "ag_operator_sequence": value(
                r, "ag_operator_sequence"
            ),
            "nb_mapping_status": nbmap,
            "ag_mapping_status": agmap,
            "curation_status": "",
            "contact_status": "",
            "training_eligible": "NOT_ASSESSED",
            "pilot_only": "TRUE",
        }

        group = None

        if geometry in {
            "NEAR_5_TO_10A",
            "DISTANT_GT_10A",
            "NO_COORDINATES_FOR_PAIR",
            "MISSING_MAPPED_SIDE",
        }:
            # Mapping 문제만 있는 사례는 별도 그룹에서 처리
            if geometry != "MISSING_MAPPED_SIDE":
                group = "contact_boundary"

        if group is None and (
            assembly not in ("", "ASSEMBLY_CONTACT_LE_5A")
            or partner in {
                "ASSEMBLY_NEAR_REVIEW",
                "ASSEMBLY_NOT_SHARED_REVIEW",
                "ASSEMBLY_CONTACT_CANDIDATE",
            }
        ):
            group = "assembly_exception"

        if group is None and (
            nbmap != "MAPPED"
            or agmap != "PROTEIN_ANTIGEN_MAPPED"
            or partner == "MAPPING_REVIEW"
        ):
            group = "mapping_exception"

        if group is None and (
            geometry == "CONTACT_LE_5A"
            and partner == "METADATA_CANDIDATE"
            and nbmap == "MAPPED"
            and agmap == "PROTEIN_ANTIGEN_MAPPED"
        ):
            group = "normal_sabdab2"

        if group:
            base["selection_group"] = group
            candidates.append(base)

    for r in dn_qc:
        sample_id = value(r, "sample_id")
        u = unified_by_source.get(
            ("DeepNano", sample_id), {}
        )

        if value(r, "curation_status") != "VERIFIED":
            continue
        if value(r, "contact_status") != "CONTACT_PASS_6A":
            continue

        pdb_id = value(r, "pdb_id").lower()
        path = resolve_path(
            value(u, "source_structure_path"),
            pdb_id,
            "DeepNano",
        )
        if not path:
            continue

        candidates.append({
            "source_dataset": "DeepNano",
            "source_record_id": sample_id,
            "unified_record_id": value(u, "unified_record_id"),
            "unified_join_status": (
                "MATCHED" if u else "UNRESOLVED"
            ),
            "instance": sample_id,
            "pdb_id": pdb_id,
            "nb_chain": value(r, "nanobody_chain_label"),
            "ag_chain": value(r, "antigen_chain_label"),
            "structure_path": path,
            "geometry_status": "",
            "partner_qc_status": "UNVERIFIED",
            "assembly_geometry_status": "",
            "assembly_id": "",
            "nb_operator_sequence": "",
            "ag_operator_sequence": "",
            "nb_mapping_status": "",
            "ag_mapping_status": "",
            "curation_status": value(r, "curation_status"),
            "contact_status": value(r, "contact_status"),
            "training_eligible": "NOT_ASSESSED",
            "pilot_only": "TRUE",
            "selection_group": "normal_deepnano",
        })

    selected = []
    used_pdb = set()
    selected_keys = set()

    for group, quota in QUOTAS.items():
        pool = sorted(
            (
                r for r in candidates
                if r["selection_group"] == group
            ),
            key=rank
        )

        taken = 0
        for r in pool:
            key = (
                r["source_dataset"],
                r["source_record_id"]
            )
            if key in selected_keys:
                continue
            if r["pdb_id"] in used_pdb:
                continue

            selected.append(dict(r))
            selected_keys.add(key)
            used_pdb.add(r["pdb_id"])
            taken += 1

            if taken == quota:
                break

        print(
            "{}: selected {}/{} from {} candidates".format(
                group, taken, quota, len(pool)
            )
        )

    if len(selected) != sum(QUOTAS.values()):
        raise RuntimeError(
            "Only {} / 20 unique-PDB pilot candidates found. "
            "Review group availability; do not silently "
            "relax the selection rules.".format(len(selected))
        )

    for idx, r in enumerate(selected, start=1):
        r["pilot_id"] = "NAI_PILOT_{:03d}".format(idx)

    columns = [
        "pilot_id",
        "selection_group",
        "source_dataset",
        "source_record_id",
        "unified_record_id",
        "unified_join_status",
        "instance",
        "pdb_id",
        "nb_chain",
        "ag_chain",
        "structure_path",
        "geometry_status",
        "partner_qc_status",
        "assembly_geometry_status",
        "assembly_id",
        "nb_operator_sequence",
        "ag_operator_sequence",
        "nb_mapping_status",
        "ag_mapping_status",
        "curation_status",
        "contact_status",
        "training_eligible",
        "pilot_only",
    ]

    csv_path = OUT / "pilot_20_manifest.csv"

    with csv_path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(selected)

    summary = {
        "schema_version": "1.0",
        "total_selected": len(selected),
        "group_counts": dict(Counter(
            r["selection_group"] for r in selected
        )),
        "source_counts": dict(Counter(
            r["source_dataset"] for r in selected
        )),
        "unique_pdb_count": len(used_pdb),
        "unresolved_unified_joins": sum(
            r["unified_join_status"] == "UNRESOLVED"
            for r in selected
        ),
        "selection_scope": "pilot_validation_only",
        "seed_policy": "sha256_stable_rank_v1_42",
    }

    json_path = OUT / "pilot_selection_summary.json"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n===== PILOT SELECTION SUMMARY =====")
    print(json.dumps(summary, indent=2))
    print("Manifest:", csv_path)
    print("Summary:", json_path)
    print("Original curation files unchanged.")

if __name__ == "__main__":
    main()
