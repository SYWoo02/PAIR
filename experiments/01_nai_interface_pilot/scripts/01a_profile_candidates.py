#!/usr/bin/env python3

import csv
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data_curation"

FILES = {
    "eligibility":
        DATA / "reports/combined/step11a_v2/11a_pair_eligibility_audit.csv",

    "sabdab2_pairs":
        DATA / "reports/sabdab2/multimodal_qc/step9c/09c_nai_pair_manifest.csv",

    "deepnano_contacts":
        DATA / "processed/deepnano/deepnano_interface_contact_qc.csv",

    "sabdab2_mapping":
        DATA / "processed/sabdab2/sabdab2_full_instance_mapping.csv",
}

FIELDS = {
    "eligibility": [
        "source_dataset",
        "final_training_eligible",
        "biological_partner_confirmed",
        "paratope_epitope_labels_generated",
        "mapping_state",
        "coordinate_state",
        "structure_file_state",
        "partner_evidence_state",
    ],

    "sabdab2_pairs": [
        "geometry_status",
        "assembly_geometry_status",
        "partner_qc_status",
        "eligible_for_labeling",
        "pair_integration_status",
    ],

    "deepnano_contacts": [
        "curation_status",
        "contact_status",
        "contact_scope",
    ],

    "sabdab2_mapping": [
        "source_structure_status",
        "nanobody_mapping_status",
        "antigen_mapping_status",
    ],
}

def read_rows(path):
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        yield from csv.DictReader(f)

def show_counts(name, rows):
    rows = list(rows)

    print("\n===== {} =====".format(name))
    print("Total records:", len(rows))

    for field in FIELDS[name]:
        counter = Counter(
            (row.get(field) or "<EMPTY>")
            for row in rows
        )

        print("\n[{}]".format(field))

        for value, count in counter.most_common(15):
            print("  {}: {}".format(value, count))

    return rows

def main():
    all_rows = {}

    for name, path in FILES.items():
        if not path.is_file():
            print("MISSING:", path)
            continue

        all_rows[name] = show_counts(
            name, read_rows(path)
        )

    # Dataset별 적격성 분포
    if "eligibility" in all_rows:
        print("\n===== ELIGIBILITY BY SOURCE =====")

        counts = defaultdict(Counter)

        for row in all_rows["eligibility"]:
            source = row.get("source_dataset", "<EMPTY>")
            state = row.get(
                "final_training_eligible", "<EMPTY>"
            )
            counts[source][state] += 1

        for source, counter in sorted(counts.items()):
            print("\nSource:", source)
            for state, count in counter.most_common():
                print(" ", repr(state), count)

    # 실제 구조 파일 존재 여부
    if "sabdab2_mapping" in all_rows:
        print("\n===== SABDAB2 STRUCTURE FILES =====")

        paths = set()

        for row in all_rows["sabdab2_mapping"]:
            raw = (row.get("source_structure_path") or "").strip()

            if raw:
                paths.add(raw)

        found = 0
        missing = []

        for raw in sorted(paths):
            path = Path(raw)

            if not path.is_absolute():
                path = DATA / path

            if path.is_file():
                found += 1
            else:
                missing.append(raw)

        print("Unique paths:", len(paths))
        print("Existing:", found)
        print("Missing:", len(missing))

        for path in missing[:15]:
            print(" MISSING:", path)

    print("\n===== DONE =====")
    print("Read-only candidate profiling complete.")

if __name__ == "__main__":
    main()
