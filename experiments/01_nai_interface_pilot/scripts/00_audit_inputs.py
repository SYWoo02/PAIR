#!/usr/bin/env python3

from pathlib import Path
import csv
import gzip
import json

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data_curation"
PILOT = ROOT / "experiments/01_nai_interface_pilot"
OUT = PILOT / "outputs/audit/input_inventory.json"

INPUTS = {
    "unified_pairs":
        "reports/combined/step10c/10c_unified_nai_pair_manifest.csv",
    "eligibility":
        "reports/combined/step11a_v2/11a_pair_eligibility_audit.csv",
    "structure_sources":
        "processed/sabdab2/sabdab2_nai_structure_source_manifest.csv",
    "instance_mapping":
        "processed/sabdab2/sabdab2_full_instance_mapping.csv",
    "nanobody_mapping":
        "processed/sabdab2/sabdab2_full_nanobody_residue_mapping.csv",
    "antigen_mapping":
        "processed/sabdab2/sabdab2_full_antigen_residue_mapping.csv",
    "sabdab2_pairs":
        "reports/sabdab2/multimodal_qc/step9c/09c_nai_pair_manifest.csv",
    "sabdab2_complexes":
        "reports/sabdab2/multimodal_qc/step9c/09c_nai_complex_manifest.csv",
    "partner_qc":
        "reports/sabdab2/partner_assembly_qc/step7d/07d_partner_qc_pair_manifest.csv",
    "nanobody_residues":
        "reports/sabdab2/multimodal_qc/step9c/09c_nai_nanobody_residues.csv.gz",
    "antigen_residues":
        "reports/sabdab2/multimodal_qc/step9c/09c_nai_antigen_residues.csv.gz",
    "cdr_mapping":
        "reports/sabdab2/cdr_qc/step8c/08c_imgt_structure_residue_mapping.csv.gz",
    "deepnano_binding_sites":
        "raw/deepnano/DeepNano-data/all_binding_site_data_5A.csv",
    "deepnano_contact_qc":
        "processed/deepnano/deepnano_interface_contact_qc.csv",
    "sabdab2_geometry_qc":
        "reports/sabdab2/partner_geometry_qc/06_partner_geometry_pairs.csv",
    "legacy_pilot_contact_qc":
        "archive/legacy_reports/sabdab2/pilot_interface_contact_qc.csv",
}

STRUCTURE_ROOTS = {
    "deepnano_cif": "raw/deepnano/pdb",
    "ppiref_cif": "raw/ppiref/original_cif"
}

def inspect_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open

    with opener(
        path, "rt", encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        samples = []

        for _, row in zip(range(2), reader):
            samples.append(row)

    return columns, samples

def main():
    results = {}
    print("===== PAIR-3D NAI INPUT AUDIT =====")
    print("Project root:", ROOT)

    for name, rel in INPUTS.items():
        path = DATA / rel

        if not path.is_file():
            print("[MISSING]", name, rel)
            results[name] = {
                "exists": False,
                "path": rel
            }
            continue

        try:
            columns, samples = inspect_csv(path)
            results[name] = {
                "exists": True,
                "path": rel,
                "size_mb": round(
                    path.stat().st_size / 1048576, 3
                ),
                "columns": columns,
                "sample_rows": samples
            }

            print("\n[FOUND]", name)
            print(" Path:", rel)
            print(" Columns:", columns)

            for i, row in enumerate(samples, 1):
                preview = {
                    k: str(v)[:90]
                    for k, v in list(row.items())[:6]
                }
                print(" Sample", i, preview)

        except Exception as exc:
            print("[ERROR]", name, str(exc))
            results[name] = {
                "exists": True,
                "path": rel,
                "read_error": str(exc)
            }

    roots = {}
    print("\n===== STRUCTURE ROOTS =====")

    for name, rel in STRUCTURE_ROOTS.items():
        path = DATA / rel
        roots[name] = {
            "path": rel,
            "exists": path.is_dir()
        }
        print(name, "FOUND" if path.is_dir() else "MISSING")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "inputs": results,
                "structure_roots": roots
            },
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    found = sum(
        1 for r in results.values()
        if r["exists"] and "read_error" not in r
    )
    print("\n===== SUMMARY =====")
    print("Readable inputs:", found, "/", len(INPUTS))
    print("Saved:", OUT)
    print("Curated files were not modified.")

if __name__ == "__main__":
    main()
