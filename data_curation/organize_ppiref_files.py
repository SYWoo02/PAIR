
# Save as: data_curation/organize_ppiref_files.py

import argparse
import csv
import hashlib
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "archive/ppiref"

PROCESSED = ROOT / "processed/ppiref"
SCRIPTS = ROOT / "scripts"
REPORTS = ROOT / "reports"

# Protect essential reproducible outputs.
KEEP_PROCESSED = {
    "ppiref_full_chain_sequences.csv",
    "ppiref_full_chain_sequences_rebuilt_test.csv",
    "ppiref_residue_mapping.csv",
    "ppiref_interface_metadata.csv",
    "ppiref_source_pdb_manifest.csv",
    "ppiref50k_curation_manifest.csv",
    "ppiref50k_final_manifest.csv",
    "ppiref50k_training_interfaces.csv",
    "ppiref50k_rebuilt_test_sequence_qc.csv",
    "ppiref50k_structure_qc_v2.csv",
}

KEEP_REPORTS = {
    "ppiref50k_final_manifest_summary.json",
    "ppiref50k_final_review_interfaces.csv",
    "ppiref50k_rebuilt_test_sequence_qc_summary.json",
    "ppiref50k_ccd_parent_summary.json",
    "ppiref50k_ccd_parent_chain_qc.csv",
    "ppiref50k_ccd_parent_validation.csv",
    "ppiref50k_all_polymer_sequence_audit.csv",
    "ppiref50k_all_polymer_sequence_audit_summary.json",
    "ppiref50k_structure_qc_v2_summary.json",
    "ppiref50k_curation_closure_summary.json",
    "ppiref50k_monomer_mismatch_summary.json",
}

# Keep core pipeline scripts in place.
KEEP_SCRIPTS = {
    "inventory_ppiref.py",
    "download_ppiref_original_cif.py",
    "extract_ppiref_full_sequences.py",
    "build_ppiref_interface_metadata.py",
    "map_ppiref_full_residues.py",
    "finalize_ppiref50k_manifest.py",
    "audit_ppiref50k_all_polymer_sequences.py",
    "audit_ppiref50k_final_sequence_qc.py",
    "audit_ppiref50k_structure_qc.py",
    "validate_ppiref50k_ccd_parents.py",
    "recheck_ppiref50k_chain_case.py",
    "build_ppiref50k_final_manifest.py",
    "analyze_ppiref50k_global_audit_impact.py",
    "diagnose_ppiref50k_global_monomer_mismatch.py",
    "audit_ppiref50k_sequence_rebuild.py",
    "test_ppiref50k_sequence_rebuild.py",
}

ARCHIVE_PROCESSED = {
    "ppiref_full_chain_sequences_rebuilt_v2_test.csv",
    "ppiref_full_chain_sequences_test20.csv",
    "ppiref_interface_metadata_test100.csv",
    "ppiref_mapping_summary_test20.csv",
    "ppiref_residue_mapping_test20.csv",
    "ppiref_source_pdb_manifest_test100.csv",
    "ppiref50k_final_sequence_qc.csv",
    "ppiref50k_structure_qc.csv",
    "ppiref_modified_residue_proposals.csv",
    "ppiref_offset_recovery_proposals.csv",
    "ppiref_partial_recovery_proposals.csv",
    "ppiref_sequence_only_proposals.csv",
    "ppiref_recovery_decision_table.csv",
}

KEEP_FINAL_LOGS = {
    "ppiref50k_final_manifest.log",
    "ppiref50k_structure_qc.log",
    "ppiref50k_chain_case_recheck.log",
    "ppiref50k_ccd_parent_validation.log",
    "ppiref50k_sequence_rebuild_test.log",
}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def processed_category(path):
    name = path.name

    if name in KEEP_PROCESSED:
        return None
    if name in ARCHIVE_PROCESSED:
        return "intermediate"
    if name.startswith("ppiref") and (
        "_test20" in name
        or "_test100" in name
        or "_test10." in name
    ):
        return "test"
    return None

def script_category(path):
    name = path.name

    if name in KEEP_SCRIPTS:
        return None
    if name.startswith("diagnose_ppiref"):
        return "diagnostic"
    if name.startswith("test_ppiref"):
        return "experimental"
    if name in {
        "check_ppiref50k_last3.py",
        "validate_ppiref50k_last_rebuild.py",
        "audit_ppiref50k_sequence_qc_shadow.py",
    }:
        return "experimental"
    return None

def report_category(path):
    name = path.name

    if name in KEEP_REPORTS or name in KEEP_FINAL_LOGS:
        return None

    if not name.startswith("ppiref"):
        return None

    if name.endswith(".log"):
        return "logs"

    if any(token in name for token in (
        "_test20", "_test100", "_test10",
        "_smoke", "_diagnosis",
        "_diagnostics", "_candidate",
        "_proposals", "_recovery",
        "_offset", "_partial",
        "_mismatch_context",
        "_index_shift",
    )):
        return "intermediate"

    return None

def references_script(path, active_scripts):
    name = path.name
    stem = path.stem

    for other in active_scripts:
        if other == path:
            continue
        try:
            text = other.read_text(errors="replace")
        except OSError:
            continue

        # Conservative textual dependency check.
        if name in text or stem in text:
            return other.name

    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply", action="store_true",
        help="Actually move approved files"
    )
    args = parser.parse_args()

    candidates = []

    for path in PROCESSED.glob("*"):
        if path.is_file() and not path.is_symlink():
            cat = processed_category(path)
            if cat:
                candidates.append((
                    path,
                    ARCHIVE / "processed/ppiref" / cat / path.name
                ))

    all_scripts = [
        p for p in SCRIPTS.glob("*.py") if p.is_file()
    ]
    script_candidates = {
        p for p in all_scripts if script_category(p)
    }

    # Check script references from scripts that remain active.
    active_scripts = [
        p for p in all_scripts if p not in script_candidates
    ]

    blocked = []

    for path in sorted(script_candidates):
        dependency = references_script(path, active_scripts)
        if dependency:
            blocked.append((path.name, dependency))
            continue

        cat = script_category(path)
        candidates.append((
            path, ARCHIVE / "scripts" / cat / path.name
        ))

    for path in REPORTS.glob("*"):
        if path.is_file() and not path.is_symlink():
            cat = report_category(path)
            if cat:
                candidates.append((
                    path,
                    ARCHIVE / "reports" / cat / path.name
                ))

    print("=== PPIREF FILE ORGANIZATION ===")
    print("Mode:", "APPLY" if args.apply else "DRY RUN")
    print("Candidate files:", len(candidates))
    print("Blocked script dependencies:", len(blocked))

    for name, dependency in blocked:
        print(f"[BLOCKED] {name} used by {dependency}")

    print("\n=== FILE MOVE PLAN ===")

    conflicts = []
    for src, dst in sorted(candidates):
        rel_src = src.relative_to(ROOT)
        rel_dst = dst.relative_to(ROOT)

        if dst.exists():
            conflicts.append(str(rel_dst))
            print(f"[CONFLICT] {rel_dst}")
        else:
            print(f"[ARCHIVE] {rel_src} -> {rel_dst}")

    if not args.apply:
        print("\nDRY RUN: no files were changed.")
        return

    if conflicts:
        raise RuntimeError(
            "Archive destination conflicts detected; "
            "no files moved. " + str(conflicts[:5])
        )

    ARCHIVE.mkdir(parents=True, exist_ok=True)

    log = ARCHIVE / (
        "archive_moves_" +
        datetime.now().strftime("%Y%m%d_%H%M%S") +
        ".csv"
    )

    with log.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "original_path",
            "archive_path",
            "sha256",
            "size_bytes",
        ])

        for src, dst in sorted(candidates):
            digest = sha256(src)
            size = src.stat().st_size

            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))

            if sha256(dst) != digest:
                raise RuntimeError(
                    f"Checksum mismatch after move: {dst}"
                )

            writer.writerow([
                str(src.relative_to(ROOT)),
                str(dst.relative_to(ROOT)),
                digest,
                size,
            ])
            f.flush()

    print("\n=== ARCHIVE COMPLETED ===")
    print("Moved files:", len(candidates))
    print("Move log:", log)
    print("No files deleted.")

if __name__ == "__main__":
    main()
