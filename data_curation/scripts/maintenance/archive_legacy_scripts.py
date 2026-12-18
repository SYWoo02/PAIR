#!/usr/bin/env python3
import argparse
import csv
import hashlib
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path("./data_curation")

FILES = [
    "scripts/diagnose_ppiref50k_global_monomer_mismatch.py",
    "scripts/download_ppiref_original_cif_test.py",
    "scripts/test_ppiref50k_sequence_rebuild.py",
    "scripts/sabdab2/06_prepare_structure_pilot.py",
    "scripts/sabdab2/07_download_structure_pilot.py",
    "scripts/sabdab2/08_audit_pilot_original_chains.py",
    "scripts/sabdab2/09_map_pilot_nanobody_sequences.py",
    "scripts/sabdab2/10_audit_pilot_antigen_entities.py",
    "scripts/sabdab2/11_resolve_pilot_protein_antigens.py",
    "scripts/sabdab2/12_validate_pilot_contacts.py",
]

ARCHIVE = ROOT / "archive/legacy_scripts"
MANIFEST = ARCHIVE / "archive_move_manifest.csv"

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def destination(rel):
    p = Path(rel)
    if "sabdab2" in p.parts:
        return ARCHIVE / "sabdab2_pilot" / p.name
    if "test" in p.name:
        return ARCHIVE / "ppiref_tests" / p.name
    return ARCHIVE / "ppiref_diagnostics" / p.name

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args()

    if args.apply and args.restore:
        raise SystemExit("Choose either --apply or --restore")

    if args.restore:
        if not MANIFEST.exists():
            raise FileNotFoundError(MANIFEST)

        with MANIFEST.open(newline="") as f:
            rows = list(csv.DictReader(f))

        # 복원 전 전체 파일 검증
        for r in rows:
            src = ROOT / r["archived_path"]
            dst = ROOT / r["original_path"]
            if not src.is_file():
                raise FileNotFoundError(src)
            if dst.exists():
                raise RuntimeError(f"Restore collision: {dst}")
            if sha256(src) != r["sha256"]:
                raise RuntimeError(f"Hash mismatch: {src}")

        for r in rows:
            src = ROOT / r["archived_path"]
            dst = ROOT / r["original_path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            if sha256(dst) != r["sha256"]:
                raise RuntimeError(f"Restored hash mismatch: {dst}")
            print("RESTORED:", dst)

        MANIFEST.rename(MANIFEST.with_suffix(".restored.csv"))
        print("RESTORE COMPLETE")
        return

    plan = []

    for rel in FILES:
        src = ROOT / rel
        dst = destination(rel)

        if not src.is_file():
            raise FileNotFoundError(src)
        if dst.exists():
            raise RuntimeError(f"Archive collision: {dst}")

        plan.append({
            "original_path": str(src.relative_to(ROOT)),
            "archived_path": str(dst.relative_to(ROOT)),
            "sha256": sha256(src),
            "archived_at": datetime.now().isoformat()
        })

    print("===== ARCHIVE PLAN =====")
    for item in plan:
        print(
            item["original_path"],
            "->",
            item["archived_path"]
        )

    if not args.apply:
        print("\nDRY RUN: no files moved")
        return

    if MANIFEST.exists():
        raise RuntimeError(f"Existing manifest: {MANIFEST}")

    ARCHIVE.mkdir(parents=True, exist_ok=True)

    # 복원 기록을 먼저 저장해 이동 중 문제 발생에 대비
    with MANIFEST.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=plan[0].keys())
        writer.writeheader()
        writer.writerows(plan)

    for item in plan:
        src = ROOT / item["original_path"]
        dst = ROOT / item["archived_path"]

        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))

        if sha256(dst) != item["sha256"]:
            raise RuntimeError(f"Hash mismatch: {dst}")

        print("MOVED:", item["original_path"])

    print("\nARCHIVE COMPLETE:", len(plan), "files")

if __name__ == "__main__":
    main()
