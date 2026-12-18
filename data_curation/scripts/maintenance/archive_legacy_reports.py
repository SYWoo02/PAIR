#!/usr/bin/env python3
from pathlib import Path
from datetime import datetime
import argparse
import csv
import hashlib
import json
import os

ROOT = Path("./data_curation")
PLAN = ROOT / "reports/cleanup/cleanup_reports_archive_plan.csv"
ARCHIVE = ROOT / "archive/legacy_reports"
MANIFEST = ARCHIVE / "archive_move_manifest.json"

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def save_manifest(items):
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, MANIFEST)

def move_plan(apply=False):
    if MANIFEST.exists():
        raise RuntimeError(
            f"Existing active manifest: {MANIFEST}. "
            "Check archive state before proceeding."
        )

    with PLAN.open(newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    if len(records) != 43:
        raise RuntimeError(
            f"Expected 43 records, got {len(records)}"
        )

    items = []
    seen = set()

    for row in records:
        if row["status"] != "READY_FOR_ARCHIVE":
            raise RuntimeError(
                f"Not approved: {row['original_path']}"
            )

        src = ROOT / row["original_path"]
        dst = ROOT / row["archive_path"]

        try:
            src.relative_to(ROOT / "reports")
            dst.relative_to(ARCHIVE)
        except ValueError:
            raise RuntimeError("Invalid archive path")

        if src in seen or dst in seen:
            raise RuntimeError("Duplicate plan entry")

        seen.update([src, dst])

        if not src.is_file() or src.is_symlink():
            raise RuntimeError(f"Invalid source: {src}")
        if dst.exists() or dst.is_symlink():
            raise RuntimeError(f"Destination exists: {dst}")

        items.append({
            "original_path": str(src.relative_to(ROOT)),
            "archive_path": str(dst.relative_to(ROOT)),
            "sha256": sha256(src),
            "size_bytes": src.stat().st_size,
            "archived_at": datetime.now().isoformat()
        })

    print("===== REPORT ARCHIVE PLAN =====")
    print("Files:", len(items))
    print(
        "Total MB:",
        round(sum(x["size_bytes"] for x in items) / 1024**2, 2)
    )

    for item in items:
        print(
            item["original_path"],
            "->",
            item["archive_path"]
        )

    if not apply:
        print("\nDRY RUN: No files moved.")
        return

    # Manifest를 먼저 저장하여 중간 종료에도 복원 가능
    save_manifest(items)

    moved = []

    try:
        for item in items:
            src = ROOT / item["original_path"]
            dst = ROOT / item["archive_path"]
            dst.parent.mkdir(parents=True, exist_ok=True)

            # 같은 파일시스템 내에서 이동
            if src.stat().st_dev != dst.parent.stat().st_dev:
                raise RuntimeError("Cross-filesystem move blocked")

            os.replace(src, dst)
            moved.append((src, dst))

            if sha256(dst) != item["sha256"]:
                raise RuntimeError(f"Hash mismatch: {dst}")

            print("MOVED:", item["original_path"], flush=True)

    except Exception:
        print("ERROR: Attempting rollback", flush=True)
        for src, dst in reversed(moved):
            if dst.is_file() and not src.exists():
                os.replace(dst, src)
        raise

    print("\nARCHIVE COMPLETE:", len(items), "/", len(items))
    print("Manifest:", MANIFEST)

def restore():
    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)

    items = json.loads(MANIFEST.read_text(encoding="utf-8"))

    # 전체 복원 가능 상태를 먼저 검사
    for item in items:
        src = ROOT / item["original_path"]
        dst = ROOT / item["archive_path"]

        if dst.is_file() and not src.exists():
            if sha256(dst) != item["sha256"]:
                raise RuntimeError(f"Hash mismatch: {dst}")
        elif src.is_file() and not dst.exists():
            if sha256(src) != item["sha256"]:
                raise RuntimeError(f"Original hash mismatch: {src}")
        else:
            raise RuntimeError(
                f"Ambiguous file state: {src} / {dst}"
            )

    restored = 0

    for item in items:
        src = ROOT / item["original_path"]
        dst = ROOT / item["archive_path"]

        if dst.is_file():
            src.parent.mkdir(parents=True, exist_ok=True)
            os.replace(dst, src)
            restored += 1
            print("RESTORED:", src.relative_to(ROOT))

    completed = MANIFEST.with_name(
        "archive_move_manifest.restored_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".json"
    )
    os.replace(MANIFEST, completed)

    print("\nRESTORE COMPLETE:", restored)
    print("History:", completed)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--restore", action="store_true")
    args = parser.parse_args()

    if args.restore:
        restore()
    else:
        move_plan(apply=args.apply)
