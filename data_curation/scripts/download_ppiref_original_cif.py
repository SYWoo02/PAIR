import argparse
import csv
import gzip
import json
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "processed/ppiref/ppiref_source_pdb_manifest.csv"
OUT = ROOT / "raw/ppiref/original_cif"
REPORTS = ROOT / "reports"

OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

def validate_gzip(path, pdb):
    """Check gzip integrity and basic mmCIF identity."""
    size = path.stat().st_size
    if size == 0:
        raise ValueError("EMPTY_FILE")

    prefix = bytearray()

    with gzip.open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            if len(prefix) < 2 * 1024 * 1024:
                prefix.extend(
                    chunk[:2 * 1024 * 1024 - len(prefix)]
                )

    text = prefix.decode("utf-8", errors="replace")
    if not text.lstrip().startswith("data_"):
        raise ValueError("INVALID_MMCIF_HEADER")

    lines = text.splitlines()
    matched = False

    for i, line in enumerate(lines):
        parts = line.split()
        if not parts or parts[0] != "_entry.id":
            continue

        value = (
            parts[1] if len(parts) >= 2
            else lines[i + 1].strip()
            if i + 1 < len(lines) else ""
        )
        if value.strip("'\"").lower() != pdb.lower():
            raise ValueError("PDB_ID_MISMATCH")
        matched = True
        break

    if not matched:
        raise ValueError("ENTRY_ID_NOT_FOUND")

    return size

def download_one(pdb, attempts):
    gz_path = OUT / f"{pdb}.cif.gz"
    cif_path = OUT / f"{pdb}.cif"

    # Reuse already validated uncompressed pilot files.
    if cif_path.exists() and cif_path.stat().st_size > 0:
        return pdb, "EXISTING_CIF", cif_path.stat().st_size, ""

    if gz_path.exists():
        try:
            size = validate_gzip(gz_path, pdb)
            return pdb, "EXISTING_GZ", size, ""
        except Exception:
            gz_path.unlink()

    url = f"https://files.rcsb.org/download/{pdb}.cif.gz"
    error = ""

    for attempt in range(1, attempts + 1):
        temp = OUT / f"{pdb}.cif.gz.part"

        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "PAIR3D-Curation/1.0"}
            )
            with urllib.request.urlopen(req, timeout=60) as response:
                with temp.open("wb") as f:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        f.write(block)

            size = validate_gzip(temp, pdb)
            temp.replace(gz_path)
            return pdb, "DOWNLOADED", size, ""

        except Exception as exc:
            error = repr(exc)
            temp.unlink(missing_ok=True)

            # A missing entry may be obsolete or unavailable.
            if (
                isinstance(exc, urllib.error.HTTPError)
                and exc.code in (404, 410)
            ):
                break

            if attempt < attempts:
                time.sleep(min(2 ** attempt, 8))

    return pdb, "FAILED", 0, error

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--attempts", type=int, default=3)
    args = ap.parse_args()

    if args.workers < 1 or args.workers > 4:
        ap.error("--workers must be between 1 and 4")

    with MANIFEST.open(newline="") as f:
        rows = list(csv.DictReader(f))

    pdbs = sorted({r["original_pdb_id"].lower() for r in rows})

    if args.limit:
        pdbs = pdbs[:args.limit]

    suffix = f"_test{args.limit}" if args.limit else ""
    status_path = REPORTS / (
        f"ppiref_original_cif_download_status{suffix}.csv"
    )
    summary_path = REPORTS / (
        f"ppiref_original_cif_download_summary{suffix}.json"
    )

    counts = Counter()

    print(f"[START] Target PDBs: {len(pdbs)}", flush=True)

    with status_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pdb_id", "status", "size_bytes", "error"])

        with ThreadPoolExecutor(
            max_workers=args.workers
        ) as pool:
            futures = {
                pool.submit(
                    download_one, pdb, args.attempts
                ): pdb
                for pdb in pdbs
            }

            for index, future in enumerate(
                as_completed(futures), 1
            ):
                pdb = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = (pdb, "FAILED", 0, repr(exc))

                writer.writerow(result)
                f.flush()
                counts[result[1]] += 1

                if index % 100 == 0 or index == len(pdbs):
                    print(
                        f"[PROGRESS] {index}/{len(pdbs)} "
                        f"status={dict(counts)}",
                        flush=True
                    )

    summary = {
        "target_pdbs": len(pdbs),
        "status_counts": dict(counts),
        "successful": sum(
            count for status, count in counts.items()
            if status != "FAILED"
        ),
        "failed": counts["FAILED"],
    }

    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n=== DOWNLOAD SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("Saved:", status_path)
    print("Saved:", summary_path)

if __name__ == "__main__":
    main()
