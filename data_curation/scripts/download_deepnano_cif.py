import csv
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = (
    ROOT / "raw/deepnano/DeepNano/data/Sabdab/"
    "all_binding_site_data_5A.csv"
)

OUT_DIR = ROOT / "raw/deepnano/pdb"
OUT_DIR.mkdir(parents=True, exist_ok=True)

with CSV_PATH.open(newline="") as f:
    rows = list(csv.DictReader(f))

pdb_ids = sorted({r["pdb"].lower() for r in rows})

success = []
failed = []

for i, pdb_id in enumerate(pdb_ids, 1):
    output_path = OUT_DIR / f"{pdb_id}.cif"

    if output_path.exists() and output_path.stat().st_size > 0:
        success.append(pdb_id)
        print(f"[{i}/{len(pdb_ids)}] SKIP {pdb_id}")
        continue

    url = f"https://files.rcsb.org/download/{pdb_id}.cif"

    downloaded = False

    for attempt in range(3):
        try:
            tmp_path = output_path.with_suffix(".cif.part")

            urllib.request.urlretrieve(url, tmp_path)

            with tmp_path.open("rb") as f:
                header = f.read(100).lstrip()

            if not header.startswith(b"data_"):
                raise ValueError("Not a valid mmCIF header")

            tmp_path.replace(output_path)
            downloaded = True
            break

        except Exception as e:
            print(f"  Retry {attempt + 1}: {e}")
            time.sleep(2 * (attempt + 1))

    if downloaded:
        success.append(pdb_id)
        print(f"[{i}/{len(pdb_ids)}] OK {pdb_id}")
    else:
        failed.append(pdb_id)
        print(f"[{i}/{len(pdb_ids)}] FAILED {pdb_id}")

    time.sleep(0.2)

report = ROOT / "reports/deepnano_download_status.txt"
report.parent.mkdir(parents=True, exist_ok=True)

report.write_text(
    f"Total PDB IDs: {len(pdb_ids)}\n"
    f"Success: {len(success)}\n"
    f"Failed: {len(failed)}\n\n"
    + "\n".join(failed)
    + "\n"
)

print("\n=== DOWNLOAD SUMMARY ===")
print("Total:", len(pdb_ids))
print("Success:", len(success))
print("Failed:", len(failed))
print("Report:", report)
