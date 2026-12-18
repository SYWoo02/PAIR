#!/usr/bin/env python3
"""QC-R3M-22A: Resolver approval and residue-file inventory.

Read-only. No automatic training eligibility.
"""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
BASE = QC / "outputs/mapping_qc"

V2 = BASE / "09_chain_resolver_v2_adjudication.csv"
OUT = BASE / "37_residue_qc_readiness.json"

with V2.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 3391
assert len({r["instance"] for r in rows}) == 3391

approval_fields = [
    "chain_identity_final_approved",
    "residue_mapping_final_approved",
    "partner_final_approved",
    "contact_final_approved",
    "training_eligible",
]

print("===== QC-R3M-22A READINESS =====")
print("Resolver rows:", len(rows))

print("\nFINAL APPROVAL FLAG COUNTS:")
approvals = {}

for field in approval_fields:
    counts = Counter(
        r.get(field, "").strip().upper()
        for r in rows
    )
    approvals[field] = dict(counts)
    print(field, dict(counts))

print("\nRESOLVER V2 CHAIN COMPARISON:")
comparison = Counter(
    (
        r["resolver_v2_status"],
        "SAME" if r["legacy_selected_chain"].strip()
                  == r["resolver_v2_chain"].strip()
        else "DIFFERENT"
    )
    for r in rows
)

for key, count in sorted(comparison.items()):
    print(key, count)

print("\nDIFFERENT CHAIN EXAMPLES:")
shown = 0

for r in rows:
    if r["legacy_selected_chain"].strip() == \
       r["resolver_v2_chain"].strip():
        continue
    print(
        r["instance"],
        "status:", r["resolver_v2_status"],
        "legacy:", repr(r["legacy_selected_chain"]),
        "v2:", repr(r["resolver_v2_chain"]),
    )
    shown += 1
    if shown >= 15:
        break

print("\n===== RESIDUE QC FILE DISCOVERY =====")

roots = [
    ROOT / "data_curation/processed/sabdab2",
    QC / "outputs",
]

candidate_files = []

for directory in roots:
    for path in directory.rglob("*"):
        if not path.is_file():
            continue

        name = path.name.lower()

        if not any(
            x in name for x in (
                "residue", "contact", "interface",
                "paratope", "epitope"
            )
        ):
            continue

        if not (
            name.endswith(".csv")
            or name.endswith(".tsv")
            or name.endswith(".jsonl")
            or name.endswith(".parquet")
        ):
            continue

        record = {
            "path": str(path.relative_to(ROOT)),
            "size_mb": round(
                path.stat().st_size / (1024 ** 2), 2
            ),
            "columns": [],
        }

        if path.suffix in (".csv", ".tsv"):
            delimiter = "\t" if path.suffix == ".tsv" else ","
            try:
                with path.open(
                    encoding="utf-8-sig", newline=""
                ) as f:
                    record["columns"] = next(
                        csv.reader(f, delimiter=delimiter), []
                    )
            except Exception as exc:
                record["header_error"] = str(exc)

        elif path.suffix == ".parquet":
            try:
                import pyarrow.parquet as pq
                pf = pq.ParquetFile(path)
                record["columns"] = pf.schema_arrow.names
                record["rows"] = pf.metadata.num_rows
            except Exception as exc:
                record["header_error"] = str(exc)

        elif path.suffix == ".jsonl":
            try:
                with path.open(encoding="utf-8") as f:
                    first = f.readline().strip()
                if first:
                    obj = json.loads(first)
                    if isinstance(obj, dict):
                        record["columns"] = list(obj)
            except Exception as exc:
                record["header_error"] = str(exc)

        candidate_files.append(record)

candidate_files.sort(key=lambda x: x["path"])

print("Candidate files:", len(candidate_files))

for record in candidate_files:
    print("\nFILE:", record["path"])
    print("SIZE MB:", record["size_mb"])
    print("COLUMNS:", record["columns"][:50])
    if "rows" in record:
        print("ROWS:", record["rows"])
    if "header_error" in record:
        print("ERROR:", record["header_error"])

summary = {
    "resolver_rows": len(rows),
    "approval_counts": approvals,
    "chain_comparison": {
        "|".join(k): v for k, v in comparison.items()
    },
    "residue_files": candidate_files,
    "training_approval_changed": False,
}

OUT.write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\nSAVED:", OUT)
print("TRAINING APPROVAL CHANGES: NONE")
