#!/usr/bin/env python3
"""QC-R1: Read-only legacy pipeline inventory.

No changes to data_curation.
No label eligibility decisions.
"""

import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data_curation"
OUT = (
    ROOT / "experiments/02_nai_qc_revalidation"
    / "outputs/inventory"
)
OUT.mkdir(parents=True, exist_ok=True)

POLICIES = {
    "CHAIN_LABEL": r"label_asym_id|original_label_chain",
    "CHAIN_AUTH": r"auth_asym_id|auth_chains",
    "RESIDUE_LABEL": r"label_seq_id",
    "RESIDUE_AUTH": r"auth_seq_id",
    "OCCUPANCY": r"occupancy|occ\s*[<>=]",
    "ALTLOC": r"altloc|label_alt_id",
    "MODEL": r"model_num|first_model|models\[",
    "HEAVY_ATOM": r"type_symbol|element|hydrogen",
    "ASSEMBLY": r"assembly_gen|oper_expression|assembly_id",
    "CONTACT": r"contact|query_ball_point|cKDTree",
    "MAPPING": r"mapping_status|seqkey|alignment",
    "MASK": r"coordinate_mask|observed_mask",
}

STATUS_COLUMNS = [
    "status",
    "geometry_status",
    "contact_status",
    "mapping_status",
    "curation_status",
    "partner_qc_status",
    "qc_status",
    "triage_priority",
    "eligible_for_labeling",
    "training_eligible",
]

KEYWORDS = (
    "qc", "audit", "mapping", "geometry",
    "contact", "manifest", "triage",
    "validation", "assembly",
)

MAX_STATUS_FILES = 30
MAX_ROWS_PER_FILE = 200000


def relative(path):
    return str(path.relative_to(ROOT))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(name, records, columns):
    path = OUT / name

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=columns, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)

    print("SAVED", path)


def source_group(path):
    p = str(path).lower()

    if "deepnano" in p and "sabdab2" not in p:
        return "DeepNano"
    if "sabdab2" in p:
        return "SAbDab2"
    return "SHARED_OR_OTHER"


# -------------------------------------
# 1. Script / policy evidence inventory
# -------------------------------------

scripts = []
evidence = []

for path in sorted((SOURCE / "scripts").rglob("*.py")):
    group = source_group(path)
    if group == "SHARED_OR_OTHER":
        continue

    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeError:
        content = path.read_text(
            encoding="utf-8", errors="replace"
        )

    lines = content.splitlines()
    flags = []

    for policy, pattern in POLICIES.items():
        matcher = re.compile(pattern, re.IGNORECASE)
        hits = []

        for lineno, line in enumerate(lines, 1):
            if matcher.search(line):
                hits.append((lineno, line.strip()))

        if hits:
            flags.append(policy)

            for lineno, line in hits[:12]:
                evidence.append({
                    "dataset": group,
                    "script": relative(path),
                    "line": lineno,
                    "policy_category": policy,
                    "code_excerpt": line[:350],
                    "interpretation": "REQUIRES_REVIEW",
                })

    scripts.append({
        "dataset": group,
        "script": relative(path),
        "sha256": sha256(path),
        "line_count": len(lines),
        "policy_keywords": ";".join(flags),
        "policy_verified": "FALSE",
    })

write_csv(
    "01_script_inventory.csv",
    scripts,
    [
        "dataset", "script", "sha256",
        "line_count", "policy_keywords",
        "policy_verified",
    ],
)

write_csv(
    "02_policy_evidence.csv",
    evidence,
    [
        "dataset", "script", "line",
        "policy_category", "code_excerpt",
        "interpretation",
    ],
)


# -------------------------------------
# 2. Existing CSV inventory
# -------------------------------------

csv_files = []

for area in ("processed", "reports"):
    folder = SOURCE / area

    if not folder.exists():
        continue

    for path in folder.rglob("*.csv"):
        group = source_group(path)

        if group not in ("DeepNano", "SAbDab2"):
            continue

        if not any(
            keyword in path.name.lower()
            for keyword in KEYWORDS
        ):
            continue

        csv_files.append(path)

csv_files.sort(key=lambda p: relative(p))

datasets = []

for path in csv_files:
    try:
        with path.open(
            encoding="utf-8-sig", newline=""
        ) as f:
            reader = csv.reader(f)
            header = next(reader, [])
        error = ""
    except Exception as exc:
        header = []
        error = type(exc).__name__ + ": " + str(exc)

    stat = path.stat()

    datasets.append({
        "dataset": source_group(path),
        "file": relative(path),
        "size_bytes": stat.st_size,
        "modified_utc": datetime.fromtimestamp(
            stat.st_mtime, tz=timezone.utc
        ).isoformat(),
        "columns_json": json.dumps(header),
        "status_columns": ";".join(
            col for col in STATUS_COLUMNS
            if col in header
        ),
        "read_error": error,
    })

write_csv(
    "03_dataset_inventory.csv",
    datasets,
    [
        "dataset", "file", "size_bytes",
        "modified_utc", "columns_json",
        "status_columns", "read_error",
    ],
)


# -------------------------------------
# 3. Status distribution for key files
# -------------------------------------

def priority(item):
    path = item["file"].lower()
    filename = Path(path).name

    score = 0

    if "partner_geometry_pairs" in filename:
        score += 100
    if "interface_contact_qc" in filename:
        score += 100
    if "partner_assembly_audit" in filename:
        score += 90
    if "nai_pair_manifest" in filename:
        score += 90
    if "full_instance_mapping" in filename:
        score += 80
    if "review" in filename or "triage" in filename:
        score += 40
    if "summary" in filename:
        score -= 30

    score += min(len(item["status_columns"].split(";")), 5)

    return (-score, item["file"])


candidates = sorted(
    [
        r for r in datasets
        if r["status_columns"] and not r["read_error"]
    ],
    key=priority,
)[:MAX_STATUS_FILES]

distributions = []
scan_log = []

for item in candidates:
    path = ROOT / item["file"]
    counts = Counter()
    scanned = 0
    truncated = False
    errors = ""

    try:
        with path.open(
            encoding="utf-8-sig", newline=""
        ) as f:
            reader = csv.DictReader(f)

            active = [
                col for col in STATUS_COLUMNS
                if col in (reader.fieldnames or [])
            ]

            for row in reader:
                if scanned >= MAX_ROWS_PER_FILE:
                    truncated = True
                    break

                scanned += 1

                for col in active:
                    value = (row.get(col) or "").strip()
                    counts[(col, value or "<EMPTY>")] += 1

    except Exception as exc:
        errors = type(exc).__name__ + ": " + str(exc)

    for (column, value), count in sorted(counts.items()):
        distributions.append({
            "dataset": item["dataset"],
            "file": item["file"],
            "column": column,
            "value": value,
            "count": count,
            "rows_scanned": scanned,
            "scan_truncated": str(truncated).upper(),
        })

    scan_log.append({
        "file": item["file"],
        "rows_scanned": scanned,
        "scan_truncated": truncated,
        "error": errors,
    })

write_csv(
    "04_status_distribution.csv",
    distributions,
    [
        "dataset", "file", "column", "value",
        "count", "rows_scanned", "scan_truncated",
    ],
)

# -------------------------------------
# 4. Summary
# -------------------------------------

summary = {
    "stage": "QC-R1",
    "scope": "LEGACY_PIPELINE_INVENTORY",
    "script_counts": dict(
        Counter(r["dataset"] for r in scripts)
    ),
    "csv_file_counts": dict(
        Counter(r["dataset"] for r in datasets)
    ),
    "policy_evidence_records": len(evidence),
    "status_files_selected": len(candidates),
    "status_scans": scan_log,
    "limitations": [
        "Inventory is not QC validation",
        "Keyword matches are not verified policies",
        "Only selected CSV files receive status scans",
        "Status scans may be truncated",
        "File modification time is not execution provenance",
        "No biological partner or training label approval",
    ],
    "data_curation_modified": False,
    "training_labels_approved": False,
}

path = OUT / "05_qcr1_summary.json"
path.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\n===== QC-R1 SUMMARY =====")
print(json.dumps(
    {
        "script_counts": summary["script_counts"],
        "csv_file_counts": summary["csv_file_counts"],
        "policy_evidence_records":
            summary["policy_evidence_records"],
        "status_files_selected":
            summary["status_files_selected"],
        "truncated_scans": sum(
            x["scan_truncated"]
            for x in scan_log
        ),
        "scan_errors": sum(
            bool(x["error"])
            for x in scan_log
        ),
    },
    indent=2,
    ensure_ascii=False,
))
print("SAVED", path)
