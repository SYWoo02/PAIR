import csv
import gzip
import hashlib
import json
import re

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]

RAW = ROOT / "data_curation/raw"

MANIFEST = (
    ROOT / "data_curation/reports/combined/step10c/"
    "10c_unified_nai_pair_manifest.csv"
)

OUT = (
    ROOT / "experiments/04_nai_qc_v3/"
    "outputs/00_input_registry"
)

OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_RECORDS = 5819
EXPECTED_PDB = 1930
EXPECTED_CANDIDATES = 2467

PATTERN = re.compile(
    r"^(?:pdb_0000|pdb)?"
    r"([0-9][a-z0-9]{3})"
    r"\.(cif|mmcif)(\.gz)?$",
    re.I
)


def norm_pdb(value):

    value = value.strip().lower()

    if re.fullmatch(r"[0-9][a-z0-9]{3}", value):
        return value

    if re.fullmatch(
        r"pdb_0000[0-9][a-z0-9]{3}", value
    ):
        return value[-4:]

    raise ValueError(
        "Unexpected PDB ID: " + value
    )


def write_csv(path, rows, fields):

    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def content_hash(path):

    opener = (
        gzip.open
        if path.suffix.lower() == ".gz"
        else open
    )

    sha = hashlib.sha256()
    size = 0
    header = bytearray()

    with opener(path, "rb") as f:

        while True:

            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            sha.update(chunk)
            size += len(chunk)

            if len(header) < 65536:

                remaining = 65536 - len(header)
                header.extend(chunk[:remaining])

    if size == 0:
        raise ValueError("EMPTY_CONTENT")

    return sha.hexdigest(), size, bytes(header)


def header_data_block(header):

    text = header.decode(
        "utf-8", errors="replace"
    )

    match = re.search(
        r"(?im)^\s*data_(\S+)\s*$",
        text
    )

    if not match:
        raise ValueError("DATA_BLOCK_NOT_FOUND")

    return match.group(1)


with MANIFEST.open(
    encoding="utf-8-sig", newline=""
) as f:

    source_rows = list(csv.DictReader(f))

assert len(source_rows) == EXPECTED_RECORDS

required = defaultdict(set)
record_counts = Counter()

for r in source_rows:

    pdb = norm_pdb(r["pdb_id"])

    required[pdb].add(r["source_dataset"])
    record_counts[pdb] += 1

assert len(required) == EXPECTED_PDB

candidates = defaultdict(list)

for path in RAW.rglob("*"):

    if not path.is_file():
        continue

    match = PATTERN.fullmatch(path.name)

    if not match:
        continue

    pdb = match.group(1).lower()

    if pdb in required:
        candidates[pdb].append(path)

candidate_count = sum(
    len(v) for v in candidates.values()
)

assert candidate_count == EXPECTED_CANDIDATES, (
    "Candidate inventory changed: "
    + str(candidate_count)
)

file_rows = []
error_rows = []
group_rows = []

processed = 0

for pdb in sorted(required):

    paths = sorted(candidates.get(pdb, []))

    valid_hashes = set()
    valid_count = 0
    error_count = 0

    for path in paths:

        relative = path.relative_to(ROOT)

        row = {
            "pdb_id": pdb,
            "file_path": str(relative),
            "file_source": path.relative_to(RAW).parts[0],
            "compression": (
                "gzip"
                if path.suffix.lower() == ".gz"
                else "none"
            ),
            "stored_bytes": "",
            "uncompressed_bytes": "",
            "content_sha256": "",
            "data_block_id": "",
            "header_id_status": "PENDING",
            "integrity_status": "PENDING",
            "error": ""
        }

        try:

            row["stored_bytes"] = path.stat().st_size

            sha, size, header = content_hash(path)

            row["content_sha256"] = sha
            row["uncompressed_bytes"] = size

            block = header_data_block(header)

            row["data_block_id"] = block

            try:
                block_pdb = norm_pdb(block)
            except ValueError:
                block_pdb = None

            if block_pdb != pdb:

                row["header_id_status"] = "MISMATCH"

                raise ValueError(
                    "DATA_BLOCK_ID_MISMATCH: "
                    + block
                )

            row["header_id_status"] = "MATCH"
            row["integrity_status"] = "PASS"

            valid_hashes.add(sha)
            valid_count += 1

        except Exception as exc:

            row["integrity_status"] = "ERROR"

            row["error"] = (
                type(exc).__name__ + ": " + str(exc)
            )

            error_rows.append(row.copy())
            error_count += 1

        file_rows.append(row)

        processed += 1

        if processed % 100 == 0:

            print(
                "AUDITED",
                processed,
                "/",
                candidate_count,
                "ERRORS",
                len(error_rows),
                flush=True
            )

    if not paths:

        group_status = "NO_FILE"

    elif not valid_count:

        group_status = "NO_VALID_CONTENT"

    elif error_count:

        group_status = "CANDIDATE_ERROR_REVIEW"

    elif len(paths) == 1:

        group_status = "SINGLE_VALID_CONTENT"

    elif len(valid_hashes) == 1:

        group_status = "MULTIPLE_IDENTICAL_CONTENT"

    else:

        group_status = "MULTIPLE_DISTINCT_CONTENT"

    group_rows.append({
        "pdb_id": pdb,
        "source_datasets": "|".join(
            sorted(required[pdb])
        ),
        "source_record_count": record_counts[pdb],
        "candidate_count": len(paths),
        "valid_candidate_count": valid_count,
        "error_candidate_count": error_count,
        "unique_valid_content_hashes": len(valid_hashes),
        "content_group_status": group_status,
        "selected_structure_path": "",
        "structure_selection_status": "PENDING",
        "training_eligible": "FALSE"
    })

assert processed == candidate_count
assert len(group_rows) == EXPECTED_PDB

file_fields = [
    "pdb_id",
    "file_path",
    "file_source",
    "compression",
    "stored_bytes",
    "uncompressed_bytes",
    "content_sha256",
    "data_block_id",
    "header_id_status",
    "integrity_status",
    "error"
]

group_fields = [
    "pdb_id",
    "source_datasets",
    "source_record_count",
    "candidate_count",
    "valid_candidate_count",
    "error_candidate_count",
    "unique_valid_content_hashes",
    "content_group_status",
    "selected_structure_path",
    "structure_selection_status",
    "training_eligible"
]

write_csv(
    OUT / "00f_structure_file_candidates.csv",
    file_rows,
    file_fields
)

write_csv(
    OUT / "00f_structure_integrity_errors.csv",
    error_rows,
    file_fields
)

write_csv(
    OUT / "00f_structure_content_groups.csv",
    group_rows,
    group_fields
)

summary = {
    "generated_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "audit_version": "V3-00F-1",

    "source_manifest": str(
        MANIFEST.relative_to(ROOT)
    ),

    "source_manifest_sha256": hashlib.sha256(
        MANIFEST.read_bytes()
    ).hexdigest(),

    "source_records": len(source_rows),
    "required_pdb": len(required),
    "candidate_files": len(file_rows),

    "candidate_source_counts": dict(Counter(
        r["file_source"] for r in file_rows
    )),

    "candidate_integrity_counts": dict(Counter(
        r["integrity_status"] for r in file_rows
    )),

    "content_group_counts": dict(Counter(
        r["content_group_status"] for r in group_rows
    )),

    "pdb_with_valid_candidate": sum(
        r["valid_candidate_count"] > 0
        for r in group_rows
    ),

    "pdb_without_valid_candidate": sum(
        r["valid_candidate_count"] == 0
        for r in group_rows
    ),

    "source_records_without_valid_candidate": sum(
        r["source_record_count"]
        for r in group_rows
        if r["valid_candidate_count"] == 0
    ),

    "integrity_errors": len(error_rows),

    "structure_selection_complete": False,
    "full_mmcif_validation_complete": False,
    "new_training_approvals": 0
}

with (
    OUT / "00f_structure_content_summary.json"
).open("w", encoding="utf-8") as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False
    )

print("\n===== CONTENT AUDIT SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\nV3_00F_01_CONTENT_AUDIT_FINISHED")
