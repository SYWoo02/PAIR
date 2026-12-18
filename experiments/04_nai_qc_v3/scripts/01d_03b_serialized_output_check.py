import os
import csv
import gzip
import json
import hashlib

from pathlib import Path
from collections import Counter

ROOT = Path(os.environ["ROOT"])
AUX = Path(os.environ["AUX"])

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

summary_path = AUX / "construction_summary.json"

expected_summary_hash = (
    "68452dfbbe0dab1662dc528dbe07be896"
    "70779c534ca0656736915c5837b070d"
)

require(
    sha(summary_path) == expected_summary_hash,
    "CONSTRUCTION_SUMMARY_HASH_MISMATCH"
)

summary = json.loads(summary_path.read_text())

print("CONSTRUCTION_SUMMARY_HASH_PASS")

# ==========================================
# 1. Construction status
# ==========================================

for key in (
    "full_auxiliary_registry_construction_complete",
    "serialized_output_validation_pass",
    "protein_modification_content_pass",
    "raw_modification_content_pass",
    "modification_scope_conservation_pass",
):
    require(summary[key] is True, key)
    print(key, "PASS")

for key in (
    "independent_full_registry_validation_complete",
    "residue_normalization_complete",
    "coordinate_validation_complete",
):
    require(summary[key] is False, key)
    print(key, "FALSE_AS_EXPECTED")

require(
    summary["new_training_approvals"] == 0,
    "UNEXPECTED_TRAINING_APPROVAL"
)

# ==========================================
# 2. Input provenance
# ==========================================

print("\n===== INPUT FILE INTEGRITY =====")

for relative_path, expected_hash in sorted(
    summary["input_files"].items()
):
    path = ROOT / relative_path

    require(path.is_file(), f"MISSING_INPUT: {path}")

    require(
        sha(path) == expected_hash,
        f"INPUT_HASH_MISMATCH: {path}"
    )

    print(relative_path, "HASH: PASS", flush=True)

print(
    "INPUT_FILES_VERIFIED:",
    len(summary["input_files"])
)

# ==========================================
# 3. Construction script integrity
# ==========================================

script = (
    ROOT
    / "experiments/04_nai_qc_v3/scripts"
    / "01d_03b_full_auxiliary.py"
)

require(
    sha(script) == summary["construction_script_sha256"],
    "CONSTRUCTION_SCRIPT_HASH_MISMATCH"
)

print("CONSTRUCTION_SCRIPT_HASH_PASS")

# ==========================================
# 4. Output file inventory
# ==========================================

expected_files = set(summary["output_files"])

require(
    len(expected_files) == 8,
    "EXPECTED_OUTPUT_COUNT"
)

require(
    expected_files == set(summary["output_row_counts"]),
    "OUTPUT_MANIFEST_MISMATCH"
)

actual_files = {p.name for p in AUX.iterdir()}

require(
    actual_files == expected_files | {
        "construction_summary.json"
    },
    "OUTPUT_DIRECTORY_CONTENT_MISMATCH"
)

print("OUTPUT_DIRECTORY_CONTENT_PASS")

# ==========================================
# 5. Serialized output verification
# ==========================================

print("\n===== SERIALIZED OUTPUT INTEGRITY =====")

total_rows = 0
total_approvals = 0

expected_pdbs = set(summary["structure_content_sha256"])

require(len(expected_pdbs) == 1930, "PDB_MANIFEST_COUNT")

for name, expected_hash in sorted(
    summary["output_files"].items()
):
    path = AUX / name

    require(
        sha(path) == expected_hash,
        f"OUTPUT_HASH_MISMATCH: {name}"
    )

    opener = gzip.open if name.endswith(".gz") else open

    rows = 0
    approvals = 0
    pdbs = set()

    with opener(
        path, "rt", encoding="utf-8", newline=""
    ) as f:

        reader = csv.DictReader(f)

        require(
            reader.fieldnames is not None,
            f"MISSING_HEADER: {name}"
        )

        require(
            len(reader.fieldnames)
            == len(set(reader.fieldnames)),
            f"DUPLICATE_HEADER: {name}"
        )

        require(
            "training_eligible" in reader.fieldnames,
            f"MISSING_TRAINING_FLAG: {name}"
        )

        require(
            "pdb_id" in reader.fieldnames,
            f"MISSING_PDB_ID: {name}"
        )

        for row in reader:

            rows += 1

            require(
                None not in row
                and all(v is not None for v in row.values()),
                f"MALFORMED_ROW: {name}:{rows}"
            )

            pdbs.add(row["pdb_id"])

            if row["training_eligible"] != "FALSE":
                approvals += 1

    require(
        rows == summary["output_row_counts"][name],
        f"ROW_COUNT_MISMATCH: {name}"
    )

    require(
        approvals == 0,
        f"UNEXPECTED_TRAINING_FLAG: {name}"
    )

    require(
        pdbs.issubset(expected_pdbs),
        f"UNKNOWN_PDB_ID: {name}"
    )

    if name in (
        "polymer_chain_registry.csv.gz",
        "position_mapping_summary.csv.gz",
        "structure_observation_summary.csv",
    ):
        require(
            pdbs == expected_pdbs,
            f"PDB_COVERAGE_MISMATCH: {name}"
        )

    total_rows += rows
    total_approvals += approvals

    print(
        name,
        "| LOGICAL_ROWS:", rows,
        "| PDBS:", len(pdbs),
        "| HASH: PASS",
        "| TRAINING_APPROVALS:", approvals,
        flush=True
    )

require(total_rows == 13639304, "TOTAL_ROW_COUNT")
require(total_approvals == 0, "TOTAL_TRAINING_APPROVALS")

print("\n===== FINAL VERIFICATION =====")
print("OUTPUT_FILES_VERIFIED:", len(expected_files))
print("TOTAL_LOGICAL_ROWS:", total_rows)
print("NEW_TRAINING_APPROVALS:", total_approvals)
print("FULL_AUXILIARY_SERIALIZED_OUTPUT_CHECK_PASS")
