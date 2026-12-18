import csv
import gzip
import hashlib
import io
import json
import re

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

import Bio
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


ROOT = Path(__file__).resolve().parents[3]

CCD = ROOT / "data_curation/raw/ccd/components.cif.gz"

REG = (
    ROOT / "experiments/04_nai_qc_v3/"
    "outputs/00_input_registry"
)

OUT = (
    ROOT / "experiments/04_nai_qc_v3/"
    "outputs/01_residue_chemistry"
)

OUT.mkdir(parents=True, exist_ok=True)

FREEZE = REG / "00f_input_registry_freeze.json"

CANONICAL = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V"
}

TARGETS = set(CANONICAL) | {
    "MSE",
    "MLY",
    "UNK",
    "A1CM8",
    "SEC",
    "PYL",
    "SEP",
    "TPO",
    "PTR",
    "HYP",
    "CSO",
    "FME"
}

FIELDS = [
    "component_id",
    "name",
    "component_type",
    "parent_component_id_raw",
    "one_letter_code_raw",
    "three_letter_code_raw",
    "release_status",
    "initial_date",
    "modified_date",
    "formula",
    "formal_charge",
    "canonical_20",
    "peptide_linking",
    "validation_status"
]


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def write_csv(path, rows, fields):

    tmp = path.with_suffix(path.suffix + ".tmp")

    with tmp.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    tmp.replace(path)


def scalar(cif, key):

    values = cif.get(key, [])

    if isinstance(values, str):
        return values

    if not values:
        return ""

    if len(values) != 1:
        raise ValueError(
            "NON_SCALAR_COMPONENT_FIELD: " + key
        )

    return values[0]


def present(value):

    return value not in ("", ".", "?")


def iter_cif_blocks(path):

    current_id = None
    buffer = []
    in_multiline = False

    with gzip.open(
        path,
        "rt",
        encoding="utf-8",
        errors="strict"
    ) as f:

        for line in f:

            if line.startswith(";"):

                in_multiline = not in_multiline

            match = None

            if not in_multiline:

                match = re.match(
                    r"^data_(\S+)\s*$",
                    line.rstrip("\r\n"),
                    flags=re.IGNORECASE
                )

            if match:

                if current_id is not None:

                    yield current_id, "".join(buffer)

                current_id = match.group(1)
                buffer = [line]

            elif current_id is not None:

                buffer.append(line)

    if in_multiline:

        raise ValueError(
            "UNCLOSED_MULTILINE_CIF_VALUE"
        )

    if current_id is not None:

        yield current_id, "".join(buffer)


# ==================================================
# 1. Verify frozen input registry
# ==================================================

print("===== INPUT FREEZE VALIDATION =====")

freeze = json.loads(
    FREEZE.read_text(encoding="utf-8")
)

assert freeze["source_records"] == 5819
assert freeze["representative_structures"] == 1930
assert freeze["training_dataset_approved"] is False

for category in ("input_files", "output_files"):

    for relative_path, expected in (
        freeze[category].items()
    ):

        path = ROOT / relative_path

        assert sha256(path) == expected, (
            "FROZEN_INPUT_CHANGED: " + str(path)
        )

print("INPUT_FREEZE_HASH_PASS")

assert CCD.is_file(), str(CCD)

ccd_hash_before = sha256(CCD)

print("CCD_PATH:", CCD)
print("CCD_BYTES:", CCD.stat().st_size)
print("CCD_SHA256:", ccd_hash_before)
print("BIOPYTHON_VERSION:", Bio.__version__)


# ==================================================
# 2. Parse individual CCD blocks
# ==================================================

print("\n===== CCD COMPONENT PARSING =====")

rows = []
errors = []

seen_blocks = set()
seen_components = set()

block_count = 0

for block_id, text in iter_cif_blocks(CCD):

    block_count += 1

    try:

        if block_id in seen_blocks:

            raise ValueError(
                "DUPLICATE_DATA_BLOCK_ID"
            )

        seen_blocks.add(block_id)

        cif = MMCIF2Dict(io.StringIO(text))

        component_id = scalar(
            cif, "_chem_comp.id"
        )

        if not present(component_id):

            raise ValueError(
                "MISSING_COMPONENT_ID"
            )

        if component_id != block_id:

            raise ValueError(
                "BLOCK_COMPONENT_ID_MISMATCH"
            )

        if component_id in seen_components:

            raise ValueError(
                "DUPLICATE_COMPONENT_ID"
            )

        seen_components.add(component_id)

        component_type = scalar(
            cif, "_chem_comp.type"
        )

        if not present(component_type):

            raise ValueError(
                "MISSING_COMPONENT_TYPE"
            )

        peptide_linking = (
            "PEPTIDE" in component_type.upper()
            and "LINKING" in component_type.upper()
        )

        row = {
            "component_id": component_id,

            "name": scalar(
                cif, "_chem_comp.name"
            ),

            "component_type": component_type,

            "parent_component_id_raw": scalar(
                cif,
                "_chem_comp.mon_nstd_parent_comp_id"
            ),

            "one_letter_code_raw": scalar(
                cif, "_chem_comp.one_letter_code"
            ),

            "three_letter_code_raw": scalar(
                cif, "_chem_comp.three_letter_code"
            ),

            "release_status": scalar(
                cif, "_chem_comp.pdbx_release_status"
            ),

            "initial_date": scalar(
                cif, "_chem_comp.pdbx_initial_date"
            ),

            "modified_date": scalar(
                cif, "_chem_comp.pdbx_modified_date"
            ),

            "formula": scalar(
                cif, "_chem_comp.formula"
            ),

            "formal_charge": scalar(
                cif, "_chem_comp.pdbx_formal_charge"
            ),

            "canonical_20": (
                "TRUE"
                if component_id in CANONICAL
                else "FALSE"
            ),

            "peptide_linking": (
                "TRUE" if peptide_linking else "FALSE"
            ),

            "validation_status": "PASS"
        }

        rows.append(row)

    except Exception as exc:

        errors.append({
            "block_id": block_id,
            "error": (
                type(exc).__name__ + ": " + str(exc)
            )
        })

    if block_count % 1000 == 0:

        print(
            "PARSED", block_count,
            "PASS", len(rows),
            "ERROR", len(errors),
            flush=True
        )


# ==================================================
# 3. Canonical reference validation
# ==================================================

print("\n===== CANONICAL AMINO ACID VALIDATION =====")

by_id = {
    r["component_id"]: r
    for r in rows
}

canonical_errors = []

for component_id, expected_aa in sorted(
    CANONICAL.items()
):

    row = by_id.get(component_id)

    if row is None:

        canonical_errors.append({
            "component_id": component_id,
            "error": "MISSING_CANONICAL_COMPONENT"
        })

        continue

    reasons = []

    if row["one_letter_code_raw"] != expected_aa:

        reasons.append(
            "ONE_LETTER_CODE_MISMATCH"
        )

    if row["peptide_linking"] != "TRUE":

        reasons.append(
            "NOT_PEPTIDE_LINKING"
        )

    if reasons:

        canonical_errors.append({
            "component_id": component_id,
            "error": "|".join(reasons)
        })

    print(
        component_id,
        "EXPECTED", expected_aa,
        "CCD", row["one_letter_code_raw"],
        "STATUS", "REVIEW" if reasons else "PASS"
    )


# ==================================================
# 4. Parent reference inventory
# ==================================================

parent_reference_counts = Counter()
missing_parent_examples = []

for row in rows:

    raw_parent = row["parent_component_id_raw"]

    if not present(raw_parent):

        parent_reference_counts["NO_PARENT"] += 1
        continue

    parent_ids = [
        p.strip()
        for p in raw_parent.split(",")
        if p.strip()
    ]

    missing = [
        p for p in parent_ids
        if p not in by_id
    ]

    if missing:

        parent_reference_counts[
            "PARENT_REFERENCE_MISSING"
        ] += 1

        if len(missing_parent_examples) < 30:

            missing_parent_examples.append({
                "component_id": row["component_id"],
                "parent_raw": raw_parent,
                "missing_parents": missing
            })

    elif len(parent_ids) == 1:

        parent_reference_counts[
            "SINGLE_PARENT_PRESENT"
        ] += 1

    else:

        parent_reference_counts[
            "MULTIPLE_PARENTS_PRESENT"
        ] += 1


# ==================================================
# 5. Target component inspection
# ==================================================

target_rows = [
    by_id[c]
    for c in sorted(TARGETS)
    if c in by_id
]

print("\n===== TARGET COMPONENT DETAILS =====")

for component_id in [
    "ALA", "MET", "LYS",
    "MSE", "MLY", "UNK", "A1CM8",
    "SEC", "PYL", "SEP", "TPO", "PTR"
]:

    row = by_id.get(component_id)

    if row is None:

        print(component_id, "NOT_FOUND")
        continue

    print(json.dumps(
        row,
        ensure_ascii=False
    ))


# ==================================================
# 6. Output and reproducibility audit
# ==================================================

ccd_hash_after = sha256(CCD)

assert ccd_hash_before == ccd_hash_after, (
    "CCD_CHANGED_DURING_AUDIT"
)

assert block_count == len(rows) + len(errors)

assert len(by_id) == len(rows)

write_csv(
    OUT / "01a_ccd_component_registry.csv",
    rows,
    FIELDS
)

write_csv(
    OUT / "01a_ccd_target_components.csv",
    target_rows,
    FIELDS
)

write_csv(
    OUT / "01a_ccd_validation_errors.csv",
    errors,
    ["block_id", "error"]
)

reference_pass = (
    block_count > 0
    and not errors
    and not canonical_errors
)

summary = {

    "audit_version": "V3-01A",

    "generated_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "ccd_path": str(CCD.relative_to(ROOT)),

    "ccd_stored_bytes": CCD.stat().st_size,

    "ccd_sha256": ccd_hash_before,

    "input_registry_freeze_sha256":
        sha256(FREEZE),

    "biopython_version": Bio.__version__,

    "total_data_blocks": block_count,

    "parsed_components": len(rows),

    "unique_component_ids": len(by_id),

    "parsing_errors": len(errors),

    "canonical_expected": len(CANONICAL),

    "canonical_found": len(
        set(CANONICAL) & set(by_id)
    ),

    "canonical_validation_errors":
        canonical_errors,

    "peptide_linking_components": sum(
        r["peptide_linking"] == "TRUE"
        for r in rows
    ),

    "release_status_counts": dict(Counter(
        r["release_status"]
        for r in rows
    )),

    "component_type_counts": dict(Counter(
        r["component_type"]
        for r in rows
    )),

    "parent_reference_counts": dict(
        parent_reference_counts
    ),

    "missing_parent_reference_examples":
        missing_parent_examples,

    "target_components_expected":
        len(TARGETS),

    "target_components_found":
        len(target_rows),

    "missing_target_components": sorted(
        TARGETS - set(by_id)
    ),

    "ccd_reference_validation_complete":
        True,

    "ccd_reference_validation_pass":
        reference_pass,

    "polymer_component_inventory_complete":
        False,

    "canonical_parent_resolution_complete":
        False,

    "residue_normalization_complete":
        False,

    "new_training_approvals": 0
}

summary["output_sha256"] = {
    name: sha256(OUT / name)
    for name in [
        "01a_ccd_component_registry.csv",
        "01a_ccd_target_components.csv",
        "01a_ccd_validation_errors.csv"
    ]
}

summary_path = (
    OUT / "01a_ccd_reference_summary.json"
)

tmp = summary_path.with_suffix(".json.tmp")

tmp.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

tmp.replace(summary_path)

print("\n===== CCD REFERENCE SUMMARY =====")

print(json.dumps(
    summary,
    indent=2,
    ensure_ascii=False
))

if reference_pass:

    print("\nV3_01A_CCD_REFERENCE_VALIDATION_PASS")

else:

    print("\nV3_01A_CCD_REFERENCE_VALIDATION_REVIEW")
    raise SystemExit(1)
