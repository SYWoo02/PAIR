import csv
import gzip
import hashlib
import json
import math
import re

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

from Bio.PDB.MMCIF2Dict import MMCIF2Dict


ROOT = Path(__file__).resolve().parents[3]

OUT = (
    ROOT / "experiments/04_nai_qc_v3/"
    "outputs/00_input_registry"
)

CANDIDATES = OUT / "00f_structure_file_candidates.csv"
GROUPS = OUT / "00f_structure_content_groups.csv"
PREVIOUS = OUT / "00f_structure_content_summary.json"

MANIFEST = (
    ROOT / "data_curation/reports/combined/step10c/"
    "10c_unified_nai_pair_manifest.csv"
)

PRIORITY = {
    "sabdab2": 0,
    "deepnano": 1,
    "ppiref": 2
}

EXPECTED_PDB = 1930
EXPECTED_FILES = 2467


def read_csv(path):

    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:

        return list(csv.DictReader(f))


def write_csv(path, rows, fields):

    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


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


def col(cif, key):

    values = cif.get(key, [])

    if isinstance(values, str):
        return [values]

    return values


def require_columns(cif, keys):

    columns = [col(cif, k) for k in keys]
    lengths = [len(v) for v in columns]

    if not lengths[0]:
        raise ValueError(
            "EMPTY_REQUIRED_CATEGORY: " + keys[0]
        )

    if len(set(lengths)) != 1:
        raise ValueError(
            "COLUMN_LENGTH_MISMATCH: "
            + str(dict(zip(keys, lengths)))
        )

    return columns


def open_structure(path):

    if path.suffix.lower() == ".gz":
        return gzip.open(
            path, "rt", encoding="utf-8"
        )

    return path.open(
        "r", encoding="utf-8"
    )


def content_sha256(path):

    opener = (
        gzip.open
        if path.suffix.lower() == ".gz"
        else open
    )

    sha = hashlib.sha256()

    with opener(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            sha.update(chunk)

    return sha.hexdigest()


def validate_structure(path, expected_pdb):

    with open_structure(path) as f:
        cif = MMCIF2Dict(f)

    entry = col(cif, "_entry.id")

    if len(entry) != 1:
        raise ValueError("INVALID_ENTRY_ID")

    if norm_pdb(entry[0]) != expected_pdb:
        raise ValueError(
            "ENTRY_ID_MISMATCH: " + entry[0]
        )

    entity_ids, entity_types = require_columns(
        cif,
        [
            "_entity.id",
            "_entity.type"
        ]
    )

    if len(set(entity_ids)) != len(entity_ids):
        raise ValueError("DUPLICATE_ENTITY_ID")

    entity_set = set(entity_ids)

    asym_ids, asym_entities = require_columns(
        cif,
        [
            "_struct_asym.id",
            "_struct_asym.entity_id"
        ]
    )

    if len(set(asym_ids)) != len(asym_ids):
        raise ValueError("DUPLICATE_LABEL_ASYM_ID")

    if not set(asym_entities) <= entity_set:
        raise ValueError("UNKNOWN_ASYM_ENTITY")

    asym_to_entity = dict(
        zip(asym_ids, asym_entities)
    )

    poly_ids, poly_types = require_columns(
        cif,
        [
            "_entity_poly.entity_id",
            "_entity_poly.type"
        ]
    )

    if len(set(poly_ids)) != len(poly_ids):
        raise ValueError("DUPLICATE_POLYMER_ENTITY")

    if not set(poly_ids) <= entity_set:
        raise ValueError("UNKNOWN_POLYMER_ENTITY")

    protein_entities = {
        eid
        for eid, typ in zip(poly_ids, poly_types)
        if typ.lower() == "polypeptide(l)"
    }

    seq_entities, seq_nums, seq_mons = (
        require_columns(
            cif,
            [
                "_entity_poly_seq.entity_id",
                "_entity_poly_seq.num",
                "_entity_poly_seq.mon_id"
            ]
        )
    )

    if not set(seq_entities) <= set(poly_ids):
        raise ValueError("UNKNOWN_SEQUENCE_ENTITY")

    protein_sequence_entities = (
        set(seq_entities) & protein_entities
    )

    if not protein_sequence_entities:
        raise ValueError("NO_PROTEIN_POLYMER_SEQUENCE")

    (
        atom_ids,
        atom_asym,
        atom_entity,
        atom_seq,
        atom_comp,
        atom_names,
        atom_x,
        atom_y,
        atom_z
    ) = require_columns(
        cif,
        [
            "_atom_site.id",
            "_atom_site.label_asym_id",
            "_atom_site.label_entity_id",
            "_atom_site.label_seq_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_atom_id",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z"
        ]
    )

    if len(set(atom_ids)) != len(atom_ids):
        raise ValueError("DUPLICATE_ATOM_SITE_ID")

    unknown_asym = set(atom_asym) - set(asym_ids)

    if unknown_asym:
        raise ValueError(
            "UNKNOWN_ATOM_ASYM: "
            + str(sorted(unknown_asym))
        )

    entity_mismatch = sum(
        asym_to_entity[a] != e
        for a, e in zip(atom_asym, atom_entity)
    )

    if entity_mismatch:
        raise ValueError(
            "ATOM_ASYM_ENTITY_MISMATCH: "
            + str(entity_mismatch)
        )

    observed_protein_chains = set()
    invalid_coordinate_count = 0
    protein_atom_count = 0

    for a, e, x, y, z in zip(
        atom_asym,
        atom_entity,
        atom_x,
        atom_y,
        atom_z
    ):

        try:

            xyz = (
                float(x), float(y), float(z)
            )

            valid = all(
                math.isfinite(v) for v in xyz
            )

        except (ValueError, TypeError):

            valid = False

        if not valid:

            invalid_coordinate_count += 1
            continue

        if e in protein_entities:

            protein_atom_count += 1
            observed_protein_chains.add(a)

    if not observed_protein_chains:
        raise ValueError(
            "NO_OBSERVED_PROTEIN_CHAIN"
        )

    model_values = col(
        cif,
        "_atom_site.pdbx_PDB_model_num"
    )

    if model_values:

        if len(model_values) != len(atom_ids):
            raise ValueError(
                "MODEL_COLUMN_LENGTH_MISMATCH"
            )

        model_count = len(set(model_values))

    else:

        model_count = ""

    scheme_asym = col(
        cif,
        "_pdbx_poly_seq_scheme.asym_id"
    )

    scheme_seq = col(
        cif,
        "_pdbx_poly_seq_scheme.seq_id"
    )

    scheme_mon = col(
        cif,
        "_pdbx_poly_seq_scheme.mon_id"
    )

    scheme_lengths = [
        len(scheme_asym),
        len(scheme_seq),
        len(scheme_mon)
    ]

    if not any(scheme_lengths):

        scheme_status = "ABSENT"

    elif len(set(scheme_lengths)) != 1:

        scheme_status = "INCONSISTENT"

    else:

        scheme_status = "PRESENT"

    revisions = col(
        cif,
        "_pdbx_audit_revision_history.revision_date"
    )

    revision_dates = [
        d for d in revisions
        if re.fullmatch(
            r"\d{4}-\d{2}-\d{2}", d
        )
    ]

    warnings = []

    if invalid_coordinate_count:
        warnings.append("INVALID_COORDINATES")

    if scheme_status != "PRESENT":
        warnings.append(
            "POLYMER_SCHEME_" + scheme_status
        )

    if protein_entities - set(seq_entities):
        warnings.append(
            "PROTEIN_ENTITY_WITHOUT_SEQUENCE"
        )

    if not model_values:
        warnings.append("MODEL_METADATA_ABSENT")

    if model_count and model_count > 1:
        warnings.append("MULTIPLE_MODELS")

    return {
        "entry_id": entry[0],
        "entity_count": len(entity_ids),
        "polymer_entity_count": len(poly_ids),
        "protein_entity_count": len(protein_entities),
        "label_asym_count": len(asym_ids),
        "protein_label_asym_count": sum(
            e in protein_entities
            for e in asym_entities
        ),
        "observed_protein_chain_count":
            len(observed_protein_chains),
        "polymer_sequence_rows": len(seq_nums),
        "polymer_scheme_status": scheme_status,
        "atom_site_rows": len(atom_ids),
        "valid_protein_atom_count":
            protein_atom_count,
        "invalid_coordinate_count":
            invalid_coordinate_count,
        "model_count": model_count,
        "latest_revision_date": (
            max(revision_dates)
            if revision_dates else ""
        ),
        "validation_status": (
            "REVIEW" if warnings else "PASS"
        ),
        "validation_warnings": "|".join(warnings)
    }


previous = json.loads(
    PREVIOUS.read_text(encoding="utf-8")
)

assert previous["integrity_errors"] == 0
assert previous["required_pdb"] == EXPECTED_PDB
assert previous["candidate_files"] == EXPECTED_FILES

assert hashlib.sha256(
    MANIFEST.read_bytes()
).hexdigest() == previous["source_manifest_sha256"]

files = read_csv(CANDIDATES)
groups = read_csv(GROUPS)

assert len(files) == EXPECTED_FILES
assert len(groups) == EXPECTED_PDB

assert len({
    r["file_path"] for r in files
}) == EXPECTED_FILES

assert len({
    r["pdb_id"] for r in groups
}) == EXPECTED_PDB

by_pdb = defaultdict(list)

for row in files:

    assert row["integrity_status"] == "PASS"
    assert row["header_id_status"] == "MATCH"

    by_pdb[row["pdb_id"]].append(row)

assert set(by_pdb) == {
    r["pdb_id"] for r in groups
}

registry = []
errors = []
provenance = []

fields = [
    "pdb_id",
    "source_datasets",
    "source_record_count",
    "candidate_count",
    "selected_structure_path",
    "selected_file_source",
    "content_sha256",
    "entry_id",
    "entity_count",
    "polymer_entity_count",
    "protein_entity_count",
    "label_asym_count",
    "protein_label_asym_count",
    "observed_protein_chain_count",
    "polymer_sequence_rows",
    "polymer_scheme_status",
    "atom_site_rows",
    "valid_protein_atom_count",
    "invalid_coordinate_count",
    "model_count",
    "latest_revision_date",
    "validation_status",
    "validation_warnings",
    "error",
    "training_eligible"
]

for index, group in enumerate(
    sorted(groups, key=lambda r: r["pdb_id"]),
    start=1
):

    pdb = group["pdb_id"]
    candidates = by_pdb[pdb]

    assert len(candidates) == int(
        group["candidate_count"]
    )

    assert len({
        r["content_sha256"] for r in candidates
    }) == 1

    chosen = min(
        candidates,
        key=lambda r: (
            PRIORITY[r["file_source"]],
            r["file_path"]
        )
    )

    path = ROOT / chosen["file_path"]

    result = {
        "pdb_id": pdb,
        "source_datasets": group["source_datasets"],
        "source_record_count":
            group["source_record_count"],
        "candidate_count": len(candidates),
        "selected_structure_path":
            chosen["file_path"],
        "selected_file_source":
            chosen["file_source"],
        "content_sha256":
            chosen["content_sha256"],
        "validation_status": "PENDING",
        "error": "",
        "training_eligible": "FALSE"
    }

    try:

        if content_sha256(path) != chosen[
            "content_sha256"
        ]:
            raise ValueError(
                "CONTENT_CHANGED_SINCE_PREVIOUS_AUDIT"
            )

        result.update(
            validate_structure(path, pdb)
        )

    except Exception as exc:

        result["validation_status"] = "ERROR"

        result["error"] = (
            type(exc).__name__ + ": " + str(exc)
        )

        errors.append(result.copy())

    registry.append(result)

    for candidate in candidates:

        provenance.append({
            "pdb_id": pdb,
            "file_path": candidate["file_path"],
            "file_source": candidate["file_source"],
            "content_sha256":
                candidate["content_sha256"],
            "selected_representative": (
                "TRUE"
                if candidate["file_path"]
                == chosen["file_path"]
                else "FALSE"
            )
        })

    if index % 50 == 0 or index == EXPECTED_PDB:

        counts = Counter(
            r["validation_status"] for r in registry
        )

        print(
            "VALIDATED", index, "/", EXPECTED_PDB,
            "PASS", counts["PASS"],
            "REVIEW", counts["REVIEW"],
            "ERROR", counts["ERROR"],
            flush=True
        )

assert len(registry) == EXPECTED_PDB
assert len(provenance) == EXPECTED_FILES

assert sum(
    r["selected_representative"] == "TRUE"
    for r in provenance
) == EXPECTED_PDB

write_csv(
    OUT / "00f_structure_registry.csv",
    registry,
    fields
)

write_csv(
    OUT / "00f_structure_validation_errors.csv",
    errors,
    fields
)

write_csv(
    OUT / "00f_structure_validation_reviews.csv",
    [
        r for r in registry
        if r["validation_status"] == "REVIEW"
    ],
    fields
)

write_csv(
    OUT / "00f_structure_file_provenance.csv",
    provenance,
    [
        "pdb_id",
        "file_path",
        "file_source",
        "content_sha256",
        "selected_representative"
    ]
)

status_counts = Counter(
    r["validation_status"] for r in registry
)

warning_counts = Counter(
    warning
    for r in registry
    for warning in r.get(
        "validation_warnings", ""
    ).split("|")
    if warning
)

summary = {
    "generated_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "audit_version": "V3-00F-2",

    "source_manifest_sha256":
        previous["source_manifest_sha256"],

    "required_pdb": EXPECTED_PDB,
    "representative_structures": len(registry),
    "preserved_file_provenance": len(provenance),

    "selection_priority": PRIORITY,

    "selected_source_counts": dict(Counter(
        r["selected_file_source"]
        for r in registry
    )),

    "validation_status_counts": dict(
        status_counts
    ),

    "validation_warning_counts": dict(
        warning_counts
    ),

    "source_records_by_validation_status": {
        status: sum(
            int(r["source_record_count"])
            for r in registry
            if r["validation_status"] == status
        )
        for status in sorted(status_counts)
    },

    "structure_selection_complete": True,
    "mmcif_validation_attempt_complete": True,
    "all_structures_pass":
        status_counts["PASS"] == EXPECTED_PDB,

    "residue_chemistry_validation_complete": False,
    "chain_resolution_complete": False,
    "biological_partner_validation_complete": False,

    "new_training_approvals": 0
}

with (
    OUT / "00f_structure_validation_summary.json"
).open("w", encoding="utf-8") as f:

    json.dump(
        summary, f, indent=2,
        ensure_ascii=False
    )

print("\n===== STRUCTURE VALIDATION SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\nV3_00F_02_STRUCTURE_VALIDATION_FINISHED")
