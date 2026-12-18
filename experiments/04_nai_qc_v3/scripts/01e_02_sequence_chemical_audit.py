"""
V3-01E-2
Sequence Projection and Chemical Identity Audit.

Read-only audit of full core registries against frozen policies.
No normalization policy modification.
No structural or biological eligibility approval.
"""

import os
import csv
import gzip
import json
import hashlib

from pathlib import Path
from collections import Counter, defaultdict
from itertools import groupby
from datetime import datetime, timezone


# ============================================================
# 1. Environment and constants
# ============================================================

ROOT = Path(os.environ["ROOT"])
V3 = Path(os.environ["V3"])
REG = Path(os.environ["REG"])
CHEM = Path(os.environ["CHEM"])
CORE = Path(os.environ["FULL_CORE"])
AUDIT = Path(os.environ["AUDIT"])

PREFLIGHT = (
    AUDIT / "01e_01_audit_preflight_summary.json"
)

PREFLIGHT_SHA = (
    "cb3ea590b010f171b1d2ccafcb3a9d46b"
    "325e6297ce7d963e57c6fae0b4ec71c"
)

POLICY_SHA = (
    "0cf1773e868f62cb4e0a9b396b31e69ec"
    "e8f4aa2cf76856083a1a5cc4fdeb3fd"
)

POLICY_VERSION = "V3-01C-3C-3B"

ALPHABET = set("ACDEFGHIKLMNPQRSTVWYX")

POS_FIELDS = (
    "pdb_id",
    "label_asym_id",
    "label_seq_id",
)

COMP_FIELDS = POS_FIELDS + (
    "raw_component_id",
)

POSITION_PATH = (
    CORE / "position_aligned_sequence_registry.csv.gz"
)

CHEMICAL_PATH = (
    CORE / "raw_chemical_registry.csv.gz"
)

COMPONENT_POLICY_PATH = (
    CHEM / "01c_03_component_normalization_policy.csv"
)

RESIDUE_POLICY_PATH = (
    CHEM / "01c_03_residue_specific_policy.csv"
)

EXCEPTION_POLICY_PATH = (
    CHEM / "01c_03_position_exception_policy.csv"
)

STRUCTURE_PATH = (
    REG / "00f_structure_registry.csv"
)

OUTPUT = (
    AUDIT / "01e_02_sequence_chemical_audit_summary.json"
)


# ============================================================
# 2. Utilities
# ============================================================

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def key(row, fields):
    return tuple(row[f] for f in fields)


def integer(value, context):

    require(
        value.isascii()
        and value.isdigit(),
        f"INVALID_INTEGER {context}: {value!r}",
    )

    return int(value)


def boolean(value, context):

    require(
        value in ("TRUE", "FALSE"),
        f"INVALID_BOOLEAN {context}: {value!r}",
    )

    return value == "TRUE"


def equal(actual, expected, context):

    require(
        actual == expected,
        (
            f"MISMATCH {context}\n"
            f"ACTUAL   {actual!r}\n"
            f"EXPECTED {expected!r}"
        ),
    )


def alternatives(value, context):

    items = value.split("|")

    require(
        all(items)
        and len(items) == len(set(items)),
        f"INVALID_ALTERNATIVES {context}: {value!r}",
    )

    return set(items)


def valid_aa(value, context):

    require(
        len(value) == 1
        and value in ALPHABET,
        f"INVALID_AA {context}: {value!r}",
    )


def read_table(path, expected_fields=None):

    opener = (
        gzip.open
        if path.suffix == ".gz"
        else open
    )

    with opener(
        path,
        "rt",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        require(
            reader.fieldnames is not None,
            f"MISSING_SCHEMA {path}",
        )

        if expected_fields is not None:

            equal(
                reader.fieldnames,
                expected_fields,
                f"SCHEMA {path}",
            )

        for line, row in enumerate(reader, 2):

            require(
                None not in row
                and None not in row.values(),
                f"INVALID_ROW {path}:{line}",
            )

            yield row


def indexed_table(path, fields, schema=None):

    result = {}

    for row in read_table(path, schema):

        k = key(row, fields)

        require(
            k not in result,
            f"DUPLICATE_KEY {path}: {k}",
        )

        result[k] = row

    return result


def structure_groups(path, schema):

    seen = set()

    for pdb, group in groupby(
        read_table(path, schema),
        key=lambda row: row["pdb_id"],
    ):

        require(
            pdb not in seen,
            f"NONCONTIGUOUS_STRUCTURE {path}: {pdb}",
        )

        seen.add(pdb)

        yield pdb, list(group)


def serial_counter(counter):

    return dict(
        sorted(counter.items())
    )


# ============================================================
# 3. Preflight gate and input integrity
# ============================================================

require(
    not OUTPUT.exists(),
    f"OUTPUT_ALREADY_EXISTS {OUTPUT}",
)

equal(
    sha(PREFLIGHT),
    PREFLIGHT_SHA,
    "PREFLIGHT_HASH",
)

preflight = json.loads(
    PREFLIGHT.read_text()
)

equal(
    preflight["audit_version"],
    "V3-01E-1",
    "PREFLIGHT_VERSION",
)

require(
    preflight["normalization_audit_preflight_complete"]
    is True,
    "PREFLIGHT_INCOMPLETE",
)

require(
    preflight["normalization_audit_complete"] is False
    and preflight["registry_freeze_complete"] is False
    and preflight["new_training_approvals"] == 0,
    "PREFLIGHT_APPROVAL_GATE",
)

verified = {}

print("===== INPUT INTEGRITY =====")

for recorded_path, expected in sorted(
    preflight["verified_input_files"].items()
):

    path = Path(recorded_path).resolve(strict=True)

    actual = sha(path)

    equal(
        actual,
        expected,
        f"INPUT_HASH {path}",
    )

    verified[str(path)] = actual

    print(
        "HASH_PASS",
        path.name,
        flush=True,
    )

equal(
    len(verified),
    41,
    "VERIFIED_INPUT_COUNT",
)

for path in (
    POSITION_PATH,
    CHEMICAL_PATH,
    COMPONENT_POLICY_PATH,
    RESIDUE_POLICY_PATH,
    EXCEPTION_POLICY_PATH,
    STRUCTURE_PATH,
):

    require(
        str(path.resolve(strict=True)) in verified,
        f"UNPINNED_AUDIT_INPUT {path}",
    )

print("INPUT_INTEGRITY_PASS", len(verified))


# ============================================================
# 4. Load frozen policy tables
# ============================================================

schemas = preflight["inspected_schemas"]

component_policy = indexed_table(
    COMPONENT_POLICY_PATH,
    ("raw_component_id",),
    schemas["component_policy"]["fields"],
)

residue_policy = indexed_table(
    RESIDUE_POLICY_PATH,
    COMP_FIELDS,
    schemas["residue_policy"]["fields"],
)

exception_policy = indexed_table(
    EXCEPTION_POLICY_PATH,
    POS_FIELDS,
    schemas["position_policy"]["fields"],
)

equal(
    len(component_policy),
    83,
    "COMPONENT_POLICY_COUNT",
)

equal(
    len(residue_policy),
    608,
    "RESIDUE_POLICY_COUNT",
)

equal(
    len(exception_policy),
    1,
    "EXCEPTION_POLICY_COUNT",
)

for table in (
    component_policy,
    residue_policy,
    exception_policy,
):

    for k, row in table.items():

        equal(
            row["policy_version"],
            POLICY_VERSION,
            f"POLICY_VERSION {k}",
        )

        equal(
            row["policy_status"],
            "FROZEN",
            f"POLICY_STATUS {k}",
        )

        equal(
            row["sequence_projection_rule_frozen"],
            "TRUE",
            f"POLICY_FREEZE_FLAG {k}",
        )

        equal(
            row["preserve_polymer_position"],
            "TRUE",
            f"PRESERVE_POSITION {k}",
        )

        equal(
            row["allow_sequence_expansion"],
            "FALSE",
            f"SEQUENCE_EXPANSION {k}",
        )

        equal(
            row["training_eligible"],
            "FALSE",
            f"POLICY_TRAINING_FLAG {k}",
        )

for table in (
    component_policy,
    residue_policy,
):

    for k, row in table.items():

        equal(
            row["preserve_raw_component"],
            "TRUE",
            f"PRESERVE_RAW_COMPONENT {k}",
        )

        equal(
            row["biological_precursor_verified"],
            "FALSE",
            f"POLICY_PRECURSOR_FLAG {k}",
        )

for k, row in exception_policy.items():

    equal(
        row["preserve_all_alternatives"],
        "TRUE",
        f"PRESERVE_ALTERNATIVES {k}",
    )

    equal(
        row["alternative_selection"],
        "NONE",
        f"ALTERNATIVE_SELECTION {k}",
    )

    equal(
        row["position_policy_priority"],
        "OVERRIDE_COMPONENT_AND_RESIDUE_POLICY",
        f"EXCEPTION_PRIORITY {k}",
    )

print("FROZEN_POLICY_GATE_PASS")


# ============================================================
# 5. Structure coverage baseline
# ============================================================

expected_pdbs = set()

for row in read_table(STRUCTURE_PATH):

    pdb = row["pdb_id"]

    require(
        pdb not in expected_pdbs,
        f"DUPLICATE_STRUCTURE {pdb}",
    )

    expected_pdbs.add(pdb)

equal(
    len(expected_pdbs),
    1930,
    "EXPECTED_STRUCTURE_COUNT",
)


# ============================================================
# 6. Audit counters
# ============================================================

totals = Counter()

aa_counts = Counter()
projection_sources = Counter()
projection_reasons = Counter()

raw_component_counts = Counter()
observed_component_counts = Counter()

component_projection_counts = Counter()

base_class_counts = Counter()
effective_class_counts = Counter()

identity_counts = Counter()
backbone_counts = Counter()
stereochemistry_counts = Counter()

context_review_counts = Counter()

x_reason_counts = Counter()
x_class_counts = Counter()
x_observation_counts = Counter()
x_component_counts = Counter()

noncanonical_observation_counts = Counter()

used_component_policy = set()
used_residue_policy = set()
used_exception_policy = set()

seen_structures = set()

structure_summaries = []

special_records = []


# ============================================================
# 7. Common registry checks
# ============================================================

def validate_common(row, context):

    equal(
        row["policy_version"],
        POLICY_VERSION,
        f"REGISTRY_POLICY_VERSION {context}",
    )

    equal(
        row["policy_freeze_sha256"],
        POLICY_SHA,
        f"REGISTRY_POLICY_HASH {context}",
    )

    equal(
        row["training_eligible"],
        "FALSE",
        f"TRAINING_FLAG {context}",
    )

    equal(
        row["biological_precursor_verified"],
        "FALSE",
        f"PRECURSOR_FLAG {context}",
    )

    equal(
        row["coordinate_validation_status"],
        "PENDING",
        f"COORDINATE_STATUS {context}",
    )


# ============================================================
# 8. Independent component policy reconstruction
# ============================================================

def validate_component(row):

    ck = key(row, COMP_FIELDS)

    raw = row["raw_component_id"]

    require(
        (raw,) in component_policy,
        f"UNKNOWN_COMPONENT {ck}",
    )

    base = component_policy[(raw,)]

    override = residue_policy.get(ck)

    used_component_policy.add(raw)

    if override is not None:

        used_residue_policy.add(ck)

        # Registry entity metadata must remain available.
        require(
            row["entity_id"] not in {"", ".", "?"}
            and bool(row["entity_id"].strip()),
            f"REGISTRY_ENTITY_MISSING {ck}",
        )

        # Frozen residue policy entity metadata is optional.
        if override["entity_id"] not in {"", ".", "?"}:
            equal(
                override["entity_id"],
                row["entity_id"],
                f"RESIDUE_POLICY_ENTITY {ck}",
            )

        equal(
            override["base_normalization_class"],
            base["normalization_class"],
            f"RESIDUE_BASE_CLASS {ck}",
        )

        equal(
            override["base_position_aligned_aa"],
            base["position_aligned_aa"],
            f"RESIDUE_BASE_AA {ck}",
        )

        expected_aa = (
            override["residue_position_aligned_aa"]
        )

        expected_class = (
            override["residue_normalization_class"]
        )

        expected_source = "RESIDUE_SPECIFIC"

        expected_parent = (
            override["parent_aa_candidate"]
        )

        expected_review = (
            override["requires_context_review"]
        )

        equal(
            row["chemical_subtype"],
            override["chemical_subtype"],
            f"CHEMICAL_SUBTYPE {ck}",
        )

        equal(
            row["chemical_subtype_status"],
            override["chemical_subtype_status"],
            f"CHEMICAL_SUBTYPE_STATUS {ck}",
        )

        equal(
            row["residue_policy_decision"],
            override["residue_policy_decision"],
            f"RESIDUE_POLICY_DECISION {ck}",
        )

        equal(
            row["residue_policy_source"],
            override["policy_source"],
            f"RESIDUE_POLICY_SOURCE {ck}",
        )

        equal(
            row["residue_parent_evidence_status"],
            override["parent_evidence_status"],
            f"RESIDUE_PARENT_EVIDENCE {ck}",
        )

    else:

        expected_aa = (
            base["position_aligned_aa"]
        )

        expected_class = (
            base["normalization_class"]
        )

        expected_source = "COMPONENT_DEFAULT"

        expected_parent = (
            base["parent_aa_candidate"]
        )

        expected_review = (
            base["requires_context_review"]
        )

        for field in (
            "residue_policy_decision",
            "residue_policy_source",
            "residue_parent_evidence_status",
        ):

            equal(
                row[field],
                "",
                f"UNEXPECTED_RESIDUE_POLICY {ck} {field}",
            )

    valid_aa(
        expected_aa,
        f"EXPECTED_COMPONENT_AA {ck}",
    )

    equal(
        row["component_projection_aa"],
        expected_aa,
        f"COMPONENT_PROJECTION {ck}",
    )

    equal(
        row["component_projection_source"],
        expected_source,
        f"COMPONENT_PROJECTION_SOURCE {ck}",
    )

    equal(
        row["normalization_class"],
        expected_class,
        f"NORMALIZATION_CLASS {ck}",
    )

    equal(
        row["parent_aa_candidate"],
        expected_parent,
        f"PARENT_AA_CANDIDATE {ck}",
    )

    equal(
        row["requires_context_review"],
        expected_review,
        f"CONTEXT_REVIEW {ck}",
    )

    # CCD metadata must remain unchanged.

    for field in (
        "ccd_component_type",
        "ccd_parent_raw",
        "ccd_parent_tokens",
        "ccd_one_letter_code_raw",
    ):

        equal(
            row[field],
            base[field],
            f"CCD_METADATA {ck} {field}",
        )

    # These fields are compared directly for
    # component-default records. Residue-specific
    # records are inventoried separately.

    if override is None:

        for field in (
            "identity_status",
            "backbone_status",
            "stereochemistry_status",
            "parent_evidence_source",
        ):

            equal(
                row[field],
                base[field],
                f"CHEMICAL_METADATA {ck} {field}",
            )

    validate_common(row, ck)

    for field in (
        "atom_bond_topology_verified",
        "backbone_geometry_verified",
    ):

        equal(
            row[field],
            "FALSE",
            f"PREMATURE_CHEMICAL_APPROVAL {ck} {field}",
        )

    observed = boolean(
        row["component_atom_site_present"],
        ck,
    )

    atom_count = integer(
        row["component_atom_row_count"],
        ck,
    )

    equal(
        observed,
        atom_count > 0,
        f"COMPONENT_ATOM_PRESENCE {ck}",
    )

    totals["raw_component_entries"] += 1
    totals["component_atom_rows"] += atom_count

    totals[
        "observed_components"
        if observed
        else "absent_components"
    ] += 1

    raw_component_counts[raw] += 1

    if observed:
        observed_component_counts[raw] += 1

    component_projection_counts[
        expected_aa
    ] += 1

    base_class_counts[
        base["normalization_class"]
    ] += 1

    effective_class_counts[
        expected_class
    ] += 1

    identity_counts[
        row["identity_status"]
    ] += 1

    backbone_counts[
        row["backbone_status"]
    ] += 1

    stereochemistry_counts[
        row["stereochemistry_status"]
    ] += 1

    context_review_counts[
        row["requires_context_review"]
    ] += 1

    if base["normalization_class"] != "CANONICAL":

        noncanonical_observation_counts[
            "OBSERVED" if observed else "ABSENT"
        ] += 1

    return expected_aa, expected_source, atom_count


# ============================================================
# 9. Position and component cross-registry audit
# ============================================================

def audit_structure(pdb, positions, components):

    pos_index = {}
    comp_index = {}

    by_position = defaultdict(list)
    by_chain = defaultdict(list)

    local = Counter()

    for row in positions:

        pk = key(row, POS_FIELDS)

        require(
            pk not in pos_index,
            f"DUPLICATE_POSITION {pk}",
        )

        pos_index[pk] = row

        by_chain[
            row["label_asym_id"]
        ].append(row)

    for row in components:

        ck = key(row, COMP_FIELDS)

        require(
            ck not in comp_index,
            f"DUPLICATE_COMPONENT {ck}",
        )

        comp_index[ck] = row

        pk = key(row, POS_FIELDS)

        require(
            pk in pos_index,
            f"ORPHAN_COMPONENT {ck}",
        )

        by_position[pk].append(row)

    equal(
        set(pos_index),
        set(by_position),
        f"POSITION_COMPONENT_COVERAGE {pdb}",
    )

    # --------------------------------------------------------
    # 9A. Chain-level sequence index integrity
    # --------------------------------------------------------

    for chain, chain_rows in by_chain.items():

        indices = [
            integer(
                r["sequence_index"],
                (pdb, chain),
            )
            for r in chain_rows
        ]

        equal(
            sorted(indices),
            list(range(1, len(chain_rows) + 1)),
            f"SEQUENCE_INDEX_CONTINUITY {pdb} {chain}",
        )

        entities = {
            r["entity_id"]
            for r in chain_rows
        }

        equal(
            len(entities),
            1,
            f"CHAIN_ENTITY_COUNT {pdb} {chain}",
        )

        ordered = sorted(
            chain_rows,
            key=lambda r: int(r["sequence_index"]),
        )

        label_ids = [
            integer(
                r["label_seq_id"],
                (pdb, chain),
            )
            for r in ordered
        ]

        require(
            all(v > 0 for v in label_ids),
            f"NONPOSITIVE_LABEL_SEQ_ID {pdb} {chain}",
        )

        equal(
            label_ids,
            sorted(set(label_ids)),
            f"POSITION_ORDER {pdb} {chain}",
        )

    totals["protein_chains"] += len(by_chain)

    # --------------------------------------------------------
    # 9B. Position-level audit
    # --------------------------------------------------------

    for pk, row in pos_index.items():

        validate_common(row, pk)

        equal(
            row["graph_node_eligibility_status"],
            "PENDING_STRUCTURAL_QC",
            f"GRAPH_ELIGIBILITY {pk}",
        )

        valid_aa(
            row["position_aligned_aa"],
            pk,
        )

        comp_rows = by_position[pk]

        raw_set = {
            r["raw_component_id"]
            for r in comp_rows
        }

        declared = alternatives(
            row["raw_component_alternatives"],
            pk,
        )

        equal(
            raw_set,
            declared,
            f"RAW_COMPONENT_ALTERNATIVES {pk}",
        )

        equal(
            len(comp_rows),
            integer(
                row["component_alternative_count"],
                pk,
            ),
            f"ALTERNATIVE_COUNT {pk}",
        )

        atom_sum = 0

        component_aas = {}
        component_sources = {}

        for comp in comp_rows:

            ck = key(comp, COMP_FIELDS)

            equal(
                comp["entity_id"],
                row["entity_id"],
                f"COMPONENT_ENTITY {ck}",
            )

            equal(
                comp["sequence_index"],
                row["sequence_index"],
                f"COMPONENT_SEQUENCE_INDEX {ck}",
            )

            aa, source, count = validate_component(comp)

            raw = comp["raw_component_id"]

            component_aas[raw] = aa
            component_sources[raw] = source

            atom_sum += count

        # ----------------------------------------------------
        # 9C. Position projection precedence
        # ----------------------------------------------------

        exception = exception_policy.get(pk)

        if exception is not None:

            used_exception_policy.add(pk)

            equal(
                raw_set,
                alternatives(
                    exception["raw_component_alternatives"],
                    pk,
                ),
                f"EXCEPTION_ALTERNATIVES {pk}",
            )

            expected_aa = (
                exception["position_aligned_aa"]
            )

            expected_source = "POSITION_EXCEPTION"

        else:

            equal(
                len(raw_set),
                1,
                f"UNREGISTERED_MICROHETEROGENEITY {pk}",
            )

            raw = next(iter(raw_set))

            expected_aa = component_aas[raw]

            expected_source = component_sources[raw]

        valid_aa(expected_aa, pk)

        equal(
            row["position_aligned_aa"],
            expected_aa,
            f"POSITION_PROJECTION {pk}",
        )

        equal(
            row["projection_source"],
            expected_source,
            f"POSITION_PROJECTION_SOURCE {pk}",
        )

        for comp in comp_rows:

            ck = key(comp, COMP_FIELDS)

            equal(
                comp["position_aligned_aa"],
                expected_aa,
                f"CROSS_REGISTRY_PROJECTION {ck}",
            )

            equal(
                comp["position_exception_applied"],
                "TRUE"
                if exception is not None
                else "FALSE",
                f"EXCEPTION_APPLICATION {ck}",
            )

        # ----------------------------------------------------
        # 9D. Atom observation conservation
        # ----------------------------------------------------

        position_atom_count = integer(
            row["numbered_atom_row_count"],
            pk,
        )

        equal(
            position_atom_count,
            atom_sum,
            f"POSITION_COMPONENT_ATOM_SUM {pk}",
        )

        observed = boolean(
            row["numbered_atom_site_present"],
            pk,
        )

        equal(
            observed,
            atom_sum > 0,
            f"POSITION_ATOM_PRESENCE {pk}",
        )

        totals["polymer_positions"] += 1
        totals["numbered_atom_rows"] += atom_sum

        local["polymer_positions"] += 1
        local["raw_component_entries"] += len(comp_rows)

        observation = (
            "OBSERVED"
            if observed
            else "ABSENT"
        )

        totals[
            "observed_positions"
            if observed
            else "absent_positions"
        ] += 1

        local[
            "observed_positions"
            if observed
            else "absent_positions"
        ] += 1

        aa_counts[expected_aa] += 1

        projection_sources[
            expected_source
        ] += 1

        projection_reasons[
            row["projection_reason"]
        ] += 1

        if len(raw_set) > 1:

            totals["multi_component_positions"] += 1

        # ----------------------------------------------------
        # 9E. X projection audit
        # ----------------------------------------------------

        if expected_aa == "X":

            totals["x_projection_positions"] += 1

            local["x_projection_positions"] += 1

            x_reason_counts[
                row["projection_reason"]
            ] += 1

            x_observation_counts[
                observation
            ] += 1

            if exception is not None:

                x_class = (
                    exception["position_exception_class"]
                )

            else:

                x_class = (
                    comp_rows[0]["normalization_class"]
                )

            x_class_counts[x_class] += 1

            for raw in raw_set:

                x_component_counts[raw] += 1

        else:

            totals[
                "standard_aa_projection_positions"
            ] += 1

        # ----------------------------------------------------
        # 9F. Preserve special cases for next audit
        # ----------------------------------------------------

        is_special = (
            exception is not None
            or any(
                key(c, COMP_FIELDS) in residue_policy
                for c in comp_rows
            )
        )

        if is_special:

            special_records.append({

                "position_key": list(pk),

                "entity_id": row["entity_id"],

                "position_aligned_aa": expected_aa,

                "projection_source": expected_source,

                "projection_reason":
                    row["projection_reason"],

                "raw_component_alternatives":
                    sorted(raw_set),

                "component_projection_aas":
                    component_aas,

                "component_projection_sources":
                    component_sources,

                "numbered_atom_site_present":
                    observed,

                "numbered_atom_row_count":
                    atom_sum,

                "components": [
                    {
                        field: c[field]
                        for field in (
                            "raw_component_id",
                            "normalization_class",
                            "parent_aa_candidate",
                            "chemical_subtype",
                            "chemical_subtype_status",
                            "residue_policy_decision",
                            "residue_parent_evidence_status",
                            "requires_context_review",
                            "component_atom_site_present",
                            "component_atom_row_count",
                            "position_exception_applied",
                        )
                    }
                    for c in comp_rows
                ],
            })

    structure_summaries.append({

        "pdb_id": pdb,

        "protein_chains": len(by_chain),

        **dict(local),
    })


# ============================================================
# 10. Stream both registries by structure
# ============================================================

print("\n===== FULL CORE REGISTRY AUDIT =====")

position_stream = structure_groups(
    POSITION_PATH,
    schemas["position_registry"]["fields"],
)

chemical_stream = structure_groups(
    CHEMICAL_PATH,
    schemas["chemical_registry"]["fields"],
)

# strict=True prevents silent truncation if one
# registry has fewer structure groups.

for pos_group, comp_group in zip(
    position_stream,
    chemical_stream,
    strict=True,
):

    pdb, positions = pos_group

    comp_pdb, components = comp_group

    equal(
        pdb,
        comp_pdb,
        "REGISTRY_STRUCTURE_ORDER",
    )

    require(
        pdb in expected_pdbs,
        f"UNREGISTERED_STRUCTURE {pdb}",
    )

    require(
        pdb not in seen_structures,
        f"DUPLICATE_STRUCTURE_GROUP {pdb}",
    )

    audit_structure(
        pdb,
        positions,
        components,
    )

    seen_structures.add(pdb)

    totals["structures"] += 1

    n = len(seen_structures)

    if n % 100 == 0 or n == 1930:

        print(
            "STRUCTURE_AUDITED",
            n,
            "/",
            1930,
            "PDB",
            pdb,
            "POSITIONS",
            totals["polymer_positions"],
            "COMPONENTS",
            totals["raw_component_entries"],
            flush=True,
        )


# ============================================================
# 11. Global conservation
# ============================================================

equal(
    seen_structures,
    expected_pdbs,
    "FULL_STRUCTURE_COVERAGE",
)

expected_totals = {

    "structures": 1930,

    "protein_chains": 9756,

    "polymer_positions": 2857330,

    "raw_component_entries": 2857331,

    "observed_positions": 2344109,

    "absent_positions": 513221,

    "observed_components": 2344110,

    "absent_components": 513221,

    "numbered_atom_rows": 20213403,

    "component_atom_rows": 20213403,

    "standard_aa_projection_positions": 2854536,

    "x_projection_positions": 2794,

    "multi_component_positions": 1,
}

print("\n===== GLOBAL CONSERVATION =====")

for field, expected in expected_totals.items():

    equal(
        totals[field],
        expected,
        f"GLOBAL_TOTAL {field}",
    )

    print(
        "TOTAL_PASS",
        field,
        totals[field],
    )

equal(
    dict(projection_sources),
    preflight[
        "expected_audit_baselines"
    ]["projection_source_counts"],
    "PROJECTION_SOURCE_CONSERVATION",
)

equal(
    sum(aa_counts.values()),
    totals["polymer_positions"],
    "AA_COUNT_CONSERVATION",
)

equal(
    sum(x_class_counts.values()),
    totals["x_projection_positions"],
    "X_CLASS_CONSERVATION",
)

equal(
    sum(x_reason_counts.values()),
    totals["x_projection_positions"],
    "X_REASON_CONSERVATION",
)

equal(
    sum(x_observation_counts.values()),
    totals["x_projection_positions"],
    "X_OBSERVATION_CONSERVATION",
)

print("GLOBAL_CONSERVATION_PASS")


# ============================================================
# 12. Policy coverage and component usage conservation
# ============================================================

equal(
    used_component_policy,
    {k[0] for k in component_policy},
    "COMPONENT_POLICY_COVERAGE",
)

equal(
    used_residue_policy,
    set(residue_policy),
    "RESIDUE_POLICY_COVERAGE",
)

equal(
    used_exception_policy,
    set(exception_policy),
    "EXCEPTION_POLICY_COVERAGE",
)

for (raw,), policy in component_policy.items():

    equal(
        raw_component_counts[raw],
        integer(
            policy["chain_component_entries"],
            raw,
        ),
        f"RAW_COMPONENT_USAGE {raw}",
    )

    equal(
        observed_component_counts[raw],
        integer(
            policy["atom_site_component_entries"],
            raw,
        ),
        f"OBSERVED_COMPONENT_USAGE {raw}",
    )

print(
    "COMPONENT_POLICY_COVERAGE_PASS",
    len(used_component_policy),
)

print(
    "RESIDUE_POLICY_COVERAGE_PASS",
    len(used_residue_policy),
)

print(
    "EXCEPTION_POLICY_COVERAGE_PASS",
    len(used_exception_policy),
)

print("COMPONENT_USAGE_CONSERVATION_PASS")


# ============================================================
# 13. Audit distributions
# ============================================================

distributions = {

    "position_aligned_aa_counts":
        serial_counter(aa_counts),

    "projection_source_counts":
        serial_counter(projection_sources),

    "projection_reason_counts":
        serial_counter(projection_reasons),

    "raw_component_counts":
        serial_counter(raw_component_counts),

    "observed_component_counts":
        serial_counter(observed_component_counts),

    "component_projection_aa_counts":
        serial_counter(component_projection_counts),

    "base_normalization_class_counts":
        serial_counter(base_class_counts),

    "effective_normalization_class_counts":
        serial_counter(effective_class_counts),

    "identity_status_counts":
        serial_counter(identity_counts),

    "backbone_status_counts":
        serial_counter(backbone_counts),

    "stereochemistry_status_counts":
        serial_counter(stereochemistry_counts),

    "context_review_counts":
        serial_counter(context_review_counts),

    "x_projection_reason_counts":
        serial_counter(x_reason_counts),

    "x_projection_class_counts":
        serial_counter(x_class_counts),

    "x_projection_observation_counts":
        serial_counter(x_observation_counts),

    "x_position_component_membership_counts":
        serial_counter(x_component_counts),

    "noncanonical_component_observation_counts":
        serial_counter(noncanonical_observation_counts),
}

for name, values in distributions.items():

    print(
        "\n===== ",
        name.upper(),
        " =====",
        sep="",
    )

    print(
        json.dumps(
            values,
            indent=2,
        )
    )


# ============================================================
# 14. Publish audit summary
# ============================================================

result = {

    "audit_version": "V3-01E-2",

    "generated_at_utc":
        datetime.now(timezone.utc).isoformat(),

    "scope":
        "FULL_CORE_SEQUENCE_AND_CHEMICAL_POLICY_AUDIT",

    "script_sha256":
        sha(Path(__file__)),

    "preflight_summary_sha256":
        PREFLIGHT_SHA,

    "policy_freeze_sha256":
        POLICY_SHA,

    "verified_input_files":
        verified,

    "verified_input_file_count":
        len(verified),

    "validated_structures":
        sorted(seen_structures),

    "totals":
        dict(totals),

    "audited_core_registry_rows":
        totals["polymer_positions"]
        + totals["raw_component_entries"],

    "component_policy_used_count":
        len(used_component_policy),

    "residue_policy_used_count":
        len(used_residue_policy),

    "position_exception_policy_used_count":
        len(used_exception_policy),

    "distributions":
        distributions,

    "structure_summaries":
        structure_summaries,

    "special_policy_position_count":
        len(special_records),

    "special_policy_positions":
        special_records,

    "input_integrity_pass":
        True,

    "full_structure_coverage_pass":
        True,

    "position_key_integrity_pass":
        True,

    "component_key_integrity_pass":
        True,

    "cross_registry_referential_integrity_pass":
        True,

    "sequence_index_integrity_pass":
        True,

    "sequence_projection_policy_pass":
        True,

    "component_policy_coverage_pass":
        True,

    "residue_policy_coverage_pass":
        True,

    "position_exception_policy_coverage_pass":
        True,

    "ccd_metadata_conservation_pass":
        True,

    "component_usage_conservation_pass":
        True,

    "observation_count_conservation_pass":
        True,

    "sequence_chemical_audit_complete":
        True,

    "special_residue_audit_complete":
        False,

    "normalization_audit_complete":
        False,

    "residue_normalization_complete":
        False,

    "registry_freeze_complete":
        False,

    "new_training_approvals":
        0,

    "limitations": [

        "Registry-to-policy audit, not independent "
        "reparsing of original mmCIF files.",

        "Projection reason strings are inventoried, "
        "not independently reconstructed.",

        "Residue-specific identity, backbone and "
        "stereochemistry status fields are inventoried "
        "rather than fully independently adjudicated.",

        "Chemical topology, biological precursor, "
        "coordinate geometry and partner identity "
        "remain outside this audit scope.",

        "Structure groups must be contiguous and "
        "have matching order in both registries.",

        "X-position component membership counts "
        "may exceed the number of X positions "
        "because alternatives are preserved.",
    ],

    "inherited_validation_limitations":
        preflight["inherited_validation_limitations"],

    "next_stage":
        "V3-01E-3",
}

with OUTPUT.open("x") as f:

    json.dump(
        result,
        f,
        indent=2,
        ensure_ascii=False,
    )

    f.write("\n")

print("\n===== FINAL SEQUENCE CHEMICAL AUDIT =====")

print("VALIDATED_STRUCTURES:", len(seen_structures))

print("POLYMER_POSITIONS:", totals["polymer_positions"])

print("RAW_COMPONENT_ENTRIES:", totals["raw_component_entries"])

print("AUDITED_CORE_ROWS:", result["audited_core_registry_rows"])

print("STANDARD_AA_POSITIONS:",
      totals["standard_aa_projection_positions"])

print("X_POSITIONS:", totals["x_projection_positions"])

print("COMPONENT_POLICIES_USED:",
      len(used_component_policy))

print("RESIDUE_POLICIES_USED:",
      len(used_residue_policy))

print("POSITION_EXCEPTION_POLICIES_USED:",
      len(used_exception_policy))

print("SPECIAL_POLICY_POSITIONS:",
      len(special_records))

print("NEW_TRAINING_APPROVALS:", 0)

print("NORMALIZATION_AUDIT_COMPLETE: FALSE")

print("REGISTRY_FREEZE_COMPLETE: FALSE")

print("SUMMARY_PATH:", OUTPUT)

print("SUMMARY_SHA256:", sha(OUTPUT))

print("V3_01E_02_SEQUENCE_CHEMICAL_AUDIT_PASS")

print("NEXT_STAGE: V3-01E-3")
