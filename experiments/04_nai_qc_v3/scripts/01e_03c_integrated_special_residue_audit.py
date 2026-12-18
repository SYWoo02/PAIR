import os
import csv
import json
import hashlib

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone


ROOT = Path(os.environ["ROOT"]).resolve(strict=True)
V3 = Path(os.environ["V3"]).resolve(strict=True)
CHEM = Path(os.environ["CHEM"]).resolve(strict=True)
AUDIT = Path(os.environ["AUDIT"]).resolve(strict=True)

VERSION = "V3-01E-3C"

AA = set("ACDEFGHIKLMNPQRSTVWY")

KEY_FIELDS = (
    "pdb_id",
    "label_asym_id",
    "label_seq_id",
    "raw_component_id",
)

OUTPUT = AUDIT / (
    "01e_03c_integrated_special_residue_audit_summary.json"
)


# ============================================================
# 1. Utilities
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def equal(actual, expected, message):

    require(
        actual == expected,
        (
            f"MISMATCH {message}\n"
            f"ACTUAL   {actual!r}\n"
            f"EXPECTED {expected!r}"
        ),
    )


def sha(path):

    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def display(value):

    print(json.dumps(
        value,
        indent=2,
        ensure_ascii=False,
        sort_keys=True,
    ))


def read_csv(path):

    with path.open(
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        require(
            reader.fieldnames is not None,
            f"MISSING_SCHEMA {path}",
        )

        rows = list(reader)

        for row in rows:

            require(
                None not in row
                and None not in row.values(),
                f"INVALID_ROW {path}",
            )

    return rows


def component_key(row):

    return tuple(row[f] for f in KEY_FIELDS)


def position_key(row):

    return (
        row["pdb_id"],
        row["label_asym_id"],
        row["label_seq_id"],
    )


def index_rows(rows, key_fn, expected, name):

    result = {}

    for row in rows:

        k = key_fn(row)

        require(
            k not in result,
            f"DUPLICATE_KEY {name} {k}",
        )

        result[k] = row

    equal(len(result), expected, name)

    return result


def equal_sets(actual, expected, name):

    missing = expected - actual
    extra = actual - expected

    require(
        not missing and not extra,
        (
            f"KEY_SET_MISMATCH {name}\n"
            f"MISSING={sorted(missing)[:20]}\n"
            f"EXTRA={sorted(extra)[:20]}"
        ),
    )

    print("KEY_SET_PASS", name, len(actual))


def valid_entity(value):

    return (
        isinstance(value, str)
        and value not in {"", ".", "?"}
        and bool(value.strip())
    )


require(
    not OUTPUT.exists(),
    f"OUTPUT_ALREADY_EXISTS {OUTPUT}",
)


# ============================================================
# 2. Pinned input integrity
# ============================================================

FREEZE = CHEM / "01c_03_policy_freeze.json"

COMPONENT = CHEM / (
    "01c_03_component_normalization_policy.csv"
)

RESIDUE = CHEM / (
    "01c_03_residue_specific_policy.csv"
)

EXCEPTION = CHEM / (
    "01c_03_position_exception_policy.csv"
)

REPRESENTATION = CHEM / (
    "01c_03_representation_policy.json"
)

GROUPED = CHEM / (
    "01c_01_grouped_parent_evidence.csv"
)

CONTEXT = CHEM / (
    "01c_02_special_component_contexts.csv"
)

CANDIDATE = CHEM / (
    "01c_03b_02_residue_specific_policy_candidate.csv"
)

ADJUDICATION = CHEM / (
    "01c_03c_02b_02_chemical_adjudication.csv"
)

REMAINING = CHEM / (
    "01c_03c_02a_remaining_contexts.csv"
)

UPSTREAM = AUDIT / (
    "01e_02_sequence_chemical_audit_summary.json"
)

PREVIOUS_LOG = V3 / (
    "logs/01e_03b_entity_provenance_audit.log"
)

pins = {

    FREEZE:
        "0cf1773e868f62cb4e0a9b396b31e69ece8f4aa2cf76856083a1a5cc4fdeb3fd",

    COMPONENT:
        "f799b0932c8dd2c7dfade80f2a3a56d2a5630e92341c9ebe82a6c7d1aca88925",

    RESIDUE:
        "05f12203790c8911a936b0bfbcb4891616baa720f7349fb58fe199ad38fbc934",

    EXCEPTION:
        "617b75ab88a1dd95a8360fe4ef4ac1bb0d3e3093ad58da856cddaf15dce81d44",

    REPRESENTATION:
        "204683c33246dac68f4801dd6b468d57d05b56300d226649c8807989f62694d9",

    GROUPED:
        "6f33d21c97f7c27841adf15139210a8a60982b3d4515e1f5b86324560d564b2e",

    CONTEXT:
        "319862f849b606e0da36fc19e2cf5a4dcc96038bc270da184dba78bb19b145eb",

    CANDIDATE:
        "c85fac2562eb6b410444d65c65e4249602ecf44756bafaf2df32293379962aad",

    ADJUDICATION:
        "b590a1ffeb5d61f4d546f29138e4dc07cf0b3b167dd84797a847aec10fa745b2",

    UPSTREAM:
        "8ededd58e7fa5ac8d681777b4f454489298f91ce45df6c88c11d24a5962b90de",

    V3 / "scripts/01c_01_grouped_parent_audit.py":
        "9588bc22ab1e87fe36a8127f796cfc57c594a686c3152ad07f7fe2447e0c88e2",

    V3 / "scripts/01c_03b_02_residue_specific_policy.py":
        "3427ddbcc3cba06e9a712660edf973cc0f38f61b3a6786a9a5b8ef5a7603b6c6",

    V3 / "scripts/01c_03c_03b_normalization_policy_freeze.py":
        "ad6b37acf0c6e5e04d3682586446363cad2587244341ec9602fb5edc90204b33",
}

print("===== PINNED INPUT INTEGRITY =====")

for path, expected in pins.items():

    equal(
        sha(path),
        expected,
        f"INPUT_HASH {path.name}",
    )

    print("HASH_PASS", path.name)


# ============================================================
# 3. Frozen provenance and upstream audit gate
# ============================================================

freeze = read_json(FREEZE)

equal(
    freeze["normalization_policy_frozen"],
    True,
    "POLICY_FROZEN",
)

equal(
    freeze["new_training_approvals"],
    0,
    "FROZEN_TRAINING_APPROVALS",
)

verified_hashes = {
    str(path.resolve()): digest
    for path, digest in pins.items()
}

for section in ("input_files", "output_files"):

    for name, expected in freeze[section].items():

        path = Path(name)

        if not path.is_absolute():
            path = ROOT / path

        path = path.resolve(strict=True)

        equal(
            sha(path),
            expected,
            f"FROZEN_PROVENANCE {path.name}",
        )

        verified_hashes[str(path)] = expected

print(
    "FROZEN_PROVENANCE_PASS",
    len(verified_hashes),
)

upstream = read_json(UPSTREAM)

equal(
    upstream["sequence_chemical_audit_complete"],
    True,
    "UPSTREAM_SEQUENCE_AUDIT",
)

equal(
    upstream["special_policy_position_count"],
    607,
    "UPSTREAM_SPECIAL_POSITION_COUNT",
)

special_positions = upstream["special_policy_positions"]

equal(
    len(special_positions),
    607,
    "UPSTREAM_SPECIAL_POSITION_ROWS",
)

log = PREVIOUS_LOG.read_text(encoding="utf-8")

for marker in (
    "V3_01E_03B_ENTITY_PROVENANCE_DATA_PASS",
    "ENTITY_OMISSION_KEY_CONSERVATION_PASS: TRUE",
    "CANDIDATE_TO_FREEZE_ENTITY_CONSERVATION_PASS: TRUE",
    "REGISTRY_ENTITY_CROSS_CHECK_PASS: TRUE",
    "POPULATED_ENTITY_CONFLICT: 0",
    "MISSING_REGISTRY_ENTITY: 0",
    "NEW_TRAINING_APPROVALS: 0",
):

    require(
        marker in log,
        f"MISSING_ENTITY_AUDIT_MARKER {marker}",
    )

previous_log_hash = sha(PREVIOUS_LOG)

remaining_hash = sha(REMAINING)

equal(
    remaining_hash,
    "9c847d56daa3fb2de5461f5336e2e13b1fba4925eb440404e4af4ffad133ae63",
    "REMAINING_CONTEXT_PREVIOUSLY_RECORDED_HASH",
)

print("UPSTREAM_AUDIT_GATE_PASS")


# ============================================================
# 4. Load and index policy records
# ============================================================

component = index_rows(
    read_csv(COMPONENT),
    lambda r: r["raw_component_id"],
    83,
    "COMPONENT_POLICIES",
)

residue = index_rows(
    read_csv(RESIDUE),
    component_key,
    608,
    "RESIDUE_POLICIES",
)

exception = index_rows(
    read_csv(EXCEPTION),
    position_key,
    1,
    "POSITION_EXCEPTIONS",
)

grouped = index_rows(
    read_csv(GROUPED),
    component_key,
    348,
    "GROUPED_EVIDENCE",
)

context = index_rows(
    read_csv(CONTEXT),
    component_key,
    267,
    "SPECIAL_CONTEXT",
)

candidate = index_rows(
    read_csv(CANDIDATE),
    component_key,
    491,
    "CANDIDATE_POLICIES",
)

adjudication = index_rows(
    read_csv(ADJUDICATION),
    component_key,
    117,
    "CHEMICAL_ADJUDICATION",
)

remaining = index_rows(
    read_csv(REMAINING),
    component_key,
    117,
    "REMAINING_CONTEXT",
)

G = set(grouped)
C = set(context)
P = set(candidate)
A = set(adjudication)
F = set(residue)

equal_sets(
    P,
    G | C,
    "CANDIDATE_SOURCE_UNION",
)

equal_sets(
    A,
    set(remaining),
    "ADJUDICATION_REMAINING_CONTEXT",
)

equal(
    len(P & A),
    0,
    "POLICY_SOURCE_OVERLAP",
)

equal_sets(
    F,
    P | A,
    "FROZEN_SOURCE_UNION",
)

equal(
    len({k[:3] for k in F}),
    607,
    "UNIQUE_SPECIAL_POSITIONS",
)


# ============================================================
# 5. Exact source record and policy conservation
# ============================================================

print("\n===== SOURCE RECORD CONSERVATION =====")

source_counts = Counter()
decision_counts = Counter()
class_counts = Counter()

for k, row in residue.items():

    base = component[k[3]]

    if k in candidate:

        original = candidate[k]

        expected_source = "EXISTING_RESIDUE_POLICY"

        expected_aa = original[
            "residue_position_aligned_aa"
        ]

        expected_class = original[
            "component_policy_class"
        ]

        expected_decision = original[
            "residue_specific_policy"
        ]

        expected_subtype = ""

        expected_modification = original[
            "modification_status"
        ]

        expected_parent_evidence = original[
            "parent_evidence_status"
        ]

        expected_review = original[
            "requires_context_review"
        ]

        expected_atom_status = (
            "PENDING_REGISTRY_VALIDATION"
        )

        expected_node_status = (
            "PENDING_STRUCTURAL_QC"
        )

    else:

        original = adjudication[k]

        expected_source = "CHEMICAL_ADJUDICATION"

        expected_aa = original[
            "adjudicated_position_aligned_aa"
        ]

        expected_class = original[
            "adjudicated_normalization_class"
        ]

        expected_decision = original[
            "adjudication_decision"
        ]

        expected_subtype = original[
            "chemical_subtype"
        ]

        expected_modification = "SEE_SOURCE_EVIDENCE"
        expected_parent_evidence = "SEE_SOURCE_EVIDENCE"

        expected_review = base[
            "requires_context_review"
        ]

        expected_atom_status = original[
            "atom_site_status"
        ]

        expected_node_status = original[
            "observed_node_status"
        ]

    equal(
        json.loads(row["source_policy_record_json"]),
        original,
        f"EXACT_SOURCE_RECORD {k}",
    )

    expected_fields = {

        "entity_id":
            original["entity_id"],

        "policy_source":
            expected_source,

        "base_normalization_class":
            base["normalization_class"],

        "residue_normalization_class":
            expected_class,

        "base_position_aligned_aa":
            base["position_aligned_aa"],

        "residue_position_aligned_aa":
            expected_aa,

        "parent_aa_candidate":
            original["parent_aa_candidate"],

        "chemical_subtype":
            expected_subtype,

        "chemical_subtype_status": (
            "PROVISIONAL_CONTEXT_CLASSIFICATION"
            if expected_subtype
            else "NOT_ASSIGNED"
        ),

        "residue_policy_decision":
            expected_decision,

        "modification_status":
            expected_modification,

        "parent_evidence_status":
            expected_parent_evidence,

        "requires_context_review":
            expected_review,

        "atom_site_status":
            expected_atom_status,

        "observed_node_status":
            expected_node_status,

        "preserve_raw_component": "TRUE",
        "preserve_polymer_position": "TRUE",
        "allow_sequence_expansion": "FALSE",
        "biological_precursor_verified": "FALSE",
        "backbone_geometry_verified": "FALSE",
        "atom_bond_topology_verified": "FALSE",
        "normalization_approved": "FALSE",
        "training_eligible": "FALSE",
        "policy_status": "FROZEN",
        "sequence_projection_rule_frozen": "TRUE",
    }

    for field, expected in expected_fields.items():

        equal(
            row[field],
            expected,
            f"FROZEN_FIELD {k} {field}",
        )

    source_counts[expected_source] += 1
    decision_counts[expected_decision] += 1
    class_counts[expected_class] += 1

equal(
    source_counts,
    Counter({
        "EXISTING_RESIDUE_POLICY": 491,
        "CHEMICAL_ADJUDICATION": 117,
    }),
    "POLICY_SOURCE_COUNTS",
)

print("EXACT_SOURCE_RECORD_CONSERVATION_PASS", 608)
print("FROZEN_POLICY_FIELD_CONSERVATION_PASS", 608)

display(dict(source_counts))
display(dict(decision_counts))
display(dict(class_counts))


# ============================================================
# 6. Entity provenance closure
# ============================================================

print("\n===== ENTITY PROVENANCE CLOSURE =====")

grouped_only = G - C

missing_entity = {
    k for k, row in residue.items()
    if row["entity_id"] == ""
}

equal_sets(
    missing_entity,
    grouped_only,
    "ENTITY_OMISSION_EQUALS_GROUPED_ONLY",
)

equal(
    len(missing_entity),
    224,
    "ENTITY_OMISSION_COUNT",
)

for k in grouped_only:

    equal(
        grouped[k]["parent_evidence_status"],
        "PARENT_MULTISET_AGREEMENT",
        f"GROUPED_PARENT_EVIDENCE {k}",
    )

    equal(
        candidate[k]["entity_id"],
        "",
        f"CANDIDATE_ENTITY_OMISSION {k}",
    )

for k in C:

    require(
        valid_entity(context[k]["entity_id"]),
        f"INVALID_CONTEXT_ENTITY {k}",
    )

    equal(
        candidate[k]["entity_id"],
        context[k]["entity_id"],
        f"CONTEXT_ENTITY_TRANSFER {k}",
    )

for k in A:

    equal(
        adjudication[k]["entity_id"],
        remaining[k]["entity_id"],
        f"ADJUDICATION_ENTITY_TRANSFER {k}",
    )

print("ENTITY_SOURCE_CONSERVATION_PASS")


# ============================================================
# 7. Reconstruct effective special position projection
# ============================================================

print("\n===== SPECIAL POSITION PROJECTION =====")

policy_by_position = {}

for k, row in residue.items():

    policy_by_position.setdefault(
        k[:3], []
    ).append(row)

multi_positions = {
    pk for pk, rows in policy_by_position.items()
    if len(rows) > 1
}

equal_sets(
    multi_positions,
    set(exception),
    "MULTI_COMPONENT_EXCEPTION_COVERAGE",
)

expected_projection = {}
expected_source = {}
effective_component_counts = Counter()

for pk, rows in policy_by_position.items():

    if pk in exception:

        ex = exception[pk]

        equal(
            {
                r["raw_component_id"]
                for r in rows
            },
            set(
                ex["raw_component_alternatives"].split("|")
            ),
            f"EXCEPTION_ALTERNATIVES {pk}",
        )

        aa = ex["position_aligned_aa"]
        source = "POSITION_EXCEPTION"

    else:

        equal(
            len(rows),
            1,
            f"SINGLE_COMPONENT_POSITION {pk}",
        )

        aa = rows[0]["residue_position_aligned_aa"]
        source = "RESIDUE_SPECIFIC"

    require(
        aa in AA | {"X"},
        f"INVALID_EFFECTIVE_AA {pk}",
    )

    expected_projection[pk] = aa
    expected_source[pk] = source

    for row in rows:
        effective_component_counts[aa] += 1

projection_counts = Counter(
    expected_projection.values()
)

equal(
    sum(
        n for aa, n in projection_counts.items()
        if aa in AA
    ),
    339,
    "STANDARD_SPECIAL_POSITIONS",
)

equal(
    projection_counts["X"],
    268,
    "X_SPECIAL_POSITIONS",
)

equal(
    effective_component_counts["X"],
    269,
    "X_EFFECTIVE_COMPONENT_MEMBERSHIP",
)

equal(
    sum(effective_component_counts.values()),
    608,
    "EFFECTIVE_COMPONENT_TOTAL",
)

print("SPECIAL_POSITION_PROJECTION_PASS")

display(dict(projection_counts))


# ============================================================
# 8. Audit Summary cross-check
# ============================================================

print("\n===== AUDITED_REGISTRY_CROSS_CHECK =====")

audited_positions = {}
audited_components = {}

entity_counts = Counter()

# Read the actual upstream summary schema before
# accessing optional observation fields.

print(
    "SPECIAL_POSITION_SCHEMA:",
    sorted(special_positions[0]),
)

print(
    "SPECIAL_COMPONENT_SCHEMA:",
    sorted(special_positions[0]["components"][0]),
)

for pos in special_positions:

    pk = tuple(pos["position_key"])

    equal(
        len(pk),
        3,
        "POSITION_KEY_LENGTH",
    )

    require(
        pk not in audited_positions,
        f"DUPLICATE_AUDITED_POSITION {pk}",
    )

    require(
        pk in expected_projection,
        f"UNEXPECTED_AUDITED_POSITION {pk}",
    )

    audited_positions[pk] = pos

    entity = pos["entity_id"]

    require(
        valid_entity(entity),
        f"REGISTRY_ENTITY_MISSING {pk}",
    )

    for comp in pos["components"]:

        ck = pk + (comp["raw_component_id"],)

        require(
            ck not in audited_components,
            f"DUPLICATE_AUDITED_COMPONENT {ck}",
        )

        require(
            ck in residue,
            f"UNEXPECTED_AUDITED_COMPONENT {ck}",
        )

        audited_components[ck] = comp

        policy_entity = residue[ck]["entity_id"]

        if policy_entity == "":

            require(
                ck in grouped_only,
                f"UNEXPECTED_ENTITY_OMISSION {ck}",
            )

            entity_counts["GROUPED_ONLY_OMISSION"] += 1

        else:

            equal(
                policy_entity,
                entity,
                f"REGISTRY_ENTITY_CONFLICT {ck}",
            )

            entity_counts["EXACT_AGREEMENT"] += 1

equal_sets(
    set(audited_positions),
    set(expected_projection),
    "AUDITED_SPECIAL_POSITION_COVERAGE",
)

equal_sets(
    set(audited_components),
    F,
    "AUDITED_SPECIAL_COMPONENT_COVERAGE",
)

equal(
    entity_counts,
    Counter({
        "GROUPED_ONLY_OMISSION": 224,
        "EXACT_AGREEMENT": 384,
    }),
    "REGISTRY_ENTITY_COUNTS",
)

print("ENTITY_REGISTRY_CROSS_CHECK_PASS")


# ============================================================
# 9. Resolve audit summary field names safely
# ============================================================

def select_field(rows, candidates, description):

    available = [
        field for field in candidates
        if all(field in row for row in rows)
    ]

    require(
        len(available) >= 1,
        (
            f"MISSING_REQUIRED_AUDIT_FIELD {description}\n"
            f"CANDIDATES={candidates}\n"
            f"ACTUAL_SCHEMA={sorted(rows[0])}"
        ),
    )

    selected = available[0]

    # If multiple aliases exist, they must agree.
    for alias in available[1:]:

        for row in rows:

            equal(
                row[alias],
                row[selected],
                f"FIELD_ALIAS_CONFLICT {description}",
            )

    print(
        "AUDIT_FIELD_SELECTED",
        description,
        selected,
    )

    return selected


position_rows = list(audited_positions.values())

aa_field = select_field(
    position_rows,
    (
        "position_aligned_aa",
        "position_aa",
    ),
    "POSITION_AA",
)

source_field = select_field(
    position_rows,
    (
        "projection_source",
        "position_projection_source",
        "position_source",
    ),
    "POSITION_PROJECTION_SOURCE",
)

observation_field = select_field(
    position_rows,
    (
        "numbered_atom_site_present",
        "atom_site_present",
        "position_observed",
        "observed",
    ),
    "POSITION_OBSERVATION",
)

atom_count_field = select_field(
    position_rows,
    (
        "numbered_atom_row_count",
        "atom_row_count",
        "position_atom_row_count",
        "position_atom_rows",
        "atom_rows",
    ),
    "POSITION_ATOM_ROW_COUNT",
)

component_rows = list(audited_components.values())

# Projection dictionaries are stored at position level.
# Keys are raw component IDs, not component list indices.

component_aa_map_field = "component_projection_aas"
component_source_map_field = "component_projection_sources"

print(
    "AUDIT_FIELD_SELECTED",
    "COMPONENT_AA_MAP",
    component_aa_map_field,
)

print(
    "AUDIT_FIELD_SELECTED",
    "COMPONENT_SOURCE_MAP",
    component_source_map_field,
)

component_atom_count_field = select_field(
    component_rows,
    (
        "component_atom_row_count",
        "atom_row_count",
        "atom_rows",
    ),
    "COMPONENT_ATOM_ROW_COUNT",
)


def observed_flag(value):

    if value is True or value in (
        "TRUE", "OBSERVED",
    ):
        return True

    if value is False or value in (
        "FALSE", "ABSENT",
    ):
        return False

    raise RuntimeError(
        f"UNKNOWN_OBSERVATION_VALUE {value!r}"
    )


def atom_count(value):

    require(
        not isinstance(value, bool),
        f"INVALID_ATOM_COUNT {value!r}",
    )

    n = int(value)

    require(
        n >= 0,
        f"NEGATIVE_ATOM_COUNT {value!r}",
    )

    require(
        str(value) == str(n),
        f"NONINTEGER_ATOM_COUNT {value!r}",
    )

    return n


observation_counts = Counter()
projection_observation_counts = Counter()

for pk, pos in audited_positions.items():

    equal(
        pos[aa_field],
        expected_projection[pk],
        f"AUDITED_POSITION_AA {pk}",
    )

    equal(
        pos[source_field],
        expected_source[pk],
        f"AUDITED_POSITION_SOURCE {pk}",
    )

    observed = observed_flag(
        pos[observation_field]
    )

    n = atom_count(pos[atom_count_field])

    equal(
        observed,
        n > 0,
        f"POSITION_OBSERVATION_CONSISTENCY {pk}",
    )

    total_component_atoms = 0

    aa_map = pos[component_aa_map_field]
    source_map = pos[component_source_map_field]
    raw_alternatives = pos["raw_component_alternatives"]

    require(
        isinstance(aa_map, dict),
        f"INVALID_COMPONENT_AA_MAP {pk}",
    )

    require(
        isinstance(source_map, dict),
        f"INVALID_COMPONENT_SOURCE_MAP {pk}",
    )

    require(
        isinstance(raw_alternatives, list),
        f"INVALID_RAW_ALTERNATIVES {pk}",
    )

    raw_ids = [
        comp["raw_component_id"]
        for comp in pos["components"]
    ]

    require(
        len(raw_ids) == len(set(raw_ids)),
        f"DUPLICATE_RAW_COMPONENT {pk}",
    )

    require(
        len(raw_alternatives) == len(set(raw_alternatives)),
        f"DUPLICATE_RAW_ALTERNATIVE {pk}",
    )

    expected_raw_set = {
        row["raw_component_id"]
        for row in policy_by_position[pk]
    }

    equal(
        set(raw_ids),
        expected_raw_set,
        f"COMPONENT_RECORD_KEYS {pk}",
    )

    equal(
        set(raw_alternatives),
        expected_raw_set,
        f"RAW_ALTERNATIVE_KEYS {pk}",
    )

    equal(
        set(aa_map),
        expected_raw_set,
        f"COMPONENT_AA_MAP_KEYS {pk}",
    )

    equal(
        set(source_map),
        expected_raw_set,
        f"COMPONENT_SOURCE_MAP_KEYS {pk}",
    )

    for comp in pos["components"]:

        raw = comp["raw_component_id"]
        ck = pk + (raw,)
        policy = residue[ck]

        equal(
            aa_map[raw],
            policy["residue_position_aligned_aa"],
            f"AUDITED_COMPONENT_AA {ck}",
        )

        equal(
            source_map[raw],
            "RESIDUE_SPECIFIC",
            f"AUDITED_COMPONENT_SOURCE {ck}",
        )

        # Compare stored chemical metadata with frozen policy.

        metadata_fields = (
            ("normalization_class", "residue_normalization_class"),
            ("parent_aa_candidate", "parent_aa_candidate"),
            ("chemical_subtype", "chemical_subtype"),
            ("chemical_subtype_status", "chemical_subtype_status"),
            ("residue_policy_decision", "residue_policy_decision"),
            ("residue_parent_evidence_status", "parent_evidence_status"),
            ("requires_context_review", "requires_context_review"),
        )

        for audit_field, policy_field in metadata_fields:

            equal(
                comp[audit_field],
                policy[policy_field],
                f"AUDITED_CHEMICAL_METADATA {ck} {audit_field}",
            )

        equal(
            comp["position_exception_applied"],
            "TRUE" if pk in exception else "FALSE",
            f"COMPONENT_POSITION_EXCEPTION {ck}",
        )

        component_atoms = atom_count(
            comp[component_atom_count_field]
        )

        equal(
            observed_flag(comp["component_atom_site_present"]),
            component_atoms > 0,
            f"COMPONENT_OBSERVATION_CONSISTENCY {ck}",
        )

        total_component_atoms += component_atoms

    equal(
        total_component_atoms,
        n,
        f"SPECIAL_POSITION_ATOM_CONSERVATION {pk}",
    )

    state = "OBSERVED" if observed else "ABSENT"

    observation_counts[state] += 1

    projection_observation_counts[
        (
            "X"
            if expected_projection[pk] == "X"
            else "STANDARD",
            state,
        )
    ] += 1

equal(
    observation_counts,
    Counter({
        "OBSERVED": 576,
        "ABSENT": 31,
    }),
    "SPECIAL_OBSERVATION_COUNTS",
)

print("AUDITED_SPECIAL_PROJECTION_PASS")
print("SPECIAL_ATOM_ROW_CONSERVATION_PASS")

display(dict(observation_counts))


# ============================================================
# 10. Explicit special residue checks
# ============================================================

print("\n===== EXPLICIT SPECIAL RESIDUE CHECKS =====")

special_checks = [

    (
        ("26ap", "B", "65", "PF5"),
        "F",
        "F",
        "MODIFIED_PARENT_PROXY",
    ),

    (
        ("5ivn", "B", "12", "6E4"),
        "X",
        "Q",
        "LOCAL_PARENT_CANDIDATE",
    ),

    (
        ("8xiq", "F", "2", "FC0"),
        "X",
        "F",
        "NONSTANDARD_LINKAGE_CONTEXT",
    ),
]

special_case_results = []

for ck, aa, parent, cls in special_checks:

    row = residue[ck]
    pk = ck[:3]

    equal(
        expected_projection[pk],
        aa,
        f"SPECIAL_CASE_AA {ck}",
    )

    equal(
        row["parent_aa_candidate"],
        parent,
        f"SPECIAL_CASE_PARENT {ck}",
    )

    equal(
        row["residue_normalization_class"],
        cls,
        f"SPECIAL_CASE_CLASS {ck}",
    )

    equal(
        row["requires_context_review"],
        "TRUE",
        f"SPECIAL_CASE_REVIEW {ck}",
    )

    result = {
        "component_key": list(ck),
        "registry_entity_id":
            audited_positions[pk]["entity_id"],
        "position_aligned_aa": aa,
        "parent_aa_candidate": parent,
        "normalization_class": cls,
        "chemical_subtype":
            row["chemical_subtype"],
        "atom_row_count": atom_count(
            audited_components[ck][
                component_atom_count_field
            ]
        ),
    }

    special_case_results.append(result)

    display(result)

    print("SPECIAL_CASE_PASS", ck)

equal(
    residue[
        ("8xiq", "F", "2", "FC0")
    ]["chemical_subtype"],
    "N_CARBOXYLATED_PHENYLALANINE",
    "FC0_PROVISIONAL_SUBTYPE",
)

equal(
    residue[
        ("8xiq", "F", "2", "FC0")
    ]["chemical_subtype_status"],
    "PROVISIONAL_CONTEXT_CLASSIFICATION",
    "FC0_SUBTYPE_STATUS",
)


# ============================================================
# 11. Microheterogeneity exception
# ============================================================

print("\n===== MICROHETEROGENEITY EXCEPTION =====")

micro = ("7a5v", "A", "334")

equal_sets(
    set(exception),
    {micro},
    "POSITION_EXCEPTION_KEY",
)

ex = exception[micro]

expected_exception_fields = {

    "raw_component_alternatives": "LYS|THR",
    "alternative_aa_candidates": "K|T",
    "position_aligned_aa": "X",

    "position_exception_class":
        "MICROHETEROGENEITY_AMBIGUOUS_IDENTITY",

    "position_policy_priority":
        "OVERRIDE_COMPONENT_AND_RESIDUE_POLICY",

    "alternative_selection": "NONE",
    "preserve_all_alternatives": "TRUE",
    "preserve_polymer_position": "TRUE",
    "allow_sequence_expansion": "FALSE",
    "requires_context_review": "TRUE",
    "normalization_approved": "FALSE",
    "training_eligible": "FALSE",
}

for field, expected in expected_exception_fields.items():

    equal(
        ex[field],
        expected,
        f"MICROHETEROGENEITY_FIELD {field}",
    )

equal(
    residue[micro + ("LYS",)][
        "residue_position_aligned_aa"
    ],
    "K",
    "MICRO_LYS_COMPONENT_AA",
)

equal(
    residue[micro + ("THR",)][
        "residue_position_aligned_aa"
    ],
    "T",
    "MICRO_THR_COMPONENT_AA",
)

equal(
    expected_projection[micro],
    "X",
    "MICRO_POSITION_AA",
)

equal(
    atom_count(
        audited_components[micro + ("LYS",)][
            component_atom_count_field
        ]
    ),
    9,
    "MICRO_LYS_ATOM_ROWS",
)

equal(
    atom_count(
        audited_components[micro + ("THR",)][
            component_atom_count_field
        ]
    ),
    7,
    "MICRO_THR_ATOM_ROWS",
)

equal(
    atom_count(
        audited_positions[micro][atom_count_field]
    ),
    16,
    "MICRO_TOTAL_ATOM_ROWS",
)

print("MICROHETEROGENEITY_EXCEPTION_PASS")


# ============================================================
# 12. Representation and approval gates
# ============================================================

print("\n===== REPRESENTATION_POLICY_GATE =====")

representation = read_json(REPRESENTATION)

sequence = representation[
    "position_aligned_sequence"
]

raw = representation[
    "raw_chemical_representation"
]

equal(
    sequence["characters_per_polymer_position"],
    1,
    "ONE_CHARACTER_PER_POSITION",
)

for field in (
    "preserve_all_polymer_positions",
    "preserve_missing_coordinate_positions",
    "parent_proxy_requires_frozen_policy",
):

    equal(
        sequence[field],
        True,
        f"SEQUENCE_POLICY {field}",
    )

for field in (
    "allow_position_deletion",
    "allow_sequence_expansion",
    "biological_precursor_reconstruction",
    "is_verified_biological_sequence",
):

    equal(
        sequence[field],
        False,
        f"SEQUENCE_POLICY {field}",
    )

for field in (
    "preserve_raw_component_ids",
    "preserve_component_alternatives",
    "preserve_ccd_parent_evidence",
    "preserve_local_modification_evidence",
    "preserve_author_mapping",
    "preserve_atom_model_altloc_information",
):

    equal(
        raw[field],
        True,
        f"RAW_POLICY {field}",
    )

equal(
    raw["overwrite_raw_identity_with_proxy"],
    False,
    "RAW_IDENTITY_OVERWRITE",
)

equal(
    representation["sequence_projection_priority"],
    [
        "POSITION_EXCEPTION",
        "RESIDUE_SPECIFIC",
        "COMPONENT_DEFAULT",
    ],
    "PROJECTION_PRIORITY",
)

equal(
    representation[
        "policy_resolution_constraints"
    ]["position_override_scope"],
    "SEQUENCE_PROJECTION_ONLY",
    "POSITION_OVERRIDE_SCOPE",
)

for name, rows in (
    ("COMPONENT", component.values()),
    ("RESIDUE", residue.values()),
    ("EXCEPTION", exception.values()),
):

    for row in rows:

        equal(
            row["training_eligible"],
            "FALSE",
            f"TRAINING_APPROVAL {name}",
        )

        equal(
            row["normalization_approved"],
            "FALSE",
            f"NORMALIZATION_APPROVAL {name}",
        )

print("REPRESENTATION_POLICY_GATE_PASS")
print("NO_NEW_TRAINING_APPROVALS_PASS")


# ============================================================
# 13. Final input integrity
# ============================================================

for name, expected in verified_hashes.items():

    equal(
        sha(Path(name)),
        expected,
        f"FINAL_INPUT_INTEGRITY {name}",
    )

equal(
    sha(PREVIOUS_LOG),
    previous_log_hash,
    "ENTITY_LOG_INTEGRITY",
)

equal(
    sha(REMAINING),
    remaining_hash,
    "REMAINING_CONTEXT_INTEGRITY",
)

print("FINAL_INPUT_INTEGRITY_PASS")


# ============================================================
# 14. Closure summary
# ============================================================

summary = {

    "audit_version": VERSION,

    "generated_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "script_sha256": sha(
        Path(__file__).resolve()
    ),

    "audit_scope":
        "SPECIAL_RESIDUE_POLICY_AND_POSITION_CONSERVATION",

    "verified_input_files": verified_hashes,

    "sequence_chemical_audit_sha256":
        sha(UPSTREAM),

    "policy_freeze_sha256":
        sha(FREEZE),

    "entity_provenance_log_sha256":
        previous_log_hash,

    "remaining_context_sha256":
        remaining_hash,

    "remaining_context_hash_scope":
        "MATCHED_PREVIOUS_AUDIT_RECORD_NOT_ORIGINAL_FREEZE_PIN",

    "component_policy_count": 83,
    "residue_policy_count": 608,
    "special_position_count": 607,
    "position_exception_count": 1,

    "policy_source_counts":
        dict(source_counts),

    "residue_policy_decision_counts":
        dict(decision_counts),

    "residue_normalization_class_counts":
        dict(class_counts),

    "special_position_projection_counts":
        dict(projection_counts),

    "effective_component_projection_counts":
        dict(effective_component_counts),

    "special_position_observation_counts":
        dict(observation_counts),

    "projection_observation_counts": {
        f"{aa}_{state}": n
        for (aa, state), n
        in projection_observation_counts.items()
    },

    "entity_exact_agreement": 384,
    "entity_grouped_only_omission": 224,
    "entity_populated_conflict": 0,
    "registry_entity_missing": 0,

    "special_case_results":
        special_case_results,

    "source_record_conservation_pass": True,
    "frozen_policy_field_conservation_pass": True,
    "entity_provenance_data_pass": True,

    "entity_source_semantics_review":
        "REVIEWED_FROM_HASH_VERIFIED_SOURCE_LOG",

    "entity_provenance_closure_pass": True,
    "special_position_projection_pass": True,
    "special_atom_row_conservation_pass": True,
    "microheterogeneity_exception_pass": True,
    "representation_policy_gate_pass": True,

    "special_residue_audit_complete": True,

    "normalization_audit_complete": False,
    "residue_normalization_complete": False,
    "registry_freeze_complete": False,

    "biological_precursor_verified": False,
    "chemical_subtypes_fully_verified": False,
    "atom_bond_topology_verified": False,
    "backbone_geometry_verified": False,
    "coordinate_geometry_validation_complete": False,
    "biological_partner_validation_complete": False,

    "frozen_policy_modified": False,
    "registry_modified": False,
    "new_training_approvals": 0,

    "limitations": [

        "Special registry records are cross-checked "
        "through the pinned V3-01E-2 audit summary; "
        "full core registries are not independently "
        "reparsed in this stage.",

        "Remaining context hash is matched to the "
        "previous audit record, not independently "
        "pinned to its original generation.",

        "Entity source semantics were reviewed "
        "from the supplied source-code audit log; "
        "this is not an independent parser validation.",

        "Atom-site presence is not evidence of "
        "valid backbone geometry or graph eligibility.",

        "Chemical subtype and parent proxy metadata "
        "do not establish verified biological precursor "
        "identity.",
    ],

    "next_stage":
        "V3-01E-4",
}

with OUTPUT.open(
    "x",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False,
    )

    f.write("\n")

equal(
    read_json(OUTPUT),
    summary,
    "SERIALIZED_CLOSURE_SUMMARY",
)

print("\n===== FINAL SPECIAL RESIDUE AUDIT =====")

print("COMPONENT_POLICIES:", 83)
print("RESIDUE_POLICIES:", 608)
print("SPECIAL_POSITIONS:", 607)
print("STANDARD_SPECIAL_POSITIONS:", 339)
print("X_SPECIAL_POSITIONS:", 268)
print("OBSERVED_SPECIAL_POSITIONS:", 576)
print("ABSENT_SPECIAL_POSITIONS:", 31)
print("POSITION_EXCEPTIONS:", 1)

print("EXACT_SOURCE_RECORDS:", 608)
print("ENTITY_EXACT_AGREEMENT:", 384)
print("ENTITY_GROUPED_ONLY_OMISSION:", 224)
print("ENTITY_CONFLICTS:", 0)
print("REGISTRY_ENTITY_MISSING:", 0)

print("ENTITY_PROVENANCE_CLOSURE_PASS: TRUE")
print("SPECIAL_RESIDUE_AUDIT_COMPLETE: TRUE")
print("NORMALIZATION_AUDIT_COMPLETE: FALSE")
print("REGISTRY_FREEZE_COMPLETE: FALSE")
print("NEW_TRAINING_APPROVALS:", 0)

print("SUMMARY_PATH:", OUTPUT)
print("SUMMARY_SHA256:", sha(OUTPUT))

print("V3_01E_03C_INTEGRATED_SPECIAL_RESIDUE_AUDIT_PASS")
print("NEXT_STAGE: V3-01E-4")
