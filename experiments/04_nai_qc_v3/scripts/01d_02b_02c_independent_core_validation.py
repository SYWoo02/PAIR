import os
import csv
import json
import gzip
import hashlib

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

from Bio.PDB.MMCIF2Dict import MMCIF2Dict


ROOT = Path(os.environ["ROOT"])
V3 = Path(os.environ["V3"])
REG = Path(os.environ["REG"])
CHEM = Path(os.environ["CHEM"])
CORE = Path(os.environ["CORE"])

ALPHABET = set("ACDEFGHIKLMNPQRSTVWYX")

checks = Counter()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def equal(actual, expected, category, key=""):
    require(
        actual == expected,
        f"{category}: {key}\n"
        f"EXPECTED: {expected}\n"
        f"ACTUAL:   {actual}"
    )
    checks[category] += 1


def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def read_csv(path):
    path = Path(path)

    opener = gzip.open if path.suffix == ".gz" else open

    with opener(
        path, "rt", encoding="utf-8", newline=""
    ) as f:

        reader = csv.DictReader(f)

        require(
            reader.fieldnames is not None,
            f"MISSING_HEADER: {path}"
        )

        require(
            len(reader.fieldnames)
            == len(set(reader.fieldnames)),
            f"DUPLICATE_HEADER: {path}"
        )

        rows = list(reader)

        for row in rows:
            require(
                None not in row
                and all(v is not None for v in row.values()),
                f"MALFORMED_CSV_ROW: {path}"
            )

        return rows


def index_rows(rows, fields):
    result = {}

    for row in rows:

        key = tuple(row[f] for f in fields)

        require(
            key not in result,
            f"DUPLICATE_KEY: {key}"
        )

        result[key] = row

    return result


def flag(value):
    return "TRUE" if value else "FALSE"


def verify_hash(path, expected):
    equal(
        sha256(path),
        expected,
        "FILE_HASH",
        str(path)
    )


POSITION_KEY = [
    "pdb_id",
    "label_asym_id",
    "label_seq_id",
]

COMPONENT_KEY = POSITION_KEY + [
    "raw_component_id"
]


# ==========================================
# 1. Provenance verification
# ==========================================

summary_path = CORE / "construction_summary.json"

verify_hash(
    summary_path,
    "c31af57d5be8f508fbc92dc30e8a15b58c460a65bffafcc3e2d24f4770365bae"
)

construction = read_json(summary_path)

equal(
    construction["construction_version"],
    "V3-01D-2B-2B",
    "CONSTRUCTION_VERSION"
)

equal(
    construction["pilot_core_registry_construction_complete"],
    True,
    "CONSTRUCTION_STATUS"
)

equal(
    construction["new_training_approvals"],
    0,
    "CONSTRUCTION_APPROVALS"
)

for relpath, expected in construction["input_files"].items():
    verify_hash(ROOT / relpath, expected)

for filename, expected in construction["output_files"].items():
    verify_hash(CORE / filename, expected)

verify_hash(
    V3 / "scripts/lib/core_registry_builder.py",
    construction["core_builder_sha256"]
)

verify_hash(
    V3 / "scripts/01d_02b_02b_core_pilot_construction.py",
    construction["construction_script_sha256"]
)

freeze_path = CHEM / "01c_03_policy_freeze.json"

freeze = read_json(freeze_path)
freeze_hash = sha256(freeze_path)

# Resolve manifest paths without changing frozen files.
for filename, expected in freeze["output_files"].items():

    path = Path(filename)

    if not path.is_absolute():
        candidates = [
            ROOT / path,
            CHEM / path,
        ]

        existing = {
            p.resolve()
            for p in candidates
            if p.is_file()
        }

        require(
            len(existing) == 1,
            f"UNRESOLVED_MANIFEST_PATH: {filename}"
        )

        path = existing.pop()

    verify_hash(path, expected)

print("PROVENANCE_HASH_AUDIT_PASS")


# ==========================================
# 2. Load policies directly
# ==========================================

component = index_rows(
    read_csv(
        CHEM / "01c_03_component_normalization_policy.csv"
    ),
    ["raw_component_id"]
)

residue = index_rows(
    read_csv(
        CHEM / "01c_03_residue_specific_policy.csv"
    ),
    COMPONENT_KEY
)

exception = index_rows(
    read_csv(
        CHEM / "01c_03_position_exception_policy.csv"
    ),
    POSITION_KEY
)

representation = read_json(
    CHEM / "01c_03_representation_policy.json"
)

version = representation["policy_version"]

equal(len(component), 83, "COMPONENT_POLICY_COUNT")
equal(len(residue), 608, "RESIDUE_POLICY_COUNT")
equal(len(exception), 1, "POSITION_POLICY_COUNT")

for table in (component, residue, exception):

    for key, row in table.items():

        equal(
            row["policy_status"],
            "FROZEN",
            "POLICY_STATUS",
            key
        )

        equal(
            row["policy_version"],
            version,
            "POLICY_VERSION",
            key
        )

        equal(
            row["sequence_projection_rule_frozen"],
            "TRUE",
            "POLICY_FROZEN_FLAG",
            key
        )

        equal(
            row["training_eligible"],
            "FALSE",
            "POLICY_TRAINING_FLAG",
            key
        )

print("DIRECT_POLICY_LOADING_PASS")


# ==========================================
# 3. Read generated registries
# ==========================================

positions = index_rows(
    read_csv(
        CORE / "position_aligned_sequence_registry.csv.gz"
    ),
    POSITION_KEY
)

chemicals = index_rows(
    read_csv(
        CORE / "raw_chemical_registry.csv.gz"
    ),
    COMPONENT_KEY
)

structures = index_rows(
    read_csv(REG / "00f_structure_registry.csv"),
    ["pdb_id"]
)

inventory = index_rows(
    read_csv(CHEM / "01b_structure_component_manifest.csv"),
    ["pdb_id"]
)

structure_summary = index_rows(
    read_csv(CORE / "structure_construction_summary.csv"),
    ["pdb_id"]
)

equal(len(positions), 10216, "POSITION_ROW_COUNT")
equal(len(chemicals), 10217, "CHEMICAL_ROW_COUNT")
equal(len(structures), 1930, "STRUCTURE_REGISTRY_COUNT")
equal(len(inventory), 1930, "INVENTORY_COUNT")

pilot = construction["pilot_structures"]

equal(len(pilot), 13, "PILOT_STRUCTURE_COUNT")
equal(len(set(pilot)), 13, "UNIQUE_PILOT_COUNT")

equal(
    set(structure_summary),
    {(p,) for p in pilot},
    "STRUCTURE_SUMMARY_KEYS"
)

actual_children = defaultdict(set)

for rk, row in chemicals.items():

    pk = rk[:3]

    require(
        pk in positions,
        f"ORPHAN_COMPONENT: {rk}"
    )

    actual_children[pk].add(rk[3])

equal(
    set(actual_children),
    set(positions),
    "POSITION_COMPONENT_COVERAGE"
)

print("REGISTRY_PRIMARY_FOREIGN_KEY_PASS")


# ==========================================
# 4. Independent mmCIF parsing
# ==========================================

def rows(cif, category, fields):

    columns = [
        cif[f"{category}.{field}"]
        for field in fields
    ]

    require(
        len({len(c) for c in columns}) == 1,
        f"INVALID_CATEGORY_LENGTH: {category}"
    )

    return zip(*columns)


def load_original_structure(pdb):

    entry = structures[(pdb,)]

    path = Path(entry["selected_structure_path"])

    if not path.is_absolute():
        path = ROOT / path

    with path.open("rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"

    opener = gzip.open if compressed else open

    with opener(path, "rb") as f:
        raw = f.read()

    digest = hashlib.sha256(raw).hexdigest()

    equal(
        digest,
        entry["content_sha256"],
        "STRUCTURE_CONTENT_HASH",
        pdb
    )

    equal(
        digest,
        construction["structure_content_sha256"][pdb],
        "CONSTRUCTION_STRUCTURE_HASH",
        pdb
    )

    from io import StringIO

    return MMCIF2Dict(
        StringIO(raw.decode("utf-8"))
    )


def independent_extract(pdb, cif):

    protein_entities = {
        entity
        for entity, kind in rows(
            cif, "_entity_poly",
            ["entity_id", "type"]
        )
        if kind.strip().lower() == "polypeptide(l)"
    }

    chain_entity = {}

    for chain, entity in rows(
        cif, "_struct_asym",
        ["id", "entity_id"]
    ):

        if entity in protein_entities:

            require(
                chain not in chain_entity,
                f"DUPLICATE_CHAIN: {pdb}:{chain}"
            )

            chain_entity[chain] = entity

    entity_keys = set()

    for entity, pos, comp in rows(
        cif, "_entity_poly_seq",
        ["entity_id", "num", "mon_id"]
    ):

        if entity not in protein_entities:
            continue

        key = (entity, pos, comp)

        require(
            key not in entity_keys,
            f"DUPLICATE_ENTITY_COMPONENT: {pdb}:{key}"
        )

        entity_keys.add(key)

    scheme_keys = set()

    for chain, entity, pos, comp in rows(
        cif, "_pdbx_poly_seq_scheme",
        ["asym_id", "entity_id", "seq_id", "mon_id"]
    ):

        if (
            chain not in chain_entity
            and entity not in protein_entities
        ):
            continue

        equal(
            chain_entity.get(chain),
            entity,
            "SCHEME_ENTITY_MAPPING",
            (pdb, chain, pos)
        )

        key = (pdb, chain, pos, comp)

        require(
            key not in scheme_keys,
            f"DUPLICATE_SCHEME_COMPONENT: {key}"
        )

        scheme_keys.add(key)

    # Independently expand entity sequences
    # into expected chain-level component keys.
    entity_by_id = defaultdict(set)

    for entity, pos, comp in entity_keys:
        entity_by_id[entity].add((pos, comp))

    expected_scheme = {
        (pdb, chain, pos, comp)
        for chain, entity in chain_entity.items()
        for pos, comp in entity_by_id[entity]
    }

    equal(
        scheme_keys,
        expected_scheme,
        "ENTITY_CHAIN_EXACT_KEYS",
        pdb
    )

    children = defaultdict(set)

    for rk in scheme_keys:

        pos = rk[2]

        require(
            pos.isascii()
            and pos.isdigit()
            and int(pos) > 0,
            f"INVALID_POLYMER_POSITION: {rk}"
        )

        children[rk[:3]].add(rk[3])

    atom_counts = Counter()
    unnumbered = 0

    for chain, pos, comp in rows(
        cif, "_atom_site",
        [
            "label_asym_id",
            "label_seq_id",
            "label_comp_id",
        ]
    ):

        if chain not in chain_entity:
            continue

        if not (
            pos.isascii()
            and pos.isdigit()
            and int(pos) > 0
        ):

            unnumbered += 1
            continue

        atom_counts[(pdb, chain, pos, comp)] += 1

    require(
        set(atom_counts).issubset(scheme_keys),
        f"UNMATCHED_ATOM_COMPONENT: {pdb}"
    )

    equal(
        unnumbered,
        0,
        "UNNUMBERED_ATOM_ROWS",
        pdb
    )

    return (
        chain_entity,
        children,
        scheme_keys,
        atom_counts,
    )


# ==========================================
# 5. Independent projection calculation
# ==========================================

def expected_projection(pk, components, entity):

    component_aa = {}

    for comp in components:

        rk = pk + (comp,)

        require(
            (comp,) in component,
            f"UNKNOWN_COMPONENT: {rk}"
        )

        base = component[(comp,)]
        local = residue.get(rk)

        if local is not None:

            if local["entity_id"] not in {"", ".", "?"}:

                equal(
                    local["entity_id"],
                    entity,
                    "RESIDUE_ENTITY_MAPPING",
                    rk
                )

            aa = local["residue_position_aligned_aa"]

        else:

            aa = base["position_aligned_aa"]

        require(
            len(aa) == 1 and aa in ALPHABET,
            f"INVALID_COMPONENT_PROJECTION: {rk}"
        )

        component_aa[comp] = aa

    if pk in exception:

        rule = exception[pk]

        equal(
            set(rule["raw_component_alternatives"].split("|")),
            components,
            "EXCEPTION_ALTERNATIVES",
            pk
        )

        aa = rule["position_aligned_aa"]
        source = "POSITION_EXCEPTION"

    else:

        require(
            len(components) == 1,
            f"UNREGISTERED_ALTERNATIVES: {pk}"
        )

        comp = next(iter(components))

        aa = component_aa[comp]

        source = (
            "RESIDUE_SPECIFIC"
            if pk + (comp,) in residue
            else "COMPONENT_DEFAULT"
        )

    require(
        len(aa) == 1 and aa in ALPHABET,
        f"INVALID_POSITION_PROJECTION: {pk}"
    )

    return aa, source, component_aa


# ==========================================
# 6. Record-level validation
# ==========================================

totals = Counter()
aa_counts = Counter()
source_counts = Counter()
raw_counts = Counter()
x_classes = Counter()
x_observation = Counter()

used_residue = set()
used_exception = set()

expected_position_keys = set()
expected_component_keys = set()

print("\n===== INDEPENDENT STRUCTURE VALIDATION =====")

for pdb in pilot:

    cif = load_original_structure(pdb)

    chain_entity, children, scheme_keys, atom_counts = (
        independent_extract(pdb, cif)
    )

    actual_pk = {
        pk for pk in positions
        if pk[0] == pdb
    }

    actual_rk = {
        rk for rk in chemicals
        if rk[0] == pdb
    }

    equal(
        actual_pk,
        set(children),
        "EXACT_POSITION_KEYS",
        pdb
    )

    equal(
        actual_rk,
        scheme_keys,
        "EXACT_COMPONENT_KEYS",
        pdb
    )

    expected_position_keys.update(children)
    expected_component_keys.update(scheme_keys)

    chain_positions = defaultdict(list)

    for pk in children:
        chain_positions[pk[1]].append(pk)

    sequence_indices = {}

    for chain, keys in chain_positions.items():

        ordered = sorted(
            keys,
            key=lambda key: int(key[2])
        )

        require(
            len({int(k[2]) for k in keys}) == len(keys),
            f"AMBIGUOUS_POSITION_ORDER: {pdb}:{chain}"
        )

        for i, pk in enumerate(ordered, 1):
            sequence_indices[pk] = str(i)

    local_counts = Counter()
    local_residue = set()
    local_exception = set()

    for pk, comps in children.items():

        p = positions[pk]
        entity = chain_entity[pk[1]]

        aa, source, component_aa = expected_projection(
            pk, comps, entity
        )

        n_atoms = sum(
            atom_counts[pk + (comp,)]
            for comp in comps
        )

        expected_position = {
            "entity_id": entity,
            "sequence_index": sequence_indices[pk],
            "position_aligned_aa": aa,
            "projection_source": source,
            "raw_component_alternatives":
                "|".join(sorted(comps)),
            "component_alternative_count": str(len(comps)),
            "numbered_atom_site_present": flag(n_atoms > 0),
            "numbered_atom_row_count": str(n_atoms),
            "policy_version": version,
            "policy_freeze_sha256": freeze_hash,
            "biological_precursor_verified": "FALSE",
            "coordinate_validation_status": "PENDING",
            "graph_node_eligibility_status":
                "PENDING_STRUCTURAL_QC",
            "training_eligible": "FALSE",
        }

        for field, expected in expected_position.items():

            equal(
                p[field],
                expected,
                "POSITION_FIELD_" + field,
                pk
            )

        equal(
            actual_children[pk],
            comps,
            "POSITION_CHILD_COMPONENTS",
            pk
        )

        local_counts["positions"] += 1
        local_counts["observed_positions"] += int(n_atoms > 0)
        local_counts["absent_positions"] += int(n_atoms == 0)
        local_counts["numbered_atom_rows"] += n_atoms

        local_counts["multi_component_positions"] += int(
            len(comps) > 1
        )

        aa_counts[aa] += 1
        source_counts[source] += 1

        if aa == "X":

            local_counts["x_positions"] += 1

            x_observation[
                "ATOM_SITE_PRESENT"
                if n_atoms > 0
                else "ATOM_SITE_ABSENT"
            ] += 1

            if pk in exception:

                x_classes[
                    exception[pk]["position_exception_class"]
                ] += 1

            else:

                comp = next(iter(comps))
                base = component[(comp,)]
                local = residue.get(pk + (comp,))

                cls = (
                    local["residue_normalization_class"]
                    if local is not None
                    else base["normalization_class"]
                )

                x_classes[cls] += 1

        if pk in exception:
            local_exception.add(pk)

        # ----------------------------------
        # Validate every chemical child
        # ----------------------------------

        for comp in comps:

            rk = pk + (comp,)

            r = chemicals[rk]
            base = component[(comp,)]
            local = residue.get(rk)
            local_fields = local or {}

            if local is not None:
                local_residue.add(rk)

            cls = (
                local["residue_normalization_class"]
                if local is not None
                else base["normalization_class"]
            )

            parent = (
                local["parent_aa_candidate"]
                if local is not None
                else base["parent_aa_candidate"]
            )

            count = atom_counts[rk]

            expected_chemical = {
                "entity_id": entity,
                "sequence_index": sequence_indices[pk],

                "component_projection_aa":
                    component_aa[comp],

                "position_aligned_aa": aa,

                "component_projection_source":
                    "RESIDUE_SPECIFIC"
                    if local is not None
                    else "COMPONENT_DEFAULT",

                "normalization_class": cls,
                "parent_aa_candidate": parent,

                "chemical_subtype":
                    local_fields.get("chemical_subtype", ""),

                "chemical_subtype_status":
                    local_fields.get(
                        "chemical_subtype_status",
                        "NOT_ASSIGNED"
                    ),

                "residue_policy_decision":
                    local_fields.get(
                        "residue_policy_decision", ""
                    ),

                "residue_policy_source":
                    local_fields.get("policy_source", ""),

                "residue_parent_evidence_status":
                    local_fields.get("parent_evidence_status", ""),

                "requires_context_review":
                    local_fields.get(
                        "requires_context_review",
                        base["requires_context_review"]
                    ),

                "component_atom_site_present": flag(count > 0),
                "component_atom_row_count": str(count),
                "position_exception_applied": flag(pk in exception),

                "policy_version": version,
                "policy_freeze_sha256": freeze_hash,
                "biological_precursor_verified": "FALSE",
                "atom_bond_topology_verified": "FALSE",
                "backbone_geometry_verified": "FALSE",
                "coordinate_validation_status": "PENDING",
                "training_eligible": "FALSE",
            }

            for field in [
                "ccd_component_type",
                "ccd_parent_raw",
                "ccd_parent_tokens",
                "ccd_one_letter_code_raw",
                "identity_status",
                "backbone_status",
                "stereochemistry_status",
                "parent_evidence_source",
            ]:

                expected_chemical[field] = base[field]

            for field, expected in expected_chemical.items():

                equal(
                    r[field],
                    expected,
                    "CHEMICAL_FIELD_" + field,
                    rk
                )

            raw_counts[comp] += 1

            local_counts["components"] += 1
            local_counts["observed_components"] += int(count > 0)
            local_counts["absent_components"] += int(count == 0)

    # --------------------------------------
    # Compare structure-level summaries
    # --------------------------------------

    inv = inventory[(pdb,)]
    ss = structure_summary[(pdb,)]

    for field, inventory_field in [
        ("positions", "chain_polymer_positions"),
        ("components", "chain_component_entries"),
        ("observed_positions", "atom_site_positions"),
        ("observed_components", "atom_site_component_entries"),
        ("multi_component_positions", "chain_multi_component_positions"),
    ]:

        equal(
            local_counts[field],
            int(inv[inventory_field]),
            "INVENTORY_CONSERVATION_" + field,
            pdb
        )

    for field in [
        "positions",
        "components",
        "observed_positions",
        "absent_positions",
        "observed_components",
        "absent_components",
        "x_positions",
    ]:

        equal(
            local_counts[field],
            int(ss[field]),
            "STRUCTURE_SUMMARY_" + field,
            pdb
        )

    equal(
        len(chain_entity),
        int(ss["protein_chains"]),
        "STRUCTURE_CHAIN_COUNT",
        pdb
    )

    equal(
        len(local_residue),
        int(ss["residue_policies_used"]),
        "STRUCTURE_RESIDUE_POLICY_COUNT",
        pdb
    )

    equal(
        len(local_exception),
        int(ss["position_exceptions_used"]),
        "STRUCTURE_EXCEPTION_COUNT",
        pdb
    )

    equal(
        ss["structure_content_sha256"],
        construction["structure_content_sha256"][pdb],
        "STRUCTURE_SUMMARY_CONTENT_HASH",
        pdb
    )

    equal(
        ss["construction_status"],
        "PASS",
        "STRUCTURE_SUMMARY_STATUS",
        pdb
    )

    equal(
        ss["training_eligible"],
        "FALSE",
        "STRUCTURE_SUMMARY_TRAINING",
        pdb
    )

    used_residue.update(local_residue)
    used_exception.update(local_exception)

    totals.update(local_counts)
    totals["structures"] += 1
    totals["protein_chains"] += len(chain_entity)

    print(
        pdb,
        "| POSITIONS:", local_counts["positions"],
        "| COMPONENTS:", local_counts["components"],
        "| X:", local_counts["x_positions"],
        "| STATUS: PASS"
    )

    del cif


# ==========================================
# 7. Global validation
# ==========================================

equal(
    set(positions),
    expected_position_keys,
    "GLOBAL_EXACT_POSITION_KEYS"
)

equal(
    set(chemicals),
    expected_component_keys,
    "GLOBAL_EXACT_COMPONENT_KEYS"
)

equal(
    used_residue,
    {rk for rk in residue if rk[0] in set(pilot)},
    "EXACT_RESIDUE_POLICY_COVERAGE"
)

equal(
    used_exception,
    {pk for pk in exception if pk[0] in set(pilot)},
    "EXACT_POSITION_EXCEPTION_COVERAGE"
)

equal(len(used_residue), 55, "RESIDUE_POLICY_USAGE")
equal(len(used_exception), 1, "POSITION_EXCEPTION_USAGE")

for field, expected in construction["totals"].items():

    equal(
        totals[field],
        expected,
        "GLOBAL_SUMMARY_" + field
    )

equal(
    dict(aa_counts),
    construction["position_aa_counts"],
    "GLOBAL_AA_DISTRIBUTION"
)

equal(
    dict(source_counts),
    construction["projection_source_counts"],
    "GLOBAL_PROJECTION_SOURCE_DISTRIBUTION"
)

equal(
    dict(raw_counts),
    construction["raw_component_counts"],
    "GLOBAL_RAW_COMPONENT_DISTRIBUTION"
)

equal(
    sum(x_classes.values()),
    aa_counts["X"],
    "X_CLASS_CONSERVATION"
)

equal(
    sum(x_observation.values()),
    aa_counts["X"],
    "X_OBSERVATION_CONSERVATION"
)

equal(
    aa_counts["X"],
    94,
    "PILOT_X_COUNT"
)

equal(
    totals["numbered_atom_rows"],
    68124,
    "GLOBAL_ATOM_ROW_CONSERVATION"
)

print("\nGLOBAL_RECORD_LEVEL_VALIDATION_PASS")


# ==========================================
# 8. Representative critical cases
# ==========================================

critical_cases = [
    ("7a5v", "A", "334", "LYS", "K", "X", True),
    ("7a5v", "A", "334", "THR", "T", "X", True),
    ("5ivn", "B", "12", "6E4", "X", "X", True),
    ("8xiq", "F", "2", "FC0", "X", "X", True),
    ("7n9u", "D", "102", "UNK", "X", "X", False),
    ("3k1k", "A", "1", "MSE", "M", "M", False),
    ("9bt8", "C", "5", "TPO", "T", "T", False),
    ("9bt8", "C", "8", "SEP", "S", "S", False),
]

print("\n===== CRITICAL CASE VALIDATION =====")

for pdb, chain, pos, comp, caa, paa, observed in critical_cases:

    rk = (pdb, chain, pos, comp)
    r = chemicals[rk]

    equal(
        r["component_projection_aa"],
        caa,
        "CRITICAL_COMPONENT_AA",
        rk
    )

    equal(
        r["position_aligned_aa"],
        paa,
        "CRITICAL_POSITION_AA",
        rk
    )

    equal(
        r["component_atom_site_present"],
        flag(observed),
        "CRITICAL_ATOM_OBSERVATION",
        rk
    )

    print(
        rk,
        "| COMPONENT_AA:", caa,
        "| POSITION_AA:", paa,
        "| ATOM_SITE:", flag(observed),
        "| STATUS: PASS"
    )

equal(
    chemicals[("7a5v", "A", "334", "LYS")][
        "component_atom_row_count"
    ],
    "9",
    "MICROHETEROGENEITY_LYS_ATOMS"
)

equal(
    chemicals[("7a5v", "A", "334", "THR")][
        "component_atom_row_count"
    ],
    "7",
    "MICROHETEROGENEITY_THR_ATOMS"
)

equal(
    chemicals[("5ivn", "B", "12", "6E4")][
        "parent_aa_candidate"
    ],
    "Q",
    "LOCAL_PARENT_CANDIDATE"
)

equal(
    chemicals[("8xiq", "F", "2", "FC0")][
        "normalization_class"
    ],
    "NONSTANDARD_LINKAGE_CONTEXT",
    "FC0_ADJUDICATION"
)

print("CRITICAL_CASE_VALIDATION_PASS")


# ==========================================
# 9. X projection audit
# ==========================================

print("\n===== X PROJECTION CLASSIFICATION =====")

for cls, count in sorted(x_classes.items()):
    print(cls, count)

print("\n===== X OBSERVATION STATUS =====")

for status, count in sorted(x_observation.items()):
    print(status, count)


# ==========================================
# 10. Independent validation summary
# ==========================================

result = {
    "audit_version": "V3-01D-2B-2C",
    "generated_utc": datetime.now(timezone.utc).isoformat(),

    "scope": "PILOT_CORE_REGISTRIES_ONLY",

    "construction_summary_sha256":
        sha256(summary_path),

    "validator_script_sha256":
        sha256(Path(__file__).resolve()),

    "validated_output_files":
        construction["output_files"],

    "policy_freeze_sha256": freeze_hash,

    "totals": dict(totals),

    "position_aa_counts":
        dict(sorted(aa_counts.items())),

    "projection_source_counts":
        dict(sorted(source_counts.items())),

    "x_projection_class_counts":
        dict(sorted(x_classes.items())),

    "x_observation_counts":
        dict(sorted(x_observation.items())),

    "used_residue_policy_count": len(used_residue),
    "used_position_exception_count": len(used_exception),

    "validation_check_counts":
        dict(sorted(checks.items())),

    "total_validation_checks": sum(checks.values()),

    "independent_of_construction_modules": True,

    "independent_core_registry_validation_pass": True,

    "error_count": 0,

    "atom_observation_registry_complete": False,
    "author_mapping_registry_complete": False,
    "chemical_evidence_registry_complete": False,
    "chain_registry_complete": False,

    "full_registry_construction_complete": False,
    "residue_normalization_complete": False,
    "coordinate_validation_complete": False,
    "biological_precursor_verified": False,
    "new_training_approvals": 0,
}

out = CHEM / "01d_02b_02c_independent_core_validation_summary.json"

# Exclusive creation: never overwrite a prior audit.
with out.open("x", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

print("\n===== INDEPENDENT VALIDATION SUMMARY =====")
print(json.dumps(result, indent=2))

print("\nSUMMARY_PATH:", out)
print("SUMMARY_SHA256:", sha256(out))

print("INDEPENDENT_CORE_REGISTRY_VALIDATION_PASS")
print("V3_01D_02B_02C_INDEPENDENT_VALIDATION_FINISHED")
