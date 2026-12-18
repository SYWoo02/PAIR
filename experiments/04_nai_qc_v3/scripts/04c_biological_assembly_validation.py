#!/usr/bin/env python3

import os
import csv
import re
import json
import math
import gzip
import hashlib
import itertools
import tempfile
import time

from pathlib import Path
from collections import Counter, defaultdict

import gemmi

START = time.time()

ROOT = Path(os.environ["ROOT"])
REG = Path(os.environ["REG"])
B = Path(os.environ["PARTNER_B"])
OUT = Path(os.environ["PARTNER_C"])

POLICY = "BIOLOGICAL_ASSEMBLY_VALIDATION_V1"

# Provisional numerical tolerances.
ORTHOGONAL_TOL = 1e-4
DETERMINANT_TOL = 1e-4
IDENTITY_TOL = 1e-6

# Safety limits: overflow is explicitly held, never truncated.
MAX_OPERATIONS_PER_GENERATOR = 100000
MAX_INSTANCES_PER_ASSEMBLY = 250000

OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. Frozen inputs
# ============================================================

INPUTS = {
    "structures": (
        REG / "00f_structure_registry.csv",
        "413c2932e8bb05fc51ef797acf78aafdaf942cc62aac76ae59067e48324a12c2",
    ),
    "pairs": (
        B / "pair_antigen_identity_registry.csv",
        "5af56238827d46914610de252976cbf5b93344336c104a62f95ff4189253f771",
    ),
    "candidates": (
        B / "assembly_analysis_candidates.csv",
        "07f7402468c6e1e573879f960bed0949630c5d5f709f01842480503547ebfc65",
    ),
    "deferred": (
        B / "assembly_analysis_deferred_registry.csv",
        "10ad838019d9e11bab751784d801ab84789ed186c60f9e3629246f9149c5b1cd",
    ),
    "source_holds": (
        B / "source_linkage_hold_registry.csv",
        "7cfa8a3a69d7268c7b43481b9586640576a1a79c6ad2da820ac58a3a0f182c1a",
    ),
    "antigen_summary": (
        B / "antigen_identity_summary.json",
        "c04637af577c9ecec0bcff950cabcf0542ef94457a37dec0dc4751ff79f5040b",
    ),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def jd(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def stable_id(prefix, values):
    return prefix + hashlib.sha256(
        jd(values).encode()
    ).hexdigest()[:24]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def unique_index(rows, key_fn, name):
    result = {}
    for row in rows:
        key = key_fn(row)
        assert key not in result, (
            "DUPLICATE_KEY", name, key
        )
        result[key] = row
    return result


input_hashes = {}

for name, (path, expected) in INPUTS.items():
    actual = sha256(path)
    assert actual == expected, (
        "INPUT_HASH_MISMATCH", name, actual, expected
    )
    input_hashes[name] = actual
    print("INPUT_HASH", name, "PINNED_PASS", actual)

assert gemmi.__version__ == "0.7.5"

pairs = read_csv(INPUTS["pairs"][0])
candidates = read_csv(INPUTS["candidates"][0])
deferred = read_csv(INPUTS["deferred"][0])
source_holds = read_csv(INPUTS["source_holds"][0])
structures = read_csv(INPUTS["structures"][0])

assert len(pairs) == 4701
assert len(candidates) == 4699
assert len(deferred) == 2
assert len(source_holds) == 85
assert len(structures) == 1930

pair_idx = unique_index(
    pairs,
    lambda r: r["physical_pair_candidate_id"],
    "pairs",
)

candidate_idx = unique_index(
    candidates,
    lambda r: r["physical_pair_candidate_id"],
    "candidates",
)

deferred_idx = unique_index(
    deferred,
    lambda r: r["physical_pair_candidate_id"],
    "deferred",
)

structure_idx = unique_index(
    structures,
    lambda r: r["pdb_id"].lower(),
    "structures",
)

assert not set(candidate_idx) & set(deferred_idx)

assert (
    set(candidate_idx) | set(deferred_idx)
    == set(pair_idx)
)

for pid, row in candidate_idx.items():
    assert row == pair_idx[pid]

for pid, row in deferred_idx.items():
    assert row == pair_idx[pid]

assert all(
    r["training_eligible"] == "FALSE"
    for r in pairs
)

target_pairs = defaultdict(list)

for row in candidates:
    pdb = row["pdb_id"].lower()
    assert pdb in structure_idx
    target_pairs[pdb].append(row)

print("INPUT_PAIRS:", len(pairs))
print("ASSEMBLY_CANDIDATES:", len(candidates))
print("DEFERRED_PAIRS:", len(deferred))
print("TARGET_STRUCTURES:", len(target_pairs))
print("INPUT_LINKAGE: PASS")


# ============================================================
# 2. mmCIF utilities
# ============================================================

def cif_text(value):
    if value is None:
        return ""
    value = str(value)
    if value in {"", ".", "?"}:
        return ""
    return gemmi.cif.as_string(value).strip()


def cif_rows(block, category, names):
    table = block.find_mmcif_category(category)

    if len(table) == 0:
        return []

    tags = list(table.tags)

    indices = {
        name: (
            tags.index(category + name)
            if category + name in tags else None
        )
        for name in names
    }

    return [
        {
            name: (
                cif_text(row[idx])
                if idx is not None else ""
            )
            for name, idx in indices.items()
        }
        for row in table
    ]


def read_structure(row):
    path = Path(row["selected_structure_path"])

    if not path.is_absolute():
        path = ROOT / path

    with open(path, "rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"

    if compressed:
        with gzip.open(path, "rb") as f:
            raw = f.read()
    else:
        raw = path.read_bytes()

    digest = hashlib.sha256(raw).hexdigest()

    assert digest == row["content_sha256"], (
        "STRUCTURE_CONTENT_HASH_MISMATCH",
        row["pdb_id"],
    )

    doc = gemmi.cif.read_string(raw.decode("utf-8"))

    return doc.sole_block(), digest


# ============================================================
# 3. Operation expression parser
# ============================================================

def expand_group(group):
    result = []

    for token in group.split(","):
        token = token.strip()

        if not token:
            raise ValueError("EMPTY_OPERATION_TOKEN")

        match = re.fullmatch(r"(\d+)-(\d+)", token)

        if match:
            first, last = map(int, match.groups())

            if last < first:
                raise ValueError("DESCENDING_OPERATION_RANGE")

            if last - first + 1 > MAX_OPERATIONS_PER_GENERATOR:
                raise ValueError("OPERATION_RANGE_LIMIT")

            result.extend(
                str(i) for i in range(first, last + 1)
            )

        elif re.fullmatch(r"[A-Za-z0-9_.]+", token):
            result.append(token)

        else:
            raise ValueError(
                "UNSUPPORTED_OPERATION_TOKEN:" + token
            )

    return result


def expand_expression(expression):
    expr = re.sub(r"\s+", "", expression)

    if not expr:
        raise ValueError("EMPTY_OPERATION_EXPRESSION")

    if "(" not in expr and ")" not in expr:
        groups = [expr]
    else:
        groups = re.findall(r"\(([^()]*)\)", expr)

        reconstructed = "".join(
            "(" + g + ")" for g in groups
        )

        if not groups or reconstructed != expr:
            raise ValueError(
                "UNSUPPORTED_OPERATION_EXPRESSION:" + expr
            )

    expanded = [expand_group(g) for g in groups]

    count = math.prod(len(g) for g in expanded)

    if count > MAX_OPERATIONS_PER_GENERATOR:
        raise ValueError(
            "OPERATION_PRODUCT_LIMIT:" + str(count)
        )

    return list(itertools.product(*expanded))


# ============================================================
# 4. Transformation mathematics
# ============================================================

I3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)

ZERO = (0.0, 0.0, 0.0)


def matmul(a, b):
    return tuple(
        tuple(
            sum(a[i][k] * b[k][j] for k in range(3))
            for j in range(3)
        )
        for i in range(3)
    )


def matvec(a, v):
    return tuple(
        sum(a[i][j] * v[j] for j in range(3))
        for i in range(3)
    )


def transpose(a):
    return tuple(
        tuple(a[j][i] for j in range(3))
        for i in range(3)
    )


def determinant(a):
    return (
        a[0][0] * (
            a[1][1] * a[2][2] - a[1][2] * a[2][1]
        )
        - a[0][1] * (
            a[1][0] * a[2][2] - a[1][2] * a[2][0]
        )
        + a[0][2] * (
            a[1][0] * a[2][1] - a[1][1] * a[2][0]
        )
    )


def compose(a, b):
    # a(b(x)): the right-hand operation is applied first.
    ra, ta = a
    rb, tb = b

    r = matmul(ra, rb)
    rotated_tb = matvec(ra, tb)

    t = tuple(
        rotated_tb[i] + ta[i] for i in range(3)
    )

    return r, t


def apply_transform(transform, point):
    r, t = transform
    rotated = matvec(r, point)

    return tuple(
        rotated[i] + t[i] for i in range(3)
    )


def validate_transform(transform):
    r, t = transform

    values = [
        x for row in r for x in row
    ] + list(t)

    if not all(math.isfinite(x) for x in values):
        raise ValueError("NONFINITE_TRANSFORMATION")

    rr = matmul(transpose(r), r)

    orthogonal_error = max(
        abs(rr[i][j] - I3[i][j])
        for i in range(3)
        for j in range(3)
    )

    det = determinant(r)

    if orthogonal_error > ORTHOGONAL_TOL:
        raise ValueError(
            "NONORTHOGONAL_MATRIX:" + str(orthogonal_error)
        )

    if abs(det - 1.0) > DETERMINANT_TOL:
        raise ValueError(
            "NONPROPER_ROTATION:" + str(det)
        )

    return orthogonal_error, det


def is_identity(transform):
    r, t = transform

    return (
        max(
            abs(r[i][j] - I3[i][j])
            for i in range(3)
            for j in range(3)
        ) <= IDENTITY_TOL
        and max(abs(x) for x in t) <= IDENTITY_TOL
    )


def parse_transform(row):
    r = tuple(
        tuple(
            float(row[f"matrix[{i}][{j}]"])
            for j in range(1, 4)
        )
        for i in range(1, 4)
    )

    t = tuple(
        float(row[f"vector[{i}]"])
        for i in range(1, 4)
    )

    transform = (r, t)

    validate_transform(transform)

    return transform


def compose_operations(operation_ids, operation_map):
    result = (I3, ZERO)

    for op_id in operation_ids:
        if op_id not in operation_map:
            raise ValueError(
                "OPERATION_ID_UNAVAILABLE:" + op_id
            )

        result = compose(result, operation_map[op_id])

    validate_transform(result)

    return result


# ============================================================
# 5. Built-in mathematical tests
# ============================================================

assert expand_expression("1") == [("1",)]

assert expand_expression("1,2,3") == [
    ("1",), ("2",), ("3",)
]

assert expand_expression("(1-3)") == [
    ("1",), ("2",), ("3",)
]

assert expand_expression("(1-2)(3,4)") == [
    ("1", "3"), ("1", "4"),
    ("2", "3"), ("2", "4"),
]

assert expand_expression("(X0)(1-2)") == [
    ("X0", "1"), ("X0", "2"),
]

rotation = (
    (
        (0.0, -1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    ZERO,
)

translation = (I3, (2.0, 0.0, 0.0))

point = (1.0, 0.0, 0.0)

assert apply_transform(
    compose(rotation, translation), point
) == (0.0, 3.0, 0.0)

assert apply_transform(
    compose(translation, rotation), point
) == (2.0, 1.0, 0.0)

assert is_identity((I3, ZERO))

validate_transform(rotation)
validate_transform(translation)

for invalid in ["", "(1-3", "(1)(2)x", "(3-1)"]:
    try:
        expand_expression(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "INVALID_EXPRESSION_ACCEPTED:" + invalid
        )

print("OPERATION_EXPRESSION_SELF_TEST: PASS")
print("TRANSFORMATION_COMPOSITION_SELF_TEST: PASS")


# ============================================================
# 6. Output schemas
# ============================================================

ASSEMBLY_FIELDS = [
    "pdb_id",
    "assembly_id",
    "details",
    "method_details",
    "oligomeric_details",
    "oligomeric_count",
    "generator_count",
    "generated_chain_instance_count",
    "unique_label_asym_count",
    "assembly_status",
    "assembly_flags_json",
    "structure_content_sha256",
    "training_eligible",
]

GENERATOR_FIELDS = [
    "pdb_id",
    "assembly_id",
    "generator_index",
    "asym_id_list",
    "oper_expression",
    "expanded_operation_count",
    "generated_instance_count",
    "generator_status",
    "error",
]

OPERATION_FIELDS = [
    "pdb_id",
    "operation_id",
    "operation_type",
    "operation_name",
    "rotation_matrix_json",
    "translation_vector_json",
    "orthogonality_error",
    "determinant",
    "identity_operation",
    "operation_status",
    "error",
]

INSTANCE_FIELDS = [
    "chain_instance_id",
    "pdb_id",
    "assembly_id",
    "label_asym_id",
    "entity_id",
    "generator_index",
    "operation_ids_json",
    "rotation_matrix_json",
    "translation_vector_json",
    "identity_transform",
    "orthogonality_error",
    "determinant",
    "training_eligible",
]

MEMBERSHIP_FIELDS = [
    "physical_pair_candidate_id",
    "pdb_id",
    "physical_domain_id",
    "assembly_id",
    "nb_label_asym_id",
    "ag_label_asym_id",
    "selected_model",
    "nb_chain_instance_ids_json",
    "ag_chain_instance_ids_json",
    "nb_instance_count",
    "ag_instance_count",
    "instance_pair_candidate_count",
    "identity_identity_pair_count",
    "assembly_membership_status",
    "training_eligible",
]

ERROR_FIELDS = [
    "pdb_id",
    "assembly_id",
    "error_scope",
    "error",
]

assembly_records = []
generator_records = []
operation_records = []
instance_records = []
membership_records = []
error_records = []
structure_records = []

pair_evidence = {}

matrix_fields = [
    f"matrix[{i}][{j}]"
    for i in range(1, 4)
    for j in range(1, 4)
]

vector_fields = [
    f"vector[{i}]" for i in range(1, 4)
]


# ============================================================
# 7. Assembly reconstruction
# ============================================================

def process_structure(pdb, structure_row, local_pairs):

    block, digest = read_structure(structure_row)

    entry = cif_text(
        block.find_value("_entry.id")
    ).lower()

    assert entry == pdb, ("ENTRY_ID_MISMATCH", pdb, entry)

    asym_rows = cif_rows(
        block,
        "_struct_asym.",
        ["id", "entity_id"],
    )

    asym_map = {
        r["id"]: r["entity_id"]
        for r in asym_rows
    }

    assert len(asym_map) == len(asym_rows)

    assemblies = cif_rows(
        block,
        "_pdbx_struct_assembly.",
        [
            "id", "details", "method_details",
            "oligomeric_details", "oligomeric_count",
        ],
    )

    generators = cif_rows(
        block,
        "_pdbx_struct_assembly_gen.",
        [
            "assembly_id",
            "oper_expression",
            "asym_id_list",
        ],
    )

    operations = cif_rows(
        block,
        "_pdbx_struct_oper_list.",
        [
            "id", "type", "name",
        ] + matrix_fields + vector_fields,
    )

    assembly_map = unique_index(
        assemblies,
        lambda r: r["id"],
        pdb + ".assemblies",
    )

    unique_index(
        operations,
        lambda r: r["id"],
        pdb + ".operations",
    )

    local_assemblies = []
    local_generators = []
    local_operations = []
    local_instances = []
    local_memberships = []
    local_errors = []
    local_evidence = {}

    operation_map = {}

    for row in operations:
        op_id = row["id"]

        record = dict.fromkeys(OPERATION_FIELDS, "")

        record.update({
            "pdb_id": pdb,
            "operation_id": op_id,
            "operation_type": row["type"],
            "operation_name": row["name"],
        })

        try:
            if not op_id:
                raise ValueError("EMPTY_OPERATION_ID")

            transform = parse_transform(row)

            error, det = validate_transform(transform)

            operation_map[op_id] = transform

            record.update({
                "rotation_matrix_json": jd(transform[0]),
                "translation_vector_json": jd(transform[1]),
                "orthogonality_error": error,
                "determinant": det,
                "identity_operation": str(
                    is_identity(transform)
                ).upper(),
                "operation_status": "PASS",
            })

        except Exception as exc:
            record["operation_status"] = "HOLD"
            record["error"] = str(exc)

            local_errors.append({
                "pdb_id": pdb,
                "assembly_id": "",
                "error_scope": "OPERATION:" + op_id,
                "error": str(exc),
            })

        local_operations.append(record)

    generators_by_assembly = defaultdict(list)

    for index, row in enumerate(generators, 1):
        generators_by_assembly[
            row["assembly_id"]
        ].append((index, row))

    all_assembly_ids = sorted(
        set(assembly_map) | set(generators_by_assembly)
    )

    valid_assemblies = {}
    incomplete_assemblies = set()

    for aid in all_assembly_ids:

        meta = assembly_map.get(aid, {})
        gen_rows = generators_by_assembly.get(aid, [])

        flags = set()
        assembly_instances = []

        if not meta:
            flags.add("ASSEMBLY_DEFINITION_MISSING")

        if not gen_rows:
            flags.add("ASSEMBLY_GENERATORS_MISSING")

        for gen_index, gen in gen_rows:

            gen_record = {
                "pdb_id": pdb,
                "assembly_id": aid,
                "generator_index": gen_index,
                "asym_id_list": gen["asym_id_list"],
                "oper_expression": gen["oper_expression"],
                "expanded_operation_count": "",
                "generated_instance_count": 0,
                "generator_status": "HOLD",
                "error": "",
            }

            try:
                asym_ids = [
                    x.strip()
                    for x in gen["asym_id_list"].split(",")
                ]

                if not asym_ids or any(not x for x in asym_ids):
                    raise ValueError("EMPTY_ASYM_ID")

                if len(set(asym_ids)) != len(asym_ids):
                    raise ValueError("DUPLICATE_ASYM_ID_IN_GENERATOR")

                unknown = set(asym_ids) - set(asym_map)

                if unknown:
                    raise ValueError(
                        "UNKNOWN_LABEL_ASYM_IDS:" + jd(sorted(unknown))
                    )

                operation_tuples = expand_expression(
                    gen["oper_expression"]
                )

                gen_record["expanded_operation_count"] = len(
                    operation_tuples
                )

                expected_count = (
                    len(asym_ids) * len(operation_tuples)
                )

                if (
                    len(assembly_instances) + expected_count
                    > MAX_INSTANCES_PER_ASSEMBLY
                ):
                    raise ValueError("ASSEMBLY_INSTANCE_LIMIT")

                # Stage a complete generator before committing.
                generated = []

                for op_ids in operation_tuples:

                    transform = compose_operations(
                        op_ids, operation_map
                    )

                    ortho_error, det = validate_transform(
                        transform
                    )

                    for asym in asym_ids:

                        # Preserve generator and operation provenance.
                        instance_id = stable_id(
                            "AI_",
                            [
                                pdb, aid, asym,
                                gen_index, list(op_ids),
                            ],
                        )

                        generated.append({
                            "chain_instance_id": instance_id,
                            "pdb_id": pdb,
                            "assembly_id": aid,
                            "label_asym_id": asym,
                            "entity_id": asym_map[asym],
                            "generator_index": gen_index,
                            "operation_ids_json": jd(list(op_ids)),
                            "rotation_matrix_json": jd(transform[0]),
                            "translation_vector_json": jd(transform[1]),
                            "identity_transform": str(
                                is_identity(transform)
                            ).upper(),
                            "orthogonality_error": ortho_error,
                            "determinant": det,
                            "training_eligible": "FALSE",
                        })

                assert len(generated) == expected_count

                assembly_instances.extend(generated)

                gen_record["generated_instance_count"] = len(
                    generated
                )

                gen_record["generator_status"] = "PASS"

            except Exception as exc:
                flags.add("GENERATOR_PROCESSING_ERROR")

                gen_record["error"] = (
                    type(exc).__name__ + ": " + str(exc)
                )

                local_errors.append({
                    "pdb_id": pdb,
                    "assembly_id": aid,
                    "error_scope": "GENERATOR:" + str(gen_index),
                    "error": gen_record["error"],
                })

            local_generators.append(gen_record)

        # Exact duplicate operation provenance is an error.
        # Geometrically equivalent transforms with distinct
        # provenance are retained and flagged, not collapsed.
        instance_ids = [
            r["chain_instance_id"]
            for r in assembly_instances
        ]

        if len(instance_ids) != len(set(instance_ids)):
            flags.add("DUPLICATE_INSTANCE_PROVENANCE")

        transform_signatures = Counter(
            (
                r["label_asym_id"],
                r["rotation_matrix_json"],
                r["translation_vector_json"],
            )
            for r in assembly_instances
        )

        duplicate_transform_count = sum(
            n - 1 for n in transform_signatures.values()
            if n > 1
        )

        fatal_flags = set(flags)

        if duplicate_transform_count:
            flags.add("EXACT_DUPLICATE_TRANSFORM_PROVENANCE")

        if not assembly_instances:
            fatal_flags.add("NO_GENERATED_INSTANCES")
            flags.add("NO_GENERATED_INSTANCES")

        if fatal_flags:
            assembly_status = "HOLD_INCOMPLETE_ASSEMBLY"
            incomplete_assemblies.add(aid)

        else:
            assembly_status = (
                "REVIEW_DUPLICATE_TRANSFORM_PROVENANCE"
                if duplicate_transform_count
                else "PASS_ASSEMBLY_RECONSTRUCTION"
            )

            by_asym = defaultdict(list)

            for instance in assembly_instances:
                by_asym[
                    instance["label_asym_id"]
                ].append(instance)

            valid_assemblies[aid] = {
                "instances": by_asym,
                "status": assembly_status,
            }

        local_instances.extend(assembly_instances)

        local_assemblies.append({
            "pdb_id": pdb,
            "assembly_id": aid,
            "details": meta.get("details", ""),
            "method_details": meta.get("method_details", ""),
            "oligomeric_details": meta.get(
                "oligomeric_details", ""
            ),
            "oligomeric_count": meta.get("oligomeric_count", ""),
            "generator_count": len(gen_rows),
            "generated_chain_instance_count": len(
                assembly_instances
            ),
            "unique_label_asym_count": len({
                r["label_asym_id"]
                for r in assembly_instances
            }),
            "assembly_status": assembly_status,
            "assembly_flags_json": jd(sorted(flags)),
            "structure_content_sha256": digest,
            "training_eligible": "FALSE",
        })

    # ========================================================
    # 8. Pair-specific assembly membership
    # ========================================================

    for pair in local_pairs:

        pid = pair["physical_pair_candidate_id"]
        nb = pair["nb_label_asym_id"]
        ag = pair["ag_label_asym_id"]

        shared = []
        nb_only = []
        ag_only = []

        flags = set()

        if incomplete_assemblies:
            flags.add("INCOMPLETE_ASSEMBLY_ALTERNATIVES")

        if (
            asym_map.get(nb) != pair["nb_entity_id"]
            or asym_map.get(ag) != pair["ag_entity_id"]
        ):
            flags.add("CHAIN_ENTITY_CROSSCHECK_MISMATCH")

        total_instance_pairs = 0
        identity_identity_pairs = 0
        duplicate_provenance = False

        for aid, assembly in valid_assemblies.items():

            by_asym = assembly["instances"]

            nb_instances = by_asym.get(nb, [])
            ag_instances = by_asym.get(ag, [])

            if nb_instances and not ag_instances:
                nb_only.append(aid)

            if ag_instances and not nb_instances:
                ag_only.append(aid)

            if not nb_instances or not ag_instances:
                continue

            shared.append(aid)

            if assembly["status"].startswith("REVIEW"):
                duplicate_provenance = True

            nb_ids = [
                r["chain_instance_id"] for r in nb_instances
            ]

            ag_ids = [
                r["chain_instance_id"] for r in ag_instances
            ]

            count = len(nb_ids) * len(ag_ids)

            identity_count = (
                sum(
                    r["identity_transform"] == "TRUE"
                    for r in nb_instances
                )
                *
                sum(
                    r["identity_transform"] == "TRUE"
                    for r in ag_instances
                )
            )

            total_instance_pairs += count
            identity_identity_pairs += identity_count

            local_memberships.append({
                "physical_pair_candidate_id": pid,
                "pdb_id": pdb,
                "physical_domain_id": pair["physical_domain_id"],
                "assembly_id": aid,
                "nb_label_asym_id": nb,
                "ag_label_asym_id": ag,
                "selected_model": pair["selected_model"],
                "nb_chain_instance_ids_json": jd(nb_ids),
                "ag_chain_instance_ids_json": jd(ag_ids),
                "nb_instance_count": len(nb_ids),
                "ag_instance_count": len(ag_ids),
                "instance_pair_candidate_count": count,
                "identity_identity_pair_count": identity_count,
                "assembly_membership_status": (
                    "CO_MEMBERSHIP_CONFIRMED"
                ),
                "training_eligible": "FALSE",
            })

        if len(shared) > 1:
            flags.add("MULTIPLE_SHARED_ASSEMBLIES")

        if total_instance_pairs > 1:
            flags.add("MULTIPLE_INSTANCE_PAIR_CANDIDATES")

        if shared and not identity_identity_pairs:
            flags.add("NO_IDENTITY_IDENTITY_INSTANCE_PAIR")

        if duplicate_provenance:
            flags.add("DUPLICATE_TRANSFORM_PROVENANCE")

        if "CHAIN_ENTITY_CROSSCHECK_MISMATCH" in flags:
            status = "HOLD_CHAIN_ENTITY_MISMATCH"

        elif not all_assembly_ids:
            status = "HOLD_NO_ASSEMBLY_ANNOTATION"

        elif not valid_assemblies:
            status = "HOLD_NO_RECONSTRUCTED_ASSEMBLY"

        elif shared:

            if (
                incomplete_assemblies
                or duplicate_provenance
                or len(shared) > 1
                or total_instance_pairs > 1
            ):
                status = "REVIEW_SHARED_ASSEMBLY"

            else:
                status = "PASS_SHARED_ASSEMBLY"

        elif incomplete_assemblies:
            status = "HOLD_INCOMPLETE_ASSEMBLY_EVIDENCE"

        elif nb_only and ag_only:
            status = "REVIEW_SEPARATE_ASSEMBLIES"

        elif nb_only or ag_only:
            status = "REVIEW_ONE_PARTNER_ABSENT"

        else:
            status = "REVIEW_BOTH_PARTNERS_ABSENT"

        local_evidence[pid] = {
            "assembly_status": status,
            "shared_assembly_ids_json": jd(sorted(shared)),
            "nb_only_assembly_ids_json": jd(sorted(nb_only)),
            "ag_only_assembly_ids_json": jd(sorted(ag_only)),
            "incomplete_assembly_ids_json": jd(
                sorted(incomplete_assemblies)
            ),
            "shared_assembly_count": len(shared),
            "instance_pair_candidate_count": total_instance_pairs,
            "identity_identity_pair_count": identity_identity_pairs,
            "assembly_membership_confirmed": str(
                bool(shared)
                and "CHAIN_ENTITY_CROSSCHECK_MISMATCH" not in flags
            ).upper(),
            "assembly_review_flags_json": jd(sorted(flags)),
        }

    return {
        "assemblies": local_assemblies,
        "generators": local_generators,
        "operations": local_operations,
        "instances": local_instances,
        "memberships": local_memberships,
        "errors": local_errors,
        "evidence": local_evidence,
        "structure": {
            "pdb_id": pdb,
            "structure_content_sha256": digest,
            "assembly_definition_count": len(assemblies),
            "assembly_generator_count": len(generators),
            "operation_count": len(operations),
            "reconstructed_assembly_count": len(valid_assemblies),
            "incomplete_assembly_count": len(incomplete_assemblies),
            "generated_instance_count": len(local_instances),
            "affected_pair_count": len(local_pairs),
            "structure_status": "CONTENT_PASS",
            "error": "",
        },
    }


# ============================================================
# 9. Process all target structures
# ============================================================

for index, pdb in enumerate(sorted(target_pairs), 1):

    local_pairs = target_pairs[pdb]

    try:
        result = process_structure(
            pdb,
            structure_idx[pdb],
            local_pairs,
        )

        assembly_records.extend(result["assemblies"])
        generator_records.extend(result["generators"])
        operation_records.extend(result["operations"])
        instance_records.extend(result["instances"])
        membership_records.extend(result["memberships"])
        error_records.extend(result["errors"])
        pair_evidence.update(result["evidence"])
        structure_records.append(result["structure"])

    except Exception as exc:

        error = type(exc).__name__ + ": " + str(exc)

        print("STRUCTURE_HOLD", pdb, error, flush=True)

        error_records.append({
            "pdb_id": pdb,
            "assembly_id": "",
            "error_scope": "STRUCTURE",
            "error": error,
        })

        structure_records.append({
            "pdb_id": pdb,
            "structure_content_sha256": "",
            "assembly_definition_count": "",
            "assembly_generator_count": "",
            "operation_count": "",
            "reconstructed_assembly_count": "",
            "incomplete_assembly_count": "",
            "generated_instance_count": "",
            "affected_pair_count": len(local_pairs),
            "structure_status": "HOLD_STRUCTURE_ERROR",
            "error": error,
        })

        for pair in local_pairs:
            pid = pair["physical_pair_candidate_id"]

            pair_evidence[pid] = {
                "assembly_status": "HOLD_STRUCTURE_ERROR",
                "shared_assembly_ids_json": "[]",
                "nb_only_assembly_ids_json": "[]",
                "ag_only_assembly_ids_json": "[]",
                "incomplete_assembly_ids_json": "[]",
                "shared_assembly_count": 0,
                "instance_pair_candidate_count": 0,
                "identity_identity_pair_count": 0,
                "assembly_membership_confirmed": "FALSE",
                "assembly_review_flags_json": jd([
                    "STRUCTURE_PROCESSING_ERROR"
                ]),
            }

    if index % 100 == 0 or index == len(target_pairs):

        print(
            "PROCESSED", index, "/", len(target_pairs),
            "ASSEMBLIES", len(assembly_records),
            "INSTANCES", len(instance_records),
            "MEMBERSHIPS", len(membership_records),
            "ERROR_ROWS", len(error_records),
            flush=True,
        )


# ============================================================
# 10. Preserve upstream HOLD pairs
# ============================================================

for pair in deferred:

    pid = pair["physical_pair_candidate_id"]

    pair_evidence[pid] = {
        "assembly_status": "HOLD_UPSTREAM_ANTIGEN_COORDINATES",
        "shared_assembly_ids_json": "[]",
        "nb_only_assembly_ids_json": "[]",
        "ag_only_assembly_ids_json": "[]",
        "incomplete_assembly_ids_json": "[]",
        "shared_assembly_count": 0,
        "instance_pair_candidate_count": 0,
        "identity_identity_pair_count": 0,
        "assembly_membership_confirmed": "FALSE",
        "assembly_review_flags_json": jd([
            "UPSTREAM_ANTIGEN_COORDINATE_HOLD"
        ]),
    }


# ============================================================
# 11. Integrate pair-level results
# ============================================================

pair_records = []

for pair in pairs:

    pid = pair["physical_pair_candidate_id"]

    record = dict(pair)
    record.update(pair_evidence[pid])

    record.update({
        # Membership is not full biological validation.
        "biological_assembly_validated": "FALSE",
        "physical_interaction_validated": "FALSE",
        "biological_partner_validated": "FALSE",
        "training_eligible": "FALSE",
    })

    pair_records.append(record)

interaction_candidates = [
    r for r in pair_records
    if r["assembly_membership_confirmed"] == "TRUE"
]

interaction_deferred = [
    r for r in pair_records
    if r["assembly_membership_confirmed"] != "TRUE"
]

review_records = [
    r for r in pair_records
    if r["assembly_status"] != "PASS_SHARED_ASSEMBLY"
]


# ============================================================
# 12. Final consistency validation
# ============================================================

assert set(pair_evidence) == set(pair_idx)

assert len(pair_records) == 4701

assert len(interaction_candidates) + len(
    interaction_deferred
) == 4701

assert sum(
    int(r["source_record_count"])
    for r in pair_records
) == 5734

assembly_idx = unique_index(
    assembly_records,
    lambda r: (r["pdb_id"], r["assembly_id"]),
    "assembly_registry",
)

instance_idx = unique_index(
    instance_records,
    lambda r: r["chain_instance_id"],
    "instance_registry",
)

unique_index(
    membership_records,
    lambda r: (
        r["physical_pair_candidate_id"],
        r["assembly_id"],
    ),
    "membership_registry",
)

memberships_by_pair = defaultdict(list)

for instance in instance_records:
    assert (
        instance["pdb_id"],
        instance["assembly_id"],
    ) in assembly_idx

for row in membership_records:

    pid = row["physical_pair_candidate_id"]
    pair = pair_idx[pid]

    assert row["pdb_id"] == pair["pdb_id"].lower()

    assert row["physical_domain_id"] == pair[
        "physical_domain_id"
    ]

    assert row["selected_model"] == pair["selected_model"]

    assembly_key = (
        row["pdb_id"], row["assembly_id"]
    )

    assert assembly_key in assembly_idx

    assert not assembly_idx[assembly_key][
        "assembly_status"
    ].startswith("HOLD")

    nb_ids = json.loads(
        row["nb_chain_instance_ids_json"]
    )

    ag_ids = json.loads(
        row["ag_chain_instance_ids_json"]
    )

    assert nb_ids and ag_ids
    assert len(nb_ids) == row["nb_instance_count"]
    assert len(ag_ids) == row["ag_instance_count"]

    assert row["instance_pair_candidate_count"] == (
        len(nb_ids) * len(ag_ids)
    )

    for ids, role in [(nb_ids, "nb"), (ag_ids, "ag")]:

        for instance_id in ids:

            instance = instance_idx[instance_id]

            assert instance["pdb_id"] == row["pdb_id"]

            assert instance["assembly_id"] == row[
                "assembly_id"
            ]

            assert instance["label_asym_id"] == pair[
                role + "_label_asym_id"
            ]

    memberships_by_pair[pid].append(row)

for row in pair_records:

    pid = row["physical_pair_candidate_id"]

    membership = memberships_by_pair.get(pid, [])

    assert len(membership) == row["shared_assembly_count"]

    assert sum(
        r["instance_pair_candidate_count"]
        for r in membership
    ) == row["instance_pair_candidate_count"]

    assert sum(
        r["identity_identity_pair_count"]
        for r in membership
    ) == row["identity_identity_pair_count"]

    if row["assembly_membership_confirmed"] == "TRUE":
        assert membership

    assert row["training_eligible"] == "FALSE"
    assert row["biological_partner_validated"] == "FALSE"

assert len(structure_records) == len(target_pairs)

assert {
    r["pdb_id"] for r in structure_records
} == set(target_pairs)

for name, (path, _) in INPUTS.items():

    assert sha256(path) == input_hashes[name], (
        "INPUT_CHANGED_DURING_EXECUTION", name
    )

print("ASSEMBLY_INSTANCE_FOREIGN_KEYS: PASS")
print("PAIR_MEMBERSHIP_CONSISTENCY: PASS")
print("REGISTRY_INPUT_INTEGRITY: PASS")
print("FINAL_CONSISTENCY: PASS")


# ============================================================
# 13. Summary statistics
# ============================================================

pair_status_counts = Counter(
    r["assembly_status"] for r in pair_records
)

assembly_status_counts = Counter(
    r["assembly_status"] for r in assembly_records
)

structure_status_counts = Counter(
    r["structure_status"] for r in structure_records
)

generator_status_counts = Counter(
    r["generator_status"] for r in generator_records
)

operation_status_counts = Counter(
    r["operation_status"] for r in operation_records
)

pair_flags = Counter()

for row in pair_records:
    pair_flags.update(
        json.loads(row["assembly_review_flags_json"])
    )

instance_counts = sorted(
    r["instance_pair_candidate_count"]
    for r in interaction_candidates
)


def quantile(values, q):
    if not values:
        return None

    x = (len(values) - 1) * q
    low = math.floor(x)
    high = math.ceil(x)

    return (
        values[low]
        + (values[high] - values[low]) * (x - low)
    )


structure_fields = [
    "pdb_id",
    "structure_content_sha256",
    "assembly_definition_count",
    "assembly_generator_count",
    "operation_count",
    "reconstructed_assembly_count",
    "incomplete_assembly_count",
    "generated_instance_count",
    "affected_pair_count",
    "structure_status",
    "error",
]

pair_fields = list(pair_records[0])

outputs = {
    "biological_assembly_registry.csv": (
        assembly_records, ASSEMBLY_FIELDS
    ),
    "assembly_generator_registry.csv": (
        generator_records, GENERATOR_FIELDS
    ),
    "assembly_operation_registry.csv": (
        operation_records, OPERATION_FIELDS
    ),
    "assembly_chain_instance_registry.csv.gz": (
        instance_records, INSTANCE_FIELDS
    ),
    "pair_assembly_membership_registry.csv.gz": (
        membership_records, MEMBERSHIP_FIELDS
    ),
    "pair_assembly_validation_registry.csv": (
        pair_records, pair_fields
    ),
    "assembly_review_registry.csv": (
        review_records, pair_fields
    ),
    "physical_interaction_candidates.csv": (
        interaction_candidates, pair_fields
    ),
    "physical_interaction_deferred_registry.csv": (
        interaction_deferred, pair_fields
    ),
    "assembly_processing_error_registry.csv": (
        error_records, ERROR_FIELDS
    ),
    "assembly_structure_validation_registry.csv": (
        structure_records, structure_fields
    ),
    "source_linkage_hold_registry.csv": (
        source_holds, list(source_holds[0])
    ),
}


# ============================================================
# 14. Stage and publish
# ============================================================

with tempfile.TemporaryDirectory(
    prefix=".04c_staging_",
    dir=OUT,
) as temp:

    staging = Path(temp)
    output_hashes = {}

    for filename, (rows, fields) in outputs.items():

        path = staging / filename

        write_csv(path, rows, fields)

        output_hashes[filename] = sha256(path)

        print("OUTPUT", filename, len(rows))

    summary = {
        "stage": "V3-04C",
        "policy": POLICY,
        "dataset_role": "NAI_FINE_TUNING_AND_EVALUATION",
        "pretraining_dataset": "PPIRef50K",
        "gemmi_version": gemmi.__version__,
        "orthogonality_tolerance": ORTHOGONAL_TOL,
        "determinant_tolerance": DETERMINANT_TOL,
        "identity_tolerance": IDENTITY_TOL,
        "max_operations_per_generator": (
            MAX_OPERATIONS_PER_GENERATOR
        ),
        "max_instances_per_assembly": (
            MAX_INSTANCES_PER_ASSEMBLY
        ),
        "input_hashes": input_hashes,
        "output_hashes": output_hashes,
        "input_pair_count": len(pairs),
        "output_pair_count": len(pair_records),
        "linked_source_record_count": 5734,
        "preserved_source_linkage_hold_count": len(source_holds),
        "upstream_deferred_pair_count": len(deferred),
        "target_structure_count": len(target_pairs),
        "structure_status_counts": dict(structure_status_counts),
        "assembly_count": len(assembly_records),
        "assembly_status_counts": dict(assembly_status_counts),
        "generator_count": len(generator_records),
        "generator_status_counts": dict(generator_status_counts),
        "operation_count": len(operation_records),
        "operation_status_counts": dict(operation_status_counts),
        "chain_instance_count": len(instance_records),
        "pair_assembly_membership_count": len(membership_records),
        "pair_assembly_status_counts": dict(pair_status_counts),
        "pair_assembly_flag_counts": dict(pair_flags),
        "processing_error_count": len(error_records),
        "assembly_membership_confirmed_pair_count": len(
            interaction_candidates
        ),
        "physical_interaction_candidate_count": len(
            interaction_candidates
        ),
        "physical_interaction_deferred_count": len(
            interaction_deferred
        ),
        "total_instance_pair_candidate_count": sum(
            r["instance_pair_candidate_count"]
            for r in interaction_candidates
        ),
        "instance_pair_count_statistics": {
            "min": min(instance_counts) if instance_counts else None,
            "median": quantile(instance_counts, 0.50),
            "q1": quantile(instance_counts, 0.25),
            "q3": quantile(instance_counts, 0.75),
            "p95": quantile(instance_counts, 0.95),
            "max": max(instance_counts) if instance_counts else None,
        },
        "pairs_with_identity_identity_candidate": sum(
            r["identity_identity_pair_count"] > 0
            for r in interaction_candidates
        ),
        "pairs_without_identity_identity_candidate": sum(
            r["identity_identity_pair_count"] == 0
            for r in interaction_candidates
        ),
        "pair_records_removed": 0,
        "source_records_removed": 0,
        "coordinates_modified": False,
        "sequences_modified": False,
        "transformed_coordinate_files_created": False,
        "operation_expression_self_test_pass": True,
        "transformation_composition_self_test_pass": True,
        "assembly_membership_validation_completed": True,
        "biological_assembly_validated_count": 0,
        "physical_interaction_validated_count": 0,
        "biological_partner_validated_count": 0,
        "training_eligible_count": 0,
        "final_consistency_pass": True,
        "registry_input_integrity_pass": True,
        "elapsed_seconds": round(time.time() - START, 3),
    }

    summary_path = staging / "biological_assembly_summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    final_summary = OUT / summary_path.name

    if final_summary.exists():
        final_summary.unlink()

    for filename in outputs:
        os.replace(staging / filename, OUT / filename)

    os.replace(summary_path, final_summary)

print(json.dumps(summary, indent=2, ensure_ascii=False))


# ============================================================
# 15. Representative cases
# ============================================================

targets = {
    "10ne", "6ysq", "3g9a", "2xv6",
    "4gft", "8xld", "8fis", "8h3m",
}

print("=== REPRESENTATIVE ASSEMBLY CASES ===")

for row in pair_records:

    if (
        row["pdb_id"].lower() in targets
        or row["nb_ag_entity_relationship"] == "SAME_ENTITY"
    ):

        print(
            row["pdb_id"],
            "NB=" + row["nb_label_asym_id"],
            "AG=" + row["ag_label_asym_id"],
            row["assembly_status"],
            "ASSEMBLIES=" + row["shared_assembly_ids_json"],
            "INSTANCE_PAIRS=" + str(
                row["instance_pair_candidate_count"]
            ),
            "IDENTITY_PAIRS=" + str(
                row["identity_identity_pair_count"]
            ),
            row["assembly_review_flags_json"],
        )

print("=== LARGEST INSTANCE PAIR CANDIDATES ===")

for row in sorted(
    interaction_candidates,
    key=lambda r: r["instance_pair_candidate_count"],
    reverse=True,
)[:15]:

    print(
        row["pdb_id"],
        row["physical_pair_candidate_id"],
        "NB=" + row["nb_label_asym_id"],
        "AG=" + row["ag_label_asym_id"],
        "INSTANCE_PAIRS=" + str(
            row["instance_pair_candidate_count"]
        ),
    )

print("=== V3-04C COMPLETE ===")
