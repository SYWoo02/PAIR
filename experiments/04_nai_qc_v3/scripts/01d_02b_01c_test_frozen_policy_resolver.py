import os
import sys
import json
import hashlib

from pathlib import Path
from collections import Counter

ROOT = Path(os.environ["ROOT"])
V3 = Path(os.environ["V3"])
CHEM = Path(os.environ["CHEM"])

sys.path.insert(0, str(V3 / "scripts/lib"))

from frozen_policy_resolver import (
    FrozenPolicyResolver,
    PolicyResolutionError,
)

resolver = FrozenPolicyResolver(ROOT, CHEM)

print("FROZEN_POLICY_RESOLVER_INITIALIZATION_PASS")
print("VERIFIED_OUTPUTS:", len(resolver.verified_outputs))
print("COMPONENT_POLICIES:", len(resolver.component))
print("RESIDUE_POLICIES:", len(resolver.residue))
print("POSITION_EXCEPTIONS:", len(resolver.position))

counts = Counter()


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def positive_test(
    name,
    pdb,
    chain,
    pos,
    components,
    expected_aa,
    expected_source,
    **kwargs,
):

    result = resolver.resolve_position(
        pdb, chain, pos, components, **kwargs
    )

    check(
        result["position_aligned_aa"] == expected_aa,
        f"{name}: AA_MISMATCH"
    )

    check(
        result["projection_source"] == expected_source,
        f"{name}: SOURCE_MISMATCH"
    )

    check(
        set(result["raw_component_alternatives"])
        == set(components),
        f"{name}: RAW_COMPONENT_LOSS"
    )

    check(
        len(result["component_records"]) == len(components),
        f"{name}: COMPONENT_COUNT_MISMATCH"
    )

    check(
        result["training_eligible"] is False,
        f"{name}: UNEXPECTED_TRAINING_APPROVAL"
    )

    print(
        "PASS",
        name,
        "| AA:", result["position_aligned_aa"],
        "| SOURCE:", result["projection_source"],
        "| RAW:", result["raw_component_alternatives"]
    )

    counts["positive"] += 1

    return result


def negative_test(
    name,
    expected_error,
    pdb,
    chain,
    pos,
    components,
    **kwargs,
):

    try:

        resolver.resolve_position(
            pdb, chain, pos, components, **kwargs
        )

    except PolicyResolutionError as exc:

        check(
            expected_error in str(exc),
            f"{name}: WRONG_ERROR: {exc}"
        )

        print("PASS", name, "| REJECTED:", exc)

        counts["negative"] += 1

        return

    raise RuntimeError(
        f"{name}: INVALID_INPUT_NOT_REJECTED"
    )


print("\n===== POSITIVE TESTS =====")

for comp, aa in [
    ("ALA", "A"),
    ("MSE", "M"),
    ("MLY", "K"),
    ("UNK", "X"),
    ("GYS", "X"),
    ("A1CM8", "X"),
    ("ASN", "N"),
]:

    positive_test(
        f"DEFAULT_{comp}",
        "test", "A", "1",
        [comp],
        aa,
        "COMPONENT_DEFAULT",
    )


local_parent = positive_test(
    "LOCAL_PARENT_6E4",
    "5ivn", "B", "12",
    ["6E4"],
    "X",
    "RESIDUE_SPECIFIC",
    entity_id="2",
)

check(
    local_parent["component_records"][0][
        "parent_aa_candidate"
    ] == "Q",
    "LOCAL_GLN_CANDIDATE_LOST"
)


fc0 = positive_test(
    "ADJUDICATED_FC0",
    "8xiq", "F", "2",
    ["FC0"],
    "X",
    "RESIDUE_SPECIFIC",
    entity_id="6",
)

check(
    fc0["component_records"][0][
        "normalization_class"
    ] == "NONSTANDARD_LINKAGE_CONTEXT",
    "FC0_RESIDUE_CLASS_LOST"
)

check(
    fc0["component_records"][0][
        "residue_specific_policy"
    ]["policy_source"] == "CHEMICAL_ADJUDICATION",
    "FC0_ADJUDICATION_PROVENANCE_LOST"
)


micro = positive_test(
    "MICROHETEROGENEITY",
    "7a5v", "A", "334",
    ["LYS", "THR"],
    "X",
    "POSITION_EXCEPTION",
    entity_id="1",
)

check(
    {
        r["raw_component_id"]: r["component_projection_aa"]
        for r in micro["component_records"]
    } == {
        "LYS": "K",
        "THR": "T",
    },
    "MICROHETEROGENEITY_COMPONENT_IDENTITY_LOST"
)

reverse = positive_test(
    "MICROHETEROGENEITY_REVERSE_ORDER",
    "7a5v", "A", "334",
    ["THR", "LYS"],
    "X",
    "POSITION_EXCEPTION",
    entity_id="1",
)

check(
    reverse == micro,
    "ALTERNATIVE_ORDER_DEPENDENCE"
)


print("\n===== NEGATIVE TESTS =====")

negative_cases = [
    (
        "UNKNOWN_COMPONENT",
        "UNKNOWN_COMPONENT_FAIL_AND_REVIEW",
        "test", "A", "1",
        ["INVALID_COMPONENT"],
    ),
    (
        "UNREGISTERED_ALTERNATIVES",
        "UNREGISTERED_ALTERNATIVE_FAIL_AND_REVIEW",
        "test", "A", "1",
        ["ALA", "GLY"],
    ),
    (
        "UNKNOWN_COMPONENT_AT_EXCEPTION",
        "UNKNOWN_COMPONENT_FAIL_AND_REVIEW",
        "7a5v", "A", "334",
        ["LYS", "THR", "INVALID_COMPONENT"],
    ),
    (
        "MISSING_EXCEPTION_ALTERNATIVE",
        "RESIDUE_POLICY_COMPONENT_MISMATCH",
        "7a5v", "A", "334",
        ["LYS"],
    ),
    (
        "EXTRA_EXCEPTION_ALTERNATIVE",
        "EXCEPTION_ALTERNATIVE_SET_MISMATCH",
        "7a5v", "A", "334",
        ["LYS", "THR", "ALA"],
    ),
    (
        "DUPLICATE_COMPONENT",
        "DUPLICATE_COMPONENT_INPUT",
        "test", "A", "1",
        ["ALA", "ALA"],
    ),
    (
        "EMPTY_COMPONENTS",
        "EMPTY_COMPONENT_SET",
        "test", "A", "1",
        [],
    ),
    (
        "INVALID_POSITION",
        "INVALID_POSITION_KEY",
        "test", "A", "?",
        ["ALA"],
    ),
    (
        "NONNUMERIC_POSITION",
        "INVALID_LABEL_SEQ_ID",
        "test", "A", "ABC",
        ["ALA"],
    ),
    (
        "WRONG_RESIDUE_COMPONENT",
        "RESIDUE_POLICY_COMPONENT_MISMATCH",
        "5ivn", "B", "12",
        ["ALA"],
    ),
    (
        "STRING_COMPONENT_INPUT",
        "COMPONENT_COLLECTION_REQUIRED",
        "test", "A", "1",
        "ALA",
    ),
]

for case in negative_cases:
    negative_test(*case)

negative_test(
    "WRONG_ENTITY",
    "RESIDUE_ENTITY_MISMATCH",
    "5ivn", "B", "12",
    ["6E4"],
    entity_id="999",
)


# ==========================================
# Exhaustive frozen policy projection tests
# ==========================================

print("\n===== EXHAUSTIVE POLICY TESTS =====")

for comp, row in resolver.component.items():

    result = resolver.resolve_position(
        "test", "A", "1", [comp]
    )

    check(
        result["position_aligned_aa"]
        == row["position_aligned_aa"],
        f"COMPONENT_POLICY_MISMATCH: {comp}"
    )

    check(
        result["projection_source"] == "COMPONENT_DEFAULT",
        f"COMPONENT_SOURCE_MISMATCH: {comp}"
    )

    counts["component_exhaustive"] += 1


for rk, row in resolver.residue.items():

    pdb, chain, pos, comp = rk

    pk = rk[:3]

    if pk in resolver.position:

        exception = resolver.position[pk]

        components = exception[
            "raw_component_alternatives"
        ].split("|")

        expected_aa = exception["position_aligned_aa"]

        expected_source = "POSITION_EXCEPTION"

    else:

        components = [comp]

        expected_aa = row["residue_position_aligned_aa"]

        expected_source = "RESIDUE_SPECIFIC"

    result = resolver.resolve_position(
        pdb, chain, pos, components
    )

    check(
        result["position_aligned_aa"] == expected_aa,
        f"RESIDUE_POLICY_MISMATCH: {rk}"
    )

    check(
        result["projection_source"] == expected_source,
        f"RESIDUE_SOURCE_MISMATCH: {rk}"
    )

    selected = [
        r for r in result["component_records"]
        if r["raw_component_id"] == comp
    ]

    check(
        len(selected) == 1,
        f"RESIDUE_COMPONENT_LOSS: {rk}"
    )

    check(
        selected[0]["component_projection_aa"]
        == row["residue_position_aligned_aa"],
        f"COMPONENT_PROJECTION_MISMATCH: {rk}"
    )

    check(
        selected[0]["residue_specific_policy"] == row,
        f"RESIDUE_METADATA_LOSS: {rk}"
    )

    counts["residue_exhaustive"] += 1


for pk, row in resolver.position.items():

    components = row[
        "raw_component_alternatives"
    ].split("|")

    result = resolver.resolve_position(
        *pk, components
    )

    check(
        result["position_aligned_aa"]
        == row["position_aligned_aa"],
        f"POSITION_POLICY_MISMATCH: {pk}"
    )

    check(
        result["position_exception_policy"] == row,
        f"POSITION_METADATA_LOSS: {pk}"
    )

    counts["position_exhaustive"] += 1


print("COMPONENT_EXHAUSTIVE_PASS:", counts["component_exhaustive"])
print("RESIDUE_EXHAUSTIVE_PASS:", counts["residue_exhaustive"])
print("POSITION_EXHAUSTIVE_PASS:", counts["position_exhaustive"])


# ==========================================
# Final summary
# ==========================================

module_path = (
    V3 / "scripts/lib/frozen_policy_resolver.py"
)

summary = {
    "audit_version": "V3-01D-2B-1C",
    "resolver_module_sha256": hashlib.sha256(
        module_path.read_bytes()
    ).hexdigest(),
    "policy_freeze_sha256": resolver.freeze_hash,
    "verified_frozen_outputs": len(
        resolver.verified_outputs
    ),
    "test_counts": dict(counts),
    "total_tests": sum(counts.values()),
    "resolver_unit_test_pass": True,
    "registry_construction_complete": False,
    "residue_normalization_complete": False,
    "new_training_approvals": 0,
}

print("\n===== RESOLVER TEST SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\nFROZEN_POLICY_RESOLVER_UNIT_TEST_PASS")
print("V3_01D_02B_01C_RESOLVER_TEST_FINISHED")
