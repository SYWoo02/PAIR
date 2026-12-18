import os
import csv
import json
import hashlib

from pathlib import Path
from collections import Counter

CHEM = Path(os.environ["CHEM"])
REG = Path(os.environ["REG"])


# ============================================================
# 1. Utilities
# ============================================================

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_csv(path):
    with path.open(
        newline="", encoding="utf-8"
    ) as f:
        return list(csv.DictReader(f))


def residue_key(r):
    return (
        r["pdb_id"].lower(),
        r["label_asym_id"],
        r["label_seq_id"],
        r["raw_component_id"],
    )


def position_key(r):
    return (
        r["pdb_id"].lower(),
        r["label_asym_id"],
        r["label_seq_id"],
    )


# ============================================================
# 2. Input registry freeze verification
# ============================================================

freeze_path = REG / "00f_input_registry_freeze.json"

freeze_hash = sha256(freeze_path)

assert freeze_hash == (
    "e22f37122d7881c46e3eb991ebcdf7590"
    "ffe537394640d9584b5c576aacf967e"
)

freeze = read_json(freeze_path)

for group in ("input_files", "output_files"):

    for name, expected in freeze[group].items():

        assert sha256(Path(name)) == expected, name

print("INPUT_REGISTRY_FREEZE_HASH_PASS")


# ============================================================
# 3. Upstream summary and output integrity
# ============================================================

root_summary_path = CHEM / (
    "01c_03c_02b_02_chemical_adjudication_summary.json"
)

root_summary = read_json(root_summary_path)

assert root_summary[
    "input_registry_freeze_sha256"
] == freeze_hash

assert root_summary[
    "remaining_context_adjudication_complete"
] is True

assert root_summary[
    "normalization_policy_frozen"
] is False

assert root_summary[
    "new_training_approvals"
] == 0

verified = {}

def verify_summary(name, expected=None):

    path = CHEM / name
    actual = sha256(path)

    if expected is not None:
        assert actual == expected, name

    if name in verified:
        assert verified[name] == actual, name
        return

    verified[name] = actual

    s = read_json(path)

    if "input_registry_freeze_sha256" in s:

        assert s[
            "input_registry_freeze_sha256"
        ] == freeze_hash, name

    for filename, digest in s.get(
        "output_sha256", {}
    ).items():

        assert sha256(
            CHEM / filename
        ) == digest, filename

    for upstream_name, digest in s.get(
        "upstream_summary_sha256", {}
    ).items():

        verify_summary(
            upstream_name, digest
        )


verify_summary(root_summary_path.name)

print("VERIFIED_SUMMARIES:", len(verified))
print("UPSTREAM_HASH_AUDIT_PASS")


# ============================================================
# 4. Load policy tables
# ============================================================

paths = {
    "component": CHEM / (
        "01c_03b_component_policy_candidate.csv"
    ),
    "residue": CHEM / (
        "01c_03b_02_residue_specific_policy_candidate.csv"
    ),
    "adjudication": CHEM / (
        "01c_03c_02b_02_chemical_adjudication.csv"
    ),
    "position": CHEM / (
        "01c_03b_02_position_exception_policy_candidate.csv"
    ),
}

tables = {
    name: read_csv(path)
    for name, path in paths.items()
}

print("\n===== POLICY SCHEMAS =====")

for name, rows in tables.items():

    assert rows, name

    print("\nTABLE:", name)
    print("ROWS:", len(rows))
    print("COLUMNS:", list(rows[0]))


# ============================================================
# 5. Component default policy validation
# ============================================================

component_rows = tables["component"]

component = {
    r["raw_component_id"]: r
    for r in component_rows
}

assert len(component_rows) == len(component) == 83

inventory = read_csv(
    CHEM / "01b_component_usage_inventory.csv"
)

inventory_components = {
    r["raw_component_id"]
    for r in inventory
}

assert set(component) == inventory_components

allowed_aa = set(
    "ACDEFGHIKLMNPQRSTVWYX"
)

for comp, r in component.items():

    aa = r["position_aligned_aa"]

    assert len(aa) == 1, comp
    assert aa in allowed_aa, comp

assert component["UNK"][
    "position_aligned_aa"
] == "X"

assert component["MSE"][
    "position_aligned_aa"
] == "M"

assert component["SEP"][
    "position_aligned_aa"
] == "S"

assert component["TPO"][
    "position_aligned_aa"
] == "T"

print("\n===== COMPONENT POLICY =====")
print("COMPONENTS:", len(component))

for status, n in sorted(Counter(
    r["normalization_class"]
    for r in component_rows
).items()):

    print(status, n)

print("COMPONENT_POLICY_VALIDATION_PASS")


# ============================================================
# 6. Residue-specific policy validation
# ============================================================

residue_rows = tables["residue"]
adjudication_rows = tables["adjudication"]

residue = {
    residue_key(r): r
    for r in residue_rows
}

adjudication = {
    residue_key(r): r
    for r in adjudication_rows
}

assert len(residue_rows) == len(residue) == 491

assert len(adjudication_rows) == len(
    adjudication
) == 117

shared_keys = set(residue) & set(adjudication)

assert not shared_keys, sorted(shared_keys)

union_keys = set(residue) | set(adjudication)

assert len(union_keys) == 608

for k, r in residue.items():

    comp = r["raw_component_id"]

    assert comp in component

    assert r["base_position_aligned_aa"] == (
        component[comp]["position_aligned_aa"]
    ), k

    aa = r["residue_position_aligned_aa"]

    assert len(aa) == 1, k
    assert aa in allowed_aa, k


for k, r in adjudication.items():

    comp = r["raw_component_id"]

    assert comp in component

    assert r["base_position_aligned_aa"] == (
        component[comp]["position_aligned_aa"]
    ), k

    aa = r["adjudicated_position_aligned_aa"]

    assert len(aa) == 1, k
    assert aa in allowed_aa, k

print("\n===== RESIDUE POLICY INTEGRATION =====")

print("EXISTING_RESIDUE_KEYS:", len(residue))
print("ADJUDICATION_KEYS:", len(adjudication))
print("SHARED_KEYS:", len(shared_keys))
print("UNION_KEYS:", len(union_keys))

print("RESIDUE_POLICY_KEY_VALIDATION_PASS")


# ============================================================
# 7. Composite component policy
# ============================================================

composite_components = {
    "CH6", "CR2", "CRO", "CRQ",
    "GYS", "NRQ", "QYG",
}

composites = [
    r for r in residue_rows
    if r["raw_component_id"] in composite_components
]

assert len(composites) == 57

assert all(
    r["residue_position_aligned_aa"] == "X"
    for r in composites
)

assert all(
    component[c]["position_aligned_aa"] == "X"
    for c in composite_components
)

print("\n===== COMPOSITE POLICY =====")

for comp, n in sorted(Counter(
    r["raw_component_id"]
    for r in composites
).items()):

    print(comp, n)

print("COMPOSITE_POLICY_VALIDATION_PASS")


# ============================================================
# 8. FC0 and absent position validation
# ============================================================

fc0_key = ("8xiq", "F", "2", "FC0")

assert fc0_key in adjudication

fc0 = adjudication[fc0_key]

assert fc0[
    "adjudicated_normalization_class"
] == "NONSTANDARD_LINKAGE_CONTEXT"

assert fc0[
    "adjudicated_position_aligned_aa"
] == "X"

assert fc0["parent_aa_candidate"] == "F"

class_changes = [
    r for r in adjudication_rows
    if r["base_normalization_class"]
    != r["adjudicated_normalization_class"]
]

assert len(class_changes) == 1
assert residue_key(class_changes[0]) == fc0_key

absent = [
    r for r in adjudication_rows
    if r["atom_site_status"] ==
    "POSITION_ABSENT_FROM_NUMBERED_ATOM_SITE"
]

assert len(absent) == 16

assert Counter(
    r["raw_component_id"]
    for r in absent
) == Counter({
    "MSE": 12,
    "SEP": 2,
    "TPO": 2,
})

assert all(
    r["observed_node_status"] ==
    "NO_NUMBERED_OBSERVED_NODE"
    for r in absent
)

print("\nFC0_POLICY_VALIDATION_PASS")
print("ABSENT_POSITION_POLICY_VALIDATION_PASS")


# ============================================================
# 9. Position exception policy
# ============================================================

position_rows = tables["position"]

position = {
    position_key(r): r
    for r in position_rows
}

assert len(position_rows) == len(position) == 1

exception_key = ("7a5v", "A", "334")

assert exception_key in position

exception = position[exception_key]

assert set(
    exception["raw_component_alternatives"].split("|")
) == {"LYS", "THR"}

assert set(
    exception["alternative_aa_candidates"].split("|")
) == {"K", "T"}

assert exception["position_aligned_aa"] == "X"

assert exception["alternative_selection"] == "NONE"

assert exception[
    "position_policy_priority"
] == "OVERRIDE_COMPONENT_AND_RESIDUE_POLICY"

assert exception[
    "preserve_all_alternatives"
] == "TRUE"

assert exception[
    "preserve_polymer_position"
] == "TRUE"

assert exception[
    "allow_sequence_expansion"
] == "FALSE"

print("\n===== POSITION EXCEPTION =====")

for name, value in exception.items():
    print(name, ":", value)

print("POSITION_EXCEPTION_VALIDATION_PASS")


# ============================================================
# 10. Effective policy resolution
# ============================================================

def resolve_aa(pdb, chain, pos, comp):

    pk = (pdb, chain, pos)
    rk = (pdb, chain, pos, comp)

    if pk in position:

        return (
            position[pk]["position_aligned_aa"],
            "POSITION_EXCEPTION",
        )

    if rk in adjudication:

        return (
            adjudication[rk][
                "adjudicated_position_aligned_aa"
            ],
            "RESIDUE_ADJUDICATION",
        )

    if rk in residue:

        return (
            residue[rk][
                "residue_position_aligned_aa"
            ],
            "RESIDUE_SPECIFIC",
        )

    return (
        component[comp]["position_aligned_aa"],
        "COMPONENT_DEFAULT",
    )


print("\n===== EFFECTIVE POLICY TESTS =====")

tests = [
    (
        ("7a5v", "A", "334", "LYS"),
        "X",
        "POSITION_EXCEPTION",
    ),
    (
        ("7a5v", "A", "334", "THR"),
        "X",
        "POSITION_EXCEPTION",
    ),
    (
        ("8xiq", "F", "2", "FC0"),
        "X",
        "RESIDUE_ADJUDICATION",
    ),
    (
        ("5ivn", "B", "12", "6E4"),
        "X",
        "RESIDUE_SPECIFIC",
    ),
    (
        ("test", "A", "1", "MSE"),
        "M",
        "COMPONENT_DEFAULT",
    ),
    (
        ("test", "A", "2", "UNK"),
        "X",
        "COMPONENT_DEFAULT",
    ),
]

for args, expected_aa, expected_source in tests:

    aa, source = resolve_aa(*args)

    assert aa == expected_aa, args
    assert source == expected_source, args

    print(args, "->", aa, "|", source)

print("POLICY_PRIORITY_TEST_PASS")


# ============================================================
# 11. Projection consistency
# ============================================================

effective_counts = Counter()
projection_changes = []

for k in sorted(union_keys):

    aa, source = resolve_aa(*k)

    effective_counts[aa] += 1

    base_aa = component[k[3]][
        "position_aligned_aa"
    ]

    if aa != base_aa:

        projection_changes.append({
            "key": k,
            "base_aa": base_aa,
            "effective_aa": aa,
            "source": source,
        })

assert len(projection_changes) == 2

assert {
    tuple(r["key"][:3])
    for r in projection_changes
} == {exception_key}

print("\n===== EFFECTIVE PROJECTION COUNTS =====")

for aa, n in sorted(effective_counts.items()):
    print(aa, n)

print("\n===== EFFECTIVE PROJECTION CHANGES =====")

for r in projection_changes:
    print(json.dumps(r, ensure_ascii=False))


# ============================================================
# 12. Training approval safety
# ============================================================

for name, rows in tables.items():

    assert "training_eligible" in rows[0], name

    assert all(
        r["training_eligible"] == "FALSE"
        for r in rows
    ), name

print("\nTRAINING_APPROVAL_SAFETY_PASS")


# ============================================================
# 13. Read-only validation summary
# ============================================================

result = {
    "audit_version": "V3-01C-3C-3A",
    "component_policy_count": len(component),
    "existing_residue_policy_count": len(residue),
    "adjudication_policy_count": len(adjudication),
    "shared_residue_keys": len(shared_keys),
    "integrated_residue_policy_keys": len(union_keys),
    "position_exception_count": len(position),
    "composite_component_entries": len(composites),
    "verified_absent_positions": len(absent),
    "effective_component_projection_changes": len(
        projection_changes
    ),
    "effective_projection_change_positions": len({
        tuple(r["key"][:3])
        for r in projection_changes
    }),
    "policy_priority_validation_pass": True,
    "integrated_policy_preflight_pass": True,
    "representation_policy": {
        "position_aligned_sequence": True,
        "raw_chemical_representation": True,
        "separate_representation_storage": True,
        "preserve_polymer_positions": True,
        "allow_sequence_expansion": False,
        "biological_precursor_verified": False,
    },
    "policy_file_sha256": {
        path.name: sha256(path)
        for path in paths.values()
    },
    "normalization_policy_frozen": False,
    "residue_normalization_complete": False,
    "new_training_approvals": 0,
    "read_only_validation": True,
}

print("\n===== INTEGRATED POLICY PREFLIGHT SUMMARY =====")

print(json.dumps(
    result,
    indent=2,
    ensure_ascii=False,
))

print("\nV3_01C_03C_03A_PREFLIGHT_FINISHED")
