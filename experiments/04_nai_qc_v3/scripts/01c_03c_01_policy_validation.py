import os
import csv
import json
import hashlib

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

CHEM = Path(os.environ["CHEM"])
REG = Path(os.environ["REG"])

VERSION = "V3-01C-3C-1"

# ============================================================
# 1. Utilities
# ============================================================

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_csv(name):
    with (CHEM / name).open(
        newline="", encoding="utf-8"
    ) as f:
        return list(csv.DictReader(f))


def read_json(name):
    return json.loads(
        (CHEM / name).read_text(
            encoding="utf-8"
        )
    )


def unique_index(rows, key_fn):
    index = {}

    for row in rows:
        key = key_fn(row)

        assert key not in index, (
            f"DUPLICATE KEY: {key}"
        )

        index[key] = row

    return index


def residue_key(row):
    return (
        row["pdb_id"].strip().lower(),
        row["label_asym_id"].strip(),
        row["label_seq_id"].strip(),
        row["raw_component_id"].strip().upper(),
    )


def position_key(row):
    return (
        row["pdb_id"].strip().lower(),
        row["label_asym_id"].strip(),
        row["label_seq_id"].strip(),
    )


AA20 = set("ACDEFGHIKLMNPQRSTVWY")
ALPHABET = AA20 | {"X"}

# ============================================================
# 2. Upstream hash validation
# ============================================================

freeze_path = REG / "00f_input_registry_freeze.json"

freeze_hash = sha256(freeze_path)

assert freeze_hash == (
    "e22f37122d7881c46e3eb991ebcdf7590"
    "ffe537394640d9584b5c576aacf967e"
)

latest_name = (
    "01c_03b_02_residue_policy_summary.json"
)

latest = read_json(latest_name)

assert latest["input_registry_freeze_sha256"] == (
    freeze_hash
)

verified = {}

for name, expected in (
    latest["upstream_summary_sha256"].items()
):
    actual = sha256(CHEM / name)

    assert actual == expected, (
        f"SUMMARY HASH MISMATCH: {name}"
    )

    verified[name] = actual

verified[latest_name] = sha256(
    CHEM / latest_name
)

checked_outputs = set()

for name in verified:

    summary = read_json(name)

    for filename, expected in (
        summary["output_sha256"].items()
    ):
        assert sha256(CHEM / filename) == expected, (
            f"OUTPUT HASH MISMATCH: {filename}"
        )

        checked_outputs.add(filename)

assert latest[
    "residue_specific_policy_candidate_complete"
] is True

assert latest[
    "position_exception_policy_candidate_complete"
] is True

assert latest[
    "normalization_policy_frozen"
] is False

assert latest[
    "new_training_approvals"
] == 0

print("UPSTREAM_HASH_AUDIT_PASS")
print("VERIFIED_SUMMARIES:", len(verified))
print("VERIFIED_OUTPUT_FILES:", len(checked_outputs))

# ============================================================
# 3. Load policy and evidence tables
# ============================================================

components = read_csv(
    "01c_03b_component_policy_candidate.csv"
)

residues = read_csv(
    "01c_03b_02_residue_specific_policy_candidate.csv"
)

positions = read_csv(
    "01c_03b_02_position_exception_policy_candidate.csv"
)

usage = read_csv(
    "01b_component_usage_inventory.csv"
)

grouped = read_csv(
    "01c_01_grouped_parent_evidence.csv"
)

contexts = read_csv(
    "01c_02_special_component_contexts.csv"
)

component_index = unique_index(
    components,
    lambda r: r["raw_component_id"]
)

usage_index = unique_index(
    usage,
    lambda r: r["raw_component_id"]
)

residue_index = unique_index(
    residues, residue_key
)

position_index = unique_index(
    positions, position_key
)

grouped_index = unique_index(
    grouped, residue_key
)

context_index = unique_index(
    contexts, residue_key
)

assert len(component_index) == 83
assert len(residue_index) == 491
assert len(position_index) == 1
assert len(grouped_index) == 348
assert len(context_index) == 267

# ============================================================
# 4. Policy coverage
# ============================================================

assert set(component_index) == set(usage_index)

expected_residue_keys = (
    set(grouped_index) | set(context_index)
)

assert set(residue_index) == expected_residue_keys

assert len(
    set(grouped_index) & set(context_index)
) == 124

for comp, row in component_index.items():

    assert row["position_aligned_aa"] in ALPHABET

    assert int(
        row["chain_component_entries"]
    ) == int(
        usage_index[comp]["chain_component_entries"]
    )

    assert row["preserve_raw_component"] == "TRUE"

for row in components + residues + positions:

    assert row["preserve_polymer_position"] == "TRUE"

    assert row["allow_sequence_expansion"] == "FALSE"

    assert row["normalization_approved"] == "FALSE"

    assert row["training_eligible"] == "FALSE"

print("\nPOLICY_COVERAGE_PASS")

# ============================================================
# 5. Residue policy consistency
# ============================================================

changes = []

for key, row in residue_index.items():

    comp = key[3]

    base = component_index[comp]

    assert row["base_position_aligned_aa"] == (
        base["position_aligned_aa"]
    )

    assert row["residue_position_aligned_aa"] in (
        ALPHABET
    )

    assert row["component_policy_class"] == (
        base["normalization_class"]
    )

    assert json.loads(
        row["grouped_parent_evidence_json"]
    ) == grouped_index.get(key, {})

    assert json.loads(
        row["special_context_json"]
    ) == context_index.get(key, {})

    assert row["has_grouped_evidence"] == (
        str(key in grouped_index).upper()
    )

    assert row["has_special_context"] == (
        str(key in context_index).upper()
    )

    if (
        row["base_position_aligned_aa"]
        != row["residue_position_aligned_aa"]
    ):
        changes.append(row)

assert len(changes) == 0

counts = Counter(
    r["residue_specific_policy"]
    for r in residues
)

assert counts == Counter({
    "COMPOSITE_PRESERVE_POSITION": 57,
    "GLYCOSYLATED_CANONICAL_ASN": 76,
    "LOCAL_GLN_CANDIDATE_ONLY": 1,
    "LOCAL_PARENT_AGREEMENT_BASE_POLICY": 224,
    "SPECIAL_CONTEXT_BASE_POLICY": 133,
})

print("RESIDUE_POLICY_CONSISTENCY_PASS")

# ============================================================
# 6. Position exception validation
# ============================================================

micro_key = ("7a5v", "A", "334")

assert set(position_index) == {micro_key}

micro = position_index[micro_key]

assert micro["position_aligned_aa"] == "X"

assert micro["alternative_selection"] == "NONE"

assert micro["preserve_all_alternatives"] == "TRUE"

assert micro["position_policy_priority"] == (
    "OVERRIDE_COMPONENT_AND_RESIDUE_POLICY"
)

alternatives = set(
    micro["raw_component_alternatives"].split("|")
)

assert alternatives == {"LYS", "THR"}

for comp in alternatives:

    key = micro_key + (comp,)

    assert key in residue_index
    assert key in context_index

embedded_context = unique_index(
    json.loads(micro["context_evidence_json"]),
    residue_key
)

assert embedded_context == {
    micro_key + (comp,):
        context_index[micro_key + (comp,)]
    for comp in alternatives
}

print("POSITION_EXCEPTION_CONSISTENCY_PASS")

# ============================================================
# 7. Expected position-level projection
# ============================================================

inventory_summary = read_json(
    "01b_component_inventory_summary.json"
)

expected_entries = 2857331
expected_positions = 2857330

entry_counts = Counter()

for row in components:

    entry_counts[
        row["position_aligned_aa"]
    ] += int(row["chain_component_entries"])

assert sum(entry_counts.values()) == expected_entries

assert entry_counts["X"] == 2793

# Apply residue-specific changes.
for row in changes:

    entry_counts[
        row["base_position_aligned_aa"]
    ] -= 1

    entry_counts[
        row["residue_position_aligned_aa"]
    ] += 1

# Collapse alternative components into one position.
for key, row in position_index.items():

    alternatives = set(
        row["raw_component_alternatives"].split("|")
    )

    for comp in alternatives:

        aa = residue_index[
            key + (comp,)
        ]["residue_position_aligned_aa"]

        entry_counts[aa] -= 1

    entry_counts[
        row["position_aligned_aa"]
    ] += 1

assert all(n >= 0 for n in entry_counts.values())

assert sum(entry_counts.values()) == expected_positions

assert entry_counts["X"] == 2794

print("\n===== EXPECTED POSITION PROJECTION =====")

for aa, n in sorted(entry_counts.items()):
    print(aa, n)

print("TOTAL_POSITIONS:", sum(entry_counts.values()))
print("EXPECTED_X_POSITIONS:", entry_counts["X"])

print(
    "EXPECTED_X_PERCENT:",
    round(
        100 * entry_counts["X"] / expected_positions,
        6
    )
)

# ============================================================
# 8. Remaining context coverage
# ============================================================

context_counts = Counter(
    r["raw_component_id"]
    for r in contexts
)

grouped_counts = Counter(
    r["raw_component_id"]
    for r in grouped
)

union_counts = Counter(
    key[3]
    for key in residue_index
)

review_rows = []

print("\n===== NONCANONICAL CONTEXT COVERAGE =====")

for comp, row in sorted(component_index.items()):

    if row["normalization_class"] == "CANONICAL":
        continue

    total = int(row["chain_component_entries"])

    special = context_counts[comp]
    annotated = grouped_counts[comp]
    union = union_counts[comp]

    assert union <= total, (
        f"EVIDENCE COUNT EXCEEDS INVENTORY: {comp}"
    )

    uncovered = total - union

    if comp == "UNK":
        status = "UNKNOWN_IDENTITY_PRESERVED"

    elif special == total:
        status = "FULL_SPECIAL_CONTEXT_COVERAGE"

    elif uncovered == 0:
        status = "FULL_COMBINED_EVIDENCE_COVERAGE"

    else:
        status = "ADDITIONAL_CONTEXT_REVIEW_CANDIDATE"

    review_rows.append({
        "raw_component_id": comp,
        "normalization_class": row["normalization_class"],
        "position_aligned_aa": row["position_aligned_aa"],
        "chain_component_entries": total,
        "special_context_entries": special,
        "grouped_annotation_entries": annotated,
        "combined_evidence_entries": union,
        "entries_without_either_evidence": uncovered,
        "context_coverage_status": status,
        "training_eligible": "FALSE",
    })

    print(
        comp,
        "| CLASS:", row["normalization_class"],
        "| AA:", row["position_aligned_aa"],
        "| TOTAL:", total,
        "| SPECIAL:", special,
        "| GROUPED:", annotated,
        "| UNION:", union,
        "| UNCOVERED:", uncovered,
        "| STATUS:", status
    )

assert len(review_rows) == 63

review_counts = Counter(
    r["context_coverage_status"]
    for r in review_rows
)

# ============================================================
# 9. Save validation results
# ============================================================

coverage_path = CHEM / (
    "01c_03c_01_context_coverage_review.csv"
)

summary_path = CHEM / (
    "01c_03c_01_policy_validation_summary.json"
)

for path in [coverage_path, summary_path]:

    assert not path.exists(), (
        f"OUTPUT ALREADY EXISTS: {path}"
    )

with coverage_path.open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(review_rows[0])
    )

    writer.writeheader()
    writer.writerows(review_rows)

summary = {
    "audit_version": VERSION,
    "generated_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "input_registry_freeze_sha256": freeze_hash,
    "upstream_summary_sha256": verified,
    "verified_output_files": len(checked_outputs),
    "component_policy_count": len(components),
    "residue_specific_policy_count": len(residues),
    "position_exception_count": len(positions),
    "expected_polymer_positions": expected_positions,
    "expected_x_positions": entry_counts["X"],
    "expected_aa_counts": dict(
        sorted(entry_counts.items())
    ),
    "context_coverage_status_counts": dict(
        sorted(review_counts.items())
    ),
    "additional_context_review_candidates": [
        r["raw_component_id"]
        for r in review_rows
        if r["context_coverage_status"]
        == "ADDITIONAL_CONTEXT_REVIEW_CANDIDATE"
    ],
    "policy_integrity_validation_pass": True,
    "chemical_context_review_complete": False,
    "normalization_policy_frozen": False,
    "residue_normalization_complete": False,
    "biological_precursor_verified": False,
    "new_training_approvals": 0,
    "output_sha256": {
        coverage_path.name: sha256(coverage_path)
    },
}

summary_path.write_text(
    json.dumps(
        summary, indent=2, ensure_ascii=False
    ) + "\n",
    encoding="utf-8"
)

print("\n===== POLICY VALIDATION SUMMARY =====")

print(json.dumps(
    summary, indent=2, ensure_ascii=False
))

print("\nV3_01C_03C_01_POLICY_VALIDATION_FINISHED")
