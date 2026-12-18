import os
import csv
import json
import hashlib

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

CHEM = Path(os.environ["CHEM"])
REG = Path(os.environ["REG"])

VERSION = "V3-01C-3B-2"

# ============================================================
# 1. Utilities
# ============================================================

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(name):
    with (CHEM / name).open(
        newline="", encoding="utf-8"
    ) as f:
        return list(csv.DictReader(f))


def read_json(name):
    return json.loads(
        (CHEM / name).read_text(encoding="utf-8")
    )


def write_csv(path, rows):
    assert rows

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def residue_key(row):
    return (
        row["pdb_id"].strip().lower(),
        row["label_asym_id"].strip(),
        row["label_seq_id"].strip(),
        row["raw_component_id"].strip().upper(),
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


def json_text(value):
    return json.dumps(
        value, ensure_ascii=False,
        sort_keys=True
    )


# ============================================================
# 2. Upstream integrity
# ============================================================

freeze_path = REG / "00f_input_registry_freeze.json"

freeze_hash = sha256(freeze_path)

assert freeze_hash == (
    "e22f37122d7881c46e3eb991ebcdf7590"
    "ffe537394640d9584b5c576aacf967e"
)

summary_names = [
    "01a_ccd_reference_summary.json",
    "01b_component_inventory_summary.json",
    "01c_01_grouped_parent_summary.json",
    "01c_02_context_summary.json",
    "01c_03b_component_policy_summary.json",
]

upstream_hashes = {}

for name in summary_names:

    summary = read_json(name)

    for filename, expected in (
        summary["output_sha256"].items()
    ):
        assert sha256(CHEM / filename) == expected, (
            f"HASH MISMATCH: {filename}"
        )

    upstream_hashes[name] = sha256(CHEM / name)

component_summary = read_json(
    "01c_03b_component_policy_summary.json"
)

assert component_summary[
    "component_policy_candidate_complete"
] is True

assert component_summary[
    "normalization_policy_frozen"
] is False

assert component_summary[
    "new_training_approvals"
] == 0

assert component_summary[
    "noncanonical_proxy_entries"
] == 263

assert component_summary[
    "noncanonical_x_entries"
] == 2793

print("UPSTREAM_HASH_AUDIT_PASS")


# ============================================================
# 3. Load inputs
# ============================================================

components = read_csv(
    "01c_03b_component_policy_candidate.csv"
)

grouped = read_csv(
    "01c_01_grouped_parent_evidence.csv"
)

contexts = read_csv(
    "01c_02_special_component_contexts.csv"
)

assert len(components) == 83
assert len(grouped) == 348
assert len(contexts) == 267

component_index = unique_index(
    components,
    lambda r: r["raw_component_id"].upper()
)

grouped_index = unique_index(
    grouped, residue_key
)

context_index = unique_index(
    contexts, residue_key
)

all_keys = (
    set(grouped_index) |
    set(context_index)
)

assert all(
    key[3] in component_index
    for key in all_keys
)

print("\n===== INPUT COVERAGE =====")
print("COMPONENT_POLICIES:", len(components))
print("GROUPED_EVIDENCE:", len(grouped))
print("SPECIAL_CONTEXTS:", len(contexts))

print(
    "SHARED_KEYS:",
    len(set(grouped_index) & set(context_index))
)

print("UNION_KEYS:", len(all_keys))


# ============================================================
# 4. Residue-specific policy construction
# ============================================================

MULTI = {
    "CRO", "CH6", "CR2", "GYS",
    "CRQ", "NRQ", "QYG"
}

rows = []

for key in sorted(all_keys):

    pdb, chain, pos, comp = key

    assert pos.isdigit() and int(pos) > 0, (
        f"INVALID POSITION: {key}"
    )

    base = component_index[comp]
    g = grouped_index.get(key, {})
    c = context_index.get(key, {})

    base_aa = base["position_aligned_aa"]
    residue_aa = base_aa

    parent_candidate = base["parent_aa_candidate"]

    evidence_status = g.get(
        "parent_evidence_status",
        "NO_GROUPED_PARENT_ANNOTATION"
    )

    modification_status = "NOT_ADJUDICATED"

    policy = "PRESERVE_BASE_POLICY"

    review = True

    mod_rows = json.loads(
        c.get("modification_rows_json") or "[]"
    )

    conn_rows = json.loads(
        c.get("connection_rows_json") or "[]"
    )

    # --------------------------------------------------------
    # 4A. Glycosylated ASN
    # --------------------------------------------------------

    if comp == "ASN":

        assert g and c

        assert any(
            str(m.get("details", "")).strip().upper()
            == "GLYCOSYLATION SITE"
            and m.get("label_comp_id") == "ASN"
            and m.get("parent_comp_id") == "ASN"
            for m in mod_rows
        ), f"ASN ANNOTATION MISMATCH: {key}"

        glyco_connections = []

        for conn in conn_rows:

            if conn.get("conn_type_id") != "covale":
                continue

            for a, b in [(1, 2), (2, 1)]:

                if (
                    conn.get(
                        f"ptnr{a}_label_asym_id"
                    ) == chain

                    and conn.get(
                        f"ptnr{a}_label_seq_id"
                    ) == pos

                    and conn.get(
                        f"ptnr{a}_label_comp_id"
                    ) == "ASN"

                    and conn.get(
                        f"ptnr{b}_label_comp_id"
                    ) == "NAG"

                    and conn.get(
                        f"ptnr{a}_label_atom_id"
                    ) == "ND2"

                    and conn.get(
                        f"ptnr{b}_label_atom_id"
                    ) == "C1"
                ):
                    glyco_connections.append(conn)

        assert glyco_connections, (
            f"ASN-NAG CONNECTION MISSING: {key}"
        )

        residue_aa = "N"
        parent_candidate = "N"

        modification_status = (
            "N_GLYCOSYLATION_ANNOTATED"
        )

        policy = "GLYCOSYLATED_CANONICAL_ASN"

    # --------------------------------------------------------
    # 4B. Composite components
    # --------------------------------------------------------

    elif comp in MULTI:

        assert c, (
            f"MISSING COMPOSITE CONTEXT: {key}"
        )

        assert base_aa == "X"

        residue_aa = "X"

        policy = "COMPOSITE_PRESERVE_POSITION"

        modification_status = (
            "COMPOSITE_COMPONENT"
        )

    # --------------------------------------------------------
    # 4C. Local parent candidate
    # --------------------------------------------------------

    elif comp == "6E4":

        assert key == (
            "5ivn", "B", "12", "6E4"
        )

        assert g and c

        assert any(
            m.get("parent_comp_id") == "GLN"
            and m.get("label_comp_id") == "6E4"
            for m in mod_rows
        )

        residue_aa = "X"
        parent_candidate = "Q"

        policy = "LOCAL_GLN_CANDIDATE_ONLY"

    # --------------------------------------------------------
    # 4D. Local single-parent agreement
    # --------------------------------------------------------

    elif (
        evidence_status
        == "PARENT_MULTISET_AGREEMENT"
    ):

        policy = (
            "LOCAL_PARENT_AGREEMENT_BASE_POLICY"
        )

    # --------------------------------------------------------
    # 4E. Unresolved or conflicting parent evidence
    # --------------------------------------------------------

    elif g:

        policy = "PARENT_EVIDENCE_REVIEW"

        # Conservative fallback.
        # Never promote uncertain evidence to a canonical AA.

        residue_aa = "X"

    # --------------------------------------------------------
    # 4F. Special context without grouped annotation
    # --------------------------------------------------------

    elif c:

        policy = "SPECIAL_CONTEXT_BASE_POLICY"

    assert residue_aa in (
        set("ACDEFGHIKLMNPQRSTVWY") | {"X"}
    )

    rows.append({
        "pdb_id": pdb,
        "label_asym_id": chain,
        "label_seq_id": pos,
        "raw_component_id": comp,
        "entity_id": c.get("entity_id", ""),
        "component_policy_class": (
            base["normalization_class"]
        ),
        "base_position_aligned_aa": base_aa,
        "residue_position_aligned_aa": residue_aa,
        "parent_aa_candidate": parent_candidate,
        "residue_specific_policy": policy,
        "modification_status": modification_status,
        "parent_evidence_status": evidence_status,
        "has_grouped_evidence": str(bool(g)).upper(),
        "has_special_context": str(bool(c)).upper(),
        "grouped_parent_evidence_json": (
            json_text(g)
        ),
        "special_context_json": json_text(c),
        "requires_context_review": (
            str(review).upper()
        ),
        "preserve_raw_component": "TRUE",
        "preserve_polymer_position": "TRUE",
        "allow_sequence_expansion": "FALSE",
        "biological_precursor_verified": "FALSE",
        "normalization_approved": "FALSE",
        "training_eligible": "FALSE",
    })


# ============================================================
# 5. Position exception policy
# ============================================================

micro_key = ("7a5v", "A", "334")

micro_rows = [
    r for key, r in context_index.items()
    if key[:3] == micro_key
]

assert len(micro_rows) == 2

assert {
    r["raw_component_id"]
    for r in micro_rows
} == {"LYS", "THR"}

for r in micro_rows:

    alternatives = {
        x.strip().upper()
        for x in r[
            "component_alternatives"
        ].split("|")
        if x.strip()
    }

    assert alternatives == {"LYS", "THR"}

position_rows = [{
    "pdb_id": micro_key[0],
    "label_asym_id": micro_key[1],
    "label_seq_id": micro_key[2],
    "raw_component_alternatives": "LYS|THR",
    "alternative_aa_candidates": "K|T",
    "position_aligned_aa": "X",
    "position_exception_class": (
        "MICROHETEROGENEITY_AMBIGUOUS_IDENTITY"
    ),
    "position_policy_priority": (
        "OVERRIDE_COMPONENT_AND_RESIDUE_POLICY"
    ),
    "alternative_selection": "NONE",
    "preserve_all_alternatives": "TRUE",
    "preserve_polymer_position": "TRUE",
    "allow_sequence_expansion": "FALSE",
    "context_evidence_json": json_text(micro_rows),
    "requires_context_review": "TRUE",
    "normalization_approved": "FALSE",
    "training_eligible": "FALSE",
}]


# ============================================================
# 6. Validation
# ============================================================

policy_counts = Counter(
    r["residue_specific_policy"]
    for r in rows
)

assert len(rows) == len(all_keys)

assert policy_counts[
    "GLYCOSYLATED_CANONICAL_ASN"
] == 76

assert policy_counts[
    "COMPOSITE_PRESERVE_POSITION"
] == 57

assert policy_counts[
    "LOCAL_GLN_CANDIDATE_ONLY"
] == 1

assert policy_counts[
    "LOCAL_PARENT_AGREEMENT_BASE_POLICY"
] == 224

assert len(position_rows) == 1

assert all(
    r["training_eligible"] == "FALSE"
    and r["normalization_approved"] == "FALSE"
    and r["allow_sequence_expansion"] == "FALSE"
    for r in rows + position_rows
)

changed = [
    r for r in rows
    if r["base_position_aligned_aa"]
    != r["residue_position_aligned_aa"]
]

print("\n===== RESIDUE POLICY COUNTS =====")

for policy, n in sorted(policy_counts.items()):
    print(policy, n)

print("\n===== RESIDUE AA CHANGES =====")
print("CHANGED_RESIDUE_POLICIES:", len(changed))

for r in changed:
    print(
        r["pdb_id"],
        r["label_asym_id"],
        r["label_seq_id"],
        r["raw_component_id"],
        r["base_position_aligned_aa"],
        "->",
        r["residue_position_aligned_aa"]
    )

print("\nPOSITION_EXCEPTIONS:", len(position_rows))


# ============================================================
# 7. Save candidate outputs
# ============================================================

residue_path = CHEM / (
    "01c_03b_02_residue_specific_policy_candidate.csv"
)

position_path = CHEM / (
    "01c_03b_02_position_exception_policy_candidate.csv"
)

summary_path = CHEM / (
    "01c_03b_02_residue_policy_summary.json"
)

for path in [
    residue_path, position_path, summary_path
]:
    assert not path.exists(), (
        f"OUTPUT ALREADY EXISTS: {path}"
    )

write_csv(residue_path, rows)
write_csv(position_path, position_rows)

summary = {
    "audit_version": VERSION,
    "generated_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "input_registry_freeze_sha256": freeze_hash,
    "upstream_summary_sha256": upstream_hashes,
    "grouped_parent_evidence_keys": len(grouped_index),
    "special_context_keys": len(context_index),
    "shared_evidence_keys": len(
        set(grouped_index) & set(context_index)
    ),
    "residue_specific_policy_keys": len(rows),
    "residue_specific_policy_counts": dict(
        sorted(policy_counts.items())
    ),
    "glycosylated_asn_positions": 76,
    "composite_component_entries": 57,
    "local_parent_candidate_entries": 1,
    "single_parent_agreement_entries": 224,
    "residue_aa_changes_from_base": len(changed),
    "position_exception_count": len(position_rows),
    "residue_specific_policy_candidate_complete": True,
    "position_exception_policy_candidate_complete": True,
    "normalization_policy_frozen": False,
    "residue_normalization_complete": False,
    "biological_precursor_verified": False,
    "new_training_approvals": 0,
    "output_sha256": {
        residue_path.name: sha256(residue_path),
        position_path.name: sha256(position_path),
    },
}

summary_path.write_text(
    json.dumps(
        summary, indent=2, ensure_ascii=False
    ) + "\n",
    encoding="utf-8"
)

print("\n===== RESIDUE POLICY SUMMARY =====")

print(json.dumps(
    summary, indent=2, ensure_ascii=False
))

print("\nV3_01C_03B_02_RESIDUE_POLICY_FINISHED")
