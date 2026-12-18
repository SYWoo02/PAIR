import os
import csv
import json
import hashlib

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

CHEM = Path(os.environ["CHEM"])
REG = Path(os.environ["REG"])

VERSION = "V3-01C-3B"

# ============================================================
# 1. Utility
# ============================================================

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows, fields):
    with path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)


def clean(value):
    value = str(value).strip()

    if value in {"", ".", "?"}:
        return ""

    return value


def parent_tokens(value):
    return [
        x.strip().upper()
        for x in clean(value).split(",")
        if x.strip()
    ]


# ============================================================
# 2. Upstream integrity
# ============================================================

freeze_path = REG / "00f_input_registry_freeze.json"
freeze_hash = sha256(freeze_path)

assert freeze_hash == (
    "e22f37122d7881c46e3eb991ebcdf7590"
    "ffe537394640d9584b5c576aacf967e"
), "INPUT REGISTRY FREEZE HASH MISMATCH"

summary_names = [
    "01a_ccd_reference_summary.json",
    "01b_component_inventory_summary.json",
    "01c_01_grouped_parent_summary.json",
    "01c_02_context_summary.json",
]

upstream_hashes = {}

for name in summary_names:
    path = CHEM / name
    summary = read_json(path)

    hashes = summary["output_sha256"]

    assert isinstance(hashes, dict) and hashes

    for filename, expected in hashes.items():
        target = CHEM / filename

        assert sha256(target) == expected, (
            f"HASH MISMATCH: {filename}"
        )

    upstream_hashes[name] = sha256(path)

context_summary = read_json(
    CHEM / "01c_02_context_summary.json"
)

assert context_summary[
    "special_component_context_audit_complete"
] is True

assert context_summary[
    "multiple_parent_coverage_pass"
] is True

assert context_summary[
    "microheterogeneity_coverage_pass"
] is True

assert context_summary[
    "new_training_approvals"
] == 0

print("UPSTREAM_HASH_AUDIT_PASS")


# ============================================================
# 3. Load component inventory
# ============================================================

ccd_rows = read_csv(
    CHEM / "01a_ccd_component_registry.csv"
)

usage = read_csv(
    CHEM / "01b_component_usage_inventory.csv"
)

noncanonical = read_csv(
    CHEM / "01b_noncanonical_component_inventory.csv"
)

ccd = {
    r["component_id"].upper(): r
    for r in ccd_rows
}

usage_ids = {
    r["raw_component_id"].upper()
    for r in usage
}

noncanonical_ids = {
    r["raw_component_id"].upper()
    for r in noncanonical
}

assert len(ccd) == len(ccd_rows)

assert len(usage) == len(usage_ids) == 83

assert len(noncanonical) == len(
    noncanonical_ids
) == 63

assert usage_ids <= set(ccd)

AA20 = {
    "ALA": "A", "ARG": "R",
    "ASN": "N", "ASP": "D",
    "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}

AA_ALPHABET = set(AA20.values()) | {"X"}

assert usage_ids - noncanonical_ids == set(AA20)


# ============================================================
# 4. Explicit noncanonical policy classes
# ============================================================

GROUPS = {

    "MODIFIED_PARENT_PROXY": {
        "MSE", "MLY", "SEP", "TPO",
        "P1L", "YCM", "CSD", "CSO",
        "HIC", "TYS", "TY5", "PF5",
        "4PH", "NLE", "HRG", "ABA",
    },

    "COMPOSITE_COMPONENT": {
        "CRO", "CH6", "CR2", "GYS",
        "CRQ", "NRQ", "QYG",
    },

    "UNKNOWN_IDENTITY": {
        "UNK",
    },

    "D_AMINO_ACID": {
        "DAL", "DAR", "DLE", "DPN",
        "DPR", "DSN", "DTR", "4J2",
    },

    "NONSTANDARD_BACKBONE": {
        "B3A", "A1MF6", "GGL",
        "AIB", "2ML", "SAR",
        "MLE", "MVA", "BMT",
    },

    "TERMINAL_MODIFICATION": {
        "FC0", "N7P", "LPD",
        "PCA", "A1D5B",
    },

    "TERMINAL_CAP_CANDIDATE": {
        "ACE", "NH2",
    },

    "NONPOLYMER_COMPONENT": {
        "0QE", "DKA", "MPT", "NIT",
    },

    "LOCAL_PARENT_CANDIDATE": {
        "6E4",
    },

    "SPECIAL_PARENT_REVIEW": {
        "A1A7R", "A1CM8", "A1CM9",
        "A1D5E", "A1EUR",
        "AR7", "LE1", "U2X",
    },

    "KNOWN_NONSTANDARD": {
        "004", "XCP",
    },
}

assigned = [
    comp
    for group in GROUPS.values()
    for comp in group
]

duplicates = [
    comp
    for comp, n in Counter(assigned).items()
    if n > 1
]

missing = noncanonical_ids - set(assigned)
extra = set(assigned) - noncanonical_ids

print("===== POLICY COVERAGE =====")
print("EXPECTED_NONCANONICAL:", len(noncanonical_ids))
print("ASSIGNED_NONCANONICAL:", len(assigned))
print("DUPLICATES:", duplicates)
print("MISSING:", sorted(missing))
print("EXTRA:", sorted(extra))

assert not duplicates
assert not missing
assert not extra

policy_lookup = {
    comp: group
    for group, components in GROUPS.items()
    for comp in components
}


# ============================================================
# 5. Construct component policy
# ============================================================

rows = []

for u in sorted(
    usage,
    key=lambda r: r["raw_component_id"]
):
    comp = u["raw_component_id"].upper()
    c = ccd[comp]

    parents = parent_tokens(
        c["parent_component_id_raw"]
    )

    ccd_aa = clean(
        c["one_letter_code_raw"]
    ).upper()

    parent_aa = ""

    if len(parents) == 1:
        parent_aa = AA20.get(parents[0], "")

    policy = policy_lookup.get(
        comp, "CANONICAL"
    )

    aa = "X"
    identity = "KNOWN_NONCANONICAL"
    backbone = "REVIEW_REQUIRED"
    stereo = "NOT_INDEPENDENTLY_VALIDATED"
    evidence = "CCD_COMPONENT_DEFINITION"
    review = True

    if policy == "CANONICAL":

        assert comp in AA20

        aa = AA20[comp]

        assert ccd_aa == aa

        parent_aa = aa
        identity = "CANONICAL"
        backbone = "CANONICAL_REFERENCE"
        stereo = (
            "ACHIRAL" if comp == "GLY"
            else "L_REFERENCE"
        )
        evidence = "CANONICAL_COMPONENT"
        review = False

    elif policy == "MODIFIED_PARENT_PROXY":

        assert len(parents) == 1
        assert parent_aa in AA20.values()
        assert ccd_aa == parent_aa

        aa = parent_aa

        identity = "KNOWN_MODIFIED_COMPONENT"
        backbone = "ALPHA_BACKBONE_CANDIDATE"
        evidence = "CCD_SINGLE_PARENT"

        # Component-level proxy only.
        # Actual residue chemistry remains unchanged.

    elif policy == "COMPOSITE_COMPONENT":

        assert len(parents) > 1

        identity = "KNOWN_COMPOSITE_COMPONENT"
        backbone = "COMPOSITE"
        evidence = "CCD_MULTIPLE_PARENTS"

    elif policy == "UNKNOWN_IDENTITY":

        identity = "UNKNOWN_IDENTITY"
        backbone = "UNKNOWN"
        evidence = "NO_RESOLVED_IDENTITY"

    elif policy == "D_AMINO_ACID":

        assert "D-PEPTIDE" in (
            c["component_type"].upper()
        )

        identity = "KNOWN_D_COMPONENT"
        stereo = "D_REFERENCE"

    elif policy == "NONSTANDARD_BACKBONE":

        backbone = "NONSTANDARD_OR_MODIFIED"

    elif policy == "TERMINAL_MODIFICATION":

        backbone = "TERMINAL_CONTEXT_REVIEW"

    elif policy == "TERMINAL_CAP_CANDIDATE":

        identity = "KNOWN_CAP_CANDIDATE"
        backbone = "NON_AMINO_ACID"

    elif policy == "NONPOLYMER_COMPONENT":

        assert c["component_type"].upper() == (
            "NON-POLYMER"
        )

        identity = "KNOWN_NONPOLYMER"
        backbone = "NON_AMINO_ACID"

    elif policy == "LOCAL_PARENT_CANDIDATE":

        # Local evidence must be applied by residue key,
        # not globally by component ID.

        evidence = "RESIDUE_SPECIFIC_EVIDENCE_REQUIRED"

    elif policy == "SPECIAL_PARENT_REVIEW":

        evidence = "CCD_PARENT_CANDIDATE"

    assert aa in AA_ALPHABET

    ccd_proxy = (
        ccd_aa
        if ccd_aa in AA20.values()
        else ""
    )

    rows.append({
        "raw_component_id": comp,
        "component_name": c["name"],
        "ccd_component_type": c["component_type"],
        "ccd_parent_raw": c["parent_component_id_raw"],
        "ccd_parent_tokens": "|".join(parents),
        "ccd_one_letter_code_raw": (
            c["one_letter_code_raw"]
        ),
        "ccd_single_aa_proxy": ccd_proxy,
        "normalization_class": policy,
        "position_aligned_aa": aa,
        "parent_aa_candidate": parent_aa,
        "identity_status": identity,
        "backbone_status": backbone,
        "stereochemistry_status": stereo,
        "parent_evidence_source": evidence,
        "requires_context_review": (
            str(review).upper()
        ),
        "preserve_raw_component": "TRUE",
        "preserve_polymer_position": "TRUE",
        "allow_sequence_expansion": "FALSE",
        "biological_precursor_verified": "FALSE",
        "normalization_approved": "FALSE",
        "training_eligible": "FALSE",
        "chain_component_entries": (
            u["chain_component_entries"]
        ),
        "atom_site_component_entries": (
            u["atom_site_component_entries"]
        ),
    })


# ============================================================
# 6. Validation
# ============================================================

assert len(rows) == 83

assert len({
    r["raw_component_id"]
    for r in rows
}) == 83

assert all(
    r["position_aligned_aa"] in AA_ALPHABET
    for r in rows
)

assert all(
    r["preserve_polymer_position"] == "TRUE"
    for r in rows
)

assert all(
    r["allow_sequence_expansion"] == "FALSE"
    for r in rows
)

assert all(
    r["training_eligible"] == "FALSE"
    for r in rows
)

assert all(
    r["normalization_approved"] == "FALSE"
    for r in rows
)

policy_by_comp = {
    r["raw_component_id"]: r
    for r in rows
}

for comp in GROUPS["COMPOSITE_COMPONENT"]:
    assert policy_by_comp[comp][
        "position_aligned_aa"
    ] == "X"

assert policy_by_comp["UNK"][
    "position_aligned_aa"
] == "X"

assert policy_by_comp["MSE"][
    "position_aligned_aa"
] == "M"

assert policy_by_comp["MLY"][
    "position_aligned_aa"
] == "K"

assert policy_by_comp["ASN"][
    "position_aligned_aa"
] == "N"

noncanonical_rows = [
    r for r in rows
    if r["raw_component_id"] not in AA20
]

assert sum(
    int(r["chain_component_entries"])
    for r in noncanonical_rows
) == 3056

assert sum(
    int(r["chain_component_entries"])
    for r in rows
) == 2857331


# ============================================================
# 7. Save candidate policy
# ============================================================

policy_path = CHEM / (
    "01c_03b_component_policy_candidate.csv"
)

summary_path = CHEM / (
    "01c_03b_component_policy_summary.json"
)

# Prevent accidental overwrite.

for path in [policy_path, summary_path]:
    assert not path.exists(), (
        f"OUTPUT ALREADY EXISTS: {path}"
    )

write_csv(
    policy_path,
    rows,
    list(rows[0])
)

class_counts = Counter(
    r["normalization_class"]
    for r in rows
)

class_entry_counts = Counter()

for r in rows:
    class_entry_counts[
        r["normalization_class"]
    ] += int(r["chain_component_entries"])

summary = {
    "audit_version": VERSION,
    "generated_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "input_registry_freeze_sha256": freeze_hash,
    "upstream_summary_sha256": upstream_hashes,
    "total_components": len(rows),
    "canonical_components": 20,
    "noncanonical_components": 63,
    "policy_class_counts": dict(
        sorted(class_counts.items())
    ),
    "policy_class_chain_entry_counts": dict(
        sorted(class_entry_counts.items())
    ),
    "total_chain_component_entries": sum(
        int(r["chain_component_entries"])
        for r in rows
    ),
    "noncanonical_x_entries": sum(
        int(r["chain_component_entries"])
        for r in noncanonical_rows
        if r["position_aligned_aa"] == "X"
    ),
    "noncanonical_proxy_entries": sum(
        int(r["chain_component_entries"])
        for r in noncanonical_rows
        if r["position_aligned_aa"] != "X"
    ),
    "component_policy_candidate_complete": True,
    "residue_specific_policy_complete": False,
    "position_exception_policy_complete": False,
    "normalization_policy_frozen": False,
    "residue_normalization_complete": False,
    "new_training_approvals": 0,
    "output_sha256": {
        policy_path.name: sha256(policy_path)
    },
}

summary_path.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    ) + "\n",
    encoding="utf-8"
)

print("\n===== COMPONENT POLICY SUMMARY =====")

print(json.dumps(
    summary,
    indent=2,
    ensure_ascii=False
))

print("\nV3_01C_03B_COMPONENT_POLICY_FINISHED")
