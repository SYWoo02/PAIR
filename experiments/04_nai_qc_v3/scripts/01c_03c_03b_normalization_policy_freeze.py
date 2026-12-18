import os
import csv
import json
import hashlib
import subprocess
import sys
import tempfile

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

V3 = Path(os.environ["V3"])
REG = Path(os.environ["REG"])
CHEM = Path(os.environ["CHEM"])

VERSION = "V3-01C-3C-3B"

NOW = datetime.now(timezone.utc).isoformat()


# ============================================================
# 1. Utilities
# ============================================================

def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def read_csv(path):
    with path.open(
        newline="", encoding="utf-8"
    ) as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_csv(path, rows):

    assert rows

    with path.open(
        "x", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):

    with path.open("x", encoding="utf-8") as f:

        json.dump(
            obj,
            f,
            indent=2,
            ensure_ascii=False
        )

        f.write("\n")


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
# 2. Pin validated candidate policy files
# ============================================================

expected_hashes = {
    "01c_03b_component_policy_candidate.csv":
        "24d0dbcd4945c2d8d8313a551c522f2ff"
        "1269f66b40f40ca40fb0bd537389eb6",

    "01c_03b_02_residue_specific_policy_candidate.csv":
        "c85fac2562eb6b410444d65c65e424960"
        "2ecf44756bafaf2df32293379962aad",

    "01c_03c_02b_02_chemical_adjudication.csv":
        "b590a1ffeb5d61f4d546f29138e4dc07"
        "cf0b3b167dd84797a847aec10fa745b2",

    "01c_03b_02_position_exception_policy_candidate.csv":
        "a5e959c29f59497adb3fc2576e7a23f85"
        "1e96504ac3fb917edb9d7bee91fe54c",
}

for name, expected in expected_hashes.items():

    assert sha256(CHEM / name) == expected, name

print("PINNED_CANDIDATE_HASH_AUDIT_PASS")


# ============================================================
# 3. Re-run integrated preflight
# ============================================================

preflight_script = V3 / "scripts" / (
    "01c_03c_03a_integrated_policy_validation.py"
)

assert preflight_script.is_file()

preflight_hash = sha256(preflight_script)

run = subprocess.run(
    [sys.executable, "-u", str(preflight_script)],
    capture_output=True,
    text=True,
)

if run.returncode != 0:

    print(run.stdout)
    print(run.stderr)

    raise RuntimeError("INTEGRATED_PREFLIGHT_FAILED")

assert sha256(preflight_script) == preflight_hash

assert (
    "V3_01C_03C_03A_PREFLIGHT_FINISHED"
    in run.stdout
)

marker = (
    "===== INTEGRATED POLICY PREFLIGHT SUMMARY ====="
)

assert marker in run.stdout

summary_text = run.stdout.split(marker, 1)[1]

preflight, _ = json.JSONDecoder().raw_decode(
    summary_text.lstrip()
)

assert preflight[
    "integrated_policy_preflight_pass"
] is True

assert preflight[
    "policy_file_sha256"
] == expected_hashes

assert preflight[
    "integrated_residue_policy_keys"
] == 608

assert preflight[
    "new_training_approvals"
] == 0

print("INTEGRATED_PREFLIGHT_REVALIDATION_PASS")


# ============================================================
# 4. Verify upstream provenance
# ============================================================

freeze_path = REG / "00f_input_registry_freeze.json"

freeze_hash = sha256(freeze_path)

assert freeze_hash == (
    "e22f37122d7881c46e3eb991ebcdf7590"
    "ffe537394640d9584b5c576aacf967e"
)

input_freeze = read_json(freeze_path)

for group in ("input_files", "output_files"):

    for name, expected in input_freeze[group].items():

        assert sha256(Path(name)) == expected, name


upstream_hashes = {}

def verify_summary(name, expected=None):

    path = CHEM / name
    actual = sha256(path)

    if expected is not None:
        assert actual == expected, name

    if name in upstream_hashes:

        assert upstream_hashes[name] == actual
        return

    upstream_hashes[name] = actual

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


verify_summary(
    "01c_03c_02b_02_chemical_adjudication_summary.json"
)

assert len(upstream_hashes) == 9

print("UPSTREAM_SUMMARIES_VERIFIED:", len(upstream_hashes))


# ============================================================
# 5. Load candidate policies
# ============================================================

component_rows = read_csv(
    CHEM / "01c_03b_component_policy_candidate.csv"
)

residue_rows = read_csv(
    CHEM / "01c_03b_02_residue_specific_policy_candidate.csv"
)

adjudication_rows = read_csv(
    CHEM / "01c_03c_02b_02_chemical_adjudication.csv"
)

position_rows = read_csv(
    CHEM / "01c_03b_02_position_exception_policy_candidate.csv"
)

component = {
    r["raw_component_id"]: r
    for r in component_rows
}

assert len(component_rows) == len(component) == 83
assert len(residue_rows) == 491
assert len(adjudication_rows) == 117
assert len(position_rows) == 1

for rows in (
    component_rows,
    residue_rows,
    adjudication_rows,
    position_rows,
):

    assert all(
        r["training_eligible"] == "FALSE"
        for r in rows
    )


# ============================================================
# 6. Freeze component default policies
# ============================================================

frozen_component_rows = []

for comp, r in sorted(component.items()):

    assert r["preserve_raw_component"] == "TRUE"
    assert r["preserve_polymer_position"] == "TRUE"
    assert r["allow_sequence_expansion"] == "FALSE"

    frozen_component_rows.append({
        **r,
        "policy_version": VERSION,
        "policy_status": "FROZEN",
        "sequence_projection_rule_frozen": "TRUE",
        "chemical_identity_verified": "FALSE",
    })

print("COMPONENT_POLICIES_PREPARED:", 83)


# ============================================================
# 7. Integrate residue-specific policies
# ============================================================

integrated = []

def integrate_row(r, source):

    comp = r["raw_component_id"]
    base = component[comp]

    assert r["base_position_aligned_aa"] == (
        base["position_aligned_aa"]
    )

    assert r["preserve_polymer_position"] == "TRUE"
    assert r["allow_sequence_expansion"] == "FALSE"

    if source == "EXISTING_RESIDUE_POLICY":

        aa = r["residue_position_aligned_aa"]

        normalization_class = r[
            "component_policy_class"
        ]

        decision = r["residue_specific_policy"]

        modification_status = r["modification_status"]

        parent_evidence_status = r[
            "parent_evidence_status"
        ]

        chemical_subtype = ""

        atom_site_status = "PENDING_REGISTRY_VALIDATION"

        observed_node_status = "PENDING_STRUCTURAL_QC"

        requires_context_review = r[
            "requires_context_review"
        ]

        assert r["preserve_raw_component"] == "TRUE"

    else:

        aa = r["adjudicated_position_aligned_aa"]

        normalization_class = r[
            "adjudicated_normalization_class"
        ]

        decision = r["adjudication_decision"]

        modification_status = "SEE_SOURCE_EVIDENCE"

        parent_evidence_status = "SEE_SOURCE_EVIDENCE"

        chemical_subtype = r["chemical_subtype"]

        atom_site_status = r["atom_site_status"]

        observed_node_status = r["observed_node_status"]

        requires_context_review = base[
            "requires_context_review"
        ]

        assert r["preserve_raw_chemistry"] == "TRUE"

    assert aa in set("ACDEFGHIKLMNPQRSTVWYX")
    assert len(aa) == 1

    return {
        "pdb_id": r["pdb_id"].lower(),
        "entity_id": r["entity_id"],
        "label_asym_id": r["label_asym_id"],
        "label_seq_id": r["label_seq_id"],
        "raw_component_id": comp,

        "policy_source": source,
        "base_normalization_class":
            base["normalization_class"],
        "residue_normalization_class":
            normalization_class,

        "base_position_aligned_aa":
            base["position_aligned_aa"],
        "residue_position_aligned_aa": aa,

        "parent_aa_candidate":
            r["parent_aa_candidate"],

        "chemical_subtype": chemical_subtype,

        "chemical_subtype_status": (
            "PROVISIONAL_CONTEXT_CLASSIFICATION"
            if chemical_subtype
            else "NOT_ASSIGNED"
        ),

        "residue_policy_decision": decision,

        "modification_status": modification_status,
        "parent_evidence_status": parent_evidence_status,

        "atom_site_status": atom_site_status,
        "observed_node_status": observed_node_status,

        "requires_context_review":
            requires_context_review,

        "source_policy_record_json": json.dumps(
            r, ensure_ascii=False, sort_keys=True
        ),

        "preserve_raw_component": "TRUE",
        "preserve_polymer_position": "TRUE",
        "allow_sequence_expansion": "FALSE",

        "biological_precursor_verified": "FALSE",
        "backbone_geometry_verified": "FALSE",
        "atom_bond_topology_verified": "FALSE",

        "normalization_approved": "FALSE",
        "training_eligible": "FALSE",

        "policy_version": VERSION,
        "policy_status": "FROZEN",
        "sequence_projection_rule_frozen": "TRUE",
    }


for r in residue_rows:

    integrated.append(
        integrate_row(r, "EXISTING_RESIDUE_POLICY")
    )

for r in adjudication_rows:

    integrated.append(
        integrate_row(r, "CHEMICAL_ADJUDICATION")
    )

integrated.sort(key=residue_key)

residue = {
    residue_key(r): r
    for r in integrated
}

assert len(integrated) == len(residue) == 608

assert set(residue) == (
    {residue_key(r) for r in residue_rows}
    |
    {residue_key(r) for r in adjudication_rows}
)

print("INTEGRATED_RESIDUE_POLICIES_PREPARED:", 608)


# ============================================================
# 8. Freeze position exception policy
# ============================================================

frozen_position_rows = []

for r in position_rows:

    assert r["preserve_all_alternatives"] == "TRUE"
    assert r["alternative_selection"] == "NONE"
    assert r["allow_sequence_expansion"] == "FALSE"

    frozen_position_rows.append({
        **r,
        "policy_version": VERSION,
        "policy_status": "FROZEN",
        "sequence_projection_rule_frozen": "TRUE",
    })

position = {
    position_key(r): r
    for r in frozen_position_rows
}

assert len(position) == 1

print("POSITION_EXCEPTION_POLICIES_PREPARED:", 1)


# ============================================================
# 9. Validate final effective projection
# ============================================================

def resolve_aa(k):

    pk = k[:3]

    if pk in position:

        return (
            position[pk]["position_aligned_aa"],
            "POSITION_EXCEPTION",
        )

    if k in residue:

        return (
            residue[k]["residue_position_aligned_aa"],
            "RESIDUE_SPECIFIC",
        )

    return (
        component[k[3]]["position_aligned_aa"],
        "COMPONENT_DEFAULT",
    )


expected_tests = {
    ("7a5v", "A", "334", "LYS"): "X",
    ("7a5v", "A", "334", "THR"): "X",
    ("8xiq", "F", "2", "FC0"): "X",
    ("5ivn", "B", "12", "6E4"): "X",
    ("test", "A", "1", "MSE"): "M",
    ("test", "A", "2", "UNK"): "X",
}

for k, expected in expected_tests.items():

    aa, source = resolve_aa(k)

    assert aa == expected, k

    print(k, "->", aa, "|", source)


projection_counts = Counter()
projection_changes = []

for k in sorted(residue):

    aa, source = resolve_aa(k)

    projection_counts[aa] += 1

    if aa != component[k[3]]["position_aligned_aa"]:

        projection_changes.append(k)

assert set(projection_changes) == {
    ("7a5v", "A", "334", "LYS"),
    ("7a5v", "A", "334", "THR"),
}

expected_projection_counts = {
    "A": 1,
    "C": 41,
    "F": 2,
    "H": 4,
    "K": 6,
    "L": 9,
    "M": 115,
    "N": 76,
    "R": 1,
    "S": 50,
    "T": 28,
    "X": 269,
    "Y": 6,
}

assert projection_counts == Counter(
    expected_projection_counts
)

assert sum(projection_counts.values()) == 608

print("FINAL_EFFECTIVE_PROJECTION_VALIDATION_PASS")


# ============================================================
# 10. Representation policy
# ============================================================

representation = {
    "policy_version": VERSION,
    "generated_utc": NOW,

    "representation_policy": (
        "SEPARATE_POSITION_ALIGNED_SEQUENCE"
        "_AND_RAW_CHEMICAL_REPRESENTATION"
    ),

    "position_aligned_sequence": {
        "enabled": True,
        "alphabet": "ACDEFGHIKLMNPQRSTVWYX",
        "characters_per_polymer_position": 1,
        "preserve_all_polymer_positions": True,
        "allow_position_deletion": False,
        "allow_sequence_expansion": False,
        "allow_parent_proxy": True,
        "parent_proxy_requires_frozen_policy": True,
        "unknown_identity_symbol": "X",
        "composite_component_symbol": "X",
        "ambiguous_microheterogeneity_symbol": "X",
        "preserve_missing_coordinate_positions": True,
        "biological_precursor_reconstruction": False,
        "is_verified_biological_sequence": False,
    },

    "raw_chemical_representation": {
        "enabled": True,
        "preserve_raw_component_ids": True,
        "preserve_component_alternatives": True,
        "preserve_ccd_parent_evidence": True,
        "preserve_local_modification_evidence": True,
        "preserve_author_mapping": True,
        "preserve_deposited_canonical_sequence": True,
        "preserve_atom_model_altloc_information": True,
        "overwrite_raw_identity_with_proxy": False,
    },

    "registry_keys": {
        "polymer_position_primary_key": [
            "pdb_id",
            "label_asym_id",
            "label_seq_id",
        ],
        "residue_component_primary_key": [
            "pdb_id",
            "label_asym_id",
            "label_seq_id",
            "raw_component_id",
        ],
        "relationship": "ONE_TO_MANY",
        "author_identifier_is_primary_key": False,
        "assembly_instance_key_required_later": True,
    },

    "sequence_projection_priority": [
        "POSITION_EXCEPTION",
        "RESIDUE_SPECIFIC",
        "COMPONENT_DEFAULT",
    ],

    "policy_resolution_constraints": {
        "position_override_scope": "SEQUENCE_PROJECTION_ONLY",
        "unknown_component_policy": "FAIL_AND_REVIEW",
        "unregistered_component_alternative": "FAIL_AND_REVIEW",
        "preserve_raw_chemistry_under_all_overrides": True,
    },

    "structural_availability_policy": {
        "sequence_identity_independent_of_atom_presence": True,
        "atom_site_presence_implies_valid_geometry": False,
        "numbered_atom_site_absence_implies_negative_label": False,
        "allow_observed_node_without_valid_coordinates": False,
        "coordinate_validation_required": True,
        "structural_qc_required": True,
    },

    "downstream_task": {
        "partner_conditioned_nanobody_paratope_prediction": True,
        "partner_conditioned_antigen_epitope_prediction": True,
        "missing_coordinates_are_automatic_negatives": False,
        "sequence_X_is_automatic_negative": False,
        "encoder_architecture_finalized": False,
        "feature_integration_finalized": False,
    },

    "scope": {
        "sequence_projection_policy_frozen": True,
        "chemical_subtypes_fully_verified": False,
        "atom_bond_topology_verified": False,
        "backbone_geometry_verified": False,
        "biological_precursor_verified": False,
        "residue_normalization_complete": False,
        "training_eligibility_approved": False,
    },
}

print("REPRESENTATION_POLICY_PREPARED")


# ============================================================
# 11. Output safety
# ============================================================

output_names = {
    "component":
        "01c_03_component_normalization_policy.csv",

    "residue":
        "01c_03_residue_specific_policy.csv",

    "position":
        "01c_03_position_exception_policy.csv",

    "representation":
        "01c_03_representation_policy.json",

    "summary":
        "01c_03_policy_validation_summary.json",

    "freeze":
        "01c_03_policy_freeze.json",
}

for name in output_names.values():

    assert not (CHEM / name).exists(), (
        f"OUTPUT ALREADY EXISTS: {name}"
    )


# ============================================================
# 12. Prepare and validate staged outputs
# ============================================================

with tempfile.TemporaryDirectory(
    prefix=".policy_freeze_",
    dir=CHEM,
) as tmp:

    stage = Path(tmp)

    write_csv(
        stage / output_names["component"],
        frozen_component_rows
    )

    write_csv(
        stage / output_names["residue"],
        integrated
    )

    write_csv(
        stage / output_names["position"],
        frozen_position_rows
    )

    write_json(
        stage / output_names["representation"],
        representation
    )

    assert read_csv(
        stage / output_names["component"]
    ) == frozen_component_rows

    assert read_csv(
        stage / output_names["residue"]
    ) == integrated

    assert read_csv(
        stage / output_names["position"]
    ) == frozen_position_rows

    assert read_json(
        stage / output_names["representation"]
    ) == representation

    # Verify source evidence survived serialization.
    for r in integrated:

        original = json.loads(
            r["source_policy_record_json"]
        )

        assert residue_key(original) == residue_key(r)

        assert original["training_eligible"] == "FALSE"

    for name, expected in expected_hashes.items():

        assert sha256(CHEM / name) == expected, name

    policy_hashes = {
        output_names[k]: sha256(
            stage / output_names[k]
        )
        for k in (
            "component",
            "residue",
            "position",
            "representation",
        )
    }

    summary = {
        "audit_version": VERSION,
        "generated_utc": NOW,

        "input_registry_freeze_sha256": freeze_hash,
        "upstream_summary_sha256": upstream_hashes,
        "candidate_policy_sha256": expected_hashes,
        "preflight_script_sha256": preflight_hash,

        "component_policy_count": 83,
        "residue_specific_policy_count": 608,
        "position_exception_count": 1,

        "residue_policy_source_counts": dict(Counter(
            r["policy_source"]
            for r in integrated
        )),

        "effective_projection_counts":
            dict(sorted(projection_counts.items())),

        "effective_component_projection_changes": 2,
        "effective_projection_change_positions": 1,

        "separate_representation_storage_required": True,
        "integrated_policy_validation_complete": True,
        "sequence_projection_policy_frozen": True,
        "normalization_policy_frozen": True,

        "chemical_policy_adjudication_complete": True,
        "chemical_subtypes_fully_verified": False,
        "atom_bond_topology_verified": False,
        "backbone_geometry_verified": False,
        "biological_precursor_verified": False,

        "residue_normalization_complete": False,
        "new_training_approvals": 0,

        "output_sha256": policy_hashes,
    }

    write_json(
        stage / output_names["summary"],
        summary
    )

    frozen_outputs = {
        **policy_hashes,

        output_names["summary"]: sha256(
            stage / output_names["summary"]
        ),
    }

    freeze = {
        "freeze_version": VERSION,
        "generated_utc": NOW,

        "freeze_scope": (
            "POSITION_ALIGNED_SEQUENCE_PROJECTION"
            "_AND_CHEMICAL_METADATA_POLICY"
        ),

        "input_registry_freeze_sha256": freeze_hash,

        "input_files": {
            str(freeze_path): freeze_hash,

            str(preflight_script): preflight_hash,

            **{
                str(CHEM / name): digest
                for name, digest in expected_hashes.items()
            },

            **{
                str(CHEM / name): digest
                for name, digest in upstream_hashes.items()
            },
        },

        "output_files": {
            str(CHEM / name): digest
            for name, digest in frozen_outputs.items()
        },

        "component_policy_count": 83,
        "residue_specific_policy_count": 608,
        "position_exception_count": 1,

        "normalization_policy_frozen": True,
        "residue_normalization_complete": False,
        "biological_precursor_verified": False,
        "training_eligibility_approved": False,
        "new_training_approvals": 0,
    }

    write_json(
        stage / output_names["freeze"],
        freeze
    )

    # Publish without overwriting existing outputs.
    # Freeze manifest is published last.
    published = []

    try:

        for name in output_names.values():

            target = CHEM / name

            os.link(stage / name, target)

            published.append(target)

        for name, expected in frozen_outputs.items():

            assert sha256(CHEM / name) == expected, name

    except BaseException:

        for path in reversed(published):
            path.unlink()

        raise


# ============================================================
# 13. Final report
# ============================================================

print("\n===== FINAL POLICY COUNTS =====")

print("COMPONENT_POLICIES:", 83)
print("RESIDUE_SPECIFIC_POLICIES:", 608)
print("POSITION_EXCEPTIONS:", 1)

print("\n===== POLICY FREEZE SUMMARY =====")

print(json.dumps(
    summary,
    indent=2,
    ensure_ascii=False
))

print("\nPOLICY_FREEZE_SHA256:", sha256(
    CHEM / output_names["freeze"]
))

print("NORMALIZATION_POLICY_FREEZE_PASS")
print("V3_01C_03C_03B_POLICY_FREEZE_FINISHED")
