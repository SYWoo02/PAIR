import os
import sys
import csv
import json
import hashlib

from pathlib import Path
from collections import Counter


ROOT = Path(os.environ["ROOT"])
V3 = Path(os.environ["V3"])
REG = Path(os.environ["REG"])
CHEM = Path(os.environ["CHEM"])

sys.path.insert(
    0, str(V3 / "scripts/lib")
)

from polymer_position_extractor import (
    load_verified_cif,
    extract_polymer_positions,
)


PILOT = [
    "2p42", "7s2s", "9pzz", "6o24",
    "7n9u", "3g9a", "3ogo", "3rjq",
    "5ivn", "8xiq", "7a5v", "3k1k",
    "9bt8",
]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def verify_hash(path, expected):

    actual = sha256(path)

    require(
        actual == expected,
        f"HASH_MISMATCH: {path}\n"
        f"EXPECTED: {expected}\n"
        f"ACTUAL:   {actual}"
    )


def load_index(path):

    result = {}

    with path.open(
        encoding="utf-8", newline=""
    ) as f:

        for row in csv.DictReader(f):

            key = row["pdb_id"]

            require(
                key not in result,
                f"DUPLICATE_PDB_ID: {key}"
            )

            result[key] = row

    return result


# ==========================================
# 1. Input hash verification
# ==========================================

verify_hash(
    REG / "00f_input_registry_freeze.json",
    "e22f37122d7881c46e3eb991ebcdf7590ffe537394640d9584b5c576aacf967e"
)

verify_hash(
    CHEM / "01c_03_policy_freeze.json",
    "0cf1773e868f62cb4e0a9b396b31e69ece8f4aa2cf76856083a1a5cc4fdeb3fd"
)

verify_hash(
    REG / "00f_structure_registry.csv",
    "413c2932e8bb05fc51ef797acf78aafdaf942cc62aac76ae59067e48324a12c2"
)

verify_hash(
    CHEM / "01b_structure_component_manifest.csv",
    "d8c24e1ebfb6c0ccd3d5403921b4c3bebad9291c9ce309a47f393fab76dd8f7a"
)

verify_hash(
    V3 / "scripts/lib/frozen_policy_resolver.py",
    "bd9d90ac1d55cfe3522c199089542bec8658cea6aa88b93c120fcef4d09909ff"
)

print("PINNED_INPUT_HASH_AUDIT_PASS")


# ==========================================
# 2. Load frozen input inventory
# ==========================================

structures = load_index(
    REG / "00f_structure_registry.csv"
)

inventory = load_index(
    CHEM / "01b_structure_component_manifest.csv"
)

require(
    len(structures) == len(inventory) == 1930,
    "REGISTRY_COUNT_MISMATCH"
)

require(
    set(structures) == set(inventory),
    "REGISTRY_KEY_MISMATCH"
)


# ==========================================
# 3. Inventory comparison fields
# ==========================================

comparison_fields = [
    "protein_entity_count",
    "protein_chain_count",
    "entity_polymer_positions",
    "entity_component_entries",
    "chain_polymer_positions",
    "chain_component_entries",
    "atom_site_positions",
    "atom_site_component_entries",
    "unnumbered_protein_atom_rows",
    "entity_multi_component_positions",
    "chain_multi_component_positions",
]


totals = Counter()
errors = []
all_records = {}

print("\n===== PILOT EXTRACTION AUDIT =====")

for pdb_id in PILOT:

    try:

        structure = structures[pdb_id]
        inv = inventory[pdb_id]

        path = Path(
            structure["selected_structure_path"]
        )

        if not path.is_absolute():
            path = ROOT / path

        cif = load_verified_cif(
            path,
            structure["content_sha256"]
        )

        records, summary = extract_polymer_positions(
            pdb_id, cif
        )

        for field in comparison_fields:

            actual = summary[field]
            expected = int(inv[field])

            require(
                actual == expected,
                f"INVENTORY_MISMATCH: "
                f"{pdb_id}:{field}:"
                f"expected={expected}:actual={actual}"
            )

        for record in records:

            key = (
                record["pdb_id"],
                record["label_asym_id"],
                record["label_seq_id"],
            )

            require(
                key not in all_records,
                f"DUPLICATE_POSITION_KEY: {key}"
            )

            all_records[key] = record

        totals["structures"] += 1

        for field, value in summary.items():

            if type(value) is int:
                totals[field] += value

        print(
            pdb_id,
            "| CHAINS:", summary["protein_chain_count"],
            "| POSITIONS:", summary["chain_polymer_positions"],
            "| COMPONENTS:", summary["chain_component_entries"],
            "| OBSERVED:", summary["atom_site_positions"],
            "| ABSENT:", summary["absent_polymer_positions"],
            "| MULTI:", summary["chain_multi_component_positions"],
            "| STATUS: PASS"
        )

    except Exception as exc:

        errors.append({
            "pdb_id": pdb_id,
            "error": str(exc),
        })

        print(
            pdb_id,
            "| STATUS: ERROR",
            "| REASON:", exc
        )


print("\n===== EXTRACTION TOTALS =====")

for field, value in totals.items():
    print(field.upper() + ":", value)

print("ERROR_COUNT:", len(errors))

for error in errors:
    print("ERROR:", error)

require(
    not errors,
    "PILOT_EXTRACTION_AUDIT_FAILED"
)


# ==========================================
# 4. Expected pilot totals
# ==========================================

expected_totals = {
    "structures": 13,
    "protein_chain_count": 54,
    "chain_polymer_positions": 10216,
    "chain_component_entries": 10217,
    "atom_site_positions": 8287,
    "absent_polymer_positions": 1929,
    "chain_multi_component_positions": 1,
    "unmatched_atom_positions": 0,
    "unmatched_atom_components": 0,
}

for field, expected in expected_totals.items():

    require(
        totals[field] == expected,
        f"PILOT_TOTAL_MISMATCH: {field}:"
        f"expected={expected}:actual={totals[field]}"
    )

print("PILOT_EXPECTED_TOTALS_PASS")


# ==========================================
# 5. Microheterogeneity validation
# ==========================================

micro = all_records[
    ("7a5v", "A", "334")
]

require(
    micro["raw_components"] == ["LYS", "THR"],
    "MICROHETEROGENEITY_COMPONENT_LOSS"
)

require(
    micro["component_alternative_count"] == 2,
    "MICROHETEROGENEITY_COUNT_MISMATCH"
)

require(
    micro["component_atom_site_counts"] == {
        "LYS": 9,
        "THR": 7,
    },
    "MICROHETEROGENEITY_ATOM_COUNT_MISMATCH"
)

print("\n===== MICROHETEROGENEITY =====")
print(json.dumps(micro, indent=2))
print("MICROHETEROGENEITY_PRESERVATION_PASS")


# ==========================================
# 6. Missing coordinate cases
# ==========================================

print("\n===== ABSENT NONCANONICAL COMPONENTS =====")

absent_targets = Counter()

for record in all_records.values():

    for comp, count in (
        record["component_atom_site_counts"].items()
    ):

        if comp in {"UNK", "MSE", "SEP", "TPO"} and count == 0:

            absent_targets[comp] += 1

            print(
                record["pdb_id"],
                record["label_asym_id"],
                record["label_seq_id"],
                comp,
                "| POSITION_OBSERVED:",
                record["numbered_atom_site_present"],
                "| COMPONENT_ATOM_ROWS:", count
            )

for comp in ["UNK", "MSE", "SEP", "TPO"]:

    require(
        absent_targets[comp] > 0,
        f"MISSING_PILOT_TEST_BRANCH: {comp}"
    )

print(
    "ABSENT_COMPONENT_COUNTS:",
    dict(absent_targets)
)

print("ABSENT_POSITION_PRESERVATION_PASS")


# ==========================================
# 7. Final summary
# ==========================================

summary = {
    "audit_version": "V3-01D-2B-2A",

    "extractor_module_sha256": sha256(
        V3 / "scripts/lib/polymer_position_extractor.py"
    ),

    "pilot_structure_count": len(PILOT),
    "extraction_totals": dict(totals),

    "absent_target_component_counts":
        dict(absent_targets),

    "inventory_consistency_pass": True,
    "polymer_extraction_audit_pass": True,

    "sequence_projection_applied": False,
    "registry_construction_complete": False,
    "residue_normalization_complete": False,
    "coordinate_validation_complete": False,
    "new_training_approvals": 0,
}

print("\n===== POLYMER EXTRACTION AUDIT SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\nPOLYMER_POSITION_EXTRACTION_AUDIT_PASS")
print("V3_01D_02B_02A_POLYMER_EXTRACTION_FINISHED")
