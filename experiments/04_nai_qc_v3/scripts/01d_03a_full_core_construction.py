import os
import sys
import csv
import json
import gzip
import hashlib
import tempfile
import shutil

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone


ROOT = Path(os.environ["ROOT"])
V3 = Path(os.environ["V3"])
REG = Path(os.environ["REG"])
CHEM = Path(os.environ["CHEM"])

LIB = V3 / "scripts/lib"

sys.path.insert(0, str(LIB))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def verify_hash(path, expected):

    actual = sha256(path)

    require(
        actual == expected,
        f"HASH_MISMATCH: {path}\n"
        f"EXPECTED: {expected}\n"
        f"ACTUAL: {actual}"
    )


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def load_index(path):

    result = {}

    with Path(path).open(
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
# 1. Pinned input verification
# ==========================================

pinned_inputs = {
    CHEM / "01d_02c_integrated_pilot_validation_summary.json":
        "2821ee5f73c7d8446676bd04e20920daaf3dd883373468e81ee77da612181167",

    LIB / "core_registry_builder.py":
        "fd1c03eba03aa4b13148c2361e784aecc973ce70ec2ca3b8b20d98d1faee4509",

    V3 / "scripts/01d_02b_02b_core_pilot_construction.py":
        "68980e9875257d5b3a3733f97e477ec54002dfcb780cd09a33e13db5557f741a",

    REG / "00f_input_registry_freeze.json":
        "e22f37122d7881c46e3eb991ebcdf7590ffe537394640d9584b5c576aacf967e",

    CHEM / "01c_03_policy_freeze.json":
        "0cf1773e868f62cb4e0a9b396b31e69ece8f4aa2cf76856083a1a5cc4fdeb3fd",

    REG / "00f_structure_registry.csv":
        "413c2932e8bb05fc51ef797acf78aafdaf942cc62aac76ae59067e48324a12c2",

    CHEM / "01b_structure_component_manifest.csv":
        "d8c24e1ebfb6c0ccd3d5403921b4c3bebad9291c9ce309a47f393fab76dd8f7a",

    LIB / "frozen_policy_resolver.py":
        "bd9d90ac1d55cfe3522c199089542bec8658cea6aa88b93c120fcef4d09909ff",

    LIB / "polymer_position_extractor.py":
        "a1a46f74f551a768146d768d69564e231f7c24a8727a3396005cf014b413d274",
}

for path, expected in pinned_inputs.items():
    verify_hash(path, expected)

print("PINNED_INPUT_HASH_AUDIT_PASS")

pilot_validation = read_json(
    CHEM / "01d_02c_integrated_pilot_validation_summary.json"
)

require(
    pilot_validation[
        "independent_integrated_pilot_validation_complete"
    ] is True,
    "PILOT_VALIDATION_INCOMPLETE"
)

require(
    pilot_validation["new_training_approvals"] == 0,
    "UNEXPECTED_PILOT_TRAINING_APPROVAL"
)

for name, digest in pilot_validation[
    "verified_input_files"
].items():
    verify_hash(ROOT / name, digest)

print("INTEGRATED_PILOT_PROVENANCE_PASS")



from frozen_policy_resolver import FrozenPolicyResolver

from polymer_position_extractor import (
    load_verified_cif,
    extract_polymer_positions,
)

from core_registry_builder import (
    build_core_records,
    POSITION_FIELDS,
    CHEMICAL_FIELDS,
)


resolver = FrozenPolicyResolver(ROOT, CHEM)

structures = load_index(
    REG / "00f_structure_registry.csv"
)

inventory = load_index(
    CHEM / "01b_structure_component_manifest.csv"
)

require(
    len(structures) == len(inventory) == 1930,
    "INPUT_REGISTRY_COUNT_MISMATCH"
)

require(
    set(structures) == set(inventory),
    "INPUT_REGISTRY_KEY_MISMATCH"
)


FULL = sorted(structures)

require(
    len(FULL) == len(set(FULL)) == 1930,
    "INVALID_FULL_STRUCTURE_LIST"
)

require(
    all(
        row["validation_status"] == "PASS"
        for row in structures.values()
    ),
    "INVALID_STRUCTURE_REGISTRY_STATUS"
)

require(
    Counter(
        row["inventory_status"]
        for row in inventory.values()
    ) == Counter({"PASS": 1929, "REVIEW": 1}),
    "INVENTORY_STATUS_MISMATCH"
)

expected_residue_keys = set(resolver.residue)
expected_exception_keys = set(resolver.position)

require(
    len(expected_residue_keys) == 608,
    "FULL_RESIDUE_POLICY_COUNT_MISMATCH"
)

require(
    len(expected_exception_keys) == 1,
    "FULL_POSITION_EXCEPTION_COUNT_MISMATCH"
)

require(
    all(k[0] in structures for k in expected_residue_keys),
    "RESIDUE_POLICY_STRUCTURE_MISSING"
)

require(
    all(k[0] in structures for k in expected_exception_keys),
    "POSITION_EXCEPTION_STRUCTURE_MISSING"
)

print("FULL_STRUCTURE_SELECTION_PASS")



# ==========================================
# 2. Output initialization
# ==========================================

OUT = CHEM / "01d_03a_full_core"

require(
    not OUT.exists(),
    f"OUTPUT_ALREADY_EXISTS: {OUT}"
)

TMP = Path(tempfile.mkdtemp(
    prefix=".01d_full_core_",
    dir=CHEM,
))

position_name = (
    "position_aligned_sequence_registry.csv.gz"
)

chemical_name = (
    "raw_chemical_registry.csv.gz"
)

structure_name = (
    "structure_construction_summary.csv"
)

totals = Counter()
aa_counts = Counter()
projection_counts = Counter()
component_counts = Counter()

used_residue_keys = set()
used_exception_keys = set()

structure_summaries = []

processed_pdb_ids = set()
validated_position_key_count = 0
validated_component_key_count = 0

structure_hashes = {}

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


try:

    with gzip.open(
        TMP / position_name,
        "wt", encoding="utf-8", newline=""
    ) as pf, gzip.open(
        TMP / chemical_name,
        "wt", encoding="utf-8", newline=""
    ) as cf:

        pw = csv.DictWriter(
            pf, fieldnames=POSITION_FIELDS
        )

        cw = csv.DictWriter(
            cf, fieldnames=CHEMICAL_FIELDS
        )

        pw.writeheader()
        cw.writeheader()

        print("\n===== FULL CORE CONSTRUCTION =====")

        # ==================================
        # 3. Structure-wise construction
        # ==================================

        for structure_index, pdb_id in enumerate(FULL, 1):

            require(
                pdb_id not in processed_pdb_ids,
                f"DUPLICATE_STRUCTURE_PROCESSING: {pdb_id}"
            )

            position_keys = set()
            component_keys = set()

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

            extracted, extraction_summary = (
                extract_polymer_positions(pdb_id, cif)
            )

            for field in comparison_fields:

                require(
                    extraction_summary[field]
                    == int(inv[field]),
                    f"INVENTORY_MISMATCH: {pdb_id}:{field}"
                )

            positions, chemicals, built = (
                build_core_records(
                    extracted,
                    resolver,
                )
            )

            c = built["counts"]

            require(
                len(positions)
                == extraction_summary[
                    "chain_polymer_positions"
                ],
                f"POSITION_COUNT_MISMATCH: {pdb_id}"
            )

            require(
                len(chemicals)
                == extraction_summary[
                    "chain_component_entries"
                ],
                f"COMPONENT_COUNT_MISMATCH: {pdb_id}"
            )

            require(
                c.get("observed_positions", 0)
                == extraction_summary["atom_site_positions"],
                f"OBSERVED_POSITION_MISMATCH: {pdb_id}"
            )

            require(
                c.get("observed_components", 0)
                == extraction_summary[
                    "atom_site_component_entries"
                ],
                f"OBSERVED_COMPONENT_MISMATCH: {pdb_id}"
            )

            for row in positions:

                require(
                    row["pdb_id"] == pdb_id,
                    "CROSS_STRUCTURE_POSITION"
                )

                require(
                    row["training_eligible"] == "FALSE",
                    "UNEXPECTED_POSITION_TRAINING_APPROVAL"
                )

                pk = (
                    row["pdb_id"],
                    row["label_asym_id"],
                    row["label_seq_id"],
                )

                require(
                    pk not in position_keys,
                    f"DUPLICATE_GLOBAL_POSITION_KEY: {pk}"
                )

                position_keys.add(pk)

            for row in chemicals:

                require(
                    row["pdb_id"] == pdb_id,
                    "CROSS_STRUCTURE_COMPONENT"
                )

                require(
                    row["training_eligible"] == "FALSE",
                    "UNEXPECTED_COMPONENT_TRAINING_APPROVAL"
                )

                pk = (
                    row["pdb_id"],
                    row["label_asym_id"],
                    row["label_seq_id"],
                )

                rk = pk + (row["raw_component_id"],)

                require(
                    pk in position_keys,
                    f"ORPHAN_COMPONENT: {rk}"
                )

                require(
                    rk not in component_keys,
                    f"DUPLICATE_GLOBAL_COMPONENT_KEY: {rk}"
                )

                component_keys.add(rk)

            require(
                len(position_keys) == len(positions),
                f"LOCAL_POSITION_KEY_COUNT_ERROR: {pdb_id}"
            )

            require(
                len(component_keys) == len(chemicals),
                f"LOCAL_COMPONENT_KEY_COUNT_ERROR: {pdb_id}"
            )

            require(
                {key[:3] for key in component_keys}
                == position_keys,
                f"LOCAL_COMPONENT_COVERAGE_ERROR: {pdb_id}"
            )

            validated_position_key_count += len(position_keys)
            validated_component_key_count += len(component_keys)

            processed_pdb_ids.add(pdb_id)

            pw.writerows(positions)
            cw.writerows(chemicals)

            totals.update(c)

            totals["structures"] += 1

            totals["protein_chains"] += (
                extraction_summary["protein_chain_count"]
            )

            aa_counts.update(
                built["position_aa_counts"]
            )

            projection_counts.update(
                built["projection_source_counts"]
            )

            component_counts.update(
                built["raw_component_counts"]
            )

            used_residue_keys.update(
                tuple(k)
                for k in built["used_residue_policy_keys"]
            )

            used_exception_keys.update(
                tuple(k)
                for k in built["used_position_exception_keys"]
            )

            structure_hashes[pdb_id] = (
                structure["content_sha256"]
            )

            structure_summaries.append({
                "pdb_id": pdb_id,

                "protein_chains":
                    extraction_summary["protein_chain_count"],

                "positions": len(positions),
                "components": len(chemicals),

                "observed_positions":
                    c.get("observed_positions", 0),

                "absent_positions":
                    c.get("absent_positions", 0),

                "observed_components":
                    c.get("observed_components", 0),

                "absent_components":
                    c.get("absent_components", 0),

                "x_positions":
                    built["position_aa_counts"].get("X", 0),

                "residue_policies_used":
                    len(built["used_residue_policy_keys"]),

                "position_exceptions_used":
                    len(built["used_position_exception_keys"]),

                "structure_content_sha256":
                    structure["content_sha256"],

                "construction_status": "PASS",
                "training_eligible": "FALSE",
            })

            print(
                f"[{structure_index}/{len(FULL)}]",
                pdb_id,
                "| POSITIONS:", len(positions),
                "| COMPONENTS:", len(chemicals),
                "| X:", built["position_aa_counts"].get("X", 0),
                "| RESIDUE_POLICIES:",
                len(built["used_residue_policy_keys"]),
                "| STATUS: PASS"
            )

            del cif, extracted, positions, chemicals
            del position_keys, component_keys, built

    # ======================================
    # 4. Global conservation checks
    # ======================================

    expected_totals = {
        "structures": 1930,
        "protein_chains": 9756,
        "positions": 2857330,
        "components": 2857331,
        "observed_positions": 2344109,
        "absent_positions": 513221,
        "observed_components": 2344110,
        "absent_components": 513221,
        "multi_component_positions": 1,
    }

    for field, expected in expected_totals.items():

        require(
            totals[field] == expected,
            f"GLOBAL_COUNT_MISMATCH: {field}:"
            f"expected={expected}:actual={totals[field]}"
        )

    require(
        validated_position_key_count == totals["positions"],
        "GLOBAL_POSITION_KEY_COUNT_MISMATCH"
    )

    require(
        validated_component_key_count == totals["components"],
        "GLOBAL_COMPONENT_KEY_COUNT_MISMATCH"
    )

    require(
        used_residue_keys == expected_residue_keys,
        f"RESIDUE_POLICY_COVERAGE_MISMATCH:"
        f"missing={sorted(expected_residue_keys-used_residue_keys)}"
    )

    require(
        used_exception_keys == expected_exception_keys,
        "POSITION_EXCEPTION_COVERAGE_MISMATCH"
    )

    require(
        sum(aa_counts.values()) == totals["positions"],
        "AA_COUNT_NOT_CONSERVED"
    )

    require(
        sum(projection_counts.values()) == totals["positions"],
        "PROJECTION_COUNT_NOT_CONSERVED"
    )

    require(
        sum(component_counts.values()) == totals["components"],
        "COMPONENT_COUNT_NOT_CONSERVED"
    )

    require(
        processed_pdb_ids == set(FULL),
        "FULL_STRUCTURE_COVERAGE_ERROR"
    )

    require(
        aa_counts.get("X", 0) == 2794,
        f"FULL_X_COUNT_MISMATCH: {aa_counts.get('X', 0)}"
    )

    require(
        set(aa_counts) <= set("ACDEFGHIKLMNPQRSTVWYX"),
        "INVALID_PROJECTED_AA_ALPHABET"
    )

    require(
        len(component_counts) == 83,
        "RAW_COMPONENT_TYPE_COUNT_MISMATCH"
    )

    print("FULL_STRUCTURE_COVERAGE_PASS")
    print("FULL_X_PROJECTION_COUNT_PASS")
    print("\nGLOBAL_CONSERVATION_CHECK_PASS")
    print("RESIDUE_POLICY_COVERAGE_PASS")
    print("POSITION_EXCEPTION_COVERAGE_PASS")

    # ======================================
    # 5. Structure summary
    # ======================================

    with (TMP / structure_name).open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(structure_summaries[0])
        )

        writer.writeheader()
        writer.writerows(structure_summaries)

    # ======================================
    # 6. Output summary and provenance
    # ======================================

    output_hashes = {
        name: sha256(TMP / name)
        for name in [
            position_name,
            chemical_name,
            structure_name,
        ]
    }

    summary = {
        "construction_version": "V3-01D-3A",

        "generated_utc":
            datetime.now(timezone.utc).isoformat(),

        "scope": "FULL_CORE_REGISTRIES_ONLY",

        "full_structure_count": len(FULL),

        "validated_position_key_count":
            validated_position_key_count,

        "validated_component_key_count":
            validated_component_key_count,

        "structure_local_key_validation_pass": True,
        "full_structure_coverage_pass": True,
        "global_conservation_pass": True,
        "residue_policy_coverage_pass": True,
        "position_exception_coverage_pass": True,

        "pilot_validation_summary_sha256":
            sha256(
                CHEM /
                "01d_02c_integrated_pilot_validation_summary.json"
            ),

        "totals": dict(totals),

        "position_aa_counts":
            dict(sorted(aa_counts.items())),

        "projection_source_counts":
            dict(sorted(projection_counts.items())),

        "raw_component_counts":
            dict(sorted(component_counts.items())),

        "used_residue_policy_count":
            len(used_residue_keys),

        "used_position_exception_count":
            len(used_exception_keys),

        "input_files": {
            str(path.relative_to(ROOT)): expected
            for path, expected in pinned_inputs.items()
        },

        "core_builder_sha256":
            sha256(LIB / "core_registry_builder.py"),

        "construction_script_sha256":
            sha256(Path(__file__).resolve()),

        "structure_content_sha256":
            structure_hashes,

        "output_files": output_hashes,

        "sequence_projection_applied": True,
        "pilot_core_registry_construction_complete": True,
        "full_core_registry_construction_complete": True,
        "independent_full_core_validation_complete": False,

        "independent_registry_validation_complete": False,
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

    with (TMP / "construction_summary.json").open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=2)

    require(
        not OUT.exists(),
        f"OUTPUT_ALREADY_EXISTS: {OUT}"
    )

    TMP.rename(OUT)

except BaseException:

    if TMP.exists():
        shutil.rmtree(TMP)

    raise


print("\n===== CORE CONSTRUCTION SUMMARY =====")

print(json.dumps(
    {
        k: v for k, v in summary.items()
        if k != "structure_content_sha256"
    },
    indent=2
))

print(
    "STRUCTURE_HASH_RECORDS:",
    len(summary["structure_content_sha256"])
)

print(
    "SUMMARY_SHA256:",
    sha256(OUT / "construction_summary.json")
)

print("\nOUTPUT_DIRECTORY:", OUT)

print("FULL_CORE_REGISTRY_CONSTRUCTION_PASS")
print("V3_01D_03A_FULL_CORE_CONSTRUCTION_FINISHED")
