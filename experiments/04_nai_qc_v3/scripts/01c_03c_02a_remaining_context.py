import os
import csv
import json
import gzip
import io
import hashlib
import math

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

CHEM = Path(os.environ["CHEM"])
REG = Path(os.environ["REG"])

VERSION = "V3-01C-3C-2A"

# ============================================================
# 1. Utilities
# ============================================================

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(
        newline="", encoding="utf-8"
    ) as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def j(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True
    )


def residue_key(row):
    return (
        row["pdb_id"].strip().lower(),
        row["label_asym_id"].strip(),
        row["label_seq_id"].strip(),
        row["raw_component_id"].strip().upper(),
    )


def category_rows(d, prefix):

    columns = {
        k[len(prefix):]: v
        for k, v in d.items()
        if k.startswith(prefix)
    }

    if not columns:
        return []

    columns = {
        k: v if isinstance(v, list) else [v]
        for k, v in columns.items()
    }

    lengths = {
        len(v) for v in columns.values()
    }

    assert len(lengths) == 1, (
        f"INCONSISTENT CATEGORY: {prefix}"
    )

    n = next(iter(lengths))

    return [
        {
            k: v[i]
            for k, v in columns.items()
        }
        for i in range(n)
    ]


def valid_xyz(row):

    try:
        xyz = [
            float(row[k])
            for k in (
                "Cartn_x",
                "Cartn_y",
                "Cartn_z"
            )
        ]

        return all(math.isfinite(v) for v in xyz)

    except (KeyError, ValueError, TypeError):
        return False


# ============================================================
# 2. Upstream integrity
# ============================================================

freeze_path = REG / "00f_input_registry_freeze.json"

freeze_hash = sha256(freeze_path)

assert freeze_hash == (
    "e22f37122d7881c46e3eb991ebcdf7590"
    "ffe537394640d9584b5c576aacf967e"
)

freeze = read_json(freeze_path)

# Verify the original frozen input/output files.
for group in ("input_files", "output_files"):

    for filename, expected in freeze[group].items():

        path = Path(filename)

        assert path.is_file(), (
            f"FROZEN FILE MISSING: {path}"
        )

        assert sha256(path) == expected, (
            f"FROZEN FILE HASH MISMATCH: {path}"
        )

validation_path = CHEM / (
    "01c_03c_01_policy_validation_summary.json"
)

validation = read_json(validation_path)

assert validation[
    "policy_integrity_validation_pass"
] is True

assert validation[
    "normalization_policy_frozen"
] is False

assert validation[
    "input_registry_freeze_sha256"
] == freeze_hash

verified_summaries = {
    validation_path.name: sha256(validation_path)
}

for name, expected in (
    validation["upstream_summary_sha256"].items()
):

    assert sha256(CHEM / name) == expected, (
        f"SUMMARY HASH MISMATCH: {name}"
    )

    verified_summaries[name] = expected

for name in verified_summaries:

    summary = read_json(CHEM / name)

    for filename, expected in (
        summary["output_sha256"].items()
    ):

        assert sha256(CHEM / filename) == expected, (
            f"OUTPUT HASH MISMATCH: {filename}"
        )

print("UPSTREAM_HASH_AUDIT_PASS")


# ============================================================
# 3. Load target components and existing evidence
# ============================================================

coverage = read_csv(
    CHEM / "01c_03c_01_context_coverage_review.csv"
)

targets = {
    r["raw_component_id"]: r
    for r in coverage
    if r["context_coverage_status"]
    == "ADDITIONAL_CONTEXT_REVIEW_CANDIDATE"
}

assert len(targets) == 23

expected_missing = {
    comp: int(r["entries_without_either_evidence"])
    for comp, r in targets.items()
}

assert sum(expected_missing.values()) == 117

grouped = read_csv(
    CHEM / "01c_01_grouped_parent_evidence.csv"
)

contexts = read_csv(
    CHEM / "01c_02_special_component_contexts.csv"
)

existing_keys = {
    residue_key(r)
    for r in grouped + contexts
}

assert len(existing_keys) == 491

components = read_csv(
    CHEM / "01c_03b_component_policy_candidate.csv"
)

policy = {
    r["raw_component_id"]: r
    for r in components
}

assert len(policy) == 83

manifest = read_csv(
    CHEM / "01b_structure_component_manifest.csv"
)

structures = read_csv(
    REG / "00f_structure_registry.csv"
)

structure_index = {
    r["pdb_id"].lower(): r
    for r in structures
}

assert len(structure_index) == 1930

target_pdbs = sorted({
    r["pdb_id"].lower()
    for r in manifest
    if set(
        r["noncanonical_components"].split("|")
    ) & set(targets)
})

print("\n===== TARGET SUMMARY =====")
print("TARGET_COMPONENTS:", len(targets))
print("TARGET_STRUCTURES:", len(target_pdbs))
print("EXPECTED_MISSING_ENTRIES:", 117)


# ============================================================
# 4. Extract missing residue contexts
# ============================================================

rows = []
errors = []

all_target_keys = set()
missing_keys = set()

for i, pdb in enumerate(target_pdbs, 1):

    try:

        structure = structure_index[pdb]

        path = Path(
            structure["selected_structure_path"]
        )

        if path.suffix == ".gz":
            with gzip.open(path, "rb") as f:
                raw = f.read()
        else:
            raw = path.read_bytes()

        actual_hash = hashlib.sha256(raw).hexdigest()

        assert actual_hash == (
            structure["content_sha256"]
        ), f"STRUCTURE HASH MISMATCH: {pdb}"

        d = MMCIF2Dict(
            io.StringIO(raw.decode("utf-8"))
        )

        entity_poly = category_rows(
            d, "_entity_poly."
        )

        entity_seq = category_rows(
            d, "_entity_poly_seq."
        )

        scheme = category_rows(
            d, "_pdbx_poly_seq_scheme."
        )

        asym = category_rows(
            d, "_struct_asym."
        )

        mods = category_rows(
            d, "_pdbx_struct_mod_residue."
        )

        connections = category_rows(
            d, "_struct_conn."
        )

        atoms = category_rows(
            d, "_atom_site."
        )

        protein_entities = {
            r["entity_id"]
            for r in entity_poly
            if r.get("type", "").lower()
            == "polypeptide(l)"
        }

        asym_to_entity = {
            r["id"]: r["entity_id"]
            for r in asym
        }

        protein_scheme = [
            r for r in scheme
            if asym_to_entity.get(
                r.get("asym_id")
            ) in protein_entities
        ]

        scheme_by_chain = defaultdict(list)
        scheme_by_position = defaultdict(list)
        entity_by_position = defaultdict(list)
        atoms_by_component = defaultdict(list)
        mods_by_component = defaultdict(list)

        for r in protein_scheme:

            chain = r["asym_id"]
            pos = r["seq_id"]

            scheme_by_chain[chain].append(r)

            scheme_by_position[
                (chain, pos)
            ].append(r)

        for r in entity_seq:

            entity_by_position[
                (r["entity_id"], r["num"])
            ].append(r)

        # Identify all target component keys.
        pdb_target_keys = set()

        for r in protein_scheme:

            comp = r["mon_id"].upper()

            if comp not in targets:
                continue

            key = (
                pdb,
                r["asym_id"],
                r["seq_id"],
                comp
            )

            pdb_target_keys.add(key)

        all_target_keys.update(pdb_target_keys)

        pdb_missing = (
            pdb_target_keys - existing_keys
        )

        missing_keys.update(pdb_missing)

        wanted = {
            key[1:] for key in pdb_missing
        }

        # Index only atom rows belonging to missing keys.
        for r in atoms:

            key = (
                r.get("label_asym_id", ""),
                r.get("label_seq_id", ""),
                r.get("label_comp_id", "").upper(),
            )

            if key in wanted:
                atoms_by_component[key].append(r)

        for r in mods:

            key = (
                r.get("label_asym_id", ""),
                r.get("label_seq_id", ""),
                r.get("label_comp_id", "").upper(),
            )

            if key in wanted:
                mods_by_component[key].append(r)

        for key in sorted(pdb_missing):

            _, chain, pos, comp = key

            assert pos.isdigit() and int(pos) > 0

            entity = asym_to_entity[chain]

            chain_rows = scheme_by_chain[chain]

            chain_positions = sorted({
                int(r["seq_id"])
                for r in chain_rows
                if r["seq_id"].isdigit()
            })

            assert int(pos) in chain_positions

            first = chain_positions[0]
            last = chain_positions[-1]

            if first == last == int(pos):
                terminal = "SINGLE_POSITION_CHAIN"

            elif int(pos) == first:
                terminal = "N_TERMINAL_POSITION"

            elif int(pos) == last:
                terminal = "C_TERMINAL_POSITION"

            else:
                terminal = "INTERNAL_POSITION"

            neighbors = [
                r for r in chain_rows
                if r["seq_id"].isdigit()
                and abs(
                    int(r["seq_id"]) - int(pos)
                ) <= 4
            ]

            chain_position_rows = (
                scheme_by_position[(chain, pos)]
            )

            entity_position_rows = (
                entity_by_position[(entity, pos)]
            )

            assert entity_position_rows, (
                f"ENTITY POSITION MISSING: {key}"
            )

            atom_rows = atoms_by_component[
                (chain, pos, comp)
            ]

            mod_rows = mods_by_component[
                (chain, pos, comp)
            ]

            conn_rows = []

            for r in connections:

                for partner in (1, 2):

                    if (
                        r.get(
                            f"ptnr{partner}_label_asym_id"
                        ) == chain

                        and r.get(
                            f"ptnr{partner}_label_seq_id"
                        ) == pos

                        and r.get(
                            f"ptnr{partner}_label_comp_id",
                            ""
                        ).upper() == comp
                    ):

                        conn_rows.append(r)
                        break

            atom_names = {
                r.get("label_atom_id", "")
                for r in atom_rows
            }

            valid_atoms = [
                r for r in atom_rows
                if valid_xyz(r)
            ]

            atom_groups = defaultdict(list)

            for r in valid_atoms:

                group = (
                    r.get("pdbx_PDB_model_num", ""),
                    r.get("label_alt_id", ""),
                )

                atom_groups[group].append(r)

            atom_group_summary = []

            for group, members in sorted(
                atom_groups.items()
            ):

                names = {
                    r.get("label_atom_id", "")
                    for r in members
                }

                atom_group_summary.append({
                    "model": group[0],
                    "altloc": group[1],
                    "atom_names": sorted(names),
                    "atom_count": len(members),
                    "occupancies": sorted({
                        r.get("occupancy", "")
                        for r in members
                    }),
                })

            required_names = {"N", "CA", "C", "O"}

            base = policy[comp]

            rows.append({
                "pdb_id": pdb,
                "entity_id": entity,
                "label_asym_id": chain,
                "label_seq_id": pos,
                "raw_component_id": comp,
                "component_name": base[
                    "component_name"
                ],
                "normalization_class": base[
                    "normalization_class"
                ],
                "position_aligned_aa": base[
                    "position_aligned_aa"
                ],
                "parent_aa_candidate": base[
                    "parent_aa_candidate"
                ],
                "ccd_component_type": base[
                    "ccd_component_type"
                ],
                "ccd_parent_raw": base[
                    "ccd_parent_raw"
                ],
                "chain_first_position": first,
                "chain_last_position": last,
                "terminal_position_status": terminal,
                "component_alternatives": "|".join(
                    sorted({
                        r["mon_id"]
                        for r in chain_position_rows
                    })
                ),
                "entity_position_rows_json": j(
                    entity_position_rows
                ),
                "chain_position_rows_json": j(
                    chain_position_rows
                ),
                "neighbor_scheme_rows_json": j(
                    neighbors
                ),
                "modification_annotation_count": len(
                    mod_rows
                ),
                "modification_rows_json": j(mod_rows),
                "connection_count": len(conn_rows),
                "connection_rows_json": j(conn_rows),
                "atom_site_row_count": len(atom_rows),
                "finite_coordinate_atom_rows": len(
                    valid_atoms
                ),
                "atom_names": "|".join(
                    sorted(atom_names)
                ),
                "missing_backbone_atom_names": "|".join(
                    sorted(required_names - atom_names)
                ),
                "atom_group_summary_json": j(
                    atom_group_summary
                ),
                "backbone_geometry_verified": "FALSE",
                "biological_precursor_verified": "FALSE",
                "policy_change_approved": "FALSE",
                "training_eligible": "FALSE",
            })

        print(
            "AUDITED", i, "/", len(target_pdbs),
            pdb,
            "MISSING_CONTEXTS", len(pdb_missing)
        )

    except Exception as exc:

        errors.append({
            "pdb_id": pdb,
            "error": repr(exc),
        })

        print("ERROR", pdb, repr(exc))


# ============================================================
# 5. Coverage validation
# ============================================================

observed_counts = Counter(
    r["raw_component_id"]
    for r in rows
)

output_keys = {
    residue_key(r)
    for r in rows
}

all_target_counts = Counter(
    key[3] for key in all_target_keys
)

expected_total_counts = {
    comp: int(r["chain_component_entries"])
    for comp, r in targets.items()
}

print("\n===== COVERAGE VALIDATION =====")
print("TARGET_STRUCTURES:", len(target_pdbs))
print("ERRORS:", len(errors))
print("EXPECTED_MISSING_CONTEXTS:", 117)
print("EXTRACTED_CONTEXTS:", len(rows))
print("UNIQUE_OUTPUT_KEYS:", len(output_keys))

for comp in sorted(targets):

    print(
        comp,
        "| EXPECTED:", expected_missing[comp],
        "| OBSERVED:", observed_counts[comp]
    )

coverage_pass = (
    not errors
    and len(rows) == len(output_keys) == 117
    and output_keys == missing_keys
    and not (output_keys & existing_keys)
    and dict(observed_counts) == expected_missing
    and dict(all_target_counts) == expected_total_counts
)

assert coverage_pass, (
    "REMAINING_CONTEXT_COVERAGE_FAILED"
)

print("REMAINING_CONTEXT_COVERAGE_PASS")


# ============================================================
# 6. Save outputs
# ============================================================

context_path = CHEM / (
    "01c_03c_02a_remaining_contexts.csv"
)

summary_path = CHEM / (
    "01c_03c_02a_remaining_context_summary.json"
)

for path in (context_path, summary_path):

    assert not path.exists(), (
        f"OUTPUT ALREADY EXISTS: {path}"
    )

with context_path.open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)

summary = {
    "audit_version": VERSION,
    "generated_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "input_registry_freeze_sha256": freeze_hash,
    "upstream_summary_sha256": verified_summaries,
    "target_components": len(targets),
    "target_structures": len(target_pdbs),
    "context_errors": len(errors),
    "expected_missing_contexts": 117,
    "extracted_contexts": len(rows),
    "component_context_counts": dict(
        sorted(observed_counts.items())
    ),
    "terminal_position_counts": dict(
        Counter(
            r["terminal_position_status"]
            for r in rows
        )
    ),
    "position_aligned_aa_counts": dict(
        Counter(
            r["position_aligned_aa"]
            for r in rows
        )
    ),
    "observed_component_contexts": sum(
        int(r["atom_site_row_count"]) > 0
        for r in rows
    ),
    "remaining_context_coverage_pass": True,
    "chemical_context_extraction_complete": True,
    "chemical_policy_adjudication_complete": False,
    "backbone_geometry_verified": False,
    "normalization_policy_frozen": False,
    "residue_normalization_complete": False,
    "new_training_approvals": 0,
    "output_sha256": {
        context_path.name: sha256(context_path)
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

print("\n===== REMAINING CONTEXT SUMMARY =====")

print(json.dumps(
    summary,
    indent=2,
    ensure_ascii=False
))

print("\nV3_01C_03C_02A_CONTEXT_EXTRACTION_FINISHED")
