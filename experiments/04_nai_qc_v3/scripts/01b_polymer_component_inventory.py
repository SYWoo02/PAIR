import csv
import gzip
import json
import hashlib

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

from Bio.PDB.MMCIF2Dict import MMCIF2Dict


ROOT = Path(__file__).resolve().parents[3]

BASE = ROOT / "experiments/04_nai_qc_v3"

REG = BASE / "outputs/00_input_registry"
OUT = BASE / "outputs/01_residue_chemistry"

STRUCTURES = REG / "00f_structure_registry.csv"
FREEZE = REG / "00f_input_registry_freeze.json"

CCD_REGISTRY = OUT / "01a_ccd_component_registry.csv"
CCD_SUMMARY = OUT / "01a_ccd_reference_summary.json"
CASE_AUDIT = OUT / "01a_ccd_parent_case_audit.json"

CANONICAL = set(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE "
    "LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
)

EXPECTED_STRUCTURES = 1930


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def read_csv(path):

    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):

    tmp = path.with_suffix(path.suffix + ".tmp")

    with tmp.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    tmp.replace(path)


def col(cif, key):

    values = cif.get(key, [])

    if isinstance(values, str):
        return [values]

    return values


def category(cif, keys, required=True):

    columns = [col(cif, k) for k in keys]

    lengths = [len(c) for c in columns]

    if not any(lengths) and not required:
        return []

    if not lengths[0]:
        raise ValueError(
            "EMPTY_CATEGORY: " + keys[0]
        )

    if len(set(lengths)) != 1:
        raise ValueError(
            "CATEGORY_LENGTH_MISMATCH: "
            + str(dict(zip(keys, lengths)))
        )

    return list(zip(*columns))


def present(value):

    return value not in ("", ".", "?")


def load_cif(path, expected_hash):

    opener = (
        gzip.open
        if path.suffix.lower() == ".gz"
        else open
    )

    h = hashlib.sha256()

    with opener(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    if h.hexdigest() != expected_hash:
        raise ValueError(
            "STRUCTURE_CONTENT_CHANGED"
        )

    with opener(
        path, "rt", encoding="utf-8"
    ) as f:

        return MMCIF2Dict(f)


# ==================================================
# 1. Upstream reference verification
# ==================================================

print("===== UPSTREAM REFERENCE VALIDATION =====")

freeze = json.loads(FREEZE.read_text())

for section in ("input_files", "output_files"):

    for rel, expected in freeze[section].items():

        assert sha256(ROOT / rel) == expected, rel

ccd_summary = json.loads(
    CCD_SUMMARY.read_text()
)

assert ccd_summary["ccd_reference_validation_pass"]

assert ccd_summary[
    "input_registry_freeze_sha256"
] == sha256(FREEZE)

for name, expected in (
    ccd_summary["output_sha256"].items()
):

    assert sha256(OUT / name) == expected, name

case = json.loads(CASE_AUDIT.read_text())

assert case["input_registry_sha256"] == sha256(
    CCD_REGISTRY
)

assert not case["unresolved_parent_references"]

ccd_rows = read_csv(CCD_REGISTRY)

ccd = {
    r["component_id"].upper(): r
    for r in ccd_rows
}

assert len(ccd) == len(ccd_rows) == 51537

structures = read_csv(STRUCTURES)

assert len(structures) == EXPECTED_STRUCTURES

assert len({
    r["pdb_id"] for r in structures
}) == EXPECTED_STRUCTURES

assert all(
    r["validation_status"] == "PASS"
    for r in structures
)

print("INPUT_FREEZE_HASH_PASS")
print("CCD_REFERENCE_HASH_PASS")
print("CCD_PARENT_CASE_AUDIT_PASS")


# ==================================================
# 2. Per-structure component inventory
# ==================================================

usage = defaultdict(Counter)
component_pdbs = defaultdict(set)

manifest = []
errors = []
modification_evidence = []

for index, structure in enumerate(
    structures, start=1
):

    pdb = structure["pdb_id"]

    try:

        path = ROOT / structure[
            "selected_structure_path"
        ]

        cif = load_cif(
            path,
            structure["content_sha256"]
        )

        # ------------------------------------------
        # Protein polymer entities
        # ------------------------------------------

        polymer_rows = category(
            cif,
            [
                "_entity_poly.entity_id",
                "_entity_poly.type"
            ]
        )

        protein_entities = {
            entity
            for entity, polymer_type in polymer_rows
            if polymer_type.lower() == "polypeptide(l)"
        }

        asym_rows = category(
            cif,
            [
                "_struct_asym.id",
                "_struct_asym.entity_id"
            ]
        )

        protein_asym = {
            asym: entity
            for asym, entity in asym_rows
            if entity in protein_entities
        }

        if not protein_entities or not protein_asym:

            raise ValueError(
                "NO_PROTEIN_POLYMER"
            )

        # ------------------------------------------
        # Entity-level full polymer sequence
        # ------------------------------------------

        entity_seq = category(
            cif,
            [
                "_entity_poly_seq.entity_id",
                "_entity_poly_seq.num",
                "_entity_poly_seq.mon_id"
            ]
        )

        entity_keys = {
            (entity, pos, comp)
            for entity, pos, comp in entity_seq
            if entity in protein_entities
        }

        entity_positions = {
            (entity, pos)
            for entity, pos, comp in entity_keys
        }

        entity_counts = Counter(
            comp
            for entity, pos, comp in entity_keys
        )

        # ------------------------------------------
        # Chain-level full polymer sequence
        # ------------------------------------------

        scheme = category(
            cif,
            [
                "_pdbx_poly_seq_scheme.asym_id",
                "_pdbx_poly_seq_scheme.seq_id",
                "_pdbx_poly_seq_scheme.mon_id"
            ]
        )

        chain_keys = {
            (asym, pos, comp)
            for asym, pos, comp in scheme
            if asym in protein_asym
        }

        chain_positions = {
            (asym, pos)
            for asym, pos, comp in chain_keys
        }

        chain_counts = Counter(
            comp
            for asym, pos, comp in chain_keys
        )

        # ------------------------------------------
        # Atom-site residue records
        #
        # No occupancy, altloc or model filtering.
        # Presence inventory only.
        # ------------------------------------------

        atom_rows = category(
            cif,
            [
                "_atom_site.label_asym_id",
                "_atom_site.label_seq_id",
                "_atom_site.label_comp_id",
                "_atom_site.pdbx_PDB_model_num"
            ]
        )

        atom_keys = set()
        atom_model_keys = set()

        unnumbered_atom_rows = 0
        unnumbered_components = Counter()

        for asym, pos, comp, model in atom_rows:

            if asym not in protein_asym:
                continue

            if not present(pos):

                unnumbered_atom_rows += 1
                unnumbered_components[comp] += 1
                continue

            atom_keys.add(
                (asym, pos, comp)
            )

            atom_model_keys.add(
                (model, asym, pos, comp)
            )

        atom_counts = Counter(
            comp
            for asym, pos, comp in atom_keys
        )

        atom_model_counts = Counter(
            comp
            for model, asym, pos, comp
            in atom_model_keys
        )

        atom_positions = {
            (asym, pos)
            for asym, pos, comp in atom_keys
        }

        # ------------------------------------------
        # Entity/chain component alternatives
        # ------------------------------------------

        entity_alternatives = defaultdict(set)

        for entity, pos, comp in entity_keys:

            entity_alternatives[
                (entity, pos)
            ].add(comp)

        chain_alternatives = defaultdict(set)

        for asym, pos, comp in chain_keys:

            chain_alternatives[
                (asym, pos)
            ].add(comp)

        entity_multi = sum(
            len(v) > 1
            for v in entity_alternatives.values()
        )

        chain_multi = sum(
            len(v) > 1
            for v in chain_alternatives.values()
        )

        # ------------------------------------------
        # Local modification annotations
        # ------------------------------------------

        mods = category(
            cif,
            [
                "_pdbx_struct_mod_residue.label_asym_id",
                "_pdbx_struct_mod_residue.label_seq_id",
                "_pdbx_struct_mod_residue.label_comp_id",
                "_pdbx_struct_mod_residue.parent_comp_id"
            ],
            required=False
        )

        local_mods = []

        for asym, pos, comp, parent in mods:

            if asym not in protein_asym:
                continue

            local_mods.append({
                "pdb_id": pdb,
                "label_asym_id": asym,
                "label_seq_id": pos,
                "raw_component_id": comp,
                "mmcif_parent_component": parent,
                "ccd_parent_component": ccd.get(
                    comp.upper(), {}
                ).get(
                    "parent_component_id_raw", ""
                )
            })

        # ------------------------------------------
        # Component-level aggregation
        # ------------------------------------------

        components = (
            set(entity_counts)
            | set(chain_counts)
            | set(atom_counts)
            | set(unnumbered_components)
            | {
                r["raw_component_id"]
                for r in local_mods
            }
        )

        if not components:

            raise ValueError(
                "NO_PROTEIN_COMPONENTS"
            )

        local_usage = {}

        for comp in components:

            local_usage[comp] = {
                "entity_component_entries":
                    entity_counts[comp],

                "chain_component_entries":
                    chain_counts[comp],

                "atom_site_component_entries":
                    atom_counts[comp],

                "atom_site_model_component_entries":
                    atom_model_counts[comp],

                "unnumbered_atom_rows":
                    unnumbered_components[comp],

                "modification_annotation_rows":
                    sum(
                        r["raw_component_id"] == comp
                        for r in local_mods
                    )
            }

        missing_ccd = sorted(
            c for c in components
            if c.upper() not in ccd
        )

        noncanonical = sorted(
            c for c in components
            if c.upper() not in CANONICAL
        )

        warnings = []

        if missing_ccd:
            warnings.append("COMPONENT_NOT_IN_CCD")

        if unnumbered_atom_rows:
            warnings.append("UNNUMBERED_PROTEIN_ATOMS")

        if atom_positions - chain_positions:
            warnings.append("ATOM_POSITION_NOT_IN_SCHEME")

        if entity_multi or chain_multi:
            warnings.append("MULTIPLE_COMPONENT_ALTERNATIVES")

        if any(
            ccd.get(c.upper(), {}).get(
                "release_status"
            ) == "OBS"
            for c in components
        ):
            warnings.append("OBSOLETE_CCD_COMPONENT")

        # Commit only after successful local audit.

        for comp, counts in local_usage.items():

            usage[comp].update(counts)
            component_pdbs[comp].add(pdb)

        modification_evidence.extend(local_mods)

        manifest.append({

            "pdb_id": pdb,

            "protein_entity_count":
                len(protein_entities),

            "protein_chain_count":
                len(protein_asym),

            "entity_polymer_positions":
                len(entity_positions),

            "entity_component_entries":
                len(entity_keys),

            "chain_polymer_positions":
                len(chain_positions),

            "chain_component_entries":
                len(chain_keys),

            "atom_site_positions":
                len(atom_positions),

            "atom_site_component_entries":
                len(atom_keys),

            "atom_site_model_component_entries":
                len(atom_model_keys),

            "unnumbered_protein_atom_rows":
                unnumbered_atom_rows,

            "entity_multi_component_positions":
                entity_multi,

            "chain_multi_component_positions":
                chain_multi,

            "atom_positions_not_in_scheme":
                len(atom_positions - chain_positions),

            "unique_components":
                len(components),

            "noncanonical_components":
                "|".join(noncanonical),

            "missing_ccd_components":
                "|".join(missing_ccd),

            "modification_annotation_rows":
                len(local_mods),

            "inventory_status":
                "REVIEW" if warnings else "PASS",

            "inventory_warnings":
                "|".join(warnings),

            "training_eligible": "FALSE"
        })

    except Exception as exc:

        errors.append({
            "pdb_id": pdb,
            "error": (
                type(exc).__name__ + ": " + str(exc)
            )
        })

        manifest.append({
            "pdb_id": pdb,
            "inventory_status": "ERROR",
            "training_eligible": "FALSE"
        })

    if index % 100 == 0 or index == EXPECTED_STRUCTURES:

        print(
            "AUDITED", index, "/", EXPECTED_STRUCTURES,
            "ERROR", len(errors),
            "COMPONENTS", len(usage),
            flush=True
        )


# ==================================================
# 3. Component usage registry
# ==================================================

inventory = []

for comp, counts in sorted(usage.items()):

    reference = ccd.get(comp.upper(), {})

    row = {

        "raw_component_id": comp,

        "pdb_count":
            len(component_pdbs[comp]),

        "entity_component_entries":
            counts["entity_component_entries"],

        "chain_component_entries":
            counts["chain_component_entries"],

        "atom_site_component_entries":
            counts["atom_site_component_entries"],

        "atom_site_model_component_entries":
            counts["atom_site_model_component_entries"],

        "unnumbered_atom_rows":
            counts["unnumbered_atom_rows"],

        "modification_annotation_rows":
            counts["modification_annotation_rows"],

        "canonical_20":
            "TRUE" if comp.upper() in CANONICAL
            else "FALSE",

        "ccd_match":
            "FOUND" if reference else "MISSING",

        "ccd_name":
            reference.get("name", ""),

        "ccd_component_type":
            reference.get("component_type", ""),

        "ccd_parent_raw":
            reference.get("parent_component_id_raw", ""),

        "ccd_one_letter_code":
            reference.get("one_letter_code_raw", ""),

        "ccd_release_status":
            reference.get("release_status", ""),

        "normalization_status":
            "PENDING"
    }

    inventory.append(row)

noncanonical_inventory = [
    r for r in inventory
    if r["canonical_20"] == "FALSE"
]

missing_inventory = [
    r for r in inventory
    if r["ccd_match"] == "MISSING"
]

assert len(manifest) == EXPECTED_STRUCTURES

assert len({
    r["pdb_id"] for r in manifest
}) == EXPECTED_STRUCTURES

assert inventory

manifest_fields = list(dict.fromkeys(
    key
    for row in manifest
    for key in row
))

inventory_fields = list(inventory[0])

write_csv(
    OUT / "01b_structure_component_manifest.csv",
    manifest,
    manifest_fields
)

write_csv(
    OUT / "01b_component_usage_inventory.csv",
    inventory,
    inventory_fields
)

write_csv(
    OUT / "01b_noncanonical_component_inventory.csv",
    noncanonical_inventory,
    inventory_fields
)

write_csv(
    OUT / "01b_missing_ccd_components.csv",
    missing_inventory,
    inventory_fields
)

write_csv(
    OUT / "01b_modification_evidence.csv",
    modification_evidence,
    [
        "pdb_id",
        "label_asym_id",
        "label_seq_id",
        "raw_component_id",
        "mmcif_parent_component",
        "ccd_parent_component"
    ]
)

write_csv(
    OUT / "01b_component_inventory_errors.csv",
    errors,
    ["pdb_id", "error"]
)


# ==================================================
# 4. Summary
# ==================================================

status_counts = Counter(
    r["inventory_status"]
    for r in manifest
)

warning_counts = Counter(
    warning
    for r in manifest
    for warning in r.get(
        "inventory_warnings", ""
    ).split("|")
    if warning
)

summary = {

    "audit_version": "V3-01B",

    "generated_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "input_registry_freeze_sha256":
        sha256(FREEZE),

    "ccd_registry_sha256":
        sha256(CCD_REGISTRY),

    "ccd_parent_case_audit_sha256":
        sha256(CASE_AUDIT),

    "required_structures":
        EXPECTED_STRUCTURES,

    "audited_structures":
        len(manifest),

    "inventory_status_counts":
        dict(status_counts),

    "inventory_warning_counts":
        dict(warning_counts),

    "inventory_errors":
        len(errors),

    "unique_protein_components":
        len(inventory),

    "canonical_components":
        len(inventory) - len(noncanonical_inventory),

    "noncanonical_components":
        len(noncanonical_inventory),

    "missing_ccd_components":
        len(missing_inventory),

    "missing_ccd_component_ids": [
        r["raw_component_id"]
        for r in missing_inventory
    ],

    "obsolete_ccd_components": [
        r["raw_component_id"]
        for r in inventory
        if r["ccd_release_status"] == "OBS"
    ],

    "total_entity_polymer_positions": sum(
        r.get("entity_polymer_positions", 0)
        for r in manifest
    ),

    "total_chain_polymer_positions": sum(
        r.get("chain_polymer_positions", 0)
        for r in manifest
    ),

    "total_atom_site_positions": sum(
        r.get("atom_site_positions", 0)
        for r in manifest
    ),

    "total_entity_component_entries": sum(
        r["entity_component_entries"]
        for r in inventory
    ),

    "total_chain_component_entries": sum(
        r["chain_component_entries"]
        for r in inventory
    ),

    "total_atom_site_component_entries": sum(
        r["atom_site_component_entries"]
        for r in inventory
    ),

    "noncanonical_chain_component_entries": sum(
        r["chain_component_entries"]
        for r in noncanonical_inventory
    ),

    "noncanonical_atom_site_component_entries": sum(
        r["atom_site_component_entries"]
        for r in noncanonical_inventory
    ),

    "modification_annotation_rows":
        len(modification_evidence),

    "noncanonical_component_ids": [
        r["raw_component_id"]
        for r in noncanonical_inventory
    ],

    "polymer_component_inventory_complete":
        not errors,

    "canonical_parent_resolution_complete":
        False,

    "residue_normalization_complete":
        False,

    "new_training_approvals": 0
}

output_names = [
    "01b_structure_component_manifest.csv",
    "01b_component_usage_inventory.csv",
    "01b_noncanonical_component_inventory.csv",
    "01b_missing_ccd_components.csv",
    "01b_modification_evidence.csv",
    "01b_component_inventory_errors.csv"
]

summary["output_sha256"] = {
    name: sha256(OUT / name)
    for name in output_names
}

summary_path = (
    OUT / "01b_component_inventory_summary.json"
)

tmp = summary_path.with_suffix(".json.tmp")

tmp.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

tmp.replace(summary_path)

print("\n===== COMPONENT INVENTORY SUMMARY =====")
print(json.dumps(summary, indent=2))

if errors:

    print("\nV3_01B_COMPONENT_INVENTORY_ERROR")
    raise SystemExit(1)

print("\nV3_01B_COMPONENT_INVENTORY_FINISHED")
