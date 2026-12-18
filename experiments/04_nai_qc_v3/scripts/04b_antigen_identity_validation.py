#!/usr/bin/env python3

import os
import csv
import re
import json
import math
import gzip
import hashlib
import time
import tempfile

from pathlib import Path
from collections import Counter, defaultdict

import gemmi

START = time.time()

REG = Path(os.environ["REG"])
CORE = Path(os.environ["FULL_CORE"])
PHYSICAL = Path(os.environ["PHYSICAL"])
PARTNER_A = Path(os.environ["PARTNER_A"])
OUT = Path(os.environ["PARTNER_B"])

POLICY = "ANTIGEN_IDENTITY_VALIDATION_V1"
SHORT_PEPTIDE_LENGTH = 30
CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")

OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. Input integrity
# ============================================================

INPUTS = {
    "pairs": (
        PARTNER_A / "physical_pair_candidate_registry.csv",
        "1a51912cbb7bc217391f65f1a20c8389106cdee08d4de6ed719fe28e55c816e0",
    ),
    "source_candidates": (
        PARTNER_A / "source_partner_candidate_registry.csv",
        "1d63e3023e7010407e83629dfa986af12ce3742b5c689db6476ba12185189363",
    ),
    "linkage_hold": (
        PARTNER_A / "partner_linkage_hold_registry.csv",
        "7cfa8a3a69d7268c7b43481b9586640576a1a79c6ad2da820ac58a3a0f182c1a",
    ),
    "structures": (
        REG / "00f_structure_registry.csv",
        "413c2932e8bb05fc51ef797acf78aafdaf942cc62aac76ae59067e48324a12c2",
    ),
    "positions": (
        CORE / "position_aligned_sequence_registry.csv.gz",
        "0badf5e8ec46ff171a0f19c3be39a627bd3cdfb83e597b833266eaf2dee6775b",
    ),
    "physical_domains": (
        PHYSICAL / "physical_domain_registry.csv",
        "1ffb057af5958da9f4ffa52fd3b50a47d06b8d6cfa51550bfb332553640457a9",
    ),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clean(value):
    value = str(value if value is not None else "").strip()
    return "" if value in {".", "?"} else value


def jdump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def require_columns(rows, columns, name):
    assert rows, ("EMPTY_INPUT", name)
    missing = set(columns) - set(rows[0])
    assert not missing, ("MISSING_COLUMNS", name, sorted(missing))


def unique_index(rows, key_fn, name):
    result = {}
    for row in rows:
        key = key_fn(row)
        assert key not in result, ("DUPLICATE_KEY", name, key)
        result[key] = row
    return result


input_hashes = {}

for name, (path, expected) in INPUTS.items():
    assert path.is_file(), ("MISSING_INPUT", name, str(path))

    actual = sha256(path)

    assert actual == expected, (
        "INPUT_HASH_MISMATCH", name, actual, expected
    )

    input_hashes[name] = actual
    print("INPUT_HASH", name, "PINNED_PASS", actual)

assert gemmi.__version__ == "0.7.5", gemmi.__version__

print("GEMMI_VERSION:", gemmi.__version__)


# ============================================================
# 2. Load pair and structure registries
# ============================================================

pairs = read_csv(INPUTS["pairs"][0])
sources = read_csv(INPUTS["source_candidates"][0])
linkage_holds = read_csv(INPUTS["linkage_hold"][0])
structures = read_csv(INPUTS["structures"][0])
physical_domains = read_csv(INPUTS["physical_domains"][0])

assert len(pairs) == 4701
assert len(sources) == 5819
assert len(linkage_holds) == 85
assert len(structures) == 1930
assert len(physical_domains) == 3469

require_columns(
    pairs,
    [
        "physical_pair_candidate_id",
        "pdb_id",
        "physical_domain_id",
        "nb_label_asym_id",
        "ag_label_asym_id",
        "selected_model",
        "source_record_count",
        "training_eligible",
    ],
    "pairs",
)

require_columns(
    structures,
    [
        "pdb_id",
        "selected_structure_path",
        "content_sha256",
    ],
    "structures",
)

require_columns(
    physical_domains,
    [
        "physical_domain_id",
        "pdb_id",
        "label_asym_id",
        "entity_id",
    ],
    "physical_domains",
)

pair_idx = unique_index(
    pairs,
    lambda r: r["physical_pair_candidate_id"],
    "pairs",
)

structure_idx = unique_index(
    structures,
    lambda r: r["pdb_id"].lower(),
    "structures",
)

domain_idx = unique_index(
    physical_domains,
    lambda r: r["physical_domain_id"],
    "physical_domains",
)

domains_by_chain = defaultdict(list)

for row in physical_domains:
    key = (
        row["pdb_id"].lower(),
        row["label_asym_id"],
    )
    domains_by_chain[key].append(row)

assert sum(
    int(r["source_record_count"]) for r in pairs
) == 5734

assert all(r["training_eligible"] == "FALSE" for r in pairs)

target_chains = defaultdict(set)
target_models = defaultdict(set)

for pair in pairs:
    pdb = pair["pdb_id"].lower()
    ag = pair["ag_label_asym_id"]
    nb = pair["nb_label_asym_id"]
    model = clean(pair["selected_model"])

    assert pdb in structure_idx
    assert ag and nb and ag != nb
    assert pair["physical_domain_id"] in domain_idx

    domain = domain_idx[pair["physical_domain_id"]]

    assert domain["pdb_id"].lower() == pdb
    assert domain["label_asym_id"] == nb

    target_chains[pdb].add(ag)
    target_models[(pdb, ag)].add(model)

target_keys = {
    (pdb, chain)
    for pdb, chains in target_chains.items()
    for chain in chains
}

assert len(target_chains) == 1918

print("PAIR_CANDIDATES:", len(pairs))
print("TARGET_STRUCTURES:", len(target_chains))
print("UNIQUE_ANTIGEN_CHAINS:", len(target_keys))
print("REGISTRY_LINKAGE: PASS")


# ============================================================
# 3. Extract full polymer positions
# ============================================================

positions = defaultdict(dict)
position_errors = defaultdict(set)
position_scan_count = 0
position_target_count = 0

with gzip.open(
    INPUTS["positions"][0],
    "rt",
    newline="",
    encoding="utf-8",
) as f:

    reader = csv.DictReader(f)

    required = {
        "pdb_id",
        "entity_id",
        "label_asym_id",
        "label_seq_id",
        "sequence_index",
        "position_aligned_aa",
    }

    assert required.issubset(set(reader.fieldnames or []))

    for row in reader:
        position_scan_count += 1

        key = (
            row["pdb_id"].lower(),
            row["label_asym_id"],
        )

        if key not in target_keys:
            continue

        position_target_count += 1

        try:
            index = int(row["sequence_index"])
            label_seq = int(row["label_seq_id"])
        except (ValueError, TypeError):
            position_errors[key].add(
                "INVALID_POLYMER_POSITION_IDENTIFIER"
            )
            continue

        aa = clean(row["position_aligned_aa"])

        if aa not in CANONICAL | {"X"}:
            position_errors[key].add(
                "NONCANONICAL_POSITION_PROJECTION"
            )

        if index in positions[key]:
            position_errors[key].add(
                "DUPLICATE_SEQUENCE_INDEX"
            )
            continue

        positions[key][index] = (
            label_seq,
            aa,
            clean(row["entity_id"]),
        )

print("POSITION_ROWS_SCANNED:", position_scan_count)
print("TARGET_POSITION_ROWS:", position_target_count)
print("CHAINS_WITH_POSITION_REGISTRY:", len(positions))


# ============================================================
# 4. mmCIF utilities
# ============================================================

def cif_text(value):
    value = str(value)
    if value in {".", "?"}:
        return ""
    return clean(gemmi.cif.as_string(value))


def cif_columns(block, category, names):
    table = block.find_mmcif_category(category)

    if len(table) == 0:
        return []

    tags = list(table.tags)

    lookup = {
        name: (
            tags.index(category + name)
            if category + name in tags
            else None
        )
        for name in names
    }

    rows = []

    for row in table:
        rows.append({
            name: (
                cif_text(row[index])
                if index is not None
                else ""
            )
            for name, index in lookup.items()
        })

    return rows


def read_structure(row):
    path = Path(row["selected_structure_path"])

    if not path.is_absolute():
        path = Path(os.environ["ROOT"]) / path

    assert path.is_file(), ("STRUCTURE_MISSING", str(path))

    with open(path, "rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"

    if compressed:
        with gzip.open(path, "rb") as f:
            raw = f.read()
    else:
        raw = path.read_bytes()

    actual = hashlib.sha256(raw).hexdigest()

    assert actual == row["content_sha256"], (
        "STRUCTURE_CONTENT_HASH_MISMATCH",
        row["pdb_id"],
        actual,
    )

    document = gemmi.cif.read_string(raw.decode("utf-8"))

    return document.sole_block(), actual


def finite_float(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def sequence_hash(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def organism_metadata(block):
    result = defaultdict(set)

    specifications = [
        (
            "_entity_src_gen.",
            "pdbx_gene_src_scientific_name",
        ),
        (
            "_entity_src_nat.",
            "pdbx_organism_scientific",
        ),
        (
            "_pdbx_entity_src_syn.",
            "organism_scientific",
        ),
    ]

    for category, organism_field in specifications:
        for row in cif_columns(
            block,
            category,
            ["entity_id", organism_field],
        ):
            entity = row["entity_id"]
            organism = row[organism_field]

            if entity and organism:
                result[entity].add(organism)

    return result


ANTIBODY_PATTERN = re.compile(
    r"\b(?:antibody|immunoglobulin|nanobody|vhh|"
    r"scfv|fab|vn ar|vnar|single.domain antibody)\b",
    re.I,
)

FUSION_PATTERN = re.compile(
    r"\b(?:fusion|chimeric|chimera)\b",
    re.I,
)


# ============================================================
# 5. Coordinate observation
# ============================================================

def atom_observations(block, antigen_chains):

    table = block.find_mmcif_category("_atom_site.")

    result = defaultdict(
        lambda: {
            "atom_rows": 0,
            "valid_heavy_atom_rows": 0,
            "invalid_heavy_atom_rows": 0,
            "observed_label_seq_ids": set(),
            "ca_label_seq_ids": set(),
            "observed_components": set(),
        }
    )

    if len(table) == 0:
        return result

    tags = list(table.tags)

    required = [
        "label_asym_id",
        "label_seq_id",
        "label_atom_id",
        "label_comp_id",
        "type_symbol",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
        "occupancy",
    ]

    for name in required:
        assert "_atom_site." + name in tags, (
            "MISSING_ATOM_SITE_COLUMN", name
        )

    idx = {
        name: tags.index("_atom_site." + name)
        for name in required
    }

    model_tag = "_atom_site.pdbx_PDB_model_num"

    model_idx = (
        tags.index(model_tag)
        if model_tag in tags
        else None
    )

    for row in table:

        chain = cif_text(row[idx["label_asym_id"]])

        if chain not in antigen_chains:
            continue

        model = (
            cif_text(row[model_idx])
            if model_idx is not None
            else "1"
        )

        model = model or "1"

        obs = result[(chain, model)]
        obs["atom_rows"] += 1

        element = cif_text(
            row[idx["type_symbol"]]
        ).upper()

        if element in {"H", "D", "T"}:
            continue

        coords = [
            finite_float(row[idx[name]])
            for name in ("Cartn_x", "Cartn_y", "Cartn_z")
        ]

        occupancy = finite_float(
            row[idx["occupancy"]]
        )

        if (
            not element
            or any(x is None for x in coords)
            or occupancy is None
            or not 0 < occupancy <= 1
        ):
            obs["invalid_heavy_atom_rows"] += 1
            continue

        obs["valid_heavy_atom_rows"] += 1

        component = cif_text(
            row[idx["label_comp_id"]]
        )

        if component:
            obs["observed_components"].add(component)

        try:
            seq_id = int(
                cif_text(row[idx["label_seq_id"]])
            )
        except ValueError:
            continue

        obs["observed_label_seq_ids"].add(seq_id)

        atom_name = cif_text(
            row[idx["label_atom_id"]]
        )

        if atom_name == "CA" and element == "C":
            obs["ca_label_seq_ids"].add(seq_id)

    return result


# ============================================================
# 6. Antigen chain registry
# ============================================================

CHAIN_FIELDS = [
    "pdb_id",
    "ag_label_asym_id",
    "ag_entity_id",
    "entity_type",
    "polymer_type",
    "entity_description",
    "organisms_json",
    "mmcif_polymer_length",
    "registry_polymer_length",
    "full_position_aligned_sequence",
    "sequence_sha256",
    "unknown_residue_count",
    "unknown_residue_fraction",
    "position_registry_available",
    "position_registry_consistent",
    "known_antibody_domain_count",
    "known_antibody_domain_ids_json",
    "antibody_annotation_candidate",
    "fusion_annotation_candidate",
    "short_peptide_candidate",
    "available_models_json",
    "molecular_identity_status",
    "identity_review_flags_json",
    "structure_content_sha256",
    "structure_error",
    "biological_partner_validated",
    "training_eligible",
]

MODEL_FIELDS = [
    "pdb_id",
    "ag_label_asym_id",
    "selected_model",
    "atom_rows",
    "valid_heavy_atom_rows",
    "invalid_heavy_atom_rows",
    "observed_polymer_position_count",
    "ca_available_position_count",
    "observed_fraction",
    "ca_available_fraction",
    "observed_components_json",
    "unregistered_observed_positions_json",
    "coordinate_status",
    "coordinate_review_flags_json",
    "training_eligible",
]

chain_records = []
model_records = []
structure_errors = []
structure_hashes = {}
asym_entity_maps = {}

for structure_number, pdb in enumerate(
    sorted(target_chains), 1
):

    chains = target_chains[pdb]

    local_chain_records = []
    local_model_records = []

    try:
        block, content_hash = read_structure(
            structure_idx[pdb]
        )

        entry = cif_text(
            block.find_value("_entry.id") or ""
        ).lower()

        assert entry == pdb, (
            "ENTRY_ID_MISMATCH", pdb, entry
        )

        asym_rows = cif_columns(
            block,
            "_struct_asym.",
            ["id", "entity_id"],
        )

        entity_rows = cif_columns(
            block,
            "_entity.",
            ["id", "type", "pdbx_description"],
        )

        polymer_rows = cif_columns(
            block,
            "_entity_poly.",
            ["entity_id", "type"],
        )

        seq_rows = cif_columns(
            block,
            "_entity_poly_seq.",
            ["entity_id", "num", "mon_id"],
        )

        asym_idx = unique_index(
            asym_rows,
            lambda r: r["id"],
            pdb + ".struct_asym",
        )

        entity_idx = unique_index(
            entity_rows,
            lambda r: r["id"],
            pdb + ".entity",
        )

        poly_idx = unique_index(
            polymer_rows,
            lambda r: r["entity_id"],
            pdb + ".entity_poly",
        )

        entity_positions = defaultdict(set)

        for row in seq_rows:
            if row["entity_id"] and row["num"]:
                entity_positions[
                    row["entity_id"]
                ].add(int(row["num"]))

        organisms = organism_metadata(block)

        observations = atom_observations(
            block, chains
        )

        asym_entity_maps[pdb] = {
            key: row["entity_id"]
            for key, row in asym_idx.items()
        }

        for ag in sorted(chains):

            key = (pdb, ag)

            hold = set()
            review = set()

            asym = asym_idx.get(ag, {})
            entity_id = asym.get("entity_id", "")
            entity = entity_idx.get(entity_id, {})
            polymer = poly_idx.get(entity_id, {})

            entity_type = entity.get("type", "").lower()
            polymer_type = polymer.get("type", "")
            description = entity.get("pdbx_description", "")

            if not asym:
                hold.add("AG_LABEL_ASYM_NOT_FOUND")

            if not entity_id or not entity:
                hold.add("AG_ENTITY_NOT_FOUND")

            if entity_type == "polymer" and not polymer_type:
                hold.add("POLYMER_TYPE_UNAVAILABLE")

            mm_positions = entity_positions.get(
                entity_id, set()
            )

            registry = positions.get(key, {})
            ordered = sorted(registry)

            registry_labels = {
                value[0] for value in registry.values()
            }

            registry_entities = {
                value[2] for value in registry.values()
            }

            is_l_protein = (
                polymer_type.lower() == "polypeptide(l)"
            )

            # The frozen AA registry is interpreted as an
            # amino-acid sequence only for L-polypeptides.
            sequence = (
                "".join(registry[i][1] for i in ordered)
                if is_l_protein
                else ""
            )

            consistent = bool(registry)

            if registry:

                if registry_entities != {entity_id}:
                    hold.add("REGISTRY_ENTITY_MISMATCH")
                    consistent = False

                if len(registry_labels) != len(registry):
                    hold.add("DUPLICATE_LABEL_SEQ_ID")
                    consistent = False

                if ordered != list(
                    range(1, len(ordered) + 1)
                ):
                    hold.add("NONCONTIGUOUS_SEQUENCE_INDEX")
                    consistent = False

                if registry_labels != mm_positions:
                    hold.add("POLYMER_POSITION_SET_MISMATCH")
                    consistent = False

                if position_errors.get(key):
                    hold.update(position_errors[key])
                    consistent = False

            elif is_l_protein:
                hold.add("PROTEIN_POSITION_REGISTRY_MISSING")

            if is_l_protein and not mm_positions:
                hold.add("PROTEIN_POLYMER_SEQUENCE_MISSING")

            known_domains = domains_by_chain.get(key, [])

            antibody_candidate = bool(
                known_domains
                or ANTIBODY_PATTERN.search(description)
            )

            fusion_candidate = bool(
                FUSION_PATTERN.search(description)
            )

            short_candidate = (
                is_l_protein
                and 0 < len(mm_positions) < SHORT_PEPTIDE_LENGTH
            )

            if antibody_candidate:
                review.add("ANTIBODY_RELATED_CANDIDATE")

            if fusion_candidate:
                review.add("FUSION_ANNOTATION_CANDIDATE")

            if short_candidate:
                review.add("SHORT_PEPTIDE_CANDIDATE")

            unknown_count = sequence.count("X")

            if unknown_count:
                review.add("UNKNOWN_SEQUENCE_POSITIONS")

            if not description:
                review.add("ENTITY_DESCRIPTION_UNAVAILABLE")

            if hold:
                status = "HOLD_MOLECULAR_IDENTITY"

            elif entity_type != "polymer":
                status = (
                    "OUT_OF_SCOPE_NONPOLYMER"
                    if entity_type in {
                        "non-polymer", "water", "branched"
                    }
                    else "REVIEW_ENTITY_TYPE"
                )

            elif is_l_protein:
                status = (
                    "REVIEW_PROTEIN_IDENTITY"
                    if review
                    else "PASS_PROTEIN_IDENTITY"
                )

            elif (
                "ribonucleotide" in polymer_type.lower()
                or "deoxyribonucleotide" in polymer_type.lower()
            ):
                status = "OUT_OF_SCOPE_NUCLEIC_ACID"

            else:
                status = "REVIEW_OTHER_POLYMER"

            available_models = sorted({
                model
                for chain, model in observations
                if chain == ag
            })

            local_chain_records.append({
                "pdb_id": pdb,
                "ag_label_asym_id": ag,
                "ag_entity_id": entity_id,
                "entity_type": entity_type,
                "polymer_type": polymer_type,
                "entity_description": description,
                "organisms_json": jdump(
                    sorted(organisms.get(entity_id, set()))
                ),
                "mmcif_polymer_length": len(mm_positions),
                "registry_polymer_length": len(registry),
                "full_position_aligned_sequence": sequence,
                "sequence_sha256": (
                    sequence_hash(sequence) if sequence else ""
                ),
                "unknown_residue_count": (
                    unknown_count if is_l_protein else ""
                ),
                "unknown_residue_fraction": (
                    unknown_count / len(sequence)
                    if sequence else ""
                ),
                "position_registry_available": (
                    str(bool(registry)).upper()
                ),
                "position_registry_consistent": (
                    str(consistent).upper()
                    if registry else "NOT_APPLICABLE_OR_MISSING"
                ),
                "known_antibody_domain_count": len(known_domains),
                "known_antibody_domain_ids_json": jdump([
                    d["physical_domain_id"]
                    for d in known_domains
                ]),
                "antibody_annotation_candidate": (
                    str(antibody_candidate).upper()
                ),
                "fusion_annotation_candidate": (
                    str(fusion_candidate).upper()
                ),
                "short_peptide_candidate": (
                    str(short_candidate).upper()
                ),
                "available_models_json": jdump(available_models),
                "molecular_identity_status": status,
                "identity_review_flags_json": jdump(
                    sorted(hold | review)
                ),
                "structure_content_sha256": content_hash,
                "structure_error": "",
                "biological_partner_validated": "FALSE",
                "training_eligible": "FALSE",
            })

            # Model-specific coordinate evidence.
            for model in sorted(target_models[key]):

                obs = observations.get((ag, model), {})

                observed = obs.get(
                    "observed_label_seq_ids", set()
                )

                ca = obs.get(
                    "ca_label_seq_ids", set()
                )

                valid_atoms = obs.get(
                    "valid_heavy_atom_rows", 0
                )

                invalid_atoms = obs.get(
                    "invalid_heavy_atom_rows", 0
                )

                observed_valid = observed & mm_positions
                ca_valid = ca & mm_positions

                unregistered = observed - mm_positions

                coord_flags = set()

                if not model:
                    coord_status = "HOLD_MODEL_UNRESOLVED"

                elif not valid_atoms:
                    coord_status = "HOLD_NO_VALID_HEAVY_ATOMS"

                elif is_l_protein and not observed_valid:
                    coord_status = "HOLD_NO_MAPPED_PROTEIN_COORDINATES"

                elif unregistered and mm_positions:
                    coord_status = "REVIEW_COORDINATE_MAPPING"
                    coord_flags.add(
                        "OBSERVED_POSITION_OUTSIDE_POLYMER"
                    )

                elif is_l_protein and not ca_valid:
                    coord_status = "REVIEW_NO_CA"

                elif invalid_atoms:
                    coord_status = "REVIEW_INVALID_ATOM_ROWS"

                else:
                    coord_status = "PASS_COORDINATE_OBSERVATION"

                if (
                    is_l_protein
                    and mm_positions
                    and len(observed_valid) < len(mm_positions)
                ):
                    coord_flags.add(
                        "PARTIAL_POLYMER_OBSERVATION"
                    )

                if (
                    is_l_protein
                    and mm_positions
                    and len(ca_valid) < len(mm_positions)
                ):
                    coord_flags.add("PARTIAL_CA_COVERAGE")

                if invalid_atoms:
                    coord_flags.add("INVALID_HEAVY_ATOM_ROWS")

                local_model_records.append({
                    "pdb_id": pdb,
                    "ag_label_asym_id": ag,
                    "selected_model": model,
                    "atom_rows": obs.get("atom_rows", 0),
                    "valid_heavy_atom_rows": valid_atoms,
                    "invalid_heavy_atom_rows": invalid_atoms,
                    "observed_polymer_position_count": len(
                        observed_valid
                    ),
                    "ca_available_position_count": len(ca_valid),
                    "observed_fraction": (
                        len(observed_valid) / len(mm_positions)
                        if mm_positions else ""
                    ),
                    "ca_available_fraction": (
                        len(ca_valid) / len(mm_positions)
                        if is_l_protein and mm_positions else ""
                    ),
                    "observed_components_json": jdump(
                        sorted(obs.get("observed_components", set()))
                    ),
                    "unregistered_observed_positions_json": jdump(
                        sorted(unregistered)
                    ),
                    "coordinate_status": coord_status,
                    "coordinate_review_flags_json": jdump(
                        sorted(coord_flags)
                    ),
                    "training_eligible": "FALSE",
                })

        assert len(local_chain_records) == len(chains)

        chain_records.extend(local_chain_records)
        model_records.extend(local_model_records)

        structure_hashes[pdb] = content_hash

    except Exception as exc:

        error = type(exc).__name__ + ": " + str(exc)

        structure_errors.append({
            "pdb_id": pdb,
            "affected_antigen_chain_count": len(chains),
            "error": error,
            "training_eligible": "FALSE",
        })

        print("STRUCTURE_HOLD", pdb, error)

        for ag in sorted(chains):

            record = dict.fromkeys(CHAIN_FIELDS, "")

            record.update({
                "pdb_id": pdb,
                "ag_label_asym_id": ag,
                "molecular_identity_status": (
                    "HOLD_STRUCTURE_PROCESSING_ERROR"
                ),
                "identity_review_flags_json": jdump([
                    "STRUCTURE_PROCESSING_ERROR"
                ]),
                "structure_error": error,
                "biological_partner_validated": "FALSE",
                "training_eligible": "FALSE",
            })

            chain_records.append(record)

            for model in sorted(target_models[(pdb, ag)]):

                record = dict.fromkeys(MODEL_FIELDS, "")

                record.update({
                    "pdb_id": pdb,
                    "ag_label_asym_id": ag,
                    "selected_model": model,
                    "coordinate_status": (
                        "HOLD_STRUCTURE_PROCESSING_ERROR"
                    ),
                    "coordinate_review_flags_json": jdump([
                        "STRUCTURE_PROCESSING_ERROR"
                    ]),
                    "training_eligible": "FALSE",
                })

                model_records.append(record)

    if (
        structure_number % 100 == 0
        or structure_number == len(target_chains)
    ):
        print(
            "PROCESSED",
            structure_number,
            "/",
            len(target_chains),
            "PASS", len(structure_hashes),
            "HOLD", len(structure_errors),
            "AG_CHAINS", len(chain_records),
            flush=True,
        )


# ============================================================
# 7. Pair-level evidence integration
# ============================================================

chain_idx = unique_index(
    chain_records,
    lambda r: (r["pdb_id"], r["ag_label_asym_id"]),
    "antigen_chains",
)

model_idx = unique_index(
    model_records,
    lambda r: (
        r["pdb_id"],
        r["ag_label_asym_id"],
        r["selected_model"],
    ),
    "antigen_models",
)

pair_records = []

for pair in pairs:

    pdb = pair["pdb_id"].lower()
    ag = pair["ag_label_asym_id"]
    nb = pair["nb_label_asym_id"]
    model = clean(pair["selected_model"])

    chain = chain_idx[(pdb, ag)]
    coords = model_idx[(pdb, ag, model)]
    domain = domain_idx[pair["physical_domain_id"]]

    nb_entity = clean(domain["entity_id"])
    ag_entity = chain["ag_entity_id"]

    flags = set(
        json.loads(chain["identity_review_flags_json"])
    )

    flags.update(
        json.loads(coords["coordinate_review_flags_json"])
    )

    molecular_status = chain["molecular_identity_status"]
    coordinate_status = coords["coordinate_status"]

    cif_nb_entity = asym_entity_maps.get(
        pdb, {}
    ).get(nb, "")

    nb_entity_mismatch = (
        not cif_nb_entity
        or not nb_entity
        or cif_nb_entity != nb_entity
    )

    if nb_entity_mismatch:
        flags.add("NB_ENTITY_CROSSCHECK_UNRESOLVED")

    if nb_entity and ag_entity:
        same_entity = nb_entity == ag_entity
        entity_relation = (
            "SAME_ENTITY"
            if same_entity else "DISTINCT_ENTITIES"
        )
    else:
        same_entity = False
        entity_relation = "UNRESOLVED"

    if same_entity:
        flags.add("NB_AG_SAME_ENTITY")

    if (
        molecular_status.startswith("HOLD")
        or nb_entity_mismatch
    ):
        status = "HOLD_ANTIGEN_IDENTITY"

    elif molecular_status.startswith("OUT_OF_SCOPE"):
        status = "OUT_OF_SCOPE_ANTIGEN_TYPE"

    elif coordinate_status.startswith("HOLD"):
        status = "HOLD_ANTIGEN_COORDINATES"

    elif (
        molecular_status.startswith("REVIEW")
        or coordinate_status.startswith("REVIEW")
        or same_entity
    ):
        status = "REVIEW_ANTIGEN_IDENTITY"

    else:
        status = "PASS_ANTIGEN_IDENTITY"

    record = dict(pair)

    record.update({
        "nb_entity_id": nb_entity,
        "ag_entity_id": ag_entity,
        "nb_ag_entity_relationship": entity_relation,
        "ag_entity_type": chain["entity_type"],
        "ag_polymer_type": chain["polymer_type"],
        "ag_entity_description": chain["entity_description"],
        "ag_polymer_length": chain["mmcif_polymer_length"],
        "ag_sequence_sha256": chain["sequence_sha256"],
        "ag_unknown_residue_count": chain["unknown_residue_count"],
        "ag_observed_fraction": coords["observed_fraction"],
        "ag_ca_available_fraction": coords["ca_available_fraction"],
        "ag_molecular_identity_status": molecular_status,
        "ag_coordinate_status": coordinate_status,
        "antigen_identity_status": status,
        "antigen_identity_flags_json": jdump(sorted(flags)),
        "antigen_identity_validated": (
            "TRUE" if status == "PASS_ANTIGEN_IDENTITY"
            else "FALSE"
        ),
        "biological_assembly_validated": "FALSE",
        "physical_interaction_validated": "FALSE",
        "biological_partner_validated": "FALSE",
        "training_eligible": "FALSE",
    })

    pair_records.append(record)


# ============================================================
# 8. Statistics and review registries
# ============================================================

chain_status_counts = Counter(
    r["molecular_identity_status"]
    for r in chain_records
)

pair_status_counts = Counter(
    r["antigen_identity_status"]
    for r in pair_records
)

polymer_chain_counts = Counter(
    r["polymer_type"] or "UNAVAILABLE"
    for r in chain_records
)

polymer_pair_counts = Counter(
    r["ag_polymer_type"] or "UNAVAILABLE"
    for r in pair_records
)

coordinate_counts = Counter(
    r["coordinate_status"]
    for r in model_records
)

flag_counts = Counter()

for row in pair_records:
    flag_counts.update(
        json.loads(row["antigen_identity_flags_json"])
    )

review_records = [
    r for r in pair_records
    if r["antigen_identity_status"] != "PASS_ANTIGEN_IDENTITY"
]

# Keep REVIEW candidates available for assembly analysis.
# These are not final biological or training approvals.

assembly_candidates = [
    r for r in pair_records
    if r["antigen_identity_status"] in {
        "PASS_ANTIGEN_IDENTITY",
        "REVIEW_ANTIGEN_IDENTITY",
    }
    and r["ag_polymer_type"].lower() == "polypeptide(l)"
]

assembly_candidate_ids = {
    r["physical_pair_candidate_id"]
    for r in assembly_candidates
}

deferred_records = [
    r for r in pair_records
    if r["physical_pair_candidate_id"]
    not in assembly_candidate_ids
]

lengths = sorted(
    int(r["mmcif_polymer_length"])
    for r in chain_records
    if r["polymer_type"].lower() == "polypeptide(l)"
    and r["mmcif_polymer_length"]
    and int(r["mmcif_polymer_length"]) > 0
)


def percentile(values, q):
    if not values:
        return None

    x = (len(values) - 1) * q
    low = math.floor(x)
    high = math.ceil(x)

    return (
        values[low]
        + (values[high] - values[low]) * (x - low)
    )


length_stats = {
    "count": len(lengths),
    "min": min(lengths) if lengths else None,
    "q1": percentile(lengths, 0.25),
    "median": percentile(lengths, 0.50),
    "q3": percentile(lengths, 0.75),
    "max": max(lengths) if lengths else None,
    "mean": sum(lengths) / len(lengths) if lengths else None,
}


# ============================================================
# 9. Final consistency and integrity
# ============================================================

assert set(chain_idx) == target_keys

expected_model_keys = {
    (pdb, ag, model)
    for (pdb, ag), models in target_models.items()
    for model in models
}

assert set(model_idx) == expected_model_keys

assert len(pair_records) == 4701

assert {
    r["physical_pair_candidate_id"]
    for r in pair_records
} == set(pair_idx)

assert len(pair_records) == sum(pair_status_counts.values())

assert len(assembly_candidates) + len(deferred_records) == 4701

assert sum(
    int(r["source_record_count"]) for r in pair_records
) == 5734

assert all(
    r["training_eligible"] == "FALSE"
    for r in chain_records + model_records + pair_records
)

assert all(
    r["biological_partner_validated"] == "FALSE"
    for r in pair_records
)

assert (
    len(structure_hashes) + len(structure_errors)
    == len(target_chains)
)

for name, (path, _) in INPUTS.items():
    assert sha256(path) == input_hashes[name], (
        "INPUT_CHANGED_DURING_EXECUTION", name
    )

print("FINAL_CONSISTENCY: PASS")
print("REGISTRY_INPUT_INTEGRITY: PASS")


# ============================================================
# 10. Stage and export outputs
# ============================================================

pair_fields = list(pair_records[0])

outputs = {
    "antigen_chain_identity_registry.csv": (
        chain_records, CHAIN_FIELDS
    ),
    "antigen_model_observation_registry.csv": (
        model_records, MODEL_FIELDS
    ),
    "pair_antigen_identity_registry.csv": (
        pair_records, pair_fields
    ),
    "antigen_identity_review_registry.csv": (
        review_records, pair_fields
    ),
    "assembly_analysis_candidates.csv": (
        assembly_candidates, pair_fields
    ),
    "assembly_analysis_deferred_registry.csv": (
        deferred_records, pair_fields
    ),
    "source_linkage_hold_registry.csv": (
        linkage_holds, list(linkage_holds[0])
    ),
    "antigen_structure_error_registry.csv": (
        structure_errors,
        [
            "pdb_id",
            "affected_antigen_chain_count",
            "error",
            "training_eligible",
        ],
    ),
    "structure_content_validation_registry.csv": (
        [
            {
                "pdb_id": pdb,
                "content_sha256": digest,
                "status": "PINNED_CONTENT_PASS",
            }
            for pdb, digest in sorted(structure_hashes.items())
        ],
        ["pdb_id", "content_sha256", "status"],
    ),
}

with tempfile.TemporaryDirectory(
    prefix=".04b_staging_",
    dir=OUT,
) as temp:

    staging = Path(temp)
    output_hashes = {}

    for filename, (rows, fields) in outputs.items():

        path = staging / filename

        write_csv(path, rows, fields)

        output_hashes[filename] = sha256(path)

        print("OUTPUT", filename, len(rows))

    summary = {
        "stage": "V3-04B",
        "policy": POLICY,
        "dataset_role": "NAI_FINE_TUNING_AND_EVALUATION",
        "pretraining_dataset": "PPIRef50K",
        "gemmi_version": gemmi.__version__,
        "short_peptide_review_threshold": SHORT_PEPTIDE_LENGTH,
        "input_hashes": input_hashes,
        "output_hashes": output_hashes,
        "input_pair_count": len(pairs),
        "output_pair_count": len(pair_records),
        "linked_source_record_count": 5734,
        "preserved_source_linkage_hold_count": len(linkage_holds),
        "unique_antigen_chain_count": len(chain_records),
        "antigen_chain_model_count": len(model_records),
        "target_structure_count": len(target_chains),
        "structure_content_pass_count": len(structure_hashes),
        "structure_error_count": len(structure_errors),
        "position_rows_scanned": position_scan_count,
        "target_position_rows": position_target_count,
        "chain_molecular_status_counts": dict(chain_status_counts),
        "pair_antigen_status_counts": dict(pair_status_counts),
        "polymer_type_chain_counts": dict(polymer_chain_counts),
        "polymer_type_pair_counts": dict(polymer_pair_counts),
        "coordinate_status_counts": dict(coordinate_counts),
        "pair_review_flag_counts": dict(flag_counts),
        "protein_antigen_length_statistics": length_stats,
        "same_entity_pair_count": sum(
            r["nb_ag_entity_relationship"] == "SAME_ENTITY"
            for r in pair_records
        ),
        "assembly_analysis_candidate_count": len(
            assembly_candidates
        ),
        "assembly_analysis_deferred_count": len(
            deferred_records
        ),
        "pair_records_removed": 0,
        "source_records_removed": 0,
        "coordinates_modified": False,
        "sequences_modified": False,
        "antigen_geometry_validated": False,
        "biological_assembly_validated": False,
        "physical_interaction_validated": False,
        "biological_partner_validated_count": 0,
        "training_eligible_count": 0,
        "final_consistency_pass": True,
        "registry_input_integrity_pass": True,
        "all_structure_content_checks_pass": (
            not structure_errors
        ),
        "elapsed_seconds": round(time.time() - START, 3),
    }

    summary_path = staging / "antigen_identity_summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Publish the summary last as the completion marker.
    final_summary = OUT / summary_path.name

    if final_summary.exists():
        final_summary.unlink()

    for filename in outputs:
        os.replace(staging / filename, OUT / filename)

    os.replace(summary_path, final_summary)

print(json.dumps(summary, indent=2, ensure_ascii=False))


# ============================================================
# 11. Representative cases
# ============================================================

targets = {
    "10ne", "8fis", "8h3m", "6ysq",
    "3g9a", "2xv6", "4gft", "8xld",
}

print("=== REPRESENTATIVE ANTIGEN CASES ===")

for row in pair_records:

    if row["pdb_id"] in targets:

        print(
            row["pdb_id"],
            "NB=" + row["nb_label_asym_id"],
            "AG=" + row["ag_label_asym_id"],
            "TYPE=" + row["ag_polymer_type"],
            "LENGTH=" + str(row["ag_polymer_length"]),
            "ENTITY_RELATION=" + row["nb_ag_entity_relationship"],
            row["antigen_identity_status"],
            row["antigen_identity_flags_json"],
        )

print("=== V3-04B COMPLETE ===")
