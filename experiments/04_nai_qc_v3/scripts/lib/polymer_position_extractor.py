from __future__ import annotations

import gzip
import hashlib

from pathlib import Path
from collections import defaultdict, Counter

from Bio.PDB.MMCIF2Dict import MMCIF2Dict


class PolymerExtractionError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise PolymerExtractionError(message)


def valid_id(value):
    return value not in {"", ".", "?"}


def valid_position(value):
    return (
        isinstance(value, str)
        and value.isascii()
        and value.isdigit()
        and int(value) > 0
    )


def load_verified_cif(path, expected_sha256):

    path = Path(path)

    require(
        path.is_file(),
        f"STRUCTURE_NOT_FOUND: {path}"
    )

    with path.open("rb") as f:
        is_gzip = f.read(2) == b"\x1f\x8b"

    opener = gzip.open if is_gzip else open

    h = hashlib.sha256()

    with opener(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    actual = h.hexdigest()

    require(
        actual == expected_sha256,
        f"STRUCTURE_CONTENT_HASH_MISMATCH: {path}"
    )

    with opener(
        path, "rt", encoding="utf-8"
    ) as f:
        return MMCIF2Dict(f)


def category_rows(cif, category, required_fields):

    columns = {}

    for field in required_fields:

        key = f"{category}.{field}"

        require(
            key in cif,
            f"MISSING_MMCIF_FIELD: {key}"
        )

        columns[field] = cif[key]

    lengths = {
        len(values)
        for values in columns.values()
    }

    require(
        len(lengths) == 1,
        f"CATEGORY_LENGTH_MISMATCH: {category}"
    )

    n = next(iter(lengths))

    for i in range(n):

        yield {
            field: values[i]
            for field, values in columns.items()
        }


def extract_polymer_positions(pdb_id, cif):

    # ======================================
    # 1. Protein entity identification
    # ======================================

    protein_entities = set()

    for row in category_rows(
        cif,
        "_entity_poly",
        ["entity_id", "type"],
    ):

        if row["type"].strip().lower() == "polypeptide(l)":

            protein_entities.add(
                row["entity_id"]
            )

    require(
        protein_entities,
        f"NO_PROTEIN_ENTITIES: {pdb_id}"
    )

    # ======================================
    # 2. Label chain -> entity mapping
    # ======================================

    chain_to_entity = {}

    for row in category_rows(
        cif,
        "_struct_asym",
        ["id", "entity_id"],
    ):

        chain = row["id"]
        entity = row["entity_id"]

        if entity not in protein_entities:
            continue

        require(
            chain not in chain_to_entity,
            f"DUPLICATE_LABEL_CHAIN: {pdb_id}:{chain}"
        )

        chain_to_entity[chain] = entity

    require(
        chain_to_entity,
        f"NO_PROTEIN_CHAINS: {pdb_id}"
    )

    # ======================================
    # 3. Entity-level polymer positions
    # ======================================

    entity_positions = defaultdict(
        lambda: defaultdict(set)
    )

    entity_raw_rows = defaultdict(list)

    for row in category_rows(
        cif,
        "_entity_poly_seq",
        ["entity_id", "num", "mon_id"],
    ):

        entity = row["entity_id"]

        if entity not in protein_entities:
            continue

        pos = row["num"]
        comp = row["mon_id"]

        require(
            valid_position(pos),
            f"INVALID_ENTITY_POSITION: "
            f"{pdb_id}:{entity}:{pos}"
        )

        require(
            valid_id(comp),
            f"INVALID_ENTITY_COMPONENT: "
            f"{pdb_id}:{entity}:{pos}"
        )

        entity_positions[entity][pos].add(comp)

        entity_raw_rows[
            (entity, pos, comp)
        ].append(row)

    require(
        set(entity_positions) == protein_entities,
        f"ENTITY_SEQUENCE_COVERAGE_MISMATCH: {pdb_id}"
    )

    # ======================================
    # 4. Chain-level polymer positions
    # ======================================

    chain_positions = defaultdict(
        lambda: defaultdict(set)
    )

    chain_raw_rows = defaultdict(list)

    for row in category_rows(
        cif,
        "_pdbx_poly_seq_scheme",
        ["asym_id", "entity_id", "seq_id", "mon_id"],
    ):

        chain = row["asym_id"]
        entity = row["entity_id"]

        if (
            chain not in chain_to_entity
            and entity not in protein_entities
        ):
            continue

        require(
            chain in chain_to_entity,
            f"UNREGISTERED_PROTEIN_CHAIN: "
            f"{pdb_id}:{chain}"
        )

        require(
            chain_to_entity[chain] == entity,
            f"CHAIN_ENTITY_MISMATCH: "
            f"{pdb_id}:{chain}:{entity}"
        )

        pos = row["seq_id"]
        comp = row["mon_id"]

        require(
            valid_position(pos),
            f"INVALID_CHAIN_POSITION: "
            f"{pdb_id}:{chain}:{pos}"
        )

        require(
            valid_id(comp),
            f"INVALID_CHAIN_COMPONENT: "
            f"{pdb_id}:{chain}:{pos}"
        )

        chain_positions[chain][pos].add(comp)

        chain_raw_rows[
            (chain, pos, comp)
        ].append(row)

    require(
        set(chain_positions) == set(chain_to_entity),
        f"CHAIN_SEQUENCE_COVERAGE_MISMATCH: {pdb_id}"
    )

    # ======================================
    # 5. Entity-chain consistency
    # ======================================

    for chain, entity in chain_to_entity.items():

        ep = entity_positions[entity]
        cp = chain_positions[chain]

        require(
            set(ep) == set(cp),
            f"ENTITY_CHAIN_POSITION_SET_MISMATCH: "
            f"{pdb_id}:{chain}:"
            f"entity_only={sorted(set(ep) - set(cp))}:"
            f"chain_only={sorted(set(cp) - set(ep))}"
        )

        for pos in ep:

            require(
                ep[pos] == cp[pos],
                f"ENTITY_CHAIN_COMPONENT_SET_MISMATCH: "
                f"{pdb_id}:{chain}:{pos}:"
                f"entity={sorted(ep[pos])}:"
                f"chain={sorted(cp[pos])}"
            )

    # ======================================
    # 6. Numbered atom-site observations
    # ======================================

    atom_component_counts = Counter()

    unnumbered_atom_rows = 0

    for row in category_rows(
        cif,
        "_atom_site",
        [
            "label_asym_id",
            "label_seq_id",
            "label_comp_id",
        ],
    ):

        chain = row["label_asym_id"]

        if chain not in chain_to_entity:
            continue

        pos = row["label_seq_id"]
        comp = row["label_comp_id"]

        if not valid_position(pos):

            unnumbered_atom_rows += 1
            continue

        atom_component_counts[
            (chain, pos, comp)
        ] += 1

    # ======================================
    # 7. Position/component key validation
    # ======================================

    position_keys = {
        (chain, pos)
        for chain, positions in chain_positions.items()
        for pos in positions
    }

    component_keys = {
        (chain, pos, comp)
        for chain, positions in chain_positions.items()
        for pos, components in positions.items()
        for comp in components
    }

    atom_component_keys = set(
        atom_component_counts
    )

    atom_position_keys = {
        key[:2]
        for key in atom_component_keys
    }

    unmatched_atom_positions = (
        atom_position_keys - position_keys
    )

    unmatched_atom_components = (
        atom_component_keys - component_keys
    )

    require(
        not unmatched_atom_positions,
        f"ATOM_POSITION_NOT_IN_POLYMER: "
        f"{pdb_id}:{sorted(unmatched_atom_positions)[:20]}"
    )

    require(
        not unmatched_atom_components,
        f"ATOM_COMPONENT_NOT_IN_POLYMER: "
        f"{pdb_id}:{sorted(unmatched_atom_components)[:20]}"
    )

    # ======================================
    # 8. Construct position records
    # ======================================

    records = []

    for chain in sorted(chain_positions):

        entity = chain_to_entity[chain]

        positions = chain_positions[chain]

        numeric_positions = [
            int(pos)
            for pos in positions
        ]

        require(
            len(numeric_positions)
            == len(set(numeric_positions)),
            f"AMBIGUOUS_NUMERIC_POSITION: "
            f"{pdb_id}:{chain}"
        )

        ordered_positions = sorted(
            positions,
            key=int
        )

        for sequence_index, pos in enumerate(
            ordered_positions, 1
        ):

            components = sorted(
                positions[pos]
            )

            records.append({
                "pdb_id": pdb_id,
                "entity_id": entity,
                "label_asym_id": chain,
                "label_seq_id": pos,
                "sequence_index": sequence_index,
                "raw_components": components,

                "component_alternative_count": len(
                    components
                ),

                "numbered_atom_site_present": (
                    (chain, pos) in atom_position_keys
                ),

                "component_atom_site_counts": {
                    comp: atom_component_counts.get(
                        (chain, pos, comp), 0
                    )
                    for comp in components
                },

                "coordinate_validation_status": "PENDING",

                "graph_node_eligibility_status":
                    "PENDING_STRUCTURAL_QC",

                "training_eligible": False,
            })

    # ======================================
    # 9. Extraction summary
    # ======================================

    summary = {
        "pdb_id": pdb_id,

        "protein_entity_count": len(
            protein_entities
        ),

        "protein_chain_count": len(
            chain_to_entity
        ),

        "entity_polymer_positions": sum(
            len(positions)
            for positions in entity_positions.values()
        ),

        "entity_component_entries": len(
            entity_raw_rows
        ),

        "chain_polymer_positions": len(
            position_keys
        ),

        "chain_component_entries": len(
            component_keys
        ),

        "atom_site_positions": len(
            atom_position_keys
        ),

        "atom_site_component_entries": len(
            atom_component_keys
        ),

        "absent_polymer_positions": len(
            position_keys - atom_position_keys
        ),

        "unnumbered_protein_atom_rows":
            unnumbered_atom_rows,

        "entity_multi_component_positions": sum(
            len(comps) > 1
            for positions in entity_positions.values()
            for comps in positions.values()
        ),

        "chain_multi_component_positions": sum(
            len(comps) > 1
            for positions in chain_positions.values()
            for comps in positions.values()
        ),

        "duplicate_entity_component_rows": sum(
            len(rows) - 1
            for rows in entity_raw_rows.values()
        ),

        "duplicate_chain_component_rows": sum(
            len(rows) - 1
            for rows in chain_raw_rows.values()
        ),

        "unmatched_atom_positions": len(
            unmatched_atom_positions
        ),

        "unmatched_atom_components": len(
            unmatched_atom_components
        ),

        "entity_chain_consistency_pass": True,
        "coordinate_validation_complete": False,
        "training_eligible": False,
    }

    require(
        len(records) == len(position_keys),
        f"POSITION_RECORD_COUNT_MISMATCH: {pdb_id}"
    )

    return records, summary
