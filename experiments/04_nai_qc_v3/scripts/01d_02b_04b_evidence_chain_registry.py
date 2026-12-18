import os
import csv
import gzip
import json
import hashlib
import tempfile
import shutil

from pathlib import Path
from io import StringIO
from collections import Counter, defaultdict
from datetime import datetime, timezone

from Bio.PDB.MMCIF2Dict import MMCIF2Dict


ROOT = Path(os.environ["ROOT"])
REG = Path(os.environ["REG"])
CHEM = Path(os.environ["CHEM"])
CORE = Path(os.environ["CORE"])
MAP = Path(os.environ["MAP"])

VALID = CHEM / (
    "01d_02b_03d_03_04_"
    "independent_mapping_validation_summary.json"
)

OUT = CHEM / "01d_02b_04b_evidence_chain_pilot"

NULL = {"", ".", "?"}

CATEGORIES = {
    "_pdbx_struct_mod_residue": "MODIFICATION_ANNOTATION",
    "_struct_conn": "STRUCTURAL_CONNECTION",
    "_struct_ref": "REFERENCE_SEQUENCE",
    "_struct_ref_seq": "REFERENCE_ALIGNMENT",
    "_struct_ref_seq_dif": "REFERENCE_DISCREPANCY",
    "_chem_comp": "LOCAL_COMPONENT_DEFINITION",
}

SOURCE_CATEGORIES = [
    "_entity_src_gen",
    "_entity_src_nat",
    "_pdbx_entity_src_syn",
]

EXPECTED_COUNTS = {
    "_pdbx_struct_mod_residue": 52,
    "_struct_conn": 157,
    "_struct_ref": 37,
    "_struct_ref_seq": 55,
    "_struct_ref_seq_dif": 253,
    "_chem_comp": 305,
}

csv.field_size_limit(100 * 1024 * 1024)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def jd(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def stable_id(value):
    return hashlib.sha256(
        jd(value).encode("utf-8")
    ).hexdigest()


def tf(value):
    return "TRUE" if value else "FALSE"


def read_csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open

    with opener(
        path, "rt", encoding="utf-8", newline=""
    ) as f:
        reader = csv.DictReader(f)

        require(
            reader.fieldnames
            and len(reader.fieldnames)
            == len(set(reader.fieldnames)),
            f"INVALID_HEADER: {path}"
        )

        return list(reader)


def unique_index(rows, key_fn):
    result = {}

    for row in rows:
        key = key_fn(row)
        require(key not in result, f"DUPLICATE_KEY: {key}")
        result[key] = row

    return result


def category(cif, prefix):

    columns = {
        k.split(".", 1)[1]: v
        for k, v in cif.items()
        if k.startswith(prefix + ".")
    }

    if not columns:
        return []

    lengths = {len(v) for v in columns.values()}

    require(
        len(lengths) == 1,
        f"CATEGORY_LENGTH_MISMATCH: {prefix}"
    )

    return [
        {
            field: values[i]
            for field, values in columns.items()
        }
        for i in range(next(iter(lengths)))
    ]


def load_cif(path, expected):

    with path.open("rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"

    opener = gzip.open if compressed else open

    with opener(path, "rb") as f:
        raw = f.read()

    require(
        hashlib.sha256(raw).hexdigest() == expected,
        f"STRUCTURE_HASH_MISMATCH: {path}"
    )

    return MMCIF2Dict(
        StringIO(raw.decode("utf-8"))
    )


def write_registry(path, rows):

    require(bool(rows), f"EMPTY_REGISTRY: {path}")

    fields = list(rows[0])

    require(
        all(set(r) == set(fields) for r in rows),
        f"INCONSISTENT_SCHEMA: {path}"
    )

    with gzip.open(
        path, "wt", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    expected = [
        {k: str(v) for k, v in row.items()}
        for row in rows
    ]

    require(
        read_csv(path) == expected,
        f"SERIALIZATION_MISMATCH: {path}"
    )


require(not OUT.exists(), f"OUTPUT_EXISTS: {OUT}")


# ==========================================
# 1. Previous validation provenance
# ==========================================

expected_validation_hash = (
    "8af954353fca6cb6f9a983dc3e6ddc250"
    "52762cb2c0da74ab9b042f384ffb91d"
)

require(
    sha256(VALID) == expected_validation_hash,
    "VALIDATION_HASH_MISMATCH"
)

validation = json.loads(VALID.read_text())

for flag in (
    "independent_observation_validation_complete",
    "independent_mapping_validation_complete",
    "integrated_cross_registry_validation_pass",
):
    require(validation[flag] is True, flag)

for name, digest in validation[
    "verified_input_files"
].items():

    require(
        sha256(ROOT / name) == digest,
        f"INPUT_HASH_MISMATCH: {name}"
    )

print("PREVIOUS_VALIDATION_PROVENANCE_PASS")


# ==========================================
# 2. Load validated registries
# ==========================================

structures = unique_index(
    read_csv(REG / "00f_structure_registry.csv"),
    lambda r: r["pdb_id"]
)

position_rows = read_csv(
    CORE / "position_aligned_sequence_registry.csv.gz"
)

component_rows = read_csv(
    CORE / "raw_chemical_registry.csv.gz"
)

mapping_rows = read_csv(
    MAP / "author_mapping_registry.csv.gz"
)

positions = unique_index(
    position_rows,
    lambda r: (
        r["pdb_id"],
        r["label_asym_id"],
        r["label_seq_id"],
    )
)

components = unique_index(
    component_rows,
    lambda r: (
        r["pdb_id"],
        r["label_asym_id"],
        r["label_seq_id"],
        r["raw_component_id"],
    )
)

chain_positions = defaultdict(list)
chain_components = defaultdict(list)
chain_author_ids = defaultdict(
    lambda: defaultdict(set)
)

component_index = defaultdict(set)
author_index = defaultdict(set)

for key, row in positions.items():
    chain_positions[key[:2]].append(row)

for key, row in components.items():

    chain_components[key[:2]].append(row)
    component_index[(key[0], key[3])].add(key)

for row in mapping_rows:

    pdb = row["pdb_id"]
    chain = row["label_asym_id"]
    source = row["mapping_source"]
    auth_chain = row["source_chain_id"]

    if auth_chain not in NULL:
        chain_author_ids[(pdb, chain)][source].add(
            auth_chain
        )

    if row["mapping_available"] == "TRUE":

        author_key = (
            pdb,
            source,
            auth_chain,
            row["source_residue_number"],
            row["source_insertion_code"],
        )

        component_key = (
            pdb,
            chain,
            row["label_seq_id"],
            row["raw_component_id"],
        )

        require(
            component_key in components,
            f"UNKNOWN_MAPPING_COMPONENT: {component_key}"
        )

        author_index[author_key].add(component_key)

require(len(positions) == 10216, "POSITION_COUNT")
require(len(components) == 10217, "COMPONENT_COUNT")
require(len(chain_positions) == 54, "CHAIN_COUNT")
require(len(mapping_rows) == 28722, "MAPPING_COUNT")


# ==========================================
# 3. Evidence linkage helpers
# ==========================================

evidence_rows = []
link_rows = []
chain_rows = []
difference_rows = []

category_counts = Counter()
link_status_counts = Counter()
chain_totals = Counter()

link_ids = set()


def add_link(
    evidence_id,
    pdb,
    role,
    target_type,
    status,
    entity="",
    chain="",
    pos="",
    comp="",
    candidates=None,
):

    if candidates is None:
        candidates = []

    identity = [
        evidence_id,
        role,
        target_type,
        status,
        entity,
        chain,
        pos,
        comp,
        candidates,
    ]

    link_id = stable_id(identity)

    require(
        link_id not in link_ids,
        f"DUPLICATE_LINK: {link_id}"
    )

    link_ids.add(link_id)

    link_rows.append({
        "link_id": link_id,
        "evidence_id": evidence_id,
        "pdb_id": pdb,
        "evidence_role": role,
        "target_type": target_type,
        "entity_id": entity,
        "label_asym_id": chain,
        "label_seq_id": pos,
        "raw_component_id": comp,
        "link_status": status,
        "candidate_keys_json": jd(candidates),
        "biological_identity_adjudicated": "FALSE",
        "training_eligible": "FALSE",
    })

    link_status_counts[status] += 1


def link_residue(
    eid,
    pdb,
    role,
    chain,
    pos,
    comp,
    auth_chain="",
    auth_number="",
    auth_ins="",
):

    key = (pdb, chain, pos, comp)

    if key in components:

        add_link(
            eid, pdb, role,
            "POLYMER_COMPONENT",
            "EXACT_LABEL_COMPONENT",
            entity=components[key]["entity_id"],
            chain=chain,
            pos=pos,
            comp=comp,
        )

        return

    position_key = key[:3]

    if position_key in positions:

        add_link(
            eid, pdb, role,
            "POLYMER_POSITION",
            "LABEL_POSITION_COMPONENT_UNRESOLVED",
            entity=positions[position_key]["entity_id"],
            chain=chain,
            pos=pos,
            comp=comp,
        )

        return

    # Preserve explicit non-protein endpoints.
    # Do not reinterpret their author identifiers
    # as protein residue identifiers.

    if chain not in NULL and chain in all_asym:

        entity = all_asym[chain]

        if entity not in protein_entities:

            add_link(
                eid, pdb, role,
                "NON_PROTEIN_ASYM",
                "NON_PROTEIN_ENDPOINT_PRESERVED",
                entity=entity,
                chain=chain,
                pos=pos,
                comp=comp,
            )

            return

    candidates = set()

    if (
        auth_chain not in NULL
        and auth_number not in NULL
    ):

        for source in (
            "SCHEME_PDB",
            "SCHEME_AUTHOR",
            "ATOM_AUTHOR",
        ):

            for ins in (
                NULL if auth_ins in NULL
                else {auth_ins}
            ):

                candidates.update(
                    author_index.get(
                        (
                            pdb,
                            source,
                            auth_chain,
                            auth_number,
                            ins,
                        ),
                        set()
                    )
                )

    # Author-based matches remain candidates.
    # They are not accepted as resolved identities.

    add_link(
        eid, pdb, role,
        "UNRESOLVED_ENDPOINT",
        (
            "AUTHOR_MAPPING_CANDIDATES"
            if candidates
            else "NO_EXACT_POLYMER_LINK"
        ),
        chain=chain,
        pos=pos,
        comp=comp,
        candidates=sorted(candidates),
    )


# ==========================================
# 4. Structure-wise registry construction
# ==========================================

print("\n===== REGISTRY CONSTRUCTION =====")

for pdb in validation["pilot_structures"]:

    structure = structures[pdb]

    path = Path(structure["selected_structure_path"])

    if not path.is_absolute():
        path = ROOT / path

    digest = structure["content_sha256"]

    require(
        digest == validation[
            "structure_content_sha256"
        ][pdb],
        f"STRUCTURE_PROVENANCE_MISMATCH: {pdb}"
    )

    cif = load_cif(path, digest)

    tables = {
        name: category(cif, name)
        for name in CATEGORIES
    }

    entities = unique_index(
        category(cif, "_entity"),
        lambda r: r["id"]
    )

    polymer_entities = unique_index(
        category(cif, "_entity_poly"),
        lambda r: r["entity_id"]
    )

    protein_entities = {
        entity: row
        for entity, row in polymer_entities.items()
        if row["type"].lower() == "polypeptide(l)"
    }

    asym_rows = unique_index(
        category(cif, "_struct_asym"),
        lambda r: r["id"]
    )

    all_asym = {
        chain: row["entity_id"]
        for chain, row in asym_rows.items()
    }

    protein_chains = {
        chain: entity
        for chain, entity in all_asym.items()
        if entity in protein_entities
    }

    require(
        set(protein_chains) == {
            chain for p, chain in chain_positions
            if p == pdb
        },
        f"CHAIN_COVERAGE_MISMATCH: {pdb}"
    )

    refs = unique_index(
        tables["_struct_ref"],
        lambda r: r["id"]
    )

    alignments = unique_index(
        tables["_struct_ref_seq"],
        lambda r: r["align_id"]
    )

    local_evidence = 0
    local_link_start = len(link_rows)

    # ======================================
    # 4A. Chemical evidence rows
    # ======================================

    for name, evidence_type in CATEGORIES.items():

        for index, row in enumerate(
            tables[name], start=1
        ):

            eid = stable_id([
                pdb, digest, name, index
            ])

            evidence_rows.append({
                "evidence_id": eid,
                "pdb_id": pdb,
                "evidence_type": evidence_type,
                "source_category": name,
                "source_row_index": index,
                "source_row_index_base": 1,
                "structure_content_sha256": digest,
                "payload_json": jd(row),
                "evidence_status":
                    "SOURCE_ANNOTATION_PRESERVED",
                "chemical_identity_verified": "FALSE",
                "training_eligible": "FALSE",
            })

            category_counts[name] += 1
            local_evidence += 1

            if name == "_pdbx_struct_mod_residue":

                link_residue(
                    eid, pdb, "MODIFIED_RESIDUE",
                    row.get("label_asym_id", ""),
                    row.get("label_seq_id", ""),
                    row.get("label_comp_id", ""),
                    row.get("auth_asym_id", ""),
                    row.get("auth_seq_id", ""),
                    row.get("PDB_ins_code", ""),
                )

            elif name == "_struct_conn":

                for partner in (1, 2, 3):

                    prefix = (
                        f"pdbx_ptnr{partner}_"
                        if partner == 3
                        else f"ptnr{partner}_"
                    )

                    chain = row.get(
                        prefix + "label_asym_id", ""
                    )

                    pos = row.get(
                        prefix + "label_seq_id", ""
                    )

                    comp = row.get(
                        prefix + "label_comp_id", ""
                    )

                    auth_chain = row.get(
                        prefix + "auth_asym_id", ""
                    )

                    auth_number = row.get(
                        prefix + "auth_seq_id", ""
                    )

                    atom = row.get(
                        prefix + "label_atom_id", ""
                    )

                    ins = row.get(
                        f"pdbx_ptnr{partner}_PDB_ins_code",
                        ""
                    )

                    if (
                        partner == 3
                        and all(
                            v in NULL for v in (
                                chain, pos, comp,
                                auth_chain, auth_number,
                                atom,
                            )
                        )
                    ):
                        continue

                    link_residue(
                        eid, pdb,
                        f"CONNECTION_PARTNER_{partner}",
                        chain, pos, comp,
                        auth_chain, auth_number, ins,
                    )

            elif name == "_chem_comp":

                comp = row["id"]

                # One component-definition link.
                # Residue instances are recoverable
                # from the raw chemical registry.

                matches = component_index.get(
                    (pdb, comp), set()
                )

                add_link(
                    eid, pdb,
                    "COMPONENT_DEFINITION",
                    "STRUCTURE_COMPONENT",
                    (
                        "POLYMER_COMPONENT_TYPE_PRESENT"
                        if matches
                        else "NO_POLYMER_COMPONENT_MATCH"
                    ),
                    comp=comp,
                )

            elif name == "_struct_ref":

                entity = row.get("entity_id", "")

                add_link(
                    eid, pdb,
                    "REFERENCE_ENTITY",
                    "ENTITY",
                    (
                        "EXACT_ENTITY_ID"
                        if entity in entities
                        else "UNRESOLVED_ENTITY"
                    ),
                    entity=entity,
                )

            elif name == "_struct_ref_seq":

                ref = refs.get(
                    row.get("ref_id", ""), {}
                )

                entity = ref.get("entity_id", "")

                add_link(
                    eid, pdb,
                    "ALIGNMENT_ENTITY",
                    "ENTITY",
                    (
                        "REFERENCE_ENTITY_LINK"
                        if entity in entities
                        else "UNRESOLVED_REFERENCE"
                    ),
                    entity=entity,
                )

            elif name == "_struct_ref_seq_dif":

                alignment = alignments.get(
                    row.get("align_id", ""), {}
                )

                ref = refs.get(
                    alignment.get("ref_id", ""), {}
                )

                entity = ref.get("entity_id", "")

                pos = row.get("seq_num", "")
                comp = row.get("mon_id", "")

                # Reference numbering is not
                # automatically label_seq_id.
                # Retain candidate links only.

                candidates = []

                for chain, chain_entity in (
                    protein_chains.items()
                ):

                    if chain_entity != entity:
                        continue

                    key = (pdb, chain, pos, comp)

                    if key in components:
                        candidates.append(key)

                add_link(
                    eid, pdb,
                    "REFERENCE_DISCREPANCY",
                    "REFERENCE_ANNOTATION",
                    (
                        "REFERENCE_POSITION_CANDIDATES"
                        if candidates
                        else "REFERENCE_POSITION_UNRESOLVED"
                    ),
                    entity=entity,
                    comp=comp,
                    candidates=sorted(candidates),
                )

    # ======================================
    # 4B. Polymer chain rows
    # ======================================

    source_tables = {
        name: category(cif, name)
        for name in SOURCE_CATEGORIES
    }

    for chain, entity in sorted(
        protein_chains.items()
    ):

        key = (pdb, chain)

        rows = sorted(
            chain_positions[key],
            key=lambda r: int(r["sequence_index"])
        )

        require(
            [
                int(r["sequence_index"])
                for r in rows
            ] == list(range(1, len(rows) + 1)),
            f"SEQUENCE_INDEX_ERROR: {key}"
        )

        require(
            all(r["entity_id"] == entity for r in rows),
            f"CHAIN_ENTITY_MISMATCH: {key}"
        )

        seq = "".join(
            r["position_aligned_aa"] for r in rows
        )

        require(
            len(seq) == len(rows)
            and set(seq) <= set(
                "ACDEFGHIKLMNPQRSTVWYX"
            ),
            f"INVALID_PROJECTED_SEQUENCE: {key}"
        )

        poly = protein_entities[entity]

        raw = poly.get(
            "pdbx_seq_one_letter_code", ""
        )

        canonical_raw = poly.get(
            "pdbx_seq_one_letter_code_can", ""
        )

        canonical = "".join(
            canonical_raw.split()
        )

        observed = sum(
            r["numbered_atom_site_present"] == "TRUE"
            for r in rows
        )

        comp_rows = chain_components[key]

        noncanonical = [
            r for r in comp_rows
            if r["raw_component_id"] not in {
                "ALA", "ARG", "ASN", "ASP",
                "CYS", "GLN", "GLU", "GLY",
                "HIS", "ILE", "LEU", "LYS",
                "MET", "PHE", "PRO", "SER",
                "THR", "TRP", "TYR", "VAL",
            }
        ]

        author_ids = {
            source: sorted(
                chain_author_ids[key].get(
                    source, set()
                )
            )
            for source in (
                "SCHEME_PDB",
                "SCHEME_AUTHOR",
                "ATOM_AUTHOR",
            )
        }

        source_metadata = []

        for name, source_rows in source_tables.items():

            for index, source_row in enumerate(
                source_rows, start=1
            ):

                if source_row.get("entity_id") == entity:

                    source_metadata.append({
                        "category": name,
                        "source_row_index": index,
                        "payload": source_row,
                    })

        policy_hashes = {
            r["policy_freeze_sha256"] for r in rows
        }

        require(
            len(policy_hashes) == 1,
            f"MIXED_POLICY_HASHES: {key}"
        )

        policy_hash = next(iter(policy_hashes))

        chain_rows.append({
            "pdb_id": pdb,
            "entity_id": entity,
            "label_asym_id": chain,
            "polymer_type": poly["type"],
            "entity_description":
                entities[entity].get(
                    "pdbx_description", ""
                ),
            "entity_metadata_json": jd(
                entities[entity]
            ),
            "polymer_metadata_json": jd(poly),
            "asym_metadata_json": jd(
                asym_rows[chain]
            ),
            "source_metadata_json": jd(
                source_metadata
            ),
            "source_author_chain_ids_json": jd(
                author_ids
            ),
            "deposited_raw_sequence": raw,
            "deposited_canonical_sequence_raw":
                canonical_raw,
            "deposited_canonical_sequence": canonical,
            "position_aligned_sequence": seq,
            "position_aligned_sequence_sha256":
                hashlib.sha256(
                    seq.encode("utf-8")
                ).hexdigest(),
            "position_count": len(rows),
            "raw_component_count": len(comp_rows),
            "observed_position_count": observed,
            "absent_position_count":
                len(rows) - observed,
            "atom_site_presence_fraction":
                f"{observed / len(rows):.8f}",
            "x_position_count": seq.count("X"),
            "noncanonical_component_count":
                len(noncanonical),
            "noncanonical_components_json": jd(
                sorted({
                    r["raw_component_id"]
                    for r in noncanonical
                })
            ),
            "multi_component_position_count": sum(
                int(r["component_alternative_count"]) > 1
                for r in rows
            ),
            "deposited_canonical_length":
                len(canonical),
            "deposited_canonical_exact_match":
                tf(canonical == seq),
            "policy_freeze_sha256": policy_hash,
            "structure_content_sha256": digest,
            "biological_precursor_verified": "FALSE",
            "chain_role": "UNASSIGNED",
            "chain_resolution_status": "PENDING",
            "domain_validation_status": "PENDING",
            "structural_qc_status": "PENDING",
            "training_eligible": "FALSE",
        })

        chain_totals["chains"] += 1
        chain_totals["positions"] += len(rows)
        chain_totals["components"] += len(comp_rows)
        chain_totals["observed_positions"] += observed
        chain_totals["absent_positions"] += (
            len(rows) - observed
        )
        chain_totals["x_positions"] += seq.count("X")

        chain_totals[
            "canonical_length_match"
            if len(canonical) == len(seq)
            else "canonical_length_difference"
        ] += 1

        chain_totals[
            "canonical_exact_match"
            if canonical == seq
            else "canonical_sequence_difference"
        ] += 1

        if canonical != seq:

            differences = []

            if len(canonical) == len(seq):

                for i, (a, b) in enumerate(
                    zip(canonical, seq)
                ):

                    if a != b:

                        r = rows[i]

                        differences.append({
                            "sequence_index": i + 1,
                            "label_seq_id":
                                r["label_seq_id"],
                            "deposited_aa": a,
                            "position_aligned_aa": b,
                            "raw_component_alternatives":
                                r["raw_component_alternatives"],
                            "projection_source":
                                r["projection_source"],
                            "projection_reason":
                                r["projection_reason"],
                        })

            difference_rows.append({
                "pdb_id": pdb,
                "entity_id": entity,
                "label_asym_id": chain,
                "deposited_canonical_sequence":
                    canonical,
                "position_aligned_sequence": seq,
                "comparison_status": (
                    "EQUAL_LENGTH_POSITION_COMPARISON"
                    if len(canonical) == len(seq)
                    else "LENGTH_DIFFERENCE_UNALIGNED"
                ),
                "difference_count": (
                    len(differences)
                    if len(canonical) == len(seq)
                    else ""
                ),
                "differences_json": jd(differences),
                "sequence_rewritten": "FALSE",
                "biological_identity_adjudicated":
                    "FALSE",
                "training_eligible": "FALSE",
            })

    print(
        pdb,
        "| CHAINS:", len(protein_chains),
        "| EVIDENCE:", local_evidence,
        "| LINKS:", len(link_rows) - local_link_start,
        "| PASS"
    )

    del cif


# ==========================================
# 5. Conservation and integrity checks
# ==========================================

require(
    dict(category_counts) == EXPECTED_COUNTS,
    "EVIDENCE_CATEGORY_COUNT_MISMATCH"
)

require(
    len(evidence_rows) == 859,
    "EVIDENCE_COUNT_MISMATCH"
)

expected_chain_totals = {
    "chains": 54,
    "positions": 10216,
    "components": 10217,
    "observed_positions": 8287,
    "absent_positions": 1929,
    "x_positions": 94,
    "canonical_length_match": 54,
    "canonical_exact_match": 50,
    "canonical_sequence_difference": 4,
}

for name, expected in expected_chain_totals.items():

    require(
        chain_totals[name] == expected,
        f"CHAIN_CONSERVATION_ERROR: {name}"
    )

evidence_index = unique_index(
    evidence_rows,
    lambda r: r["evidence_id"]
)

chain_index = unique_index(
    chain_rows,
    lambda r: (
        r["pdb_id"], r["label_asym_id"]
    )
)

require(
    set(chain_index) == set(chain_positions),
    "CHAIN_KEY_CONSERVATION_ERROR"
)

require(
    {
        r["evidence_id"] for r in link_rows
    } == set(evidence_index),
    "EVIDENCE_LINK_COVERAGE_ERROR"
)

for row in link_rows:

    eid = row["evidence_id"]

    require(
        row["pdb_id"]
        == evidence_index[eid]["pdb_id"],
        f"CROSS_STRUCTURE_LINK: {eid}"
    )

    if row["link_status"] == "EXACT_LABEL_COMPONENT":

        key = (
            row["pdb_id"],
            row["label_asym_id"],
            row["label_seq_id"],
            row["raw_component_id"],
        )

        require(
            key in components,
            f"INVALID_COMPONENT_LINK: {key}"
        )

    for candidate in json.loads(
        row["candidate_keys_json"]
    ):

        require(
            tuple(candidate) in components,
            f"INVALID_CANDIDATE: {candidate}"
        )

require(
    {
        (r["pdb_id"], r["label_asym_id"])
        for r in difference_rows
    } == {
        ("6o24", "A"),
        ("5ivn", "B"),
        ("8xiq", "F"),
        ("7a5v", "A"),
    },
    "SEQUENCE_DIFFERENCE_CHAIN_SET_MISMATCH"
)

for registry in (
    evidence_rows,
    link_rows,
    chain_rows,
    difference_rows,
):

    require(
        all(
            r["training_eligible"] == "FALSE"
            for r in registry
        ),
        "UNEXPECTED_TRAINING_APPROVAL"
    )

print("CHEMICAL_EVIDENCE_CONSERVATION_PASS")
print("CHAIN_SEQUENCE_CONSERVATION_PASS")
print("EVIDENCE_LINK_INTEGRITY_PASS")


# ==========================================
# 6. Atomic output publication
# ==========================================

stage = Path(tempfile.mkdtemp(
    prefix=".01d_02b_04b_",
    dir=CHEM
))

try:

    outputs = {
        "chemical_evidence_registry.csv.gz":
            evidence_rows,
        "chemical_evidence_link_registry.csv.gz":
            link_rows,
        "polymer_chain_registry.csv.gz":
            chain_rows,
        "sequence_difference_registry.csv.gz":
            difference_rows,
    }

    for name, rows in outputs.items():

        write_registry(stage / name, rows)

    summary = {
        "construction_version":
            "V3-01D-2B-4B",

        "generated_utc":
            datetime.now(timezone.utc).isoformat(),

        "scope":
            "PILOT_EVIDENCE_AND_CHAIN_REGISTRY",

        "construction_script_sha256":
            sha256(__file__),

        "pilot_structures":
            validation["pilot_structures"],

        "input_files": {
            **validation["verified_input_files"],
            str(VALID.relative_to(ROOT)):
                expected_validation_hash,
        },

        "structure_content_sha256":
            validation["structure_content_sha256"],

        "output_files": {
            name: sha256(stage / name)
            for name in outputs
        },

        "output_row_counts": {
            name: len(rows)
            for name, rows in outputs.items()
        },

        "chemical_evidence_category_counts":
            dict(category_counts),

        "evidence_link_status_counts":
            dict(link_status_counts),

        "chain_totals":
            dict(chain_totals),

        "chemical_evidence_conservation_pass": True,
        "chain_sequence_conservation_pass": True,
        "evidence_link_integrity_pass": True,
        "serialized_output_validation_pass": True,

        "pilot_chemical_evidence_registry_complete":
            True,

        "pilot_polymer_chain_registry_complete":
            True,

        "independent_integrated_pilot_validation_complete":
            False,

        "chemical_identity_adjudication_complete":
            False,

        "author_mapping_adjudication_complete":
            False,

        "biological_chain_resolution_complete":
            False,

        "coordinate_validation_complete":
            False,

        "full_registry_construction_complete":
            False,

        "residue_normalization_complete":
            False,

        "new_training_approvals": 0,
    }

    with (stage / "construction_summary.json").open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            summary, f,
            ensure_ascii=False,
            indent=2,
            sort_keys=True
        )

        f.write("\n")

    require(
        not OUT.exists(),
        f"OUTPUT_ALREADY_EXISTS: {OUT}"
    )

    stage.rename(OUT)

except Exception:

    if stage.exists():
        shutil.rmtree(stage)

    raise


print("\n===== SEQUENCE DIFFERENCES =====")

for row in difference_rows:

    print(
        row["pdb_id"],
        row["label_asym_id"],
        row["differences_json"]
    )


print("\n===== CONSTRUCTION SUMMARY =====")

print(json.dumps(
    summary,
    ensure_ascii=False,
    indent=2,
    sort_keys=True
))

print(
    "SUMMARY_SHA256:",
    sha256(OUT / "construction_summary.json")
)

print("PILOT_EVIDENCE_CHAIN_REGISTRY_CONSTRUCTION_PASS")
print("V3_01D_02B_04B_CONSTRUCTION_FINISHED")
