import os
import csv
import gzip
import json
import hashlib

from pathlib import Path
from io import StringIO
from collections import Counter, defaultdict
from datetime import datetime, timezone
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(os.environ["ROOT"])
REG = Path(os.environ["REG"])
CHEM = Path(os.environ["CHEM"])
CORE = Path(os.environ["CORE"])
OBS = Path(os.environ["OBS"])
MAP = Path(os.environ["MAP"])
EVID = Path(os.environ["EVID"])

SUMMARY = EVID / "construction_summary.json"
OUT = CHEM / "01d_02c_integrated_pilot_validation_summary.json"

PIN = "34c5bf3eb601f30145b1ee0a9e406713ade1f7c0964e43dab43b1ae96f582515"

NULL = {"", ".", "?"}
AA20 = set("ACDEFGHIKLMNPQRSTVWY")
CANONICAL = set(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE "
    "LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
)

csv.field_size_limit(100 * 1024 * 1024)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def sid(value):
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        check(
            len(reader.fieldnames) == len(set(reader.fieldnames)),
            f"DUPLICATE_HEADER: {path}"
        )
        return list(reader)


def index(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        check(key not in result, f"DUPLICATE_KEY: {key}")
        result[key] = row
    return result


def category(cif, name):
    cols = {
        k[len(name)+1:]: v
        for k, v in cif.items()
        if k.startswith(name + ".")
    }

    if not cols:
        return []

    check(
        len({len(v) for v in cols.values()}) == 1,
        f"CATEGORY_LENGTH_ERROR: {name}"
    )

    return [
        dict(zip(cols, values))
        for values in zip(*cols.values())
    ]


def load_structure(row):
    path = ROOT / row["selected_structure_path"]

    with path.open("rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"

    opener = gzip.open if compressed else open

    with opener(path, "rb") as f:
        raw = f.read()

    check(
        hashlib.sha256(raw).hexdigest()
        == row["content_sha256"],
        f"STRUCTURE_HASH_ERROR: {path}"
    )

    return MMCIF2Dict(StringIO(raw.decode("utf-8")))


# ==========================================
# 1. Provenance verification
# ==========================================

check(not OUT.exists(), f"OUTPUT_EXISTS: {OUT}")
check(sha(SUMMARY) == PIN, "SUMMARY_HASH_MISMATCH")

summary = json.loads(SUMMARY.read_text())

verified = {}

for name, digest in summary["input_files"].items():
    path = ROOT / name
    check(sha(path) == digest, f"INPUT_HASH_ERROR: {name}")
    verified[name] = digest

for name, digest in summary["output_files"].items():
    path = EVID / name
    check(sha(path) == digest, f"OUTPUT_HASH_ERROR: {name}")
    verified[str(path.relative_to(ROOT))] = digest

verified[str(SUMMARY.relative_to(ROOT))] = PIN

print("PROVENANCE_PASS:", len(verified), "FILES")


# ==========================================
# 2. Load all pilot registries
# ==========================================

PKEY = ["pdb_id", "label_asym_id", "label_seq_id"]
CKEY = PKEY + ["raw_component_id"]
CHKEY = PKEY[:2]

structures = index(
    read(REG / "00f_structure_registry.csv"),
    ["pdb_id"]
)

positions = index(
    read(CORE / "position_aligned_sequence_registry.csv.gz"),
    PKEY
)

components = index(
    read(CORE / "raw_chemical_registry.csv.gz"),
    CKEY
)

observations = read(
    OBS / "atom_observation_registry.csv.gz"
)

mappings = read(
    MAP / "author_mapping_registry.csv.gz"
)

mapping_summary = index(
    read(MAP / "position_mapping_summary.csv.gz"),
    PKEY
)

evidence = index(
    read(EVID / "chemical_evidence_registry.csv.gz"),
    ["evidence_id"]
)

links = index(
    read(EVID / "chemical_evidence_link_registry.csv.gz"),
    ["link_id"]
)

chains = index(
    read(EVID / "polymer_chain_registry.csv.gz"),
    CHKEY
)

differences = index(
    read(EVID / "sequence_difference_registry.csv.gz"),
    CHKEY
)

expected_counts = {
    "positions": 10216,
    "components": 10217,
    "observations": 8415,
    "mappings": 28722,
    "mapping_summary": 10216,
    "evidence": 859,
    "links": 1016,
    "chains": 54,
    "differences": 4,
}

for name, count in expected_counts.items():
    actual = len(globals()[name])
    check(actual == count, f"ROW_COUNT_ERROR: {name}")
    print("LOGICAL_ROW_COUNT_PASS:", name, actual)

print("POLYMER_CHAIN_LOGICAL_RECORD_COUNT_PASS")


# ==========================================
# 3. Cross-registry relationships
# ==========================================

position_components = defaultdict(list)
chain_positions = defaultdict(list)
chain_components = defaultdict(list)
observed_components = set()
observed_positions = set()
author_ids = defaultdict(lambda: defaultdict(set))
links_by_evidence = defaultdict(list)

for key, row in positions.items():
    chain_positions[key[:2]].append(row)

for key, row in components.items():
    check(key[:3] in positions, f"ORPHAN_COMPONENT: {key}")

    check(
        row["entity_id"] == positions[key[:3]]["entity_id"],
        f"COMPONENT_ENTITY_ERROR: {key}"
    )

    position_components[key[:3]].append(row)
    chain_components[key[:2]].append(row)

for row in observations:
    key = tuple(row[f] for f in CKEY)

    check(key in components, f"ORPHAN_OBSERVATION: {key}")

    observed_components.add(key)
    observed_positions.add(key[:3])

for row in mappings:
    key = tuple(row[f] for f in CKEY)

    check(key in components, f"ORPHAN_MAPPING: {key}")

    if row["source_chain_id"] not in NULL:
        author_ids[key[:2]][row["mapping_source"]].add(
            row["source_chain_id"]
        )

for key, row in positions.items():
    actual = sorted(
        r["raw_component_id"]
        for r in position_components[key]
    )

    check(
        actual == sorted(row["raw_component_alternatives"].split("|")),
        f"COMPONENT_ALTERNATIVE_ERROR: {key}"
    )

    check(
        len(actual) == int(row["component_alternative_count"]),
        f"COMPONENT_COUNT_ERROR: {key}"
    )

    check(
        (key in observed_positions)
        == (row["numbered_atom_site_present"] == "TRUE"),
        f"POSITION_OBSERVATION_ERROR: {key}"
    )

for key, row in components.items():
    check(
        (key in observed_components)
        == (row["component_atom_site_present"] == "TRUE"),
        f"COMPONENT_OBSERVATION_ERROR: {key}"
    )

check(set(mapping_summary) == set(positions), "MAPPING_POSITION_KEYS")
check(set(chains) == set(chain_positions), "CHAIN_POSITION_KEYS")

for row in links.values():
    eid = row["evidence_id"]

    check((eid,) in evidence, f"ORPHAN_EVIDENCE_LINK: {eid}")

    check(
        row["pdb_id"] == evidence[(eid,)]["pdb_id"],
        f"CROSS_PDB_LINK: {eid}"
    )

    links_by_evidence[eid].append(row)

    for candidate in json.loads(row["candidate_keys_json"]):
        check(tuple(candidate) in components, "INVALID_CANDIDATE")

check(
    set(links_by_evidence) == {k[0] for k in evidence},
    "EVIDENCE_LINK_COVERAGE_ERROR"
)

print("CROSS_REGISTRY_CONSISTENCY_PASS")


# ==========================================
# 4. Independent mmCIF source validation
# ==========================================

categories = {
    "_pdbx_struct_mod_residue": "MODIFICATION_ANNOTATION",
    "_struct_conn": "STRUCTURAL_CONNECTION",
    "_struct_ref": "REFERENCE_SEQUENCE",
    "_struct_ref_seq": "REFERENCE_ALIGNMENT",
    "_struct_ref_seq_dif": "REFERENCE_DISCREPANCY",
    "_chem_comp": "LOCAL_COMPONENT_DEFINITION",
}

seen_evidence = set()
seen_links = set()
seen_chains = set()
seen_differences = set()

totals = Counter()
category_counts = Counter()
status_counts = Counter()
mismatch_positions = []

expected_mismatches = {
    ("6o24", "A", "1", "Q", "X"),
    ("5ivn", "B", "1", "P", "X"),
    ("8xiq", "F", "2", "F", "X"),
    ("8xiq", "F", "4", "K", "X"),
    ("7a5v", "A", "334", "T", "X"),
}


def validate_link(
    link, role, target, status,
    entity="", chain="", pos="", comp="",
    candidates=None
):
    candidates = candidates or []

    expected = {
        "evidence_role": role,
        "target_type": target,
        "link_status": status,
        "entity_id": entity,
        "label_asym_id": chain,
        "label_seq_id": pos,
        "raw_component_id": comp,
    }

    for field, value in expected.items():
        check(
            link[field] == value,
            f"LINK_FIELD_ERROR: {link['link_id']}:{field}"
        )

    check(
        json.loads(link["candidate_keys_json"])
        == candidates,
        f"CANDIDATE_MISMATCH: {link['link_id']}"
    )

    expected_id = sid([
        link["evidence_id"], role, target, status,
        entity, chain, pos, comp, candidates
    ])

    check(link["link_id"] == expected_id, "LINK_ID_ERROR")
    check(expected_id not in seen_links, "DUPLICATE_LINK_USE")

    seen_links.add(expected_id)
    status_counts[status] += 1


for pdb in summary["pilot_structures"]:

    structure = structures[(pdb,)]
    digest = structure["content_sha256"]

    check(
        digest == summary["structure_content_sha256"][pdb],
        f"STRUCTURE_PROVENANCE_ERROR: {pdb}"
    )

    cif = load_structure(structure)

    entity_rows = {
        r["id"]: r
        for r in category(cif, "_entity")
    }

    poly_rows = {
        r["entity_id"]: r
        for r in category(cif, "_entity_poly")
        if r["type"].lower() == "polypeptide(l)"
    }

    asym_rows = {
        r["id"]: r
        for r in category(cif, "_struct_asym")
    }

    protein_chains = {
        chain: r["entity_id"]
        for chain, r in asym_rows.items()
        if r["entity_id"] in poly_rows
    }

    tables = {
        name: category(cif, name)
        for name in categories
    }

    refs = {
        r["id"]: r for r in tables["_struct_ref"]
    }

    aligns = {
        r["align_id"]: r for r in tables["_struct_ref_seq"]
    }

    local = Counter()

    # --------------------------------------
    # 4A. Source evidence and linkage
    # --------------------------------------

    for name, rows in tables.items():

        for i, raw in enumerate(rows, 1):

            eid = sid([pdb, digest, name, i])

            check((eid,) in evidence, f"MISSING_EVIDENCE: {eid}")

            row = evidence[(eid,)]

            check(
                json.loads(row["payload_json"]) == raw,
                f"EVIDENCE_PAYLOAD_ERROR: {eid}"
            )

            check(
                row["source_category"] == name
                and row["source_row_index"] == str(i)
                and row["source_row_index_base"] == "1"
                and row["structure_content_sha256"] == digest
                and row["evidence_type"] == categories[name],
                f"EVIDENCE_METADATA_ERROR: {eid}"
            )

            seen_evidence.add(eid)
            category_counts[name] += 1
            local["evidence"] += 1

            actual_links = {
                r["evidence_role"]: r
                for r in links_by_evidence[eid]
            }

            check(
                len(actual_links) == len(links_by_evidence[eid]),
                f"DUPLICATE_EVIDENCE_ROLE: {eid}"
            )

            endpoints = []

            if name == "_pdbx_struct_mod_residue":
                endpoints.append((
                    "MODIFIED_RESIDUE",
                    raw.get("label_asym_id", ""),
                    raw.get("label_seq_id", ""),
                    raw.get("label_comp_id", "")
                ))

            elif name == "_struct_conn":

                for n in (1, 2, 3):

                    prefix = (
                        f"pdbx_ptnr{n}_"
                        if n == 3 else f"ptnr{n}_"
                    )

                    fields = [
                        raw.get(prefix + f, "")
                        for f in (
                            "label_asym_id",
                            "label_seq_id",
                            "label_comp_id",
                            "auth_asym_id",
                            "auth_seq_id",
                            "label_atom_id",
                        )
                    ]

                    if n == 3 and all(v in NULL for v in fields):
                        continue

                    endpoints.append((
                        f"CONNECTION_PARTNER_{n}",
                        *fields[:3]
                    ))

            if endpoints:

                check(
                    set(actual_links)
                    == {e[0] for e in endpoints},
                    f"ENDPOINT_ROLE_ERROR: {eid}"
                )

                for role, chain, pos, comp in endpoints:

                    key = (pdb, chain, pos, comp)

                    if key in components:

                        validate_link(
                            actual_links[role], role,
                            "POLYMER_COMPONENT",
                            "EXACT_LABEL_COMPONENT",
                            components[key]["entity_id"],
                            chain, pos, comp
                        )

                    elif (
                        chain in asym_rows
                        and asym_rows[chain]["entity_id"]
                        not in poly_rows
                    ):

                        validate_link(
                            actual_links[role], role,
                            "NON_PROTEIN_ASYM",
                            "NON_PROTEIN_ENDPOINT_PRESERVED",
                            asym_rows[chain]["entity_id"],
                            chain, pos, comp
                        )

                    else:
                        raise RuntimeError(
                            f"UNEXPECTED_PILOT_ENDPOINT: {key}"
                        )

            elif name == "_chem_comp":

                comp = raw["id"]

                present = any(
                    k[0] == pdb and k[3] == comp
                    for k in components
                )

                validate_link(
                    actual_links["COMPONENT_DEFINITION"],
                    "COMPONENT_DEFINITION",
                    "STRUCTURE_COMPONENT",
                    (
                        "POLYMER_COMPONENT_TYPE_PRESENT"
                        if present
                        else "NO_POLYMER_COMPONENT_MATCH"
                    ),
                    comp=comp
                )

            elif name == "_struct_ref":

                entity = raw["entity_id"]
                check(entity in entity_rows, "REFERENCE_ENTITY_ERROR")

                validate_link(
                    actual_links["REFERENCE_ENTITY"],
                    "REFERENCE_ENTITY",
                    "ENTITY",
                    "EXACT_ENTITY_ID",
                    entity=entity
                )

            elif name == "_struct_ref_seq":

                entity = refs[raw["ref_id"]]["entity_id"]

                validate_link(
                    actual_links["ALIGNMENT_ENTITY"],
                    "ALIGNMENT_ENTITY",
                    "ENTITY",
                    "REFERENCE_ENTITY_LINK",
                    entity=entity
                )

            elif name == "_struct_ref_seq_dif":

                alignment = aligns[raw["align_id"]]
                entity = refs[alignment["ref_id"]]["entity_id"]

                candidates = sorted([
                    [pdb, chain, raw["seq_num"], raw["mon_id"]]
                    for chain, ent in protein_chains.items()
                    if ent == entity
                    and (
                        pdb, chain, raw["seq_num"], raw["mon_id"]
                    ) in components
                ])

                validate_link(
                    actual_links["REFERENCE_DISCREPANCY"],
                    "REFERENCE_DISCREPANCY",
                    "REFERENCE_ANNOTATION",
                    (
                        "REFERENCE_POSITION_CANDIDATES"
                        if candidates
                        else "REFERENCE_POSITION_UNRESOLVED"
                    ),
                    entity=entity,
                    comp=raw["mon_id"],
                    candidates=candidates
                )

            local["links"] += len(actual_links)

    # --------------------------------------
    # 4B. Chain sequence and metadata
    # --------------------------------------

    source_categories = [
        "_entity_src_gen",
        "_entity_src_nat",
        "_pdbx_entity_src_syn",
    ]

    for chain, entity in protein_chains.items():

        key = (pdb, chain)
        row = chains[key]

        pp = sorted(
            chain_positions[key],
            key=lambda r: int(r["sequence_index"])
        )

        cc = chain_components[key]

        check(
            [int(r["sequence_index"]) for r in pp]
            == list(range(1, len(pp) + 1)),
            f"SEQUENCE_INDEX_ERROR: {key}"
        )

        seq = "".join(r["position_aligned_aa"] for r in pp)

        check(set(seq) <= AA20 | {"X"}, f"ALPHABET_ERROR: {key}")

        poly = poly_rows[entity]
        raw = poly["pdbx_seq_one_letter_code"]
        can_raw = poly["pdbx_seq_one_letter_code_can"]
        can = "".join(can_raw.split())

        observed = sum(
            tuple(r[f] for f in PKEY) in observed_positions
            for r in pp
        )

        noncanonical = [
            r["raw_component_id"]
            for r in cc
            if r["raw_component_id"] not in CANONICAL
        ]

        expected = {
            "entity_id": entity,
            "polymer_type": poly["type"],
            "entity_description": entity_rows[entity].get(
                "pdbx_description", ""
            ),
            "deposited_raw_sequence": raw,
            "deposited_canonical_sequence_raw": can_raw,
            "deposited_canonical_sequence": can,
            "position_aligned_sequence": seq,
            "position_aligned_sequence_sha256":
                hashlib.sha256(seq.encode("utf-8")).hexdigest(),
            "position_count": str(len(pp)),
            "raw_component_count": str(len(cc)),
            "observed_position_count": str(observed),
            "absent_position_count": str(len(pp)-observed),
            "atom_site_presence_fraction":
                f"{observed/len(pp):.8f}",
            "x_position_count": str(seq.count("X")),
            "noncanonical_component_count": str(len(noncanonical)),
            "multi_component_position_count": str(sum(
                int(r["component_alternative_count"]) > 1
                for r in pp
            )),
            "deposited_canonical_length": str(len(can)),
            "deposited_canonical_exact_match":
                "TRUE" if can == seq else "FALSE",
            "structure_content_sha256": digest,
            "chain_role": "UNASSIGNED",
            "chain_resolution_status": "PENDING",
            "domain_validation_status": "PENDING",
            "structural_qc_status": "PENDING",
            "biological_precursor_verified": "FALSE",
        }

        for field, value in expected.items():
            check(
                row[field] == value,
                f"CHAIN_FIELD_ERROR: {key}:{field}"
            )

        check(
            {r["policy_freeze_sha256"] for r in pp}
            == {row["policy_freeze_sha256"]},
            f"CHAIN_POLICY_ERROR: {key}"
        )

        expected_json = {
            "entity_metadata_json": entity_rows[entity],
            "polymer_metadata_json": poly,
            "asym_metadata_json": asym_rows[chain],
            "noncanonical_components_json":
                sorted(set(noncanonical)),
            "source_author_chain_ids_json": {
                source: sorted(author_ids[key].get(source, set()))
                for source in (
                    "SCHEME_PDB", "SCHEME_AUTHOR", "ATOM_AUTHOR"
                )
            },
            "source_metadata_json": [
                {
                    "category": name,
                    "source_row_index": i,
                    "payload": source,
                }
                for name in source_categories
                for i, source in enumerate(category(cif, name), 1)
                if source.get("entity_id") == entity
            ]
        }

        for field, value in expected_json.items():
            check(
                json.loads(row[field]) == value,
                f"CHAIN_METADATA_ERROR: {key}:{field}"
            )

        seen_chains.add(key)

        totals["chains"] += 1
        totals["positions"] += len(pp)
        totals["components"] += len(cc)
        totals["observed_positions"] += observed
        totals["absent_positions"] += len(pp)-observed
        totals["x_positions"] += seq.count("X")

        check(len(can) == len(seq), f"PILOT_LENGTH_ERROR: {key}")

        totals["canonical_length_match"] += 1

        if can == seq:
            totals["canonical_exact_match"] += 1
            check(key not in differences, "UNEXPECTED_DIFFERENCE_ROW")

        else:

            totals["canonical_sequence_difference"] += 1
            drow = differences[key]

            expected_diff = []

            for i, (a, b) in enumerate(zip(can, seq)):

                if a == b:
                    continue

                p = pp[i]

                expected_diff.append({
                    "sequence_index": i + 1,
                    "label_seq_id": p["label_seq_id"],
                    "deposited_aa": a,
                    "position_aligned_aa": b,
                    "raw_component_alternatives":
                        p["raw_component_alternatives"],
                    "projection_source": p["projection_source"],
                    "projection_reason": p["projection_reason"],
                })

                mismatch_positions.append((
                    pdb, chain, p["label_seq_id"], a, b
                ))

            check(
                json.loads(drow["differences_json"])
                == expected_diff,
                f"SEQUENCE_DIFFERENCE_ERROR: {key}"
            )

            check(
                int(drow["difference_count"]) == len(expected_diff)
                and drow["deposited_canonical_sequence"] == can
                and drow["position_aligned_sequence"] == seq
                and drow["entity_id"] == entity
                and drow["comparison_status"]
                == "EQUAL_LENGTH_POSITION_COMPARISON"
                and drow["sequence_rewritten"] == "FALSE",
                f"DIFFERENCE_METADATA_ERROR: {key}"
            )

            seen_differences.add(key)

        local["chains"] += 1

    print(
        pdb,
        "| CHAINS:", local["chains"],
        "| EVIDENCE:", local["evidence"],
        "| LINKS:", local["links"],
        "| PASS"
    )


# ==========================================
# 5. Global conservation and safety gates
# ==========================================

check(
    seen_evidence == {k[0] for k in evidence},
    "EVIDENCE_CONSERVATION_ERROR"
)

check(
    seen_links == {k[0] for k in links},
    "LINK_CONSERVATION_ERROR"
)

check(seen_chains == set(chains), "CHAIN_CONSERVATION_ERROR")
check(seen_differences == set(differences), "DIFFERENCE_CONSERVATION")

check(
    dict(category_counts)
    == summary["chemical_evidence_category_counts"],
    "CATEGORY_TOTAL_ERROR"
)

check(
    dict(status_counts) == summary["evidence_link_status_counts"],
    "LINK_STATUS_TOTAL_ERROR"
)

check(
    dict(totals) == summary["chain_totals"],
    "CHAIN_TOTAL_ERROR"
)

check(
    len(mismatch_positions) == 5
    and set(mismatch_positions) == expected_mismatches,
    "MISMATCH_POSITION_ERROR"
)

for registry in (
    positions.values(),
    components.values(),
    observations,
    mappings,
    mapping_summary.values(),
    evidence.values(),
    links.values(),
    chains.values(),
    differences.values(),
):
    for row in registry:
        check(
            row["training_eligible"] == "FALSE",
            "UNEXPECTED_TRAINING_APPROVAL"
        )

for row in evidence.values():
    check(
        row["chemical_identity_verified"] == "FALSE",
        "UNEXPECTED_CHEMICAL_APPROVAL"
    )

for registry in (links.values(), differences.values()):
    for row in registry:
        check(
            row["biological_identity_adjudicated"] == "FALSE",
            "UNEXPECTED_IDENTITY_ADJUDICATION"
        )

print("EVIDENCE_SOURCE_PAYLOAD_VALIDATION_PASS")
print("EVIDENCE_ENDPOINT_VALIDATION_PASS")
print("CHAIN_SEQUENCE_METADATA_VALIDATION_PASS")
print("SEQUENCE_DIFFERENCE_VALIDATION_PASS")
print("GLOBAL_REGISTRY_CONSERVATION_PASS")


# ==========================================
# 6. Validation summary
# ==========================================

result = {
    "validation_version": "V3-01D-2C",
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "validation_script_sha256": sha(Path(__file__)),
    "verified_input_files": verified,
    "pilot_structures": summary["pilot_structures"],
    "structure_content_sha256":
        summary["structure_content_sha256"],
    "registry_row_counts": expected_counts,
    "chain_totals": dict(totals),
    "evidence_category_counts": dict(category_counts),
    "evidence_link_status_counts": dict(status_counts),
    "sequence_mismatch_positions": sorted(mismatch_positions),
    "logical_csv_record_validation_pass": True,
    "cross_registry_consistency_pass": True,
    "evidence_source_payload_validation_pass": True,
    "evidence_endpoint_validation_pass": True,
    "chain_sequence_metadata_validation_pass": True,
    "sequence_difference_validation_pass": True,
    "independent_integrated_pilot_validation_complete": True,
    "pilot_registry_construction_complete": True,
    "full_registry_construction_complete": False,
    "residue_normalization_complete": False,
    "chemical_identity_adjudication_complete": False,
    "author_mapping_adjudication_complete": False,
    "biological_chain_resolution_complete": False,
    "coordinate_validation_complete": False,
    "new_training_approvals": 0,
}

tmp = OUT.with_suffix(".json.tmp")

with tmp.open("x", encoding="utf-8") as f:
    json.dump(result, f, indent=2, sort_keys=True)
    f.write("\n")

tmp.rename(OUT)

print("\n===== INTEGRATED PILOT VALIDATION SUMMARY =====")
print(json.dumps(result, indent=2, sort_keys=True))
print("SUMMARY_SHA256:", sha(OUT))
print("INDEPENDENT_INTEGRATED_PILOT_VALIDATION_PASS")
print("V3_01D_02C_INTEGRATED_PILOT_VALIDATION_FINISHED")
