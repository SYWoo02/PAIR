import os
import csv
import gzip
import json
import hashlib
import tempfile

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone


ROOT = Path(os.environ["ROOT"]).resolve()
V3 = ROOT / "experiments/04_nai_qc_v3"

REG = V3 / "outputs/00_input_registry"
CHEM = V3 / "outputs/01_residue_chemistry"
AUX = CHEM / "01d_03b_full_auxiliary"
AUDIT = CHEM / "01e_normalization_audit"

OUT = V3 / "outputs/02_chain_vhh_domain/02a_chain_resolution"

FREEZE = AUDIT / "01e_04_registry_freeze.json"
INPUT_FREEZE = REG / "00f_input_registry_freeze.json"

SOURCE = REG / "00f_source_record_registry.csv"
STRUCTURE = REG / "00f_structure_registry.csv"
LINKS = REG / "00f_source_structure_links.csv"
CHAINS = AUX / "polymer_chain_registry.csv.gz"

AA = set("ACDEFGHIKLMNPQRSTVWYX")
NULL = {"", ".", "?"}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def equal(actual, expected, message):
    require(
        actual == expected,
        f"{message}\nACTUAL={actual!r}\nEXPECTED={expected!r}",
    )


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sequence_sha(seq):
    return hashlib.sha256(seq.encode("ascii")).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact(obj):
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open

    with opener(
        path, "rt", encoding="utf-8", newline=""
    ) as f:

        reader = csv.DictReader(f)

        require(
            reader.fieldnames is not None,
            f"MISSING_SCHEMA {path}",
        )

        rows = list(reader)

        require(
            all(None not in row for row in rows),
            f"MALFORMED_CSV {path}",
        )

        require(
            all(
                value is not None
                for row in rows
                for value in row.values()
            ),
            f"INCOMPLETE_CSV_ROW {path}",
        )

    return rows


def unique_index(rows, key_fn, name):
    result = {}

    for row in rows:
        key = key_fn(row)

        require(
            key not in result,
            f"DUPLICATE_KEY {name} {key}",
        )

        result[key] = row

    return result


def write_csv(path, rows):
    require(rows, f"EMPTY_OUTPUT {path}")

    fields = list(rows[0])

    with path.open(
        "x", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 1. Frozen upstream integrity
# ============================================================

print("===== FROZEN UPSTREAM INTEGRITY =====")

pins = {
    FREEZE:
        "e1b01f77c7c48b2f6d70c4a0ad726d0863a56425ff0bd03ff946594f00e9447b",

    INPUT_FREEZE:
        "e22f37122d7881c46e3eb991ebcdf7590ffe537394640d9584b5c576aacf967e",

    SOURCE:
        "65f4d0c8749384dfec6c5ea78299bd851fd50850506181f8eea6efbc486a9583",

    STRUCTURE:
        "413c2932e8bb05fc51ef797acf78aafdaf942cc62aac76ae59067e48324a12c2",

    CHAINS:
        "aa83c9ab0814e8fa5b4b6cfc045f4cf55e0ad8289b17e19091c94456c8f96048",
}

for path, expected in pins.items():
    equal(sha(path), expected, f"INPUT_HASH {path}")
    print("HASH_PASS", path.name)

freeze = read_json(FREEZE)
input_freeze = read_json(INPUT_FREEZE)

for field in (
    "v3_01_complete",
    "registry_freeze_complete",
    "normalization_audit_complete",
    "entity_provenance_closure_complete",
):
    equal(freeze[field], True, f"UPSTREAM_GATE {field}")

equal(freeze["new_training_approvals"], 0, "UPSTREAM_APPROVALS")
equal(freeze["next_stage"], "V3-02", "UPSTREAM_NEXT_STAGE")

# Recover source-structure link hash from the pinned input freeze.

def find_file_hash(obj, filename):
    found = set()

    def valid_hash(value):
        return (
            isinstance(value, str)
            and len(value) == 64
            and all(c in "0123456789abcdef" for c in value)
        )

    def walk(value):
        if isinstance(value, dict):

            for key, item in value.items():

                if Path(str(key)).name == filename:

                    if valid_hash(item):
                        found.add(item)

                    elif isinstance(item, dict):
                        for field in (
                            "sha256",
                            "file_sha256",
                            "output_sha256",
                        ):
                            if valid_hash(item.get(field)):
                                found.add(item[field])

            if any(
                isinstance(value.get(field), str)
                and Path(value[field]).name == filename
                for field in (
                    "path",
                    "file",
                    "filename",
                    "file_path",
                    "output_path",
                    "output_file",
                    "name",
                )
            ):
                for field in (
                    "sha256",
                    "file_sha256",
                    "output_sha256",
                ):
                    if valid_hash(value.get(field)):
                        found.add(value[field])

            for item in value.values():
                walk(item)

        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(obj)

    require(
        len(found) == 1,
        f"FILE_HASH_NOT_UNIQUE {filename} {sorted(found)}",
    )

    return next(iter(found))


pins[LINKS] = find_file_hash(
    input_freeze["output_files"],
    LINKS.name,
)

equal(sha(LINKS), pins[LINKS], "SOURCE_LINK_HASH")
print("HASH_PASS", LINKS.name)

require(not OUT.exists(), f"OUTPUT_ALREADY_EXISTS {OUT}")

print("UPSTREAM_GATE_PASS")


# ============================================================
# 2. Load and validate frozen registries
# ============================================================

print("\n===== REGISTRY INVENTORY =====")

sources = read_csv(SOURCE)
structures = read_csv(STRUCTURE)
links = read_csv(LINKS)
chains = read_csv(CHAINS)

equal(len(sources), 5819, "SOURCE_COUNT")
equal(len(structures), 1930, "STRUCTURE_COUNT")
equal(len(links), 5819, "SOURCE_LINK_COUNT")
equal(len(chains), 9756, "PROTEIN_CHAIN_COUNT")

source_index = unique_index(
    sources,
    lambda r: r["v3_source_record_id"],
    "SOURCE",
)

structure_index = unique_index(
    structures,
    lambda r: r["pdb_id"],
    "STRUCTURE",
)

link_index = unique_index(
    links,
    lambda r: r["v3_source_record_id"],
    "SOURCE_LINK",
)

chain_index = unique_index(
    chains,
    lambda r: (r["pdb_id"], r["label_asym_id"]),
    "CHAIN",
)

equal(
    set(source_index),
    set(link_index),
    "SOURCE_LINK_KEY_COVERAGE",
)

equal(
    Counter(r["source_dataset"] for r in sources),
    Counter({"SAbDab2": 4635, "DeepNano": 1184}),
    "SOURCE_DATASET_COUNTS",
)

print("SOURCE_RECORDS:", len(sources))
print("STRUCTURES:", len(structures))
print("PROTEIN_CHAINS:", len(chains))

namespace_counts = Counter()
identifier_counts = Counter()

for row in sources:

    for role in ("nb", "ag"):

        namespace = row[f"{role}_chain_id_type"]
        raw = row[f"{role}_chain_id_original"]

        namespace_counts[
            (row["source_dataset"], role, namespace)
        ] += 1

        if raw in NULL:
            identifier_counts["MISSING"] += 1

        elif any(c in raw for c in ("|", ",", ";")):
            identifier_counts["DELIMITER_PRESENT"] += 1

        else:
            identifier_counts["OTHER_LITERAL"] += 1

print("SOURCE_NAMESPACE_COUNTS:")

for key, count in sorted(namespace_counts.items()):
    print(key, count)

print("IDENTIFIER_INVENTORY:", dict(identifier_counts))


# ============================================================
# 3. Construct label and author lookup indices
# ============================================================

print("\n===== CHAIN LOOKUP CONSTRUCTION =====")

author_index = defaultdict(lambda: defaultdict(set))
author_namespace_counts = Counter()
chain_counts = Counter()
sequence_by_hash = {}

allowed_author_sources = {
    "ATOM_AUTHOR",
    "SCHEME_AUTHOR",
    "SCHEME_PDB",
}

for key, row in chain_index.items():

    pdb, label = key

    require(pdb in structure_index, f"UNKNOWN_PDB {key}")
    require(label not in NULL, f"MISSING_LABEL {key}")
    require(row["entity_id"] not in NULL, f"MISSING_ENTITY {key}")

    equal(
        row["structure_content_sha256"],
        structure_index[pdb]["content_sha256"],
        f"CHAIN_STRUCTURE_HASH {key}",
    )

    equal(
        row["polymer_type"].lower(),
        "polypeptide(l)",
        f"POLYMER_TYPE {key}",
    )

    equal(row["training_eligible"], "FALSE", f"CHAIN_APPROVAL {key}")

    seq = row["position_aligned_sequence"]
    seq_hash = row["position_aligned_sequence_sha256"]

    require(seq and set(seq) <= AA, f"INVALID_SEQUENCE {key}")

    equal(len(seq), int(row["position_count"]), f"SEQUENCE_LENGTH {key}")
    equal(sequence_sha(seq), seq_hash, f"SEQUENCE_HASH {key}")
    equal(seq.count("X"), int(row["x_position_count"]), f"X_COUNT {key}")

    equal(
        int(row["observed_position_count"])
        + int(row["absent_position_count"]),
        len(seq),
        f"OBSERVATION_CONSERVATION {key}",
    )

    if seq_hash in sequence_by_hash:
        equal(sequence_by_hash[seq_hash], seq, "SEQUENCE_HASH_COLLISION")
    else:
        sequence_by_hash[seq_hash] = seq

    author_ids = json.loads(row["source_author_chain_ids_json"])

    require(isinstance(author_ids, dict), f"AUTHOR_SCHEMA {key}")

    require(
        set(author_ids) <= allowed_author_sources,
        f"UNKNOWN_AUTHOR_SOURCE {key} {set(author_ids)}",
    )

    for evidence, ids in author_ids.items():

        require(isinstance(ids, list), f"AUTHOR_ID_LIST {key}")

        for raw_id in ids:

            require(isinstance(raw_id, str), f"AUTHOR_ID_TYPE {key}")

            if raw_id in NULL:
                continue

            author_index[(pdb, raw_id)][label].add(evidence)
            author_namespace_counts[evidence] += 1

    chain_counts[pdb] += 1

equal(set(chain_counts), set(structure_index), "CHAIN_PDB_COVERAGE")

for pdb, count in chain_counts.items():

    equal(
        count,
        int(structure_index[pdb]["protein_label_asym_count"]),
        f"STRUCTURE_CHAIN_COUNT {pdb}",
    )

print("LABEL_LOOKUP_KEYS:", len(chain_index))
print("AUTHOR_LOOKUP_KEYS:", len(author_index))
print("AUTHOR_EVIDENCE_COUNTS:", dict(author_namespace_counts))

print("CHAIN_LOOKUP_CONSTRUCTION_PASS")


# ============================================================
# 4. Conservative chain candidate resolution
# ============================================================

def resolve(pdb, raw, namespace):

    result = {
        "status": "",
        "label": "",
        "entity": "",
        "candidate_labels": [],
        "evidence": {},
    }

    if raw in NULL:
        result["status"] = "HOLD_MISSING_IDENTIFIER"
        return result

    if namespace == "label":

        key = (pdb, raw)

        if key not in chain_index:

            result["status"] = (
                "REVIEW_COMPOSITE_IDENTIFIER"
                if any(c in raw for c in ("|", ",", ";"))
                else "HOLD_LABEL_NOT_IN_PROTEIN_REGISTRY"
            )

            return result

        result["candidate_labels"] = [raw]
        result["evidence"] = {raw: ["EXACT_LABEL"]}
        result["status"] = "RESOLVED_EXACT_LABEL"

    elif namespace == "auth":

        matches = author_index.get((pdb, raw), {})

        result["candidate_labels"] = sorted(matches)

        result["evidence"] = {
            label: sorted(evidence)
            for label, evidence in sorted(matches.items())
        }

        if not matches:

            result["status"] = (
                "REVIEW_COMPOSITE_IDENTIFIER"
                if any(c in raw for c in ("|", ",", ";"))
                else "HOLD_AUTHOR_NOT_IN_PROTEIN_REGISTRY"
            )

            return result

        if len(matches) != 1:
            result["status"] = "REVIEW_MULTIPLE_AUTHOR_CANDIDATES"
            return result

        label = next(iter(matches))
        evidence = matches[label]

        if "ATOM_AUTHOR" not in evidence:
            result["status"] = "REVIEW_SCHEME_ONLY_AUTHOR_MATCH"
            return result

        result["status"] = "RESOLVED_UNIQUE_ATOM_AUTHOR"

    else:
        result["status"] = "REVIEW_UNSUPPORTED_NAMESPACE"
        return result

    label = result["candidate_labels"][0]
    chain = chain_index[(pdb, label)]

    result["label"] = label
    result["entity"] = chain["entity_id"]

    return result


def is_resolved(result):
    return result["status"].startswith("RESOLVED_")


def pair_status(nb, ag):

    if any(
        r["status"].startswith("HOLD_")
        for r in (nb, ag)
    ):
        return "HOLD_UNRESOLVED_CHAIN"

    if not (is_resolved(nb) and is_resolved(ag)):
        return "REVIEW_CHAIN_AMBIGUITY"

    if nb["label"] == ag["label"]:
        return "REVIEW_SAME_LABEL_CHAIN"

    return "RESOLVED_DISTINCT_LABEL_CHAINS"


# ============================================================
# 5. Resolve every source record
# ============================================================

print("\n===== FULL SOURCE CHAIN RESOLUTION =====")

resolved_rows = []
role_counts = Counter()
pair_counts = Counter()
dataset_pair_counts = Counter()
sequence_match_counts = Counter()

nb_sources = defaultdict(set)
nb_resolved_pair_sources = defaultdict(set)

for source in sources:

    sid = source["v3_source_record_id"]
    pdb = source["v3_pdb_id"]
    dataset = source["source_dataset"]

    equal(source["pdb_id"], pdb, f"SOURCE_PDB {sid}")

    require(pdb in structure_index, f"SOURCE_UNKNOWN_PDB {sid}")

    link = link_index[sid]
    structure = structure_index[pdb]

    for field in (
        "unified_record_id",
        "source_dataset",
        "source_record_id",
    ):
        equal(source[field], link[field], f"SOURCE_LINK {sid} {field}")

    equal(link["pdb_id"], pdb, f"LINK_PDB {sid}")
    equal(link["link_status"], "LINKED", f"LINK_STATUS {sid}")

    equal(
        source["v3_structure_content_sha256"],
        structure["content_sha256"],
        f"SOURCE_STRUCTURE_HASH {sid}",
    )

    equal(
        link["content_sha256"],
        structure["content_sha256"],
        f"LINK_STRUCTURE_HASH {sid}",
    )

    for field in (
        "v3_ssl_eligible",
        "v3_supervised_eligible",
        "v3_training_eligible",
    ):
        equal(source[field], "FALSE", f"SOURCE_APPROVAL {sid} {field}")

    nb = resolve(
        pdb,
        source["nb_chain_id_original"],
        source["nb_chain_id_type"],
    )

    ag = resolve(
        pdb,
        source["ag_chain_id_original"],
        source["ag_chain_id_type"],
    )

    status = pair_status(nb, ag)

    row = {
        "v3_source_record_id": sid,
        "unified_record_id": source["unified_record_id"],
        "source_dataset": dataset,
        "source_record_id": source["source_record_id"],
        "instance_original": source["instance"],
        "pdb_id": pdb,
        "structure_content_sha256": structure["content_sha256"],
        "source_sequence_pair_complete": source["sequence_pair_complete"],
        "source_pair_status": source["pair_status"],
        "source_exact_pair_group_id": source["exact_pair_group_id"],
    }

    for role, result in (("nb", nb), ("ag", ag)):

        row[f"{role}_chain_id_original"] = source[
            f"{role}_chain_id_original"
        ]

        row[f"{role}_chain_id_type"] = source[
            f"{role}_chain_id_type"
        ]

        row[f"{role}_resolution_status"] = result["status"]
        row[f"{role}_label_asym_id"] = result["label"]
        row[f"{role}_entity_id"] = result["entity"]

        row[f"{role}_candidate_labels_json"] = compact(
            result["candidate_labels"]
        )

        row[f"{role}_candidate_evidence_json"] = compact(
            result["evidence"]
        )

        original_seq_id = source[f"{role}_sequence_id"]

        row[f"{role}_source_sequence_id"] = original_seq_id
        row[f"{role}_full_sequence_sha256"] = ""
        row[f"{role}_position_count"] = ""
        row[f"{role}_observed_position_count"] = ""
        row[f"{role}_x_position_count"] = ""

        seq_status = "NOT_COMPARABLE_UNRESOLVED_CHAIN"

        if is_resolved(result):

            chain = chain_index[(pdb, result["label"])]
            seq_hash = chain["position_aligned_sequence_sha256"]

            row[f"{role}_full_sequence_sha256"] = seq_hash

            for field in (
                "position_count",
                "observed_position_count",
                "x_position_count",
            ):
                row[f"{role}_{field}"] = chain[field]

            if original_seq_id in NULL:

                seq_status = "SOURCE_SEQUENCE_ID_MISSING"

            elif original_seq_id == f"{role.upper()}_{seq_hash}":

                seq_status = "FULL_SEQUENCE_ID_EXACT_MATCH"

            else:

                seq_status = "FULL_SEQUENCE_ID_NOT_EXACT_MATCH"

        row[f"{role}_source_full_sequence_comparison"] = seq_status

        role_counts[(role, result["status"])] += 1
        sequence_match_counts[(dataset, role, seq_status)] += 1

    row["pair_chain_resolution_status"] = status

    row["vhh_domain_identification_complete"] = "FALSE"
    row["biological_partner_validation_complete"] = "FALSE"
    row["structural_interaction_id"] = ""

    row["ssl_eligible"] = "FALSE"
    row["supervised_eligible"] = "FALSE"
    row["training_eligible"] = "FALSE"

    resolved_rows.append(row)

    pair_counts[status] += 1
    dataset_pair_counts[(dataset, status)] += 1

    if is_resolved(nb):

        key = (pdb, nb["label"])
        nb_sources[key].add(sid)

        if status == "RESOLVED_DISTINCT_LABEL_CHAINS":
            nb_resolved_pair_sources[key].add(sid)


equal(len(resolved_rows), len(sources), "SOURCE_CONSERVATION")

equal(
    {r["v3_source_record_id"] for r in resolved_rows},
    set(source_index),
    "RESOLVED_SOURCE_KEY_CONSERVATION",
)

print("ROLE_RESOLUTION_COUNTS:")

for key, count in sorted(role_counts.items()):
    print(key, count)

print("PAIR_RESOLUTION_COUNTS:", dict(pair_counts))

print("DATASET_PAIR_RESOLUTION_COUNTS:")

for key, count in sorted(dataset_pair_counts.items()):
    print(key, count)

print("SOURCE_FULL_SEQUENCE_ID_COMPARISON:")

for key, count in sorted(sequence_match_counts.items()):
    print(key, count)

print("SOURCE_RECORD_CONSERVATION_PASS")


# ============================================================
# 6. NB candidate inventory and unique sequence input
# ============================================================

print("\n===== NB CANDIDATE SEQUENCE INVENTORY =====")

nb_rows = []
nb_sequences = {}
sequence_chain_counts = Counter()

for key, source_ids in sorted(nb_sources.items()):

    chain = chain_index[key]

    seq = chain["position_aligned_sequence"]
    seq_hash = chain["position_aligned_sequence_sha256"]

    nb_sequences[seq_hash] = seq
    sequence_chain_counts[seq_hash] += 1

    nb_rows.append({
        "pdb_id": key[0],
        "label_asym_id": key[1],
        "entity_id": chain["entity_id"],
        "entity_description": chain["entity_description"],
        "source_metadata_json": chain["source_metadata_json"],
        "structure_content_sha256": chain["structure_content_sha256"],
        "full_sequence_id": f"NB_FULL_{seq_hash}",
        "full_sequence_sha256": seq_hash,
        "position_aligned_sequence": seq,
        "position_count": chain["position_count"],
        "observed_position_count": chain["observed_position_count"],
        "absent_position_count": chain["absent_position_count"],
        "x_position_count": chain["x_position_count"],
        "source_record_count": len(source_ids),
        "source_record_ids_json": compact(sorted(source_ids)),
        "resolved_pair_source_count": len(
            nb_resolved_pair_sources[key]
        ),
        "anarcii_numbering_status": "PENDING",
        "vhh_domain_status": "PENDING",
        "training_eligible": "FALSE",
    })

require(nb_rows, "NO_NB_CANDIDATES")

equal(
    sum(len(ids) for ids in nb_sources.values()),
    sum(
        count
        for (role, status), count in role_counts.items()
        if role == "nb" and status.startswith("RESOLVED_")
    ),
    "NB_SOURCE_CHAIN_LINK_CONSERVATION",
)

lengths = [len(seq) for seq in nb_sequences.values()]

print("UNIQUE_NB_CANDIDATE_CHAINS:", len(nb_rows))
print("UNIQUE_NB_FULL_SEQUENCES:", len(nb_sequences))
print("MIN_SEQUENCE_LENGTH:", min(lengths))
print("MAX_SEQUENCE_LENGTH:", max(lengths))

print(
    "UNIQUE_SEQUENCES_WITH_X:",
    sum("X" in seq for seq in nb_sequences.values()),
)

print(
    "UNIQUE_SEQUENCES_GT_160:",
    sum(len(seq) > 160 for seq in nb_sequences.values()),
)

print(
    "UNIQUE_SEQUENCES_LT_80:",
    sum(len(seq) < 80 for seq in nb_sequences.values()),
)

print("NB_SEQUENCE_INVENTORY_PASS")


# ============================================================
# 7. Exception diagnostics
# ============================================================

print("\n===== NONRESOLVED PAIR EXAMPLES =====")

example_counts = Counter()

for row in resolved_rows:

    status = row["pair_chain_resolution_status"]

    if status == "RESOLVED_DISTINCT_LABEL_CHAINS":
        continue

    key = (
        row["source_dataset"],
        row["nb_resolution_status"],
        row["ag_resolution_status"],
        status,
    )

    if example_counts[key] >= 3:
        continue

    example_counts[key] += 1

    print(compact({
        field: row[field]
        for field in (
            "source_dataset",
            "source_record_id",
            "pdb_id",
            "nb_chain_id_original",
            "nb_chain_id_type",
            "nb_resolution_status",
            "nb_candidate_evidence_json",
            "ag_chain_id_original",
            "ag_chain_id_type",
            "ag_resolution_status",
            "ag_candidate_evidence_json",
            "pair_chain_resolution_status",
        )
    }))


# ============================================================
# 8. Final validation and atomic publication
# ============================================================

print("\n===== FINAL VALIDATION =====")

equal(sum(pair_counts.values()), 5819, "PAIR_COUNT_CONSERVATION")
equal(sum(role_counts.values()), 11638, "ROLE_COUNT_CONSERVATION")

for row in resolved_rows:

    equal(row["training_eligible"], "FALSE", "TRAINING_APPROVAL")
    equal(row["ssl_eligible"], "FALSE", "SSL_APPROVAL")
    equal(row["supervised_eligible"], "FALSE", "SUPERVISED_APPROVAL")
    equal(row["structural_interaction_id"], "", "INTERACTION_APPROVAL")

    for role in ("nb", "ag"):

        if row[f"{role}_resolution_status"].startswith("RESOLVED_"):

            key = (
                row["pdb_id"],
                row[f"{role}_label_asym_id"],
            )

            equal(
                row[f"{role}_entity_id"],
                chain_index[key]["entity_id"],
                f"RESOLVED_ENTITY {key}",
            )

        else:

            equal(row[f"{role}_label_asym_id"], "", "UNRESOLVED_LABEL")
            equal(row[f"{role}_entity_id"], "", "UNRESOLVED_ENTITY")

for path, expected in pins.items():
    equal(sha(path), expected, f"FINAL_INPUT_HASH {path}")

print("FINAL_INPUT_INTEGRITY_PASS", len(pins))

OUT.parent.mkdir(parents=True, exist_ok=True)

require(not OUT.exists(), f"OUTPUT_ALREADY_EXISTS {OUT}")

temp = Path(tempfile.mkdtemp(
    prefix=".02a_chain_resolution_",
    dir=OUT.parent,
))

resolution_path = temp / "02a_source_chain_resolution.csv"
nb_path = temp / "02a_nb_candidate_chains.csv"
fasta_path = temp / "02a_nb_unique_sequences.fasta"

write_csv(resolution_path, resolved_rows)
write_csv(nb_path, nb_rows)

with fasta_path.open("x", encoding="ascii") as f:

    for seq_hash, seq in sorted(nb_sequences.items()):

        f.write(f">NB_FULL_{seq_hash}\n")

        for i in range(0, len(seq), 80):
            f.write(seq[i:i + 80] + "\n")

def validate_csv_serialization(path, expected_rows, name):

    actual_rows = read_csv(path)

    require(
        len(actual_rows) == len(expected_rows),
        f"{name} ROW_COUNT_MISMATCH "
        f"actual={len(actual_rows)} "
        f"expected={len(expected_rows)}",
    )

    for index, (actual, expected) in enumerate(
        zip(actual_rows, expected_rows, strict=True),
        start=1,
    ):

        require(
            list(actual) == list(expected),
            f"{name} FIELD_SCHEMA_MISMATCH row={index}",
        )

        for field, value in expected.items():

            require(
                isinstance(value, (str, int)),
                f"{name} UNSUPPORTED_TYPE "
                f"row={index} field={field}",
            )

            expected_value = str(value)

            if actual[field] != expected_value:

                raise RuntimeError(
                    f"{name} FIELD_MISMATCH "
                    f"row={index} field={field} "
                    f"actual={actual[field][:200]!r} "
                    f"expected={expected_value[:200]!r}"
                )

    print(name + "_PASS", len(actual_rows))


validate_csv_serialization(
    resolution_path,
    resolved_rows,
    "RESOLUTION_SERIALIZATION",
)

validate_csv_serialization(
    nb_path,
    nb_rows,
    "NB_SERIALIZATION",
)

output_files = {
    path.name: {
        "path": str(OUT / path.name),
        "sha256": sha(path),
    }
    for path in (resolution_path, nb_path, fasta_path)
}

summary = {
    "stage": "V3-02A-1",
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "scope": "SOURCE_CHAIN_CANDIDATE_RESOLUTION",
    "script_sha256": sha(Path(__file__)),
    "verified_inputs": {
        str(path): digest
        for path, digest in pins.items()
    },
    "source_record_count": len(resolved_rows),
    "protein_chain_count": len(chains),
    "structure_count": len(structures),
    "pair_resolution_counts": dict(pair_counts),
    "role_resolution_counts": [
        {
            "role": role,
            "status": status,
            "count": count,
        }
        for (role, status), count in sorted(role_counts.items())
    ],
    "unique_nb_candidate_chains": len(nb_rows),
    "unique_nb_full_sequences": len(nb_sequences),
    "unique_nb_sequences_with_x": sum(
        "X" in seq for seq in nb_sequences.values()
    ),
    "unique_nb_sequences_gt_160": sum(
        len(seq) > 160 for seq in nb_sequences.values()
    ),
    "source_records_dropped": 0,
    "source_chain_candidate_resolution_complete": True,
    "all_source_chains_resolved": (
        pair_counts["RESOLVED_DISTINCT_LABEL_CHAINS"]
        == len(sources)
    ),
    "vhh_domain_identification_complete": False,
    "biological_partner_validation_complete": False,
    "structural_interactions_finalized": False,
    "registry_modified": False,
    "new_training_approvals": 0,
    "output_files": output_files,
    "limitations": [
        "Resolution is restricted to frozen protein polymer chains.",
        "Author matching uses inherited chain-level mapping evidence.",
        "Scheme-only and multiple-candidate mappings remain unresolved.",
        "Nonprotein or composite partner identifiers are not adjudicated.",
        "Source sequence ID differences do not establish sequence errors.",
        "Resolved chain identifiers do not establish biological interaction.",
        "NB candidates are not yet validated VHH domains.",
    ],
    "next_stage": "V3-02A_REVIEW_OR_V3-02B",
}

summary_path = temp / "02a_chain_resolution_summary.json"

with summary_path.open("x", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
    f.write("\n")

require(not OUT.exists(), f"OUTPUT_ALREADY_EXISTS {OUT}")

os.rename(temp, OUT)

print("\n===== V3-02A-1 FINAL SUMMARY =====")

print("SOURCE_RECORDS:", len(resolved_rows))
print("SOURCE_RECORDS_DROPPED: 0")

for status, count in sorted(pair_counts.items()):
    print(status, count)

print("NB_CANDIDATE_CHAINS:", len(nb_rows))
print("NB_UNIQUE_FULL_SEQUENCES:", len(nb_sequences))
print("REGISTRY_MODIFIED: FALSE")
print("VHH_DOMAIN_IDENTIFICATION_COMPLETE: FALSE")
print("BIOLOGICAL_PARTNER_VALIDATION_COMPLETE: FALSE")
print("NEW_TRAINING_APPROVALS: 0")

print("OUTPUT_DIRECTORY:", OUT)

final_summary = OUT / summary_path.name

print("SUMMARY_PATH:", final_summary)
print("SUMMARY_SHA256:", sha(final_summary))

print("V3_02A_01_SOURCE_CHAIN_RESOLUTION_PASS")
