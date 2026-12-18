#!/usr/bin/env python3

import csv
import gzip
import json
import hashlib
import os
import tempfile

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

from Bio import SeqIO


ROOT = Path(os.environ["ROOT"]).resolve()
V3 = Path(os.environ["V3"]).resolve()

DC = ROOT / "data_curation"

LEGACY = DC / "reports/combined/step10b2a"

CHEM = V3 / "outputs/01_residue_chemistry"

A = (
    V3 / "outputs/02_chain_vhh_domain"
    / "02a_chain_resolution"
)

OUT = (
    V3 / "outputs/02_chain_vhh_domain"
    / "02a_02b_01_sequence_discrepancy_profile"
)

AA = set("ACDEFGHIKLMNPQRSTVWYX")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def seq_sha(seq):
    return hashlib.sha256(
        seq.encode("utf-8")
    ).hexdigest()


def csv_rows(path):
    opener = (
        gzip.open
        if path.suffix == ".gz"
        else open
    )

    with opener(
        path,
        "rt",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        yield from csv.DictReader(f)


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def dump(obj):
    print(json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
    ))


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


def is_subsequence(short, long):
    iterator = iter(long)

    return all(
        any(c == aa for c in iterator)
        for aa in short
    )


def substring_starts(short, long):
    starts = []
    offset = 0

    while True:
        pos = long.find(short, offset)

        if pos < 0:
            break

        starts.append(pos + 1)
        offset = pos + 1

    return starts


def load_fasta(path, role, expected_count):
    result = {}

    for record in SeqIO.parse(path, "fasta"):
        sid = record.id
        seq = str(record.seq)

        require(
            bool(seq) and set(seq) <= AA,
            f"INVALID_FASTA_SEQUENCE {sid}",
        )

        require(
            sid == f"{role}_{seq_sha(seq)}",
            f"FASTA_HASH_MISMATCH {sid}",
        )

        require(
            sid not in result,
            f"DUPLICATE_FASTA_ID {sid}",
        )

        result[sid] = seq

    require(
        len(result) == expected_count,
        f"FASTA_COUNT {role}",
    )

    return result


print("===== INPUT INTEGRITY =====")

require(
    not OUT.exists(),
    f"OUTPUT_ALREADY_EXISTS {OUT}",
)

SUMMARY = A / "02a_chain_resolution_summary.json"

RESOLUTION = A / "02a_source_chain_resolution.csv"

CHAIN = (
    CHEM / "01d_03b_full_auxiliary"
    / "polymer_chain_registry.csv.gz"
)

POSITION = (
    CHEM / "01d_03a_full_core"
    / "position_aligned_sequence_registry.csv.gz"
)

CHEM_FREEZE = (
    CHEM / "01e_normalization_audit"
    / "01e_04_registry_freeze.json"
)

MANIFEST = (
    DC / "reports/combined/step10c"
    / "10c_unified_nai_pair_manifest.csv"
)

NB_FASTA = LEGACY / "nanobody_all_unique.fasta"
AG_FASTA = LEGACY / "antigen_all_unique.fasta"

PAIR_LINK = LEGACY / "pair_sequence_links.csv"

SOURCE_MAP = LEGACY / "sequence_source_mapping.csv"

pins = {
    SUMMARY:
        "119d7d97316207e3b232d3a1b9c293d8a1dcde346d4cc38c60230636ff70b039",

    CHEM_FREEZE:
        "e1b01f77c7c48b2f6d70c4a0ad726d0863a56425ff0bd03ff946594f00e9447b",

    CHAIN:
        "aa83c9ab0814e8fa5b4b6cfc045f4cf55e0ad8289b17e19091c94456c8f96048",

    POSITION:
        "0badf5e8ec46ff171a0f19c3be39a627bd3cdfb83e597b833266eaf2dee6775b",

    MANIFEST:
        "bd5a5c58434f6a47471ebcbb9df786846951b6264005d4a1b1ca212efac6ad10",

    NB_FASTA:
        "c3d43c437108792fef3e09659da444ed9bfdfb74a747d3c10ab2607d103c7130",

    AG_FASTA:
        "e1500ebcd3fe7d791ee24ec5795ba4b98a6e041e007e2309f69f7a72f88505e0",

    PAIR_LINK:
        "91d442b6a497daefa130501842eba14f2c7491f1e162a9044bad7d26abbf4c5c",

    SOURCE_MAP:
        "69468446555e0e335d2fe62ecb8771251b4a3d8c95ec3c6e2b9b4e90445f2f3e",
}

require(
    sha(SUMMARY) == pins[SUMMARY],
    "CHAIN_RESOLUTION_SUMMARY_HASH",
)

summary = load_json(SUMMARY)

for name, info in summary["output_files"].items():
    pins[A / name] = info["sha256"]

require(
    RESOLUTION in pins,
    "RESOLUTION_HASH_PIN_MISSING",
)

for path, expected in pins.items():
    require(
        sha(path) == expected,
        f"INPUT_HASH_MISMATCH {path}",
    )

    print("HASH_PASS", path.name)


print("\n===== LEGACY SEQUENCE INVENTORY =====")

fasta = {
    "nb": load_fasta(NB_FASTA, "NB", 1652),
    "ag": load_fasta(AG_FASTA, "AG", 1949),
}

manifest = unique_index(
    csv_rows(MANIFEST),
    lambda r: r["unified_record_id"],
    "MANIFEST",
)

links = unique_index(
    csv_rows(PAIR_LINK),
    lambda r: (
        r["source_dataset"],
        r["record_id"],
    ),
    "PAIR_LINK",
)

mapping = unique_index(
    csv_rows(SOURCE_MAP),
    lambda r: (
        r["source_dataset"],
        r["source_record_type"],
        r["source_record_id"],
        r["chain_role"],
    ),
    "SOURCE_MAPPING",
)

resolution = unique_index(
    csv_rows(RESOLUTION),
    lambda r: r["v3_source_record_id"],
    "RESOLUTION",
)

require(len(manifest) == 5819, "MANIFEST_COUNT")
require(len(links) == 5819, "LINK_COUNT")
require(len(mapping) == 10484, "MAPPING_COUNT")
require(len(resolution) == 5819, "RESOLUTION_COUNT")

for row in mapping.values():
    role = row["chain_role"].lower()
    sid = row["sequence_id"]

    require(
        role in fasta,
        "INVALID_MAPPING_ROLE",
    )

    if sid:
        require(
            sid in fasta[role],
            f"MAPPING_FASTA_ID_MISSING {sid}",
        )

        seq = fasta[role][sid]

        require(
            row["sequence_sha256"] == seq_sha(seq),
            f"MAPPING_HASH_MISMATCH {sid}",
        )

        require(
            int(row["sequence_length"]) == len(seq),
            f"MAPPING_LENGTH_MISMATCH {sid}",
        )

        require(
            int(row["noncanonical_residue_count"])
            == seq.count("X"),
            f"MAPPING_X_COUNT_MISMATCH {sid}",
        )

        require(
            row["in_fasta"] == "True",
            f"MAPPING_FASTA_FLAG_MISMATCH {sid}",
        )

    else:
        require(
            row["in_fasta"] == "False",
            "EMPTY_MAPPING_ID_WITH_FASTA_FLAG",
        )

print("LEGACY_MAPPING_FASTA_INTEGRITY_PASS")


print("\n===== SOURCE PROVENANCE LINK VALIDATION =====")

used_mapping_keys = set()
used_manifest_keys = set()
used_link_keys = set()
required_chains = set()

for row in resolution.values():

    uid = row["unified_record_id"]
    dataset = row["source_dataset"]
    rid = row["source_record_id"]
    instance = row["instance_original"]

    require(uid in manifest, f"MISSING_MANIFEST {uid}")

    m = manifest[uid]

    lk = (dataset, rid)

    require(lk in links, f"MISSING_PAIR_LINK {lk}")

    l = links[lk]

    used_manifest_keys.add(uid)
    used_link_keys.add(lk)

    require(
        m["source_dataset"] == dataset
        and m["source_record_id"] == rid
        and m["pdb_id"] == row["pdb_id"]
        and l["pdb_id"] == row["pdb_id"]
        and m["instance"] == instance
        and l["instance"] == instance,
        f"SOURCE_METADATA_MISMATCH {uid}",
    )

    for role in ("nb", "ag"):

        sid = row[f"{role}_source_sequence_id"]

        require(
            sid == m[f"{role}_sequence_id"]
            == l[f"{role}_sequence_id"],
            f"SOURCE_ID_MISMATCH {uid} {role}",
        )

        original_chain = row[f"{role}_chain_id_original"]

        require(
            original_chain
            == m[f"{role}_chain_id_original"]
            == l[f"{role}_label_chain"],
            f"SOURCE_CHAIN_MISMATCH {uid} {role}",
        )

        if dataset == "DeepNano":
            mk = (
                dataset,
                "sample",
                rid,
                role.upper(),
            )

        elif dataset == "SAbDab2":

            if role == "nb":
                mk = (
                    dataset,
                    "instance",
                    instance,
                    "NB",
                )

            else:
                mk = (
                    dataset,
                    "instance_antigen_chain",
                    f"{instance}|{original_chain}",
                    "AG",
                )

        else:
            raise RuntimeError(
                f"UNKNOWN_DATASET {dataset}"
            )

        if sid:
            require(
                mk in mapping,
                f"SOURCE_MAPPING_MISSING {mk}",
            )

            sm = mapping[mk]

            require(
                sm["sequence_id"] == sid
                and sm["pdb_id"] == row["pdb_id"]
                and sm["instance"] == instance,
                f"SOURCE_MAPPING_METADATA_MISMATCH {mk}",
            )

            # Legacy SAbDab2 NB mapping may document
            # multiple labels using semicolon separation.
            if dataset == "SAbDab2" and role == "nb":
                if original_chain:
                    require(
                        original_chain
                        in sm["chain_label"].split(";"),
                        f"NB_MAPPING_CHAIN_MISMATCH {mk}",
                    )
            else:
                require(
                    sm["chain_label"] == original_chain,
                    f"MAPPING_CHAIN_MISMATCH {mk}",
                )

            used_mapping_keys.add(mk)

        if row[f"{role}_resolution_status"].startswith(
            "RESOLVED_"
        ):
            required_chains.add((
                row["pdb_id"],
                row[f"{role}_label_asym_id"],
            ))

require(
    used_manifest_keys == set(manifest),
    "MANIFEST_COVERAGE",
)

require(
    used_link_keys == set(links),
    "PAIR_LINK_COVERAGE",
)

print("SOURCE_PROVENANCE_LINK_PASS")
print("USED_MAPPING_KEYS:", len(used_mapping_keys))
print(
    "UNREFERENCED_MAPPING_KEYS:",
    len(set(mapping) - used_mapping_keys),
)

print("REQUIRED_V3_CHAINS:", len(required_chains))


print("\n===== V3 CHAIN SEQUENCE INVENTORY =====")

chains = {}
total_chain_rows = 0

for row in csv_rows(CHAIN):
    total_chain_rows += 1

    key = (
        row["pdb_id"],
        row["label_asym_id"],
    )

    if key not in required_chains:
        continue

    require(
        key not in chains,
        f"DUPLICATE_CHAIN {key}",
    )

    full = row["position_aligned_sequence"]

    require(
        bool(full) and set(full) <= AA,
        f"INVALID_FULL_SEQUENCE {key}",
    )

    require(
        len(full) == int(row["position_count"]),
        f"FULL_SEQUENCE_LENGTH {key}",
    )

    require(
        seq_sha(full)
        == row["position_aligned_sequence_sha256"],
        f"FULL_SEQUENCE_HASH {key}",
    )

    chains[key] = row

require(total_chain_rows == 9756, "CHAIN_ROW_COUNT")
require(set(chains) == required_chains, "CHAIN_COVERAGE")

print("V3_CHAIN_INVENTORY_PASS", len(chains))


print("\n===== POSITION-LEVEL OBSERVATION RECONSTRUCTION =====")

position_data = defaultdict(dict)
total_positions = 0

for row in csv_rows(POSITION):

    total_positions += 1

    key = (
        row["pdb_id"],
        row["label_asym_id"],
    )

    if key not in required_chains:
        continue

    idx = int(row["sequence_index"])
    aa = row["position_aligned_aa"]

    require(
        row["entity_id"] == chains[key]["entity_id"],
        f"POSITION_ENTITY_MISMATCH {key} {idx}",
    )

    require(
        idx not in position_data[key],
        f"DUPLICATE_POSITION {key} {idx}",
    )

    observed_raw = row[
        "numbered_atom_site_present"
    ].upper()

    require(
        observed_raw in {"TRUE", "FALSE"},
        f"INVALID_OBSERVATION_FLAG {key} {idx}",
    )

    position_data[key][idx] = (
        aa,
        observed_raw == "TRUE",
    )

    if total_positions % 500000 == 0:
        print("POSITION_ROWS_SCANNED", total_positions)

require(
    total_positions == 2857330,
    "TOTAL_POSITION_COUNT",
)

observed_sequences = {}
observed_indices = {}

for key, chain in chains.items():

    full = chain["position_aligned_sequence"]

    positions = position_data[key]

    require(
        sorted(positions)
        == list(range(1, len(full) + 1)),
        f"POSITION_INDEX_COVERAGE {key}",
    )

    reconstructed = "".join(
        positions[i][0]
        for i in range(1, len(full) + 1)
    )

    require(
        reconstructed == full,
        f"POSITION_SEQUENCE_MISMATCH {key}",
    )

    indices = [
        i
        for i in range(1, len(full) + 1)
        if positions[i][1]
    ]

    require(
        len(indices)
        == int(chain["observed_position_count"]),
        f"OBSERVED_COUNT_MISMATCH {key}",
    )

    observed_indices[key] = indices

    observed_sequences[key] = "".join(
        full[i - 1]
        for i in indices
    )

print("POSITION_RECONSTRUCTION_PASS")
print("TOTAL_POSITION_ROWS_SCANNED:", total_positions)

del position_data


print("\n===== FULL SEQUENCE DISCREPANCY PROFILING =====")

counts = Counter()
baseline = Counter()
relationship_counts = Counter()
examples = defaultdict(list)
output_rows = []

source_to_full = defaultdict(set)
full_to_source = defaultdict(set)

for row in resolution.values():

    dataset = row["source_dataset"]

    for role in ("nb", "ag"):

        sid = row[f"{role}_source_sequence_id"]

        source = fasta[role].get(sid, "")

        status = row[f"{role}_resolution_status"]

        old_comparison = row[
            f"{role}_source_full_sequence_comparison"
        ]

        baseline[
            dataset, role, old_comparison
        ] += 1

        result = {
            "v3_source_record_id":
                row["v3_source_record_id"],

            "unified_record_id":
                row["unified_record_id"],

            "source_dataset": dataset,

            "source_record_id":
                row["source_record_id"],

            "instance":
                row["instance_original"],

            "pdb_id": row["pdb_id"],

            "chain_role": role.upper(),

            "original_chain_id":
                row[f"{role}_chain_id_original"],

            "label_asym_id":
                row[f"{role}_label_asym_id"],

            "entity_id":
                row[f"{role}_entity_id"],

            "chain_resolution_status": status,

            "source_sequence_id": sid,

            "source_length": str(len(source)),

            "source_x_count": str(source.count("X")),

            "full_sequence_sha256": "",
            "full_length": "",
            "observed_length": "",
            "deposited_canonical_length": "",
            "source_minus_full_length": "",
            "full_x_count": "",

            "exact_full": "",
            "exact_deposited_canonical": "",
            "exact_observed": "",

            "source_substring_of_full": "",
            "source_subsequence_of_full": "",
            "full_substring_of_source": "",

            "substring_start_indices_json": "[]",
            "substring_match_count": "",

            "terminal_prefix_length": "",
            "terminal_suffix_length": "",

            "same_length_difference_count": "",
            "same_length_difference_positions_json": "[]",

            "primary_classification": "",

            "source_sequence": source,
            "full_sequence": "",
            "observed_sequence": "",
            "deposited_canonical_sequence": "",

            "biological_discrepancy_adjudicated": "FALSE",
            "training_eligible": "FALSE",
        }

        if not status.startswith("RESOLVED_"):

            category = "HOLD_UNRESOLVED_CHAIN"

        else:

            require(
                bool(source),
                "RESOLVED_CHAIN_WITHOUT_SOURCE_SEQUENCE",
            )

            key = (
                row["pdb_id"],
                row[f"{role}_label_asym_id"],
            )

            chain = chains[key]

            full = chain["position_aligned_sequence"]

            canonical = chain[
                "deposited_canonical_sequence"
            ]

            observed = observed_sequences[key]

            digest = seq_sha(full)

            require(
                digest == row[
                    f"{role}_full_sequence_sha256"
                ],
                f"RESOLUTION_FULL_HASH_MISMATCH {key}",
            )

            require(
                chain["entity_id"]
                == row[f"{role}_entity_id"],
                f"RESOLUTION_ENTITY_MISMATCH {key}",
            )

            require(
                chain["structure_content_sha256"]
                == row["structure_content_sha256"],
                f"RESOLUTION_STRUCTURE_HASH_MISMATCH {key}",
            )

            exact_full = source == full

            exact_canonical = bool(
                canonical and source == canonical
            )

            exact_observed = bool(
                observed and source == observed
            )

            expected_baseline = (
                "FULL_SEQUENCE_ID_EXACT_MATCH"
                if exact_full
                else "FULL_SEQUENCE_ID_NOT_EXACT_MATCH"
            )

            require(
                old_comparison == expected_baseline,
                f"BASELINE_REPRODUCTION_MISMATCH {key}",
            )

            starts = substring_starts(source, full)

            source_substring = bool(starts)

            source_subsequence = (
                len(source) <= len(full)
                and is_subsequence(source, full)
            )

            full_substring = full in source

            differences = []

            if len(source) == len(full):
                differences = [
                    {
                        "sequence_index": i,
                        "source_aa": s,
                        "full_aa": f,
                    }
                    for i, (s, f) in enumerate(
                        zip(source, full), 1
                    )
                    if s != f
                ]

            if exact_full:
                category = "EXACT_FULL_POLYMER"

            elif exact_canonical:
                category = "EXACT_DEPOSITED_CANONICAL"

            elif exact_observed:
                category = "EXACT_OBSERVED_SEQUENCE"

            elif source_substring:
                category = "SOURCE_SUBSTRING_OF_FULL"

            elif source_subsequence:
                category = "SOURCE_SUBSEQUENCE_OF_FULL"

            elif full_substring:
                category = "FULL_SUBSTRING_OF_SOURCE"

            elif len(source) == len(full):
                category = "SAME_LENGTH_DIFFERENT_RESIDUES"

            else:
                category = "COMPLEX_DIFFERENCE"

            relationships = {
                "exact_full": exact_full,
                "exact_deposited_canonical":
                    exact_canonical,
                "exact_observed": exact_observed,
                "source_substring_of_full":
                    source_substring,
                "source_subsequence_of_full":
                    source_subsequence,
                "full_substring_of_source":
                    full_substring,
            }

            for name, value in relationships.items():

                result[name] = str(value).upper()

                if value:
                    relationship_counts[
                        dataset, role, name
                    ] += 1

            source_to_full[
                dataset, role, sid
            ].add(digest)

            full_to_source[
                dataset, role, digest
            ].add(sid)

            result.update({
                "full_sequence_sha256": digest,
                "full_length": str(len(full)),
                "observed_length": str(len(observed)),
                "deposited_canonical_length":
                    str(len(canonical)),

                "source_minus_full_length":
                    str(len(source) - len(full)),

                "full_x_count": str(full.count("X")),

                "substring_start_indices_json":
                    json.dumps(starts),

                "substring_match_count":
                    str(len(starts)),

                "same_length_difference_count":
                    str(len(differences))
                    if len(source) == len(full)
                    else "",

                "same_length_difference_positions_json":
                    json.dumps(differences),

                "full_sequence": full,
                "observed_sequence": observed,
                "deposited_canonical_sequence": canonical,
            })

            # Report terminal offsets only when the
            # substring placement is unique.
            if len(starts) == 1:

                prefix = starts[0] - 1

                suffix = (
                    len(full) - prefix - len(source)
                )

                result["terminal_prefix_length"] = str(prefix)

                result["terminal_suffix_length"] = str(suffix)

        result["primary_classification"] = category

        counts[dataset, role, category] += 1

        output_rows.append(result)

        ek = (dataset, role, category)

        if len(examples[ek]) < 2:

            examples[ek].append({
                "pdb_id": result["pdb_id"],
                "source_record_id":
                    result["source_record_id"],

                "label_asym_id":
                    result["label_asym_id"],

                "source_length":
                    result["source_length"],

                "full_length":
                    result["full_length"],

                "observed_length":
                    result["observed_length"],

                "terminal_prefix_length":
                    result["terminal_prefix_length"],

                "terminal_suffix_length":
                    result["terminal_suffix_length"],

                "source_sequence": source[:180],

                "full_sequence":
                    result["full_sequence"][:180],
            })


print("\n===== PRIMARY CLASSIFICATION COUNTS =====")

for key, count in sorted(counts.items()):
    print(key, count)


print("\n===== NONEXCLUSIVE RELATIONSHIP COUNTS =====")

for key, count in sorted(
    relationship_counts.items()
):
    print(key, count)


print("\n===== ORIGINAL BASELINE REPRODUCTION =====")

for key, count in sorted(baseline.items()):
    print(key, count)


print("\n===== SEQUENCE ID CARDINALITY =====")

cardinality = Counter()

for (dataset, role, sid), hashes in source_to_full.items():

    cardinality[
        dataset,
        role,
        "SOURCE_TO_MULTIPLE_FULL"
        if len(hashes) > 1
        else "SOURCE_TO_SINGLE_FULL",
    ] += 1

for (dataset, role, digest), ids in full_to_source.items():

    cardinality[
        dataset,
        role,
        "FULL_TO_MULTIPLE_SOURCE"
        if len(ids) > 1
        else "FULL_TO_SINGLE_SOURCE",
    ] += 1

for key, count in sorted(cardinality.items()):
    print(key, count)


print("\n===== CLASSIFICATION EXAMPLES =====")

for key, items in sorted(examples.items()):

    print("CLASS:", key)

    for item in items:
        dump(item)


print("\n===== FINAL VALIDATION =====")

require(
    len(output_rows) == 11638,
    "OUTPUT_ROLE_COUNT",
)

require(
    len({
        (
            r["v3_source_record_id"],
            r["chain_role"],
        )
        for r in output_rows
    }) == 11638,
    "OUTPUT_ROLE_KEY_UNIQUENESS",
)

total_hold = sum(
    n for (_, _, c), n in counts.items()
    if c == "HOLD_UNRESOLVED_CHAIN"
)

total_exact = sum(
    n for (_, _, c), n in counts.items()
    if c == "EXACT_FULL_POLYMER"
)

total_mismatch = (
    len(output_rows) - total_hold - total_exact
)

require(total_hold == 154, "HOLD_COUNT")
require(total_exact == 5931, "EXACT_COUNT")
require(total_mismatch == 5553, "MISMATCH_COUNT")

require(
    all(
        r["training_eligible"] == "FALSE"
        and r["biological_discrepancy_adjudicated"]
        == "FALSE"
        for r in output_rows
    ),
    "UNAUTHORIZED_APPROVAL",
)

for path, expected in pins.items():

    require(
        sha(path) == expected,
        f"FINAL_INPUT_HASH_MISMATCH {path}",
    )

print("FINAL_INPUT_INTEGRITY_PASS", len(pins))

OUT.parent.mkdir(parents=True, exist_ok=True)

stage = Path(tempfile.mkdtemp(
    prefix=".02a_02b_01_",
    dir=OUT.parent,
))

table = stage / "sequence_discrepancy_profile.csv.gz"

with gzip.open(
    table,
    "wt",
    encoding="utf-8",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(output_rows[0]),
    )

    writer.writeheader()
    writer.writerows(output_rows)

serialized = list(csv_rows(table))

require(
    serialized == output_rows,
    "OUTPUT_SERIALIZATION_MISMATCH",
)

print("SERIALIZATION_PASS", len(serialized))

report = {
    "stage": "V3-02A-2B-1",

    "scope":
        "PRELIMINARY_SEQUENCE_RELATIONSHIP_PROFILING",

    "generated_utc":
        datetime.now(timezone.utc).isoformat(),

    "script_sha256":
        sha(Path(__file__).resolve()),

    "verified_inputs": {
        str(p): h for p, h in pins.items()
    },

    "source_records": 5819,

    "total_role_records": len(output_rows),

    "resolved_role_records": 11484,

    "hold_role_records": total_hold,

    "exact_full_role_records": total_exact,

    "nonexact_full_role_records": total_mismatch,

    "primary_classification_counts": [
        {
            "dataset": d,
            "role": r,
            "classification": c,
            "count": n,
        }
        for (d, r, c), n in sorted(counts.items())
    ],

    "nonexclusive_relationship_counts": [
        {
            "dataset": d,
            "role": r,
            "relationship": c,
            "count": n,
        }
        for (d, r, c), n
        in sorted(relationship_counts.items())
    ],

    "sequence_cardinality_counts": [
        {
            "dataset": d,
            "role": r,
            "relationship": c,
            "count": n,
        }
        for (d, r, c), n
        in sorted(cardinality.items())
    ],

    "source_records_dropped": 0,

    "registry_modified": False,

    "sequence_relationship_profiling_complete": True,

    "biological_discrepancy_adjudication_complete": False,

    "anarcii_numbering_approved": False,

    "new_training_approvals": 0,

    "output_files": {
        table.name: {
            "sha256": sha(table),
            "rows": len(output_rows),
        }
    },

    "limitations": [
        "Exact sequence relationships are not biological adjudication.",
        "Observed sequence uses numbered atom-site presence.",
        "No coordinate or conformer validation is implied.",
        "Legacy mapping tables are cross-checked, not independently regenerated.",
        "Substring and subsequence relationships do not prove domain identity.",
        "Equal-length differences are positional comparisons, not confirmed substitutions.",
        "DeepNano upstream sequence generation remains to be audited.",
        "No ANARCII numbering or domain boundary assignment.",
    ],
}

report_path = (
    stage / "sequence_discrepancy_profile_summary.json"
)

report_path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

require(not OUT.exists(), "OUTPUT_ALREADY_EXISTS")

stage.rename(OUT)

final_summary = OUT / report_path.name

print("\n===== FINAL SUMMARY =====")
print("TOTAL_ROLE_RECORDS:", len(output_rows))
print("RESOLVED_ROLE_RECORDS:", 11484)
print("HOLD_ROLE_RECORDS:", total_hold)
print("EXACT_FULL_ROLE_RECORDS:", total_exact)
print("NONEXACT_FULL_ROLE_RECORDS:", total_mismatch)
print("SOURCE_RECORDS_DROPPED: 0")
print("REGISTRY_MODIFIED: FALSE")
print("BIOLOGICAL_ADJUDICATION_COMPLETE: FALSE")
print("ANARCII_NUMBERING_APPROVED: FALSE")
print("NEW_TRAINING_APPROVALS: 0")
print("OUTPUT_DIRECTORY:", OUT)
print("SUMMARY_PATH:", final_summary)
print("SUMMARY_SHA256:", sha(final_summary))
print("V3_02A_02B_01_SEQUENCE_PROFILE_PASS")
