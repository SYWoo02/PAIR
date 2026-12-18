import os
import csv
import gzip
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

V3 = Path(os.environ["V3"])

BASE = (
    V3 / "outputs/02_chain_vhh_domain"
    / "02a_02b_01_sequence_discrepancy_profile"
)

CORE = (
    V3 / "outputs/01_residue_chemistry"
    / "01d_03a_full_core"
)

SUMMARY = BASE / "sequence_discrepancy_profile_summary.json"
PROFILE = BASE / "sequence_discrepancy_profile.csv.gz"
POSITION = CORE / "position_aligned_sequence_registry.csv.gz"
CHEMICAL = CORE / "raw_chemical_registry.csv.gz"

CANONICAL = set("""
ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE
LEU LYS MET PHE PRO SER THR TRP TYR VAL
""".split())


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


assert sha256(SUMMARY) == (
    "892a5a170963e2bbfcf95e42c32d01f571"
    "891adaf754f50597769cb721da002a"
)

summary = json.loads(SUMMARY.read_text())

expected_hashes = {
    SUMMARY: (
        "892a5a170963e2bbfcf95e42c32d01f571"
        "891adaf754f50597769cb721da002a"
    ),
    PROFILE: summary["output_files"][PROFILE.name]["sha256"],
    POSITION: (
        "0badf5e8ec46ff171a0f19c3be39a627bd"
        "3cdfb83e597b833266eaf2dee6775b"
    ),
    CHEMICAL: (
        "5a9b8063e7911a7ed16b417a1694bec4b"
        "afd0edffbd47ac9332bba7e2d95db6a"
    ),
}

for path, expected in expected_hashes.items():
    assert sha256(path) == expected, path
    print("HASH_PASS:", path.name)


def read_gzip(path):
    with gzip.open(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def chain_key(row):
    return (
        row["pdb_id"],
        row["label_asym_id"],
    )


def position_key(row):
    return (
        row["pdb_id"],
        row["label_asym_id"],
        row["label_seq_id"],
    )


rows = list(read_gzip(PROFILE))

assert len(rows) == 11638

targets = [
    r for r in rows
    if r["primary_classification"]
    == "SOURCE_SUBSEQUENCE_OF_FULL"
]

assert len(targets) == 53
assert all(r["source_dataset"] == "DeepNano" for r in targets)

target_chains = {chain_key(r) for r in targets}

assert len(target_chains) == 48

print("TARGET_ROLE_RECORDS:", len(targets))
print("TARGET_PHYSICAL_CHAINS:", len(target_chains))


# --------------------------------------------------
# 1. Load position and chemical evidence
# --------------------------------------------------

positions = defaultdict(list)
chemistry = defaultdict(list)

for r in read_gzip(POSITION):
    if chain_key(r) in target_chains:
        positions[chain_key(r)].append(r)

for r in read_gzip(CHEMICAL):
    if chain_key(r) in target_chains:
        chemistry[position_key(r)].append(r)

assert set(positions) == target_chains

for key, records in positions.items():
    records.sort(key=lambda r: int(r["sequence_index"]))

    assert [
        int(r["sequence_index"]) for r in records
    ] == list(range(1, len(records) + 1))

    for p in records:
        components = chemistry[position_key(p)]

        assert components
        assert len(components) == int(
            p["component_alternative_count"]
        )

        assert all(
            c["entity_id"] == p["entity_id"]
            and c["sequence_index"] == p["sequence_index"]
            and c["position_aligned_aa"]
                == p["position_aligned_aa"]
            for c in components
        )

        assert (
            any(
                c["component_atom_site_present"] == "TRUE"
                for c in components
            )
            ==
            (p["numbered_atom_site_present"] == "TRUE")
        )

print("POSITION_CHEMISTRY_JOIN_PASS")


# --------------------------------------------------
# 2. Fixed candidate reconstruction rules
# --------------------------------------------------

RULES = [
    "R0_FULL",
    "R1_OBSERVED",
    "R2_OBSERVED_NO_X",
    "R3_OBSERVED_CANONICAL_RAW",
    "R4_OBSERVED_NO_MSE",
    "R5_OBSERVED_NO_PARENT_PROXY",
    "R6_OBSERVED_NO_PARENT_PROXY_NO_X",
]


def keep(rule, p, components):

    if rule == "R0_FULL":
        return True

    if p["numbered_atom_site_present"] != "TRUE":
        return False

    observed_components = [
        c for c in components
        if c["component_atom_site_present"] == "TRUE"
    ]

    assert observed_components

    raw = {
        c["raw_component_id"]
        for c in observed_components
    }

    classes = {
        c["normalization_class"]
        for c in observed_components
    }

    aa = p["position_aligned_aa"]

    if rule == "R1_OBSERVED":
        return True

    if rule == "R2_OBSERVED_NO_X":
        return aa != "X"

    if rule == "R3_OBSERVED_CANONICAL_RAW":
        return raw.issubset(CANONICAL)

    if rule == "R4_OBSERVED_NO_MSE":
        return "MSE" not in raw

    if rule == "R5_OBSERVED_NO_PARENT_PROXY":
        return "MODIFIED_PARENT_PROXY" not in classes

    if rule == "R6_OBSERVED_NO_PARENT_PROXY_NO_X":
        return (
            "MODIFIED_PARENT_PROXY" not in classes
            and aa != "X"
        )

    raise ValueError(rule)


def reconstruct(records, rule):

    selected = [
        p for p in records
        if keep(
            rule,
            p,
            chemistry[position_key(p)],
        )
    ]

    sequence = "".join(
        p["position_aligned_aa"] for p in selected
    )

    mapping = tuple(
        p["label_seq_id"] for p in selected
    )

    return sequence, mapping


# --------------------------------------------------
# 3. Unconstrained subsequence uniqueness
# --------------------------------------------------

def embedding(source, full, reverse=False):

    result = []

    if not reverse:
        cursor = 0

        for aa in source:
            i = full.find(aa, cursor)
            assert i >= 0
            result.append(i)
            cursor = i + 1

        return result

    cursor = len(full)

    for aa in reversed(source):
        i = full.rfind(aa, 0, cursor)
        assert i >= 0
        result.append(i)
        cursor = i

    return list(reversed(result))


# --------------------------------------------------
# 4. Record-level reconstruction audit
# --------------------------------------------------

rule_matches = Counter()
rule_role_matches = Counter()
mapping_status = Counter()
transition_counts = Counter()
omitted_raw_counts = Counter()
omitted_class_counts = Counter()
unmatched_records = []

print("\n===== RECONSTRUCTION EVIDENCE =====")

for r in targets:

    key = chain_key(r)
    records = positions[key]

    source = r["source_sequence"]
    full = r["full_sequence"]

    assert all(
        p["entity_id"] == r["entity_id"]
        for p in records
    )

    assert reconstruct(records, "R0_FULL")[0] == full

    assert (
        reconstruct(records, "R1_OBSERVED")[0]
        == r["observed_sequence"]
    )

    early = embedding(source, full)
    late = embedding(source, full, reverse=True)

    original_status = (
        "UNIQUE" if early == late else "AMBIGUOUS"
    )

    matched = defaultdict(list)
    candidate_lengths = {}

    for rule in RULES:

        seq, mapping = reconstruct(records, rule)
        candidate_lengths[rule] = len(seq)

        if seq == source:
            matched[mapping].append(rule)

            rule_matches[rule] += 1
            rule_role_matches[(rule, r["chain_role"])] += 1

    if len(matched) == 0:
        status = "NO_RULE_REPRODUCES_SOURCE"

    elif len(matched) == 1:
        status = "ONE_DISTINCT_RULE_SUPPORTED_MAPPING"

    else:
        status = "MULTIPLE_DISTINCT_RULE_SUPPORTED_MAPPINGS"

    mapping_status[status] += 1
    transition_counts[(original_status, status)] += 1

    print("\nRECORD:", r["source_record_id"])
    print("CHAIN:", key)
    print("ROLE:", r["chain_role"])
    print("SOURCE_LENGTH:", len(source))
    print("ORIGINAL_MAPPING_STATUS:", original_status)
    print("CANDIDATE_LENGTHS:", candidate_lengths)
    print("RECONSTRUCTION_STATUS:", status)

    if not matched:

        unmatched_records.append((
            r["source_record_id"],
            r["chain_role"],
            key,
        ))

    for mapping, rules in matched.items():

        print("MATCHED_RULES:", rules)

        print(
            "MAPPING_SHA256:",
            hashlib.sha256(
                json.dumps(mapping).encode()
            ).hexdigest()
        )

        retained = set(mapping)

        omitted_observed = [
            p for p in records
            if p["label_seq_id"] not in retained
            and p["numbered_atom_site_present"] == "TRUE"
        ]

        print("OMITTED_OBSERVED_COUNT:", len(omitted_observed))

        for p in omitted_observed:

            components = [
                c for c in chemistry[position_key(p)]
                if c["component_atom_site_present"] == "TRUE"
            ]

            raw = sorted({
                c["raw_component_id"]
                for c in components
            })

            classes = sorted({
                c["normalization_class"]
                for c in components
            })

            print("OMITTED_CHEMICAL_EVIDENCE:", {
                "label_seq_id": p["label_seq_id"],
                "aa": p["position_aligned_aa"],
                "raw_components": raw,
                "normalization_classes": classes,
            })

            # Count only records with one distinct
            # rule-supported mapping.
            if len(matched) == 1:

                omitted_raw_counts.update(raw)
                omitted_class_counts.update(classes)


# --------------------------------------------------
# 5. Summary
# --------------------------------------------------

print("\n===== RULE MATCH SUMMARY =====")

for rule in RULES:
    print(
        rule,
        "TOTAL", rule_matches[rule],
        "NB", rule_role_matches[(rule, "NB")],
        "AG", rule_role_matches[(rule, "AG")],
    )

print("\n===== DISTINCT MAPPING SUMMARY =====")

for k, v in sorted(mapping_status.items()):
    print(k, v)

print("\n===== MAPPING TRANSITION SUMMARY =====")

for k, v in sorted(transition_counts.items()):
    print(k, v)

print("\n===== OMITTED RAW COMPONENTS =====")

for k, v in omitted_raw_counts.most_common():
    print(k, v)

print("\n===== OMITTED NORMALIZATION CLASSES =====")

for k, v in omitted_class_counts.most_common():
    print(k, v)

print("\n===== UNMATCHED RECORDS =====")

for record in unmatched_records:
    print(record)

assert sum(mapping_status.values()) == 53

assert sum(
    v for (old, new), v in transition_counts.items()
    if old == "UNIQUE"
) == 22

assert sum(
    v for (old, new), v in transition_counts.items()
    if old == "AMBIGUOUS"
) == 31

for path, expected in expected_hashes.items():
    assert sha256(path) == expected, path

print("\nINPUT_UNCHANGED_PASS")
print("TARGET_ROLE_RECORDS:", len(targets))
print("UNMATCHED_RECORDS:", len(unmatched_records))
print("SOURCE_EXTRACTION_ALGORITHM_VERIFIED: FALSE")
print("BIOLOGICAL_DISCREPANCY_ADJUDICATED: FALSE")
print("REGISTRY_MODIFIED: FALSE")
print("NEW_TRAINING_APPROVALS: 0")
print("SUBSEQUENCE_CHEMICAL_RECONSTRUCTION_AUDIT_COMPLETE")
