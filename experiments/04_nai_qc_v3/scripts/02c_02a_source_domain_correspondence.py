import os
import csv
import gzip
import json
import time
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

START = time.perf_counter()

BASE = Path(os.environ["DOMAIN"])
CORE = Path(os.environ["FULL_CORE"])
PHYSICAL = Path(os.environ["PHYSICAL"])
OUT = Path(os.environ["SOURCE_MAP"])

PROFILE = (
    BASE
    / "02a_02b_01_sequence_discrepancy_profile"
    / "sequence_discrepancy_profile.csv.gz"
)

PROFILE_SUMMARY = (
    PROFILE.parent
    / "sequence_discrepancy_profile_summary.json"
)

CHAIN = (
    BASE
    / "02a_chain_resolution"
    / "02a_nb_candidate_chains.csv"
)

DOM = PHYSICAL / "physical_domain_registry.csv"
RES = PHYSICAL / "physical_domain_residue_registry.csv.gz"
CHAIN_STATUS = PHYSICAL / "physical_chain_domain_status.csv"

POS = CORE / "position_aligned_sequence_registry.csv.gz"

EXPECTED = {
    PROFILE_SUMMARY:
        "892a5a170963e2bbfcf95e42c32d01f571891adaf754f50597769cb721da002a",
    CHAIN:
        "bdf08dc555b046108636e9aa459875cc69bc6990383e375631f053b3fd65a1d5",
    DOM:
        "1ffb057af5958da9f4ffa52fd3b50a47d06b8d6cfa51550bfb332553640457a9",
    RES:
        "57dc8a741ef3e0197c9f45be18ab0e88a3794302043e153708f88c61ae508b14",
    CHAIN_STATUS:
        "acf62210942de43ff7e14930055cc9bb65d262dfcb85fd67d20272694f77ec0c",
    POS:
        "0badf5e8ec46ff171a0f19c3be39a627bd3cdfb83e597b833266eaf2dee6775b",
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open

    with opener(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def chain_key(row):
    return (
        row["pdb_id"],
        row["label_asym_id"]
    )


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":")
    )


def unique_index(rows, key_function):
    result = {}

    for row in rows:
        key = key_function(row)

        require(
            key not in result,
            f"Duplicate key: {key}"
        )

        result[key] = row

    return result


def substring_mappings(source, full):
    mappings = []
    start = 0

    while True:
        idx = full.find(source, start)

        if idx < 0:
            break

        mappings.append(
            tuple(
                range(
                    idx + 1,
                    idx + len(source) + 1
                )
            )
        )

        start = idx + 1

    return mappings


def subsequence_bounds(source, full):
    """
    Return the lexicographically earliest and latest
    valid monotonic exact-residue mappings.

    If both mappings are identical, the mapping is unique.
    """

    earliest = []
    cursor = 0

    for aa in source:
        idx = full.find(aa, cursor)

        if idx < 0:
            return None, None

        earliest.append(idx + 1)
        cursor = idx + 1

    latest = []
    cursor = len(full)

    for aa in reversed(source):
        idx = full.rfind(aa, 0, cursor)

        if idx < 0:
            return None, None

        latest.append(idx + 1)
        cursor = idx

    latest.reverse()

    return tuple(earliest), tuple(latest)


print("===== V3-02C-2A SOURCE DOMAIN CORRESPONDENCE =====")

# ============================================================
# 1. Input integrity
# ============================================================

require(
    sha256(PROFILE_SUMMARY)
    == EXPECTED[PROFILE_SUMMARY],
    "Discrepancy profile summary hash mismatch"
)

with PROFILE_SUMMARY.open() as f:
    profile_summary = json.load(f)

EXPECTED[PROFILE] = (
    profile_summary["output_files"]
    [PROFILE.name]["sha256"]
)

for path, expected in EXPECTED.items():
    require(
        sha256(path) == expected,
        f"Input hash mismatch: {path}"
    )

    print("HASH_PASS:", path.name)

# ============================================================
# 2. Load source records and physical domains
# ============================================================

profile_rows = list(read_rows(PROFILE))

require(
    len(profile_rows) == 11638,
    "Unexpected discrepancy profile count"
)

role_counts = Counter(
    r["chain_role"] for r in profile_rows
)

print("PROFILE_ROLE_COUNTS:", dict(role_counts))

nb_roles = {"NB", "NANOBODY"}

sources = [
    r for r in profile_rows
    if r["chain_role"].strip().upper() in nb_roles
]

require(
    len(sources) == 5819,
    "Unexpected nanobody source count"
)

source_keys = [
    (
        r["source_dataset"],
        r["v3_source_record_id"]
    )
    for r in sources
]

require(
    len(set(source_keys)) == len(sources),
    "Duplicate source record"
)

chains = unique_index(
    read_rows(CHAIN),
    chain_key
)

chain_status = unique_index(
    read_rows(CHAIN_STATUS),
    chain_key
)

domains = unique_index(
    read_rows(DOM),
    lambda r: r["physical_domain_id"]
)

require(len(chains) == 3456, "Chain count mismatch")
require(len(domains) == 3469, "Domain count mismatch")

require(
    set(chains) == set(chain_status),
    "Chain status linkage mismatch"
)

domains_by_chain = defaultdict(list)

for did, d in domains.items():
    ck = chain_key(d)

    require(
        ck in chains,
        f"Unknown physical chain: {ck}"
    )

    require(
        d["training_eligible"] == "FALSE",
        "Unexpected training approval"
    )

    domains_by_chain[ck].append(d)

# ============================================================
# 3. Load physical domain residue correspondence
# ============================================================

domain_positions = defaultdict(dict)
residue_count = 0

for r in read_rows(RES):
    residue_count += 1

    did = r["physical_domain_id"]
    idx = int(r["full_sequence_index"])

    require(
        did in domains,
        f"Unknown physical domain: {did}"
    )

    require(
        chain_key(r) == chain_key(domains[did]),
        "Domain residue chain mismatch"
    )

    require(
        idx not in domain_positions[did],
        "Duplicate domain residue position"
    )

    domain_positions[did][idx] = r

require(
    residue_count == 424853,
    "Physical residue count mismatch"
)

for did, d in domains.items():
    start = int(d["domain_start_1based"])
    end = int(d["domain_end_1based"])

    require(
        set(domain_positions[did])
        == set(range(start, end + 1)),
        f"Domain position coverage mismatch: {did}"
    )

print("PHYSICAL_DOMAIN_INPUTS: PASS")

# ============================================================
# 4. Recover full polymer and observed position correspondence
# ============================================================

positions = defaultdict(dict)
scanned = 0

for r in read_rows(POS):
    scanned += 1
    ck = chain_key(r)

    if ck not in chains:
        continue

    idx = int(r["sequence_index"])

    require(
        idx not in positions[ck],
        f"Duplicate polymer position: {ck}, {idx}"
    )

    require(
        r["entity_id"] == chains[ck]["entity_id"],
        f"Entity mismatch: {ck}"
    )

    positions[ck][idx] = {
        "aa": r["position_aligned_aa"],
        "label_seq_id": r["label_seq_id"],
        "observed": (
            r["numbered_atom_site_present"].upper()
            == "TRUE"
        ),
        "projection_reason": r["projection_reason"],
        "raw_components": r["raw_component_alternatives"],
    }

require(
    scanned == 2857330,
    "Position registry count mismatch"
)

require(
    sum(map(len, positions.values())) == 485966,
    "NB polymer position count mismatch"
)

observed_positions = {}

for ck, c in chains.items():
    full = c["position_aligned_sequence"]
    pp = positions[ck]

    require(
        set(pp) == set(range(1, len(full) + 1)),
        f"Noncontiguous polymer positions: {ck}"
    )

    reconstructed = "".join(
        pp[i]["aa"]
        for i in range(1, len(full) + 1)
    )

    require(
        reconstructed == full,
        f"Full polymer reconstruction mismatch: {ck}"
    )

    observed_positions[ck] = tuple(
        i for i in range(1, len(full) + 1)
        if pp[i]["observed"]
    )

print("POLYMER_POSITION_RECONSTRUCTION: PASS")

# ============================================================
# 5. Source-to-polymer mapping
# ============================================================

def map_source(row, ck):

    source = row["source_sequence"]
    full = chains[ck]["position_aligned_sequence"]

    if not source:
        return None, "HOLD_EMPTY_SOURCE_SEQUENCE", {}

    require(
        row["full_sequence"] == full,
        f"Profile/full sequence mismatch: {ck}"
    )

    obs_idx = observed_positions[ck]

    observed = "".join(
        full[i - 1] for i in obs_idx
    )

    require(
        row["observed_sequence"] == observed,
        f"Observed sequence mismatch: {ck}"
    )

    # Full-polymer equality fixes every source position.
    if source == full:
        return (
            tuple(range(1, len(full) + 1)),
            "EXACT_FULL_POLYMER",
            {}
        )

    # Observed equality is a provenance-based hypothesis.
    # Check whether another exact subsequence is possible.
    earliest, latest = subsequence_bounds(source, full)

    if source == observed:
        if earliest == latest == obs_idx:
            return obs_idx, "EXACT_OBSERVED_UNIQUE", {}

        return (
            None,
            "HOLD_OBSERVED_MAPPING_AMBIGUITY",
            {
                "observed_mapping": obs_idx,
                "earliest_mapping": earliest,
                "latest_mapping": latest,
            }
        )

    # Unique exact contiguous substring.
    candidates = substring_mappings(source, full)

    if len(candidates) == 1:
        return (
            candidates[0],
            "UNIQUE_CONTIGUOUS_SUBSTRING",
            {}
        )

    if len(candidates) > 1:
        return (
            None,
            "HOLD_MULTIPLE_SUBSTRINGS",
            {
                "substring_start_positions": [
                    m[0] for m in candidates
                ]
            }
        )

    # Unique noncontiguous subsequence.
    if earliest is not None:

        if earliest == latest:
            return (
                earliest,
                "UNIQUE_MONOTONIC_SUBSEQUENCE",
                {}
            )

        return (
            None,
            "HOLD_AMBIGUOUS_SUBSEQUENCE",
            {
                "earliest_mapping": earliest,
                "latest_mapping": latest,
            }
        )

    # Do not force substitutions or circular alignments.
    return (
        None,
        "HOLD_CHEMICAL_OR_COMPLEX_MAPPING",
        {
            "primary_classification":
                row["primary_classification"]
        }
    )

# ============================================================
# 6. Source-to-domain correspondence
# ============================================================

source_results = []
source_residues = []
candidate_links = []

for n, row in enumerate(sources, start=1):

    ck = chain_key(row)

    source = row["source_sequence"]

    record_id = row["v3_source_record_id"]

    base = {
        "v3_source_record_id": record_id,
        "unified_record_id": row["unified_record_id"],
        "source_dataset": row["source_dataset"],
        "source_record_id": row["source_record_id"],
        "instance": row["instance"],
        "pdb_id": row["pdb_id"],
        "label_asym_id": row["label_asym_id"],
        "source_sequence_id": row["source_sequence_id"],
        "source_length": len(source),
        "primary_classification":
            row["primary_classification"],
    }

    result = {
        **base,
        "polymer_mapping_status": "PENDING",
        "domain_correspondence_status": "PENDING",
        "selected_physical_domain_id": "",
        "candidate_domain_ids_json": "[]",
        "mapped_source_residue_count": 0,
        "source_residues_in_selected_domain": 0,
        "source_residues_outside_selected_domain": 0,
        "selected_domain_coverage_fraction": "",
        "source_domain_fraction": "",
        "mapping_evidence_json": "{}",
        "vhh_identity_status": "PENDING",
        "biological_partner_status": "PENDING",
        "training_eligible": "FALSE",
    }

    if ck not in chains:

        require(
            not row["chain_resolution_status"].startswith(
                "RESOLVED"
            ),
            f"Resolved source absent from chain registry: {ck}"
        )

        result["polymer_mapping_status"] = (
            "HOLD_CHAIN_UNRESOLVED"
        )

        result["domain_correspondence_status"] = (
            "HOLD_CHAIN_UNRESOLVED"
        )

        source_results.append(result)
        continue

    mapping, method, evidence = map_source(row, ck)

    result["polymer_mapping_status"] = method
    result["mapping_evidence_json"] = encode(evidence)

    dd = domains_by_chain[ck]

    if mapping is None:

        result["domain_correspondence_status"] = (
            "HOLD_SOURCE_POLYMER_MAPPING"
        )

        result["candidate_domain_ids_json"] = encode([
            d["physical_domain_id"] for d in dd
        ])

        source_results.append(result)
        continue

    require(
        len(mapping) == len(source),
        f"Source mapping length mismatch: {record_id}"
    )

    require(
        all(a < b for a, b in zip(mapping, mapping[1:])),
        f"Nonmonotonic source mapping: {record_id}"
    )

    pp = positions[ck]

    require(
        "".join(pp[i]["aa"] for i in mapping) == source,
        f"Source residue reconstruction mismatch: {record_id}"
    )

    result["mapped_source_residue_count"] = len(mapping)

    mapped_set = set(mapping)
    overlapping = []

    for d in dd:

        did = d["physical_domain_id"]
        dp = domain_positions[did]

        overlap = mapped_set.intersection(dp)

        if not overlap:
            continue

        overlap_count = len(overlap)

        link = {
            **base,
            "physical_domain_id": did,
            "chain_type": d["chain_type"],
            "overlap_residue_count": overlap_count,
            "domain_length": len(dp),
            "domain_coverage_fraction":
                round(overlap_count / len(dp), 6),
            "source_domain_fraction":
                round(overlap_count / len(source), 6),
            "polymer_mapping_status": method,
            "training_eligible": "FALSE",
        }

        candidate_links.append(link)
        overlapping.append(link)

    result["candidate_domain_ids_json"] = encode([
        d["physical_domain_id"] for d in overlapping
    ])

    selected = None

    if not any(d["chain_type"] == "H" for d in dd):

        status = "HOLD_NO_HEAVY_DOMAIN"

    elif not overlapping:

        status = "HOLD_NO_DOMAIN_OVERLAP"

    elif len(overlapping) > 1:

        status = "HOLD_MULTIPLE_DOMAIN_OVERLAP"

    elif overlapping[0]["chain_type"] != "H":

        status = "HOLD_NON_HEAVY_DOMAIN_ONLY"

    else:

        candidate = overlapping[0]
        did = candidate["physical_domain_id"]

        dp = domain_positions[did]

        overlap_count = candidate["overlap_residue_count"]

        if overlap_count == len(dp) == len(source):

            status = "MATCH_EXACT_DOMAIN"
            selected = did

        elif overlap_count == len(dp):

            status = "MATCH_COMPLETE_DOMAIN_WITH_EXTENSION"
            selected = did

        elif overlap_count == len(source):

            status = "CANDIDATE_SOURCE_WITHIN_DOMAIN"

        else:

            status = "CANDIDATE_PARTIAL_DOMAIN_OVERLAP"

        result["selected_domain_coverage_fraction"] = (
            candidate["domain_coverage_fraction"]
        )

        result["source_domain_fraction"] = (
            candidate["source_domain_fraction"]
        )

    result["domain_correspondence_status"] = status

    if selected:

        result["selected_physical_domain_id"] = selected

        overlap_count = len(
            mapped_set.intersection(
                domain_positions[selected]
            )
        )

        result["source_residues_in_selected_domain"] = (
            overlap_count
        )

        result["source_residues_outside_selected_domain"] = (
            len(source) - overlap_count
        )

    # Preserve source residue mapping even if the domain
    # correspondence itself remains unresolved.
    for source_idx, full_idx in enumerate(mapping, start=1):

        p = pp[full_idx]

        dres = (
            domain_positions[selected].get(full_idx)
            if selected else None
        )

        source_residues.append({
            "v3_source_record_id": record_id,
            "source_dataset": row["source_dataset"],
            "pdb_id": ck[0],
            "label_asym_id": ck[1],
            "source_sequence_index": source_idx,
            "source_amino_acid": source[source_idx - 1],
            "full_sequence_index": full_idx,
            "label_seq_id": p["label_seq_id"],
            "polymer_amino_acid": p["aa"],
            "numbered_atom_site_present":
                str(p["observed"]).upper(),
            "raw_component_alternatives":
                p["raw_components"],
            "projection_reason":
                p["projection_reason"],
            "selected_physical_domain_id":
                selected or "",
            "inside_selected_domain":
                str(dres is not None).upper(),
            "imgt_label":
                dres["imgt_label"] if dres else "",
            "imgt_region":
                dres["region"] if dres else "",
            "polymer_mapping_status": method,
            "domain_correspondence_status": status,
            "training_eligible": "FALSE",
        })

    source_results.append(result)

    if n % 500 == 0:
        print(
            "SOURCE_RECORDS_PROCESSED:",
            n, "/", len(sources),
            flush=True
        )

# ============================================================
# 7. Integrated consistency checks
# ============================================================

require(
    len(source_results) == 5819,
    "Incomplete source record processing"
)

require(
    sum(
        r["mapped_source_residue_count"]
        for r in source_results
    ) == len(source_residues),
    "Source residue cardinality mismatch"
)

result_index = unique_index(
    source_results,
    lambda r: (
        r["source_dataset"],
        r["v3_source_record_id"]
    )
)

require(
    set(result_index) == set(source_keys),
    "Source record loss detected"
)

selected_results = [
    r for r in source_results
    if r["selected_physical_domain_id"]
]

for r in selected_results:

    did = r["selected_physical_domain_id"]

    require(
        domains[did]["chain_type"] == "H",
        "Selected domain is not heavy"
    )

    require(
        chain_key(r) == chain_key(domains[did]),
        "Selected domain chain mismatch"
    )

    require(
        r["selected_domain_coverage_fraction"] == 1.0,
        "Selected domain is not fully covered"
    )

for path, expected in EXPECTED.items():

    require(
        sha256(path) == expected,
        f"Input changed during processing: {path}"
    )

print("FINAL_CONSISTENCY_VALIDATION: PASS")

# ============================================================
# 8. Save output registries
# ============================================================

review_rows = [
    r for r in source_results
    if not r["selected_physical_domain_id"]
]

outputs = {
    "source_domain_correspondence.csv": source_results,
    "source_polymer_residue_mapping.csv.gz": source_residues,
    "source_domain_candidate_links.csv": candidate_links,
    "source_domain_review.csv": review_rows,
}

OUT.mkdir(parents=True, exist_ok=True)

manifest = {}

for name, rows in outputs.items():

    require(
        bool(rows),
        f"Unexpected empty output: {name}"
    )

    path = OUT / name
    temp = OUT / (name + ".tmp")

    opener = gzip.open if name.endswith(".gz") else open

    with opener(temp, "wt", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    temp.replace(path)

    manifest[name] = {
        "rows": len(rows),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }

    print("SAVED:", name, "ROWS:", len(rows))

# ============================================================
# 9. Summary
# ============================================================

dataset_status = defaultdict(Counter)

for r in source_results:
    dataset_status[r["source_dataset"]][
        r["domain_correspondence_status"]
    ] += 1

linked_domains = {
    r["selected_physical_domain_id"]
    for r in selected_results
}

summary = {
    "source_records": len(source_results),
    "physical_domain_candidates": len(domains),
    "heavy_domain_candidates": sum(
        d["chain_type"] == "H"
        for d in domains.values()
    ),
    "source_polymer_mapping_status_counts": dict(Counter(
        r["polymer_mapping_status"]
        for r in source_results
    )),
    "domain_correspondence_status_counts": dict(Counter(
        r["domain_correspondence_status"]
        for r in source_results
    )),
    "dataset_domain_status_counts": {
        k: dict(v)
        for k, v in dataset_status.items()
    },
    "source_records_with_polymer_mapping": sum(
        r["mapped_source_residue_count"] > 0
        for r in source_results
    ),
    "source_records_with_selected_domain":
        len(selected_results),
    "source_records_pending_review":
        len(review_rows),
    "linked_unique_physical_domains":
        len(linked_domains),
    "source_residue_mapping_rows":
        len(source_residues),
    "domain_candidate_link_rows":
        len(candidate_links),
    "source_records_dropped": 0,
    "input_unchanged": True,
    "existing_registry_modified": False,
    "chemical_aware_recovery_applied": False,
    "historical_mapping_recovery_applied": False,
    "vhh_identity_adjudicated": False,
    "biological_partner_adjudicated": False,
    "training_approved_count": 0,
    "input_hashes": {
        str(p): h
        for p, h in EXPECTED.items()
    },
    "output_files": manifest,
    "elapsed_seconds":
        round(time.perf_counter() - START, 3),
}

summary_path = OUT / "source_domain_correspondence_summary.json"

temp = OUT / "source_domain_correspondence_summary.json.tmp"

with temp.open("w") as f:
    json.dump(summary, f, indent=2)

temp.replace(summary_path)

# Print known exceptional constructs for targeted review.
print("\n===== TARGETED CONSTRUCT RESULTS =====")

target_pdbs = {
    "10ne", "7fh0", "6ul6", "8yns", "8ynt",
    "8xld", "7d30", "21tw", "8fis", "8h3m",
    "6ysq", "4gft", "5wb2"
}

for r in source_results:

    if r["pdb_id"] not in target_pdbs:
        continue

    print(encode({
        "pdb_id": r["pdb_id"],
        "label_asym_id": r["label_asym_id"],
        "source_dataset": r["source_dataset"],
        "source_record_id": r["source_record_id"],
        "source_length": r["source_length"],
        "polymer_mapping_status":
            r["polymer_mapping_status"],
        "domain_correspondence_status":
            r["domain_correspondence_status"],
        "selected_physical_domain_id":
            r["selected_physical_domain_id"],
        "candidate_domain_ids_json":
            r["candidate_domain_ids_json"],
    }))

print("\n===== SOURCE DOMAIN CORRESPONDENCE SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\nSOURCE_DOMAIN_CORRESPONDENCE_COMPLETE")
