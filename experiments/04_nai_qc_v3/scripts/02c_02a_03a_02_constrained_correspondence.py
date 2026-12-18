import os
import csv
import gzip
import json
import hashlib
import time

from pathlib import Path
from collections import Counter, defaultdict

START = time.perf_counter()

DOMAIN = Path(os.environ["DOMAIN"])
PREV = Path(os.environ["SB_RECOVERY"])
OUT = Path(os.environ["SB_CONSTRAINED"])

REC = PREV / "sabdab2_provenance_recovery.csv"

RES = (
    PREV
    / "sabdab2_legacy_residue_validation.csv.gz"
)

EVID = (
    PREV
    / "sabdab2_domain_overlap_evidence.csv"
)

PROFILE = (
    DOMAIN
    / "02a_02b_01_sequence_discrepancy_profile"
    / "sequence_discrepancy_profile.csv.gz"
)

EXPECTED = {
    REC:
        "19bdbdc937be2fed50d9e40cf2a0bf46079560c92d5fa7fc5dda7ac794823df0",
    RES:
        "0c32e87b0f6a2bc186a3b82dab9686770033799bf642625e707523219c2fbfec",
    EVID:
        "1f0e6eb8548a4821a7a01030503bdac7958a05ceba820825d4a366865d52f144",
    PROFILE:
        "ccbbc3e6957da48b6c22cab0699181b2925f30e8778dbeeabffd9ebe371d30ab",
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open

    with opener(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def key(r):
    return (
        r["source_dataset"],
        r["v3_source_record_id"]
    )


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":")
    )


def index(records):
    result = {}

    for r in records:
        k = key(r)

        require(
            k not in result,
            f"Duplicate record: {k}"
        )

        result[k] = r

    return result


def substring_starts(source, full):
    """Return all overlapping exact matches, 1-based."""

    if not source:
        return []

    starts = []
    cursor = 0

    while True:

        p = full.find(source, cursor)

        if p < 0:
            break

        starts.append(p + 1)
        cursor = p + 1

    return starts


print(
    "===== V3-02C-2A-3A-2 "
    "CONSTRAINED CORRESPONDENCE ====="
)

# ============================================================
# 1. Frozen input verification
# ============================================================

for path, expected in EXPECTED.items():

    require(
        sha256(path) == expected,
        f"Input hash mismatch: {path}"
    )

    print("HASH_PASS:", path.name)

# ============================================================
# 2. Load existing evidence
# ============================================================

records = index(rows(REC))

require(
    len(records) == 362,
    "Unexpected source record count"
)

profiles = index(
    r for r in rows(PROFILE)
    if key(r) in records
    and r["chain_role"].upper()
    in {"NB", "NANOBODY"}
)

require(
    set(profiles) == set(records),
    "Source profile linkage mismatch"
)

residues = defaultdict(list)
residue_count = 0

for r in rows(RES):

    require(
        key(r) in records,
        "Unexpected residue source record"
    )

    residues[key(r)].append(r)
    residue_count += 1

require(
    residue_count == 44815,
    "Unexpected residue evidence count"
)

domains = defaultdict(list)
domain_count = 0

for r in rows(EVID):

    require(
        key(r) in records,
        "Unexpected domain evidence record"
    )

    domains[key(r)].append(r)
    domain_count += 1

require(
    domain_count == 371,
    "Unexpected domain evidence count"
)

require(
    set(residues) == set(domains) == set(records),
    "Evidence record linkage mismatch"
)

print("INPUT_CARDINALITY_AND_LINKAGE: PASS")

# ============================================================
# 3. Constrained correspondence
# ============================================================

results = []
candidate_rows = []
mapping_rows = []

for k, previous in records.items():

    p = profiles[k]

    source = p["source_sequence"]
    full = p["full_sequence"]

    require(
        len(source) == int(previous["source_length"]),
        f"Source length mismatch: {k}"
    )

    require(
        p["pdb_id"] == previous["pdb_id"]
        and p["label_asym_id"]
        == previous["label_asym_id"],
        f"Physical chain mismatch: {k}"
    )

    rr = sorted(
        residues[k],
        key=lambda r: int(
            r["source_sequence_index"]
        )
    )

    require(
        [int(r["source_sequence_index"]) for r in rr]
        == list(range(1, len(source) + 1)),
        f"Residue index mismatch: {k}"
    )

    require(
        "".join(
            r["source_amino_acid"] for r in rr
        ) == source,
        f"Source reconstruction mismatch: {k}"
    )

    dd = domains[k]

    domain_ids = [
        d["physical_domain_id"] for d in dd
    ]

    require(
        len(domain_ids) == len(set(domain_ids)),
        f"Duplicate physical domain: {k}"
    )

    for d in dd:

        ds = int(d["domain_start"])
        de = int(d["domain_end"])

        require(
            1 <= ds <= de <= len(full),
            f"Invalid domain boundary: {k}"
        )

        require(
            de - ds + 1 == int(d["domain_length"]),
            f"Domain length mismatch: {k}"
        )

    starts = substring_starts(source, full)

    exact_legacy = all(
        r["residue_validation_status"]
        == "LEGACY_POSITION_EXACT_AA"
        for r in rr
    )

    legacy_positions = [
        int(r["v3_full_sequence_index"])
        for r in rr
        if r["residue_validation_status"]
        == "LEGACY_POSITION_EXACT_AA"
    ]

    for r in rr:

        if (
            r["residue_validation_status"]
            != "LEGACY_POSITION_EXACT_AA"
        ):
            continue

        pos = int(r["v3_full_sequence_index"])

        require(
            1 <= pos <= len(full)
            and full[pos - 1]
            == r["source_amino_acid"],
            f"Legacy residue contradiction: {k}"
        )

    result = {
        "source_dataset":
            previous["source_dataset"],
        "v3_source_record_id":
            previous["v3_source_record_id"],
        "source_record_id":
            previous["source_record_id"],
        "instance":
            previous["instance"],
        "pdb_id":
            previous["pdb_id"],
        "label_asym_id":
            previous["label_asym_id"],
        "source_length":
            len(source),
        "full_length":
            len(full),
        "previous_recovery_status":
            previous["recovery_status"],
        "contiguous_match_count":
            len(starts),
        "contiguous_match_starts_json":
            encode(starts),
        "legacy_mapping_reproduced":
            previous["legacy_mapping_reproduced"],
        "legacy_contiguous_agreement":
            "FALSE",
        "supported_physical_domain_id":
            "",
        "source_domain_overlap_count":
            0,
        "source_coverage":
            "",
        "domain_coverage":
            "",
        "source_outside_domain_count":
            "",
        "domain_outside_source_count":
            "",
        "domain_identity_supported":
            "FALSE",
        "residue_mapping_status":
            "UNRESOLVED",
        "unrestricted_mapping_unique":
            previous["exact_sequence_mapping_unique"],
        "recovery_status":
            "PENDING",
        "vhh_identity_status":
            "PENDING",
        "biological_partner_status":
            "PENDING",
        "training_eligible":
            "FALSE",
    }

    # Preserve all contiguous mapping candidates.

    for start in starts:

        end = start + len(source) - 1

        for d in dd:

            ds = int(d["domain_start"])
            de = int(d["domain_end"])

            overlap = max(
                0,
                min(end, de) - max(start, ds) + 1
            )

            candidate_rows.append({
                "source_dataset": k[0],
                "v3_source_record_id": k[1],
                "instance": previous["instance"],
                "pdb_id": previous["pdb_id"],
                "label_asym_id":
                    previous["label_asym_id"],
                "source_start": start,
                "source_end": end,
                "physical_domain_id":
                    d["physical_domain_id"],
                "chain_type":
                    d["chain_type"],
                "domain_start": ds,
                "domain_end": de,
                "overlap_count": overlap,
                "source_coverage":
                    round(overlap / len(source), 8),
                "domain_coverage":
                    round(overlap / (de - ds + 1), 8),
                "training_eligible": "FALSE",
            })

    # No exact contiguous mapping.

    if not starts:

        result["recovery_status"] = (
            "REVIEW_NO_EXACT_CONTIGUOUS_MAPPING"
        )

        results.append(result)
        continue

    # Repeated exact contiguous sequence.

    if len(starts) > 1:

        result["recovery_status"] = (
            "HOLD_MULTIPLE_CONTIGUOUS_MAPPINGS"
        )

        results.append(result)
        continue

    # Unique contiguous mapping candidate.

    start = starts[0]
    end = start + len(source) - 1

    expected_positions = list(
        range(start, end + 1)
    )

    legacy_agrees = (
        exact_legacy
        and previous["legacy_mapping_reproduced"]
        == "TRUE"
        and legacy_positions == expected_positions
    )

    result["legacy_contiguous_agreement"] = (
        str(legacy_agrees).upper()
    )

    if not legacy_agrees:

        result["recovery_status"] = (
            "REVIEW_LEGACY_CONTIGUOUS_DISAGREEMENT"
        )

        results.append(result)
        continue

    # Domain correspondence is evaluated separately.

    overlapping = []

    for d in dd:

        ds = int(d["domain_start"])
        de = int(d["domain_end"])

        overlap = max(
            0,
            min(end, de) - max(start, ds) + 1
        )

        if overlap > 0:

            overlapping.append(
                (d, ds, de, overlap)
            )

    if len(overlapping) != 1:

        result["recovery_status"] = (
            "HOLD_NONUNIQUE_DOMAIN_OVERLAP"
        )

        results.append(result)
        continue

    d, ds, de, overlap = overlapping[0]

    if d["chain_type"] != "H":

        result["recovery_status"] = (
            "HOLD_NON_HEAVY_DOMAIN"
        )

        results.append(result)
        continue

    domain_length = de - ds + 1

    result["source_domain_overlap_count"] = overlap

    result["source_coverage"] = round(
        overlap / len(source), 8
    )

    result["domain_coverage"] = round(
        overlap / domain_length, 8
    )

    result["source_outside_domain_count"] = (
        len(source) - overlap
    )

    result["domain_outside_source_count"] = (
        domain_length - overlap
    )

    source_inside = (
        ds <= start and end <= de
    )

    domain_inside = (
        start <= ds and de <= end
    )

    if not (source_inside or domain_inside):

        result["recovery_status"] = (
            "REVIEW_PARTIAL_BOUNDARY_OVERLAP"
        )

        results.append(result)
        continue

    # Conservative conditional domain support.
    # This is not unconditional residue adjudication.

    result["supported_physical_domain_id"] = (
        d["physical_domain_id"]
    )

    result["domain_identity_supported"] = "TRUE"

    result["residue_mapping_status"] = (
        "CONDITIONAL_UNIQUE_CONTIGUOUS_LEGACY_AGREEMENT"
    )

    if start == ds and end == de:

        status = "SUPPORTED_EXACT_DOMAIN_BOUNDARY"

    elif source_inside:

        status = "SUPPORTED_SOURCE_WITHIN_DOMAIN"

    else:

        status = "SUPPORTED_DOMAIN_WITHIN_SOURCE"

    result["recovery_status"] = status

    results.append(result)

    # Preserve the complete conditional mapping.
    # Domain-external residues are not silently deleted.

    for r, pos in zip(rr, expected_positions):

        mapping_rows.append({
            "source_dataset": k[0],
            "v3_source_record_id": k[1],
            "instance": previous["instance"],
            "pdb_id": previous["pdb_id"],
            "label_asym_id":
                previous["label_asym_id"],
            "physical_domain_id":
                d["physical_domain_id"],
            "source_sequence_index":
                r["source_sequence_index"],
            "source_amino_acid":
                r["source_amino_acid"],
            "full_sequence_index": pos,
            "label_seq_id":
                r["legacy_label_seq_id"],
            "inside_supported_domain":
                str(ds <= pos <= de).upper(),
            "mapping_evidence":
                result["residue_mapping_status"],
            "training_eligible": "FALSE",
        })

# ============================================================
# 4. Final consistency
# ============================================================

supported = [
    r for r in results
    if r["domain_identity_supported"] == "TRUE"
]

remaining = [
    r for r in results
    if r["domain_identity_supported"] != "TRUE"
]

require(
    len(results) == 362,
    "Source record count mismatch"
)

require(
    set(map(key, results)) == set(records),
    "Source record loss"
)

require(
    len(supported) + len(remaining) == 362,
    "Partition mismatch"
)

require(
    len(mapping_rows) == sum(
        int(r["source_length"])
        for r in supported
    ),
    "Conditional mapping cardinality mismatch"
)

require(
    all(
        r["contiguous_match_count"] == 1
        and r["legacy_contiguous_agreement"] == "TRUE"
        for r in supported
    ),
    "Unsupported automatic recovery"
)

for path, expected in EXPECTED.items():

    require(
        sha256(path) == expected,
        f"Input modified: {path}"
    )

print("FINAL_CONSISTENCY_VALIDATION: PASS")

# ============================================================
# 5. Save outputs
# ============================================================

OUT.mkdir(parents=True, exist_ok=True)

result_fields = list(results[0])

candidate_fields = [
    "source_dataset",
    "v3_source_record_id",
    "instance",
    "pdb_id",
    "label_asym_id",
    "source_start",
    "source_end",
    "physical_domain_id",
    "chain_type",
    "domain_start",
    "domain_end",
    "overlap_count",
    "source_coverage",
    "domain_coverage",
    "training_eligible",
]

mapping_fields = [
    "source_dataset",
    "v3_source_record_id",
    "instance",
    "pdb_id",
    "label_asym_id",
    "physical_domain_id",
    "source_sequence_index",
    "source_amino_acid",
    "full_sequence_index",
    "label_seq_id",
    "inside_supported_domain",
    "mapping_evidence",
    "training_eligible",
]

outputs = {
    "constrained_correspondence.csv":
        (results, result_fields),
    "additional_domain_support.csv":
        (supported, result_fields),
    "remaining_domain_review.csv":
        (remaining, result_fields),
    "contiguous_candidate_evidence.csv":
        (candidate_rows, candidate_fields),
    "conditional_residue_mapping.csv.gz":
        (mapping_rows, mapping_fields),
}

manifest = {}

for name, (data, fields) in outputs.items():

    path = OUT / name
    temp = OUT / (name + ".tmp")

    opener = (
        gzip.open if name.endswith(".gz")
        else open
    )

    with opener(temp, "wt", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(data)

    temp.replace(path)

    manifest[name] = {
        "rows": len(data),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }

    print("SAVED:", name, "ROWS:", len(data))

# ============================================================
# 6. Summary
# ============================================================

summary = {
    "target_source_records": len(results),
    "contiguous_match_count_distribution":
        dict(Counter(
            r["contiguous_match_count"]
            for r in results
        )),
    "legacy_contiguous_agreement_records":
        sum(
            r["legacy_contiguous_agreement"]
            == "TRUE"
            for r in results
        ),
    "additional_domain_supported_records":
        len(supported),
    "additional_supported_unique_domains":
        len({
            r["supported_physical_domain_id"]
            for r in supported
        }),
    "remaining_domain_review_records":
        len(remaining),
    "recovery_status_counts":
        dict(Counter(
            r["recovery_status"]
            for r in results
        )),
    "conditional_residue_mapping_records":
        len(supported),
    "conditional_residue_mapping_rows":
        len(mapping_rows),
    "conditionally_mapped_domain_external_residues":
        sum(
            r["inside_supported_domain"] == "FALSE"
            for r in mapping_rows
        ),
    "unrestricted_mapping_ambiguity_eliminated":
        False,
    "legacy_mapping_used_as_independent_ground_truth":
        False,
    "chemical_recovery_applied": False,
    "existing_registry_modified": False,
    "input_unchanged": True,
    "source_records_dropped": 0,
    "vhh_identity_adjudicated": False,
    "biological_partner_adjudicated": False,
    "training_approved_count": 0,
    "input_hashes": {
        str(p): h for p, h in EXPECTED.items()
    },
    "output_files": manifest,
    "elapsed_seconds":
        round(time.perf_counter() - START, 3),
}

path = OUT / "constrained_correspondence_summary.json"
temp = OUT / (path.name + ".tmp")

with temp.open("w") as f:
    json.dump(summary, f, indent=2)

temp.replace(path)

print("\n===== TARGETED EXCEPTION RESULTS =====")

for r in results:

    if r["pdb_id"] in {
        "21tw", "8xld", "4gft", "5wb2"
    }:

        print(encode(r))

print("\n===== CONSTRAINED CORRESPONDENCE SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\nCONSTRAINED_CORRESPONDENCE_COMPLETE")
