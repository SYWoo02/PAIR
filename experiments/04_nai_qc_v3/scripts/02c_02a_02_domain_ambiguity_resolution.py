import os
import csv
import json
import hashlib
import time

from pathlib import Path
from collections import Counter, defaultdict

START = time.perf_counter()

PHYSICAL = Path(os.environ["PHYSICAL"])
SOURCE = Path(os.environ["SOURCE_MAP"])
OUT = Path(os.environ["RECOVERY"])

DOM = PHYSICAL / "physical_domain_registry.csv"
CORR = SOURCE / "source_domain_correspondence.csv"
REVIEW = SOURCE / "source_domain_review.csv"
LINK = SOURCE / "source_domain_candidate_links.csv"

EXPECTED = {
    DOM:
        "1ffb057af5958da9f4ffa52fd3b50a47d06b8d6cfa51550bfb332553640457a9",
    CORR:
        "5b9fbbdf5d2c8bf896fd3f2dd6b2042cd64a87ee20cf118b146931f32a687119",
    REVIEW:
        "86dfe1af8cd629ea2e590caea8598586b978d29268529d298468fee5cb4b954a",
    LINK:
        "5ff618662dd66415b24dae6497bf36dada9538339510341c075dc3c517599418",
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


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return (
        r["source_dataset"],
        r["v3_source_record_id"]
    )


def chain_key(r):
    return (
        r["pdb_id"],
        r["label_asym_id"]
    )


def encode(x):
    return json.dumps(
        x,
        ensure_ascii=False,
        separators=(",", ":")
    )


def index(rows, fn):
    out = {}

    for r in rows:
        k = fn(r)

        require(k not in out, f"Duplicate key: {k}")
        out[k] = r

    return out


print("===== V3-02C-2A-2 DOMAIN AMBIGUITY RESOLUTION =====")

# ============================================================
# 1. Input validation
# ============================================================

for path, expected in EXPECTED.items():

    require(
        sha256(path) == expected,
        f"Hash mismatch: {path}"
    )

    print("HASH_PASS:", path.name)

domains = index(
    read_csv(DOM),
    lambda r: r["physical_domain_id"]
)

sources = index(read_csv(CORR), key)
reviews = index(read_csv(REVIEW), key)
links = read_csv(LINK)

require(len(domains) == 3469, "Domain count mismatch")
require(len(sources) == 5819, "Source count mismatch")
require(len(reviews) == 1172, "Review count mismatch")
require(len(links) == 4834, "Link count mismatch")

require(
    set(reviews) == {
        k for k, r in sources.items()
        if not r["selected_physical_domain_id"]
    },
    "Review/source linkage mismatch"
)

for k, r in reviews.items():
    require(
        r == sources[k],
        f"Review record mismatch: {k}"
    )

domains_by_chain = defaultdict(list)

for d in domains.values():
    domains_by_chain[chain_key(d)].append(d)

links_by_source = defaultdict(list)

for r in links:
    require(
        key(r) in sources,
        "Unknown candidate link source"
    )

    require(
        r["physical_domain_id"] in domains,
        "Unknown candidate link domain"
    )

    links_by_source[key(r)].append(r)

print("INPUT_CARDINALITY_AND_LINKAGE: PASS")

# ============================================================
# 2. Evaluate mapping ambiguity
# ============================================================

results = []

for k, r in reviews.items():

    ck = chain_key(r)

    method = r["polymer_mapping_status"]
    old_status = r["domain_correspondence_status"]

    dd = domains_by_chain[ck]

    heavy = [
        d for d in dd
        if d["chain_type"] == "H"
    ]

    evidence = json.loads(r["mapping_evidence_json"])

    result = {
        "source_dataset": r["source_dataset"],
        "v3_source_record_id": r["v3_source_record_id"],
        "source_record_id": r["source_record_id"],
        "pdb_id": r["pdb_id"],
        "label_asym_id": r["label_asym_id"],
        "source_length": r["source_length"],
        "original_polymer_mapping_status": method,
        "original_domain_status": old_status,
        "heavy_domain_count": len(heavy),
        "recovery_status": "HOLD_UNCHANGED",
        "supported_physical_domain_id": "",
        "source_residue_mapping_resolved": "FALSE",
        "domain_identity_supported": "FALSE",
        "ambiguous_source_positions": "",
        "source_mapping_envelope_start": "",
        "source_mapping_envelope_end": "",
        "observed_mapping_domain_ids_json": "[]",
        "recovery_evidence_json": "{}",
        "vhh_identity_status": "PENDING",
        "biological_partner_status": "PENDING",
        "training_eligible": "FALSE",
    }

    if method in {
        "HOLD_OBSERVED_MAPPING_AMBIGUITY",
        "HOLD_AMBIGUOUS_SUBSEQUENCE"
    }:

        earliest = evidence.get("earliest_mapping")
        latest = evidence.get("latest_mapping")
        observed = evidence.get("observed_mapping")

        require(
            earliest is not None and latest is not None,
            f"Missing ambiguity bounds: {k}"
        )

        n = int(r["source_length"])

        require(
            len(earliest) == len(latest) == n,
            f"Mapping length mismatch: {k}"
        )

        require(
            all(a < b for a, b in zip(
                earliest, earliest[1:]
            )),
            f"Invalid earliest mapping: {k}"
        )

        require(
            all(a < b for a, b in zip(
                latest, latest[1:]
            )),
            f"Invalid latest mapping: {k}"
        )

        require(
            all(a <= b for a, b in zip(
                earliest, latest
            )),
            f"Invalid mapping bounds: {k}"
        )

        lo = earliest[0]
        hi = latest[-1]

        ambiguous = [
            i
            for i, (a, b) in enumerate(
                zip(earliest, latest),
                start=1
            )
            if a != b
        ]

        result["ambiguous_source_positions"] = len(
            ambiguous
        )

        result["source_mapping_envelope_start"] = lo
        result["source_mapping_envelope_end"] = hi

        # Sufficient condition:
        # every possible monotonic exact mapping
        # lies entirely inside one heavy domain.
        invariant = []

        for d in heavy:

            ds = int(d["domain_start_1based"])
            de = int(d["domain_end_1based"])

            if ds <= lo and hi <= de:
                invariant.append(d)

        require(
            len(invariant) <= 1,
            f"Overlapping invariant domains: {k}"
        )

        observed_ids = []

        if observed is not None:

            require(
                len(observed) == n,
                f"Observed mapping length mismatch: {k}"
            )

            require(
                all(a < b for a, b in zip(
                    observed, observed[1:]
                )),
                f"Invalid observed mapping: {k}"
            )

            require(
                all(a <= o <= b for a, o, b in zip(
                    earliest, observed, latest
                )),
                f"Observed mapping outside bounds: {k}"
            )

            for d in dd:

                ds = int(d["domain_start_1based"])
                de = int(d["domain_end_1based"])

                if any(ds <= p <= de for p in observed):
                    observed_ids.append(
                        d["physical_domain_id"]
                    )

        result["observed_mapping_domain_ids_json"] = (
            encode(observed_ids)
        )

        if len(invariant) == 1:

            result["recovery_status"] = (
                "DOMAIN_INVARIANT_RESIDUE_MAPPING_AMBIGUOUS"
            )

            result["supported_physical_domain_id"] = (
                invariant[0]["physical_domain_id"]
            )

            result["domain_identity_supported"] = "TRUE"

        elif not heavy:

            result["recovery_status"] = (
                "HOLD_NO_HEAVY_DOMAIN"
            )

        elif len(heavy) == 1:

            result["recovery_status"] = (
                "REVIEW_SINGLE_HEAVY_DOMAIN_BOUNDARY"
            )

        else:

            result["recovery_status"] = (
                "HOLD_MULTIDOMAIN_MAPPING_AMBIGUITY"
            )

        result["recovery_evidence_json"] = encode({
            "earliest_mapping": earliest,
            "latest_mapping": latest,
            "observed_mapping": observed,
            "ambiguous_source_indices": ambiguous,
            "invariant_domain_ids": [
                d["physical_domain_id"]
                for d in invariant
            ],
        })

    elif old_status in {
        "CANDIDATE_SOURCE_WITHIN_DOMAIN",
        "CANDIDATE_PARTIAL_DOMAIN_OVERLAP"
    }:

        ll = links_by_source[k]

        require(
            len(ll) == 1,
            f"Unexpected candidate link count: {k}"
        )

        link = ll[0]
        did = link["physical_domain_id"]
        d = domains[did]

        require(
            chain_key(d) == ck,
            f"Candidate chain mismatch: {k}"
        )

        require(
            d["chain_type"] == "H",
            f"Non-heavy candidate: {k}"
        )

        result["source_residue_mapping_resolved"] = "TRUE"

        if old_status == "CANDIDATE_SOURCE_WITHIN_DOMAIN":

            require(
                int(link["overlap_residue_count"])
                == int(r["source_length"]),
                f"Source containment mismatch: {k}"
            )

            result["recovery_status"] = (
                "DOMAIN_CONTAINMENT_SUPPORTED"
            )

            result["supported_physical_domain_id"] = did
            result["domain_identity_supported"] = "TRUE"

        else:

            result["recovery_status"] = (
                "REVIEW_PARTIAL_DOMAIN_BOUNDARY"
            )

        result["recovery_evidence_json"] = encode({
            "candidate_domain_id": did,
            "overlap_residue_count":
                link["overlap_residue_count"],
            "domain_length": link["domain_length"],
            "domain_coverage_fraction":
                link["domain_coverage_fraction"],
            "source_domain_fraction":
                link["source_domain_fraction"],
        })

    elif method == "HOLD_MULTIPLE_SUBSTRINGS":

        result["recovery_status"] = (
            "HOLD_REPEATED_DOMAIN_SEQUENCE"
        )

        result["recovery_evidence_json"] = encode(evidence)

    elif method == "HOLD_CHEMICAL_OR_COMPLEX_MAPPING":

        result["recovery_status"] = (
            "HOLD_CHEMICAL_HISTORICAL_RECOVERY"
        )

        result["recovery_evidence_json"] = encode(evidence)

    elif method == "HOLD_CHAIN_UNRESOLVED":

        result["recovery_status"] = (
            "HOLD_CHAIN_UNRESOLVED"
        )

    results.append(result)

# ============================================================
# 3. Final validation
# ============================================================

require(
    len(results) == 1172,
    "Recovery record count mismatch"
)

require(
    set(map(key, results)) == set(reviews),
    "Recovery record loss"
)

supported = [
    r for r in results
    if r["domain_identity_supported"] == "TRUE"
]

for r in supported:

    did = r["supported_physical_domain_id"]

    require(did in domains, "Unknown supported domain")

    require(
        domains[did]["chain_type"] == "H",
        "Supported domain is not heavy"
    )

    require(
        chain_key(domains[did]) == chain_key(r),
        "Supported domain chain mismatch"
    )

for path, expected in EXPECTED.items():

    require(
        sha256(path) == expected,
        f"Input changed: {path}"
    )

print("FINAL_CONSISTENCY_VALIDATION: PASS")

# ============================================================
# 4. Save recovery registry
# ============================================================

OUT.mkdir(parents=True, exist_ok=True)

outputs = {
    "domain_ambiguity_resolution.csv": results,
    "additional_domain_support.csv": supported,
    "remaining_domain_review.csv": [
        r for r in results
        if r["domain_identity_supported"] != "TRUE"
    ],
}

manifest = {}

for name, rows in outputs.items():

    path = OUT / name
    temp = OUT / (name + ".tmp")

    with temp.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0])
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
# 5. Summary
# ============================================================

original_selected = [
    r for r in sources.values()
    if r["selected_physical_domain_id"]
]

original_ids = {
    r["selected_physical_domain_id"]
    for r in original_selected
}

additional_ids = {
    r["supported_physical_domain_id"]
    for r in supported
}

dataset_counts = defaultdict(Counter)

for r in results:
    dataset_counts[r["source_dataset"]][
        r["recovery_status"]
    ] += 1

summary = {
    "input_review_records": len(results),
    "original_selected_domain_records":
        len(original_selected),
    "additional_domain_supported_records":
        len(supported),
    "additional_domain_supported_with_resolved_residue_mapping":
        sum(
            r["source_residue_mapping_resolved"] == "TRUE"
            for r in supported
        ),
    "additional_domain_supported_with_ambiguous_residue_mapping":
        sum(
            r["source_residue_mapping_resolved"] == "FALSE"
            for r in supported
        ),
    "combined_selected_or_supported_records":
        len(original_selected) + len(supported),
    "combined_selected_or_supported_unique_domains":
        len(original_ids | additional_ids),
    "remaining_domain_review_records":
        len(results) - len(supported),
    "recovery_status_counts": dict(Counter(
        r["recovery_status"]
        for r in results
    )),
    "dataset_recovery_status_counts": {
        k: dict(v)
        for k, v in dataset_counts.items()
    },
    "ambiguous_residue_mappings_forced": 0,
    "chemical_aware_recovery_applied": False,
    "historical_mapping_recovery_applied": False,
    "existing_registry_modified": False,
    "input_unchanged": True,
    "vhh_identity_adjudicated": False,
    "biological_partner_adjudicated": False,
    "training_approved_count": 0,
    "input_hashes": {
        str(p): h
        for p, h in EXPECTED.items()
    },
    "output_files": manifest,
    "elapsed_seconds": round(
        time.perf_counter() - START, 3
    ),
}

path = OUT / "domain_ambiguity_resolution_summary.json"
temp = OUT / (path.name + ".tmp")

with temp.open("w") as f:
    json.dump(summary, f, indent=2)

temp.replace(path)

print("\n===== DOMAIN AMBIGUITY RESOLUTION SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\nDOMAIN_AMBIGUITY_RESOLUTION_COMPLETE")
