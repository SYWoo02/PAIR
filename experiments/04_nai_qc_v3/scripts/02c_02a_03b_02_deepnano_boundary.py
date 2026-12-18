import os
import csv
import gzip
import json
import hashlib
import re
import time

from pathlib import Path
from collections import Counter, defaultdict

START = time.perf_counter()

ROOT = Path(os.environ["ROOT"])
DOMAIN = Path(os.environ["DOMAIN"])
PHYSICAL = Path(os.environ["PHYSICAL"])
RECOVERY = Path(os.environ["RECOVERY"])
CORE = Path(os.environ["FULL_CORE"])
PREV = Path(os.environ["DN_RECOVERY"])
OUT = Path(os.environ["DN_BOUNDARY"])

REV = PREV / "remaining_residue_review.csv"
CAND = PREV / "reconstruction_candidates.csv.gz"
LINK = PREV / "candidate_domain_links.csv"

DOM = PHYSICAL / "physical_domain_registry.csv"
POS = CORE / "position_aligned_sequence_registry.csv.gz"

SUP = RECOVERY / "additional_domain_support.csv"

PROFILE = (
    DOMAIN
    / "02a_02b_01_sequence_discrepancy_profile"
    / "sequence_discrepancy_profile.csv.gz"
)

HIST = (
    ROOT
    / "data_curation/reports"
    / "deepnano_five_index_mapping.json"
)

EXPECTED = {
    REV:
        "dc7927cf20e7f65d25eefe5e7726455c1928068ceee26bc8aedfdbc4f834abae",
    CAND:
        "e125163ea33dc48e054acfde647ef7a85d675d5be9b5541cae1e2a6234b618e6",
    LINK:
        "bc4ef58f3dbbd96926014c29e818bd23e7a82de06b2b7ccd7476225c47caa334",
    DOM:
        "1ffb057af5958da9f4ffa52fd3b50a47d06b8d6cfa51550bfb332553640457a9",
    POS:
        "0badf5e8ec46ff171a0f19c3be39a627bd3cdfb83e597b833266eaf2dee6775b",
    SUP:
        "9cb31d7a02082fcad94a93345412c5c7682048e2f9455c4f142dae81f61ae45f",
    PROFILE:
        "ccbbc3e6957da48b6c22cab0699181b2925f30e8778dbeeabffd9ebe371d30ab",
}

HIST_HASH = (
    "dd9aebef92089c36d819c0d0ddabe0f3f"
    "bbddc244bb60896fdfa5e3fb067b110"
)

AA3 = dict(zip(
    [
        "ALA", "ARG", "ASN", "ASP", "CYS",
        "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO",
        "SER", "THR", "TRP", "TYR", "VAL",
    ],
    "ARNDCQEGHILKMFPSTWYV"
))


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


def ck(r):
    return (
        r["pdb_id"],
        r["label_asym_id"]
    )


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":")
    )


def index(records, fn=key):
    result = {}

    for r in records:
        k = fn(r)

        require(
            k not in result,
            f"Duplicate key: {k}"
        )

        result[k] = r

    return result


def atom_present(r):
    value = r["numbered_atom_site_present"].upper()

    require(
        value in {"TRUE", "FALSE", "1", "0"},
        f"Unexpected atom presence: {value}"
    )

    return value in {"TRUE", "1"}


def raw_components(value):
    value = value.strip()

    if not value:
        return None

    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, list):

        if not all(
            isinstance(x, str) for x in parsed
        ):
            return None

        tokens = parsed

    elif isinstance(parsed, str):
        tokens = [parsed]

    elif re.fullmatch(
        r"[A-Za-z0-9]+(?:[;,| ]+[A-Za-z0-9]+)*",
        value
    ):
        tokens = re.split(r"[;,| ]+", value)

    else:
        return None

    return {
        x.strip().upper()
        for x in tokens
    } if tokens else None


def canonical_observed(r):

    if not atom_present(r):
        return False

    raw = raw_components(
        r["raw_component_alternatives"]
    )

    require(
        raw is not None,
        "Unsupported raw component serialization"
    )

    if not raw or not raw <= set(AA3):
        return False

    aa = {AA3[x] for x in raw}

    require(
        len(aa) == 1
        and r["position_aligned_aa"] in aa,
        "Canonical component contradiction"
    )

    return True


print(
    "===== V3-02C-2A-3B-2 "
    "DEEPNANO BOUNDARY ADJUDICATION ====="
)

# ============================================================
# 1. Input integrity
# ============================================================

for path, expected in EXPECTED.items():

    require(
        sha256(path) == expected,
        f"Input hash mismatch: {path}"
    )

    print("HASH_PASS:", path.name)

# Historical evidence is optional.
# Its failure must not block independent boundary adjudication.

historical = []
historical_status = "NOT_AVAILABLE"

if HIST.is_file():

    if sha256(HIST) == HIST_HASH:

        try:
            historical = json.loads(
                HIST.read_text()
            )

            if isinstance(historical, list):
                historical_status = "HASH_VERIFIED"
            else:
                historical = []
                historical_status = "SCHEMA_UNSUPPORTED"

        except (ValueError, OSError):

            historical = []
            historical_status = "READ_ERROR"

    else:

        historical_status = "HASH_MISMATCH"

print(
    "HISTORICAL_EVIDENCE_STATUS:",
    historical_status
)

# ============================================================
# 2. Load target records
# ============================================================

targets = index(rows(REV))

require(
    len(targets) == 111,
    "Unexpected review count"
)

boundary = {
    k: r for k, r in targets.items()
    if r["recovery_status"]
    == "REVIEW_DOMAIN_CANDIDATE_CONFLICT_OR_BOUNDARY"
}

no_candidate = {
    k: r for k, r in targets.items()
    if r["recovery_status"]
    == "HOLD_NO_RECONSTRUCTION_CANDIDATE"
}

require(
    len(boundary) == 107
    and len(no_candidate) == 4,
    "Unexpected target partition"
)

require(
    not (set(boundary) & set(no_candidate)),
    "Overlapping target groups"
)

require(
    set(boundary) | set(no_candidate)
    == set(targets),
    "Incomplete target partition"
)

profiles = index(
    r for r in rows(PROFILE)
    if key(r) in targets
    and r["chain_role"].upper()
    in {"NB", "NANOBODY"}
)

previous_support = index(
    r for r in rows(SUP)
    if key(r) in targets
)

candidates = index(
    r for r in rows(CAND)
    if key(r) in targets
)

require(
    set(candidates) == set(boundary),
    "Candidate linkage mismatch"
)

require(
    set(profiles) == set(targets),
    "Profile linkage mismatch"
)

links = defaultdict(list)

for r in rows(LINK):

    if key(r) in targets:
        links[key(r)].append(r)

chains = {
    ck(r) for r in targets.values()
}

domains = defaultdict(list)

for r in rows(DOM):

    if ck(r) in chains:
        domains[ck(r)].append(r)

print("BOUNDARY_TARGETS:", len(boundary))
print("NO_CANDIDATE_TARGETS:", len(no_candidate))

# ============================================================
# 3. Load frozen polymer positions
# ============================================================

positions = defaultdict(list)
scanned = 0

for r in rows(POS):

    scanned += 1

    if ck(r) in chains:
        positions[ck(r)].append(r)

require(
    scanned == 2857330,
    "Polymer registry count mismatch"
)

require(
    set(positions) == chains,
    "Missing target physical chain"
)

position_index = {}
observable_index = {}

for chain, pp in positions.items():

    pp.sort(
        key=lambda r: int(r["sequence_index"])
    )

    require(
        [int(r["sequence_index"]) for r in pp]
        == list(range(1, len(pp) + 1)),
        f"Noncontiguous polymer index: {chain}"
    )

    require(
        len({r["label_seq_id"] for r in pp})
        == len(pp),
        f"Duplicate label_seq_id: {chain}"
    )

    position_index[chain] = {
        int(r["sequence_index"]): r
        for r in pp
    }

    observable_index[chain] = {
        int(r["sequence_index"])
        for r in pp
        if canonical_observed(r)
    }

print("POLYMER_ROWS_SCANNED:", scanned)
print("TARGET_CHAINS_LOADED:", len(chains))

# ============================================================
# 4. Boundary adjudication
# ============================================================

results = []
mapping_rows = []
boundary_evidence = []
historical_evidence = []

for k, old in targets.items():

    p = profiles[k]
    chain = ck(old)

    pp = position_index[chain]
    oc = observable_index[chain]
    dd = domains[chain]

    source = p["source_sequence"]
    full = p["full_sequence"]

    require(
        ck(p) == chain,
        f"Physical chain mismatch: {k}"
    )

    require(
        len(source) == int(old["source_length"]),
        f"Source length mismatch: {k}"
    )

    require(
        "".join(
            pp[i]["position_aligned_aa"]
            for i in sorted(pp)
        ) == full,
        f"Full sequence mismatch: {k}"
    )

    previous_did = previous_support.get(
        k, {}
    ).get(
        "supported_physical_domain_id", ""
    )

    result = {
        "source_dataset": k[0],
        "v3_source_record_id": k[1],
        "source_record_id": old["source_record_id"],
        "pdb_id": chain[0],
        "label_asym_id": chain[1],
        "source_length": len(source),
        "previous_recovery_status":
            old["recovery_status"],
        "previous_domain_supported":
            str(bool(previous_did)).upper(),
        "supported_physical_domain_id":
            previous_did,
        "domain_identity_supported":
            str(bool(previous_did)).upper(),
        "new_domain_support": "FALSE",
        "conditional_residue_mapping": "FALSE",
        "source_coverage": "",
        "full_domain_coverage": "",
        "observable_domain_coverage": "",
        "domain_observable_fraction": "",
        "domain_external_residue_count": "",
        "domain_unmapped_unobserved_count": "",
        "domain_unmapped_filtered_count": "",
        "domain_unmapped_observable_count": "",
        "recovery_status": "PENDING",
        "review_flags_json": "[]",
        "vhh_identity_status": "PENDING",
        "biological_partner_status": "PENDING",
        "training_eligible": "FALSE",
    }

    # --------------------------------------------------------
    # 4A. Historical / chain discrepancy cases
    # --------------------------------------------------------

    if k in no_candidate:

        if chain[0] == "6ysq":

            result["recovery_status"] = (
                "HOLD_CHAIN_DOMAIN_DISCREPANCY"
            )

            result["review_flags_json"] = encode([
                "NO_RECONSTRUCTION_CANDIDATE",
                "CHAIN_IDENTITY_REQUIRES_REVIEW",
            ])

        elif chain[0] in {"3g9a", "2xv6"}:

            matches = [
                h for h in historical
                if isinstance(h, dict)
                and str(h.get("pdb", "")).lower()
                == chain[0]
                and str(h.get("role", "")).upper()
                in {"NB", "NANOBODY", "PARATOPE"}
                and str(h.get("nanobody_chain", ""))
                == p["original_chain_id"]
            ]

            historical_evidence.append({
                "source_dataset": k[0],
                "v3_source_record_id": k[1],
                "source_record_id":
                    old["source_record_id"],
                "pdb_id": chain[0],
                "label_asym_id": chain[1],
                "original_chain_id":
                    p["original_chain_id"],
                "historical_file_status":
                    historical_status,
                "historical_match_count":
                    len(matches),
                "historical_evidence_json":
                    encode(matches),
                "historical_mapping_adjudicated":
                    "FALSE",
                "training_eligible": "FALSE",
            })

            result["recovery_status"] = (
                "HOLD_HISTORICAL_RESIDUE_MAPPING"
            )

            result["review_flags_json"] = encode([
                "PREVIOUS_DOMAIN_SUPPORT_PRESERVED",
                "HISTORICAL_IDENTIFIER_NAMESPACE_UNVERIFIED",
            ])

        else:

            result["recovery_status"] = (
                "HOLD_UNEXPECTED_RECONSTRUCTION_FAILURE"
            )

        results.append(result)
        continue

    # --------------------------------------------------------
    # 4B. Reuse unique mapping candidate
    # --------------------------------------------------------

    c = candidates[k]

    require(
        ck(c) == chain,
        f"Candidate physical chain mismatch: {k}"
    )

    mapping = json.loads(
        c["mapping_positions_json"]
    )

    label_ids = json.loads(
        c["mapping_label_seq_ids_json"]
    )

    rules = json.loads(
        c["rules_json"]
    )

    require(
        len(mapping) == len(source),
        f"Mapping length mismatch: {k}"
    )

    require(
        all(
            type(i) is int and i in pp
            for i in mapping
        ),
        f"Invalid mapping positions: {k}"
    )

    require(
        all(
            a < b for a, b in zip(
                mapping, mapping[1:]
            )
        ),
        f"Nonmonotonic mapping: {k}"
    )

    require(
        [
            pp[i]["label_seq_id"]
            for i in mapping
        ] == label_ids,
        f"Label position mismatch: {k}"
    )

    require(
        "".join(
            pp[i]["position_aligned_aa"]
            for i in mapping
        ) == source,
        f"Source reconstruction mismatch: {k}"
    )

    M = set(mapping)

    require(
        "OBSERVED_RAW_CANONICAL_EXACT" in rules
        and M == oc,
        f"Observed canonical evidence mismatch: {k}"
    )

    # Residue correspondence is independent of
    # the domain correspondence decision.

    result["conditional_residue_mapping"] = "TRUE"

    overlapping = []

    for d in dd:

        ds = int(d["domain_start_1based"])
        de = int(d["domain_end_1based"])

        require(
            1 <= ds <= de <= len(full),
            f"Invalid domain boundary: {k}"
        )

        D = set(range(ds, de + 1))

        overlap = M & D

        if overlap:

            overlapping.append(
                (d, D, overlap)
            )

    expected_links = {
        (
            d["physical_domain_id"],
            len(overlap)
        )
        for d, _, overlap in overlapping
    }

    actual_links = {
        (
            r["physical_domain_id"],
            int(r["overlap_count"])
        )
        for r in links[k]
        if r["candidate_id"] == c["candidate_id"]
    }

    require(
        expected_links == actual_links,
        f"Previous domain overlap mismatch: {k}"
    )

    flags = []
    selected_domain = None

    if len(overlapping) != 1:

        flags.append(
            "NONUNIQUE_VARIABLE_DOMAIN_OVERLAP"
        )

    elif overlapping[0][0]["chain_type"] != "H":

        flags.append(
            "NON_HEAVY_DOMAIN_OVERLAP"
        )

    else:

        d, D, overlap = overlapping[0]

        ds = min(D)
        de = max(D)

        observable_domain = D & oc
        external = M - D
        missing = D - M

        missing_unobserved = {
            i for i in missing
            if not atom_present(pp[i])
        }

        missing_filtered = {
            i for i in missing
            if atom_present(pp[i])
            and i not in oc
        }

        missing_observable = (
            missing & observable_domain
        )

        require(
            missing == (
                missing_unobserved
                | missing_filtered
                | missing_observable
            ),
            f"Missing residue partition mismatch: {k}"
        )

        source_cov = len(overlap) / len(M)
        full_cov = len(overlap) / len(D)

        observable_cov = (
            len(overlap & observable_domain)
            / len(observable_domain)
            if observable_domain else 0.0
        )

        observable_fraction = (
            len(observable_domain) / len(D)
        )

        result.update({
            "source_coverage":
                round(source_cov, 8),
            "full_domain_coverage":
                round(full_cov, 8),
            "observable_domain_coverage":
                round(observable_cov, 8),
            "domain_observable_fraction":
                round(observable_fraction, 8),
            "domain_external_residue_count":
                len(external),
            "domain_unmapped_unobserved_count":
                len(missing_unobserved),
            "domain_unmapped_filtered_count":
                len(missing_filtered),
            "domain_unmapped_observable_count":
                len(missing_observable),
        })

        if not observable_domain:
            flags.append("EMPTY_OBSERVABLE_DOMAIN")

        if missing_observable:
            flags.append("OBSERVABLE_DOMAIN_NOT_COVERED")

        if source_cov <= 0.5:
            flags.append("SOURCE_DOMAIN_NOT_MAJORITY")

        if observable_fraction <= 0.5:
            flags.append("LOW_DOMAIN_OBSERVABILITY")

        # Domain-external positions are recorded,
        # not classified automatically as affinity tags.

        boundary_evidence.append({
            "source_dataset": k[0],
            "v3_source_record_id": k[1],
            "pdb_id": chain[0],
            "label_asym_id": chain[1],
            "physical_domain_id":
                d["physical_domain_id"],
            "domain_start": ds,
            "domain_end": de,
            "domain_length": len(D),
            "observable_domain_length":
                len(observable_domain),
            "overlap_count": len(overlap),
            "source_coverage":
                round(source_cov, 8),
            "full_domain_coverage":
                round(full_cov, 8),
            "observable_domain_coverage":
                round(observable_cov, 8),
            "domain_observable_fraction":
                round(observable_fraction, 8),
            "n_terminal_external_positions_json":
                encode(sorted(i for i in external if i < ds)),
            "c_terminal_external_positions_json":
                encode(sorted(i for i in external if i > de)),
            "unobserved_domain_positions_json":
                encode(sorted(missing_unobserved)),
            "filtered_domain_positions_json":
                encode(sorted(missing_filtered)),
            "unmapped_observable_positions_json":
                encode(sorted(missing_observable)),
            "review_flags_json": encode(flags),
            "training_eligible": "FALSE",
        })

        if not flags:

            selected_domain = d

            result["supported_physical_domain_id"] = (
                d["physical_domain_id"]
            )

            result["domain_identity_supported"] = "TRUE"
            result["new_domain_support"] = "TRUE"

    if selected_domain is not None:

        result["recovery_status"] = (
            "SUPPORTED_OBSERVABLE_DOMAIN_CONTAINMENT"
        )

    else:

        result["recovery_status"] = (
            "REVIEW_DOMAIN_CONDITIONAL_MAPPING_AVAILABLE"
        )

    result["review_flags_json"] = encode(flags)

    # --------------------------------------------------------
    # 4C. Export mapping independently of domain support
    # --------------------------------------------------------

    for idx, pos in enumerate(mapping, 1):

        r = pp[pos]

        did = result["supported_physical_domain_id"]

        inside = ""

        if selected_domain is not None:

            ds = int(
                selected_domain["domain_start_1based"]
            )

            de = int(
                selected_domain["domain_end_1based"]
            )

            inside = str(
                ds <= pos <= de
            ).upper()

        mapping_rows.append({
            "source_dataset": k[0],
            "v3_source_record_id": k[1],
            "source_record_id":
                old["source_record_id"],
            "pdb_id": chain[0],
            "label_asym_id": chain[1],
            "physical_domain_id": did,
            "source_sequence_index": idx,
            "source_amino_acid": source[idx - 1],
            "full_sequence_index": pos,
            "label_seq_id": r["label_seq_id"],
            "polymer_amino_acid":
                r["position_aligned_aa"],
            "inside_supported_domain": inside,
            "mapping_evidence":
                "CONDITIONAL_UNIQUE_OBSERVED_RAW_CANONICAL",
            "training_eligible": "FALSE",
        })

    results.append(result)

# ============================================================
# 5. Final consistency
# ============================================================

new_support = [
    r for r in results
    if r["new_domain_support"] == "TRUE"
]

remaining_domain = [
    r for r in results
    if r["domain_identity_supported"] != "TRUE"
]

remaining_residue = [
    r for r in results
    if r["conditional_residue_mapping"] != "TRUE"
]

conditional = [
    r for r in results
    if r["conditional_residue_mapping"] == "TRUE"
]

require(
    len(results) == 111
    and set(map(key, results)) == set(targets),
    "Target record loss"
)

require(
    len(conditional) == 107,
    "Independent residue mapping count mismatch"
)

require(
    len(remaining_residue) == 4,
    "Unexpected remaining residue count"
)

require(
    len(new_support) + len(remaining_domain) == 109,
    "Domain partition mismatch"
)

require(
    len(mapping_rows) == sum(
        int(r["source_length"])
        for r in conditional
    ),
    "Residue mapping cardinality mismatch"
)

require(
    all(
        r["domain_identity_supported"] == "TRUE"
        for r in results
        if r["previous_domain_supported"] == "TRUE"
    ),
    "Previous domain support revoked"
)

require(
    all(
        r["observable_domain_coverage"] == 1.0
        and r["source_coverage"] > 0.5
        and r["domain_observable_fraction"] > 0.5
        for r in new_support
    ),
    "Unsupported domain recovery"
)

for path, expected in EXPECTED.items():

    require(
        sha256(path) == expected,
        f"Input modified: {path}"
    )

print("FINAL_CONSISTENCY_VALIDATION: PASS")

# ============================================================
# 6. Save outputs
# ============================================================

OUT.mkdir(parents=True, exist_ok=True)

manifest = {}


def save(name, data, fields):

    path = OUT / name
    temp = OUT / (name + ".tmp")

    opener = (
        gzip.open if name.endswith(".gz")
        else open
    )

    with opener(temp, "wt", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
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


fields = list(results[0])

save(
    "deepnano_boundary_results.csv",
    results, fields
)

save(
    "additional_domain_support.csv",
    new_support, fields
)

save(
    "remaining_domain_review.csv",
    remaining_domain, fields
)

save(
    "remaining_residue_review.csv",
    remaining_residue, fields
)

save(
    "conditional_residue_mapping_records.csv",
    conditional, fields
)

save(
    "conditional_residue_mapping.csv.gz",
    mapping_rows, list(mapping_rows[0])
)

save(
    "boundary_evidence.csv",
    boundary_evidence,
    list(boundary_evidence[0])
    if boundary_evidence else [
        "source_dataset",
        "v3_source_record_id",
        "physical_domain_id",
    ]
)

save(
    "historical_evidence.csv",
    historical_evidence,
    list(historical_evidence[0])
    if historical_evidence else [
        "source_dataset",
        "v3_source_record_id",
        "historical_file_status",
    ]
)

# ============================================================
# 7. Summary
# ============================================================

summary = {
    "target_records": len(results),

    "boundary_review_records": len(boundary),

    "new_domain_supported_records":
        len(new_support),

    "new_supported_unique_domains":
        len({
            r["supported_physical_domain_id"]
            for r in new_support
        }),

    "new_conditional_residue_mapping_records":
        len(conditional),

    "new_conditional_residue_mapping_rows":
        len(mapping_rows),

    "remaining_deepnano_domain_review":
        len(remaining_domain),

    "remaining_target_residue_review":
        len(remaining_residue),

    "combined_deepnano_recovery_mapping_records":
        457 + len(conditional),

    "combined_domain_supported_records":
        5627 + len(new_support),

    "combined_domain_unresolved_records":
        192 - len(new_support),

    "recovery_status_counts":
        dict(Counter(
            r["recovery_status"]
            for r in results
        )),

    "review_flag_counts":
        dict(Counter(
            flag
            for r in results
            for flag in json.loads(
                r["review_flags_json"]
            )
        )),

    "boundary_coverage_statistics": {
        field: {
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "mean": (
                round(sum(values) / len(values), 8)
                if values else None
            ),
        }
        for field in [
            "source_coverage",
            "full_domain_coverage",
            "observable_domain_coverage",
            "domain_observable_fraction",
        ]
        for values in [[
            float(r[field])
            for r in results
            if r[field] != ""
        ]]
    },

    "historical_evidence_status":
        historical_status,

    "historical_evidence_records":
        len(historical_evidence),

    "historical_mapping_recovery_applied":
        False,

    "previous_domain_support_revoked":
        False,

    "domain_boundaries_modified":
        False,

    "unrestricted_subsequence_used":
        False,

    "residue_mapping_independent_of_domain_support":
        True,

    "terminal_extension_biological_identity_verified":
        False,

    "original_extraction_algorithm_verified":
        False,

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

path = OUT / "deepnano_boundary_summary.json"
temp = OUT / (path.name + ".tmp")

with temp.open("w") as f:
    json.dump(summary, f, indent=2)

temp.replace(path)

print("\n===== REMAINING DOMAIN REVIEW =====")

for r in remaining_domain:
    print(encode(r))

print("\n===== HISTORICAL EVIDENCE SUMMARY =====")

for r in historical_evidence:

    print(encode({
        k: v for k, v in r.items()
        if k != "historical_evidence_json"
    }))

print("\n===== DEEPNANO BOUNDARY SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\nDEEPNANO_BOUNDARY_COMPLETE")
