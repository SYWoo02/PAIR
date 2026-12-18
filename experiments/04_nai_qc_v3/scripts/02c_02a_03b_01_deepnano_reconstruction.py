import os
import csv
import gzip
import json
import re
import hashlib
import time

from pathlib import Path
from collections import Counter, defaultdict

START = time.perf_counter()

DOMAIN = Path(os.environ["DOMAIN"])
PHYSICAL = Path(os.environ["PHYSICAL"])
SOURCE = Path(os.environ["SOURCE_MAP"])
RECOVERY = Path(os.environ["RECOVERY"])
CORE = Path(os.environ["FULL_CORE"])
OUT = Path(os.environ["DN_RECOVERY"])

DOM = PHYSICAL / "physical_domain_registry.csv"
CORR = SOURCE / "source_domain_correspondence.csv"

REV = RECOVERY / "remaining_domain_review.csv"
SUP = RECOVERY / "additional_domain_support.csv"

PROFILE = (
    DOMAIN
    / "02a_02b_01_sequence_discrepancy_profile"
    / "sequence_discrepancy_profile.csv.gz"
)

POS = CORE / "position_aligned_sequence_registry.csv.gz"

EXPECTED = {
    DOM:
        "1ffb057af5958da9f4ffa52fd3b50a47d06b8d6cfa51550bfb332553640457a9",
    CORR:
        "5b9fbbdf5d2c8bf896fd3f2dd6b2042cd64a87ee20cf118b146931f32a687119",
    REV:
        "67f3869695799103fca5afdfedbd1b999c673c7229d7c6e72a392f76570053b3",
    SUP:
        "9cb31d7a02082fcad94a93345412c5c7682048e2f9455c4f142dae81f61ae45f",
    PROFILE:
        "ccbbc3e6957da48b6c22cab0699181b2925f30e8778dbeeabffd9ebe371d30ab",
    POS:
        "0badf5e8ec46ff171a0f19c3be39a627bd3cdfb83e597b833266eaf2dee6775b",
}

AA3 = dict(zip(
    [
        "ALA", "ARG", "ASN", "ASP", "CYS",
        "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO",
        "SER", "THR", "TRP", "TYR", "VAL",
    ],
    "ARNDCQEGHILKMFPSTWYV"
))

AA20 = set(AA3.values())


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
    out = {}

    for r in records:

        k = fn(r)

        require(
            k not in out,
            f"Duplicate key: {k}"
        )

        out[k] = r

    return out


def is_deepnano(r):
    return r["source_dataset"].lower() == "deepnano"


def atom_present(r):
    value = r["numbered_atom_site_present"].upper()

    require(
        value in {"TRUE", "FALSE", "1", "0"},
        f"Unexpected atom presence value: {value}"
    )

    return value in {"TRUE", "1"}


def raw_components(value):
    """
    Parse simple component-ID serialization.

    Unsupported serialization is not silently interpreted.
    """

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

    if not tokens:
        return None

    return {
        x.strip().upper()
        for x in tokens
    }


def match_starts(source, sequence):
    if not source:
        return []

    starts = []
    cursor = 0

    while True:

        pos = sequence.find(source, cursor)

        if pos < 0:
            break

        starts.append(pos)
        cursor = pos + 1

    return starts


def candidate_id(k, mapping):

    payload = encode([
        k[0],
        k[1],
        list(mapping)
    ])

    return (
        "NAI3_DNMAP_"
        + hashlib.sha256(
            payload.encode()
        ).hexdigest()
    )


print(
    "===== V3-02C-2A-3B-1 "
    "DEEPNANO RECONSTRUCTION ====="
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

# ============================================================
# 2. Target selection
# ============================================================

review_all = list(rows(REV))
support_all = list(rows(SUP))

require(
    len(review_all) == 770,
    "Unexpected review cardinality"
)

require(
    len(support_all) == 402,
    "Unexpected support cardinality"
)

review = index(
    r for r in review_all
    if is_deepnano(r)
)

ambiguous = index(
    r for r in support_all
    if is_deepnano(r)
    and r["recovery_status"]
    == "DOMAIN_INVARIANT_RESIDUE_MAPPING_AMBIGUOUS"
)

require(
    len(review) == 331,
    "Unexpected DeepNano review count"
)

require(
    len(ambiguous) == 237,
    "Unexpected DeepNano ambiguity count"
)

require(
    not (set(review) & set(ambiguous)),
    "Target groups overlap"
)

targets = {
    **review,
    **ambiguous,
}

require(
    len(targets) == 568,
    "Unexpected target count"
)

corr = index(
    r for r in rows(CORR)
    if key(r) in targets
)

profiles = index(
    r for r in rows(PROFILE)
    if key(r) in targets
    and r["chain_role"].upper()
    in {"NB", "NANOBODY"}
)

require(
    set(targets) == set(corr) == set(profiles),
    "Target linkage mismatch"
)

chains = {
    ck(r) for r in corr.values()
}

print("TARGET_RECORDS:", len(targets))
print("DOMAIN_UNRESOLVED:", len(review))
print("RESIDUE_AMBIGUOUS:", len(ambiguous))
print("TARGET_PHYSICAL_CHAINS:", len(chains))

# ============================================================
# 3. Physical domains
# ============================================================

domains = defaultdict(list)
domain_total = 0

for d in rows(DOM):

    domain_total += 1

    if ck(d) in chains:
        domains[ck(d)].append(d)

require(
    domain_total == 3469,
    "Unexpected physical domain count"
)

# ============================================================
# 4. Frozen polymer positions
# ============================================================

positions = defaultdict(list)
scanned = 0

for r in rows(POS):

    scanned += 1

    if ck(r) in chains:
        positions[ck(r)].append(r)

require(
    scanned == 2857330,
    "Unexpected polymer registry count"
)

require(
    set(positions) == chains,
    "Missing target polymer chain"
)

print("POLYMER_ROWS_SCANNED:", scanned)

# ============================================================
# 5. Reconstruct sequence views once per physical chain
# ============================================================

chain_views = {}
chain_positions = {}
chain_flags = {}

for chain, pp in positions.items():

    pp.sort(
        key=lambda r: int(r["sequence_index"])
    )

    require(
        [int(r["sequence_index"]) for r in pp]
        == list(range(1, len(pp) + 1)),
        f"Polymer index mismatch: {chain}"
    )

    require(
        len({r["label_seq_id"] for r in pp})
        == len(pp),
        f"Duplicate label_seq_id: {chain}"
    )

    observed = [
        r for r in pp if atom_present(r)
    ]

    observed_no_x = [
        r for r in observed
        if r["position_aligned_aa"] != "X"
    ]

    flags = []
    raw_canonical = []
    raw_parse_failed = False

    for r in observed:

        raw = raw_components(
            r["raw_component_alternatives"]
        )

        if raw is None:
            raw_parse_failed = True
            break

        if raw and raw <= set(AA3):

            aa = {
                AA3[x] for x in raw
            }

            if (
                len(aa) == 1
                and r["position_aligned_aa"]
                in aa
            ):
                raw_canonical.append(r)

            else:
                # Do not choose between chemical alternatives.
                raw_parse_failed = True
                break

    views = {
        "FULL_POLYMER": pp,
        "OBSERVED_POLYMER": observed,
        "OBSERVED_NO_X": observed_no_x,
    }

    if not raw_parse_failed:

        views["OBSERVED_RAW_CANONICAL"] = (
            raw_canonical
        )

    else:

        flags.append(
            "RAW_CANONICAL_VIEW_UNAVAILABLE"
        )

    chain_views[chain] = views

    chain_positions[chain] = {
        int(r["sequence_index"]): r
        for r in pp
    }

    chain_flags[chain] = flags

print(
    "CHAIN_SEQUENCE_VIEWS_BUILT:",
    len(chain_views)
)

print(
    "RAW_CANONICAL_VIEW_UNAVAILABLE_CHAINS:",
    sum(
        bool(flags)
        for flags in chain_flags.values()
    )
)

# ============================================================
# 6. Candidate generation and adjudication
# ============================================================

results = []
candidate_rows = []
domain_links = []
mapping_rows = []
ambiguous_rows = []

for number, (k, target) in enumerate(
    targets.items(), 1
):

    c = corr[k]
    p = profiles[k]

    chain = ck(c)
    source = p["source_sequence"]
    full = p["full_sequence"]
    observed = p["observed_sequence"]

    views = chain_views[chain]
    pp = chain_positions[chain]
    dd = domains[chain]

    require(
        ck(p) == chain,
        f"Profile chain mismatch: {k}"
    )

    require(
        len(source) == int(c["source_length"]),
        f"Source length mismatch: {k}"
    )

    require(
        "".join(
            r["position_aligned_aa"]
            for r in views["FULL_POLYMER"]
        ) == full,
        f"Full sequence reconstruction mismatch: {k}"
    )

    require(
        "".join(
            r["position_aligned_aa"]
            for r in views["OBSERVED_POLYMER"]
        ) == observed,
        f"Observed sequence reconstruction mismatch: {k}"
    )

    require(
        all(
            r["entity_id"] == p["entity_id"]
            for r in views["FULL_POLYMER"]
        ),
        f"Entity mismatch: {k}"
    )

    # mapping tuple -> supporting reconstruction rules
    candidates = defaultdict(set)

    for rule, view in views.items():

        seq = "".join(
            r["position_aligned_aa"]
            for r in view
        )

        # Chemical filtering is tested as a whole-view
        # reconstruction, not arbitrary substring extraction.
        if rule in {
            "OBSERVED_NO_X",
            "OBSERVED_RAW_CANONICAL"
        }:

            starts = [0] if seq == source else []

        else:

            starts = match_starts(
                source, seq
            )

        for start in starts:

            selected = view[
                start:start + len(source)
            ]

            mapping = tuple(
                int(r["sequence_index"])
                for r in selected
            )

            require(
                len(mapping) == len(source),
                f"Candidate length mismatch: {k}"
            )

            require(
                all(
                    a < b for a, b in zip(
                        mapping, mapping[1:]
                    )
                ),
                f"Nonmonotonic candidate: {k}"
            )

            require(
                "".join(
                    pp[i]["position_aligned_aa"]
                    for i in mapping
                ) == source,
                f"Candidate reconstruction mismatch: {k}"
            )

            match_type = (
                "EXACT"
                if len(seq) == len(source)
                else "CONTIGUOUS_SEGMENT"
            )

            candidates[mapping].add(
                rule + "_" + match_type
            )

    flags = set(chain_flags[chain])

    result = {
        "source_dataset": k[0],
        "v3_source_record_id": k[1],
        "source_record_id": c["source_record_id"],
        "instance": c["instance"],
        "pdb_id": chain[0],
        "label_asym_id": chain[1],
        "source_length": len(source),
        "full_length": len(full),
        "observed_length": len(observed),
        "target_group": (
            "DOMAIN_UNRESOLVED"
            if k in review
            else "PREVIOUS_DOMAIN_SUPPORTED"
        ),
        "previous_recovery_status":
            target["recovery_status"],
        "distinct_mapping_candidate_count":
            len(candidates),
        "candidate_rules_json": encode(
            sorted({
                rule
                for rules in candidates.values()
                for rule in rules
            })
        ),
        "supported_physical_domain_id": "",
        "domain_identity_supported": "FALSE",
        "new_domain_support": "FALSE",
        "conditional_residue_mapping": "FALSE",
        "source_residue_mapping_status":
            "UNRESOLVED",
        "source_coverage_min": "",
        "source_coverage_max": "",
        "domain_coverage_min": "",
        "domain_coverage_max": "",
        "recovery_status": "PENDING",
        "review_flags_json": "[]",
        "vhh_identity_status": "PENDING",
        "biological_partner_status": "PENDING",
        "training_eligible": "FALSE",
    }

    candidate_domain_ids = []
    coverage_values = []

    for mapping, rules in candidates.items():

        cid = candidate_id(k, mapping)

        overlap = []

        for d in dd:

            ds = int(d["domain_start_1based"])
            de = int(d["domain_end_1based"])

            require(
                1 <= ds <= de <= len(full),
                f"Invalid domain boundary: {k}"
            )

            n = sum(
                ds <= i <= de
                for i in mapping
            )

            if not n:
                continue

            overlap.append(
                (d, ds, de, n)
            )

            domain_links.append({
                "source_dataset": k[0],
                "v3_source_record_id": k[1],
                "candidate_id": cid,
                "physical_domain_id":
                    d["physical_domain_id"],
                "chain_type": d["chain_type"],
                "overlap_count": n,
                "source_coverage":
                    round(n / len(source), 8),
                "domain_coverage":
                    round(n / (de - ds + 1), 8),
                "training_eligible": "FALSE",
            })

        # A candidate must overlap exactly one
        # detected variable domain, which must be H.
        #
        # At least one complete containment relation
        # is required for automatic domain support.

        did = ""

        if (
            len(overlap) == 1
            and overlap[0][0]["chain_type"] == "H"
        ):

            d, ds, de, n = overlap[0]

            if (
                n == len(source)
                or n == de - ds + 1
            ):

                did = d["physical_domain_id"]

                coverage_values.append((
                    n / len(source),
                    n / (de - ds + 1)
                ))

        candidate_domain_ids.append(did)

        candidate_rows.append({
            "source_dataset": k[0],
            "v3_source_record_id": k[1],
            "instance": c["instance"],
            "pdb_id": chain[0],
            "label_asym_id": chain[1],
            "candidate_id": cid,
            "rules_json": encode(sorted(rules)),
            "mapping_positions_json":
                encode(mapping),
            "mapping_label_seq_ids_json":
                encode([
                    pp[i]["label_seq_id"]
                    for i in mapping
                ]),
            "overlapping_domain_ids_json":
                encode([
                    d["physical_domain_id"]
                    for d, _, _, _ in overlap
                ]),
            "candidate_supported_domain_id": did,
            "training_eligible": "FALSE",
        })

    # ========================================================
    # 7. Domain correspondence
    # ========================================================

    invariant = (
        bool(candidates)
        and "" not in candidate_domain_ids
        and len(set(candidate_domain_ids)) == 1
    )

    if not candidates:

        result["recovery_status"] = (
            "HOLD_NO_RECONSTRUCTION_CANDIDATE"
        )

    elif invariant:

        did = candidate_domain_ids[0]

        # For records supported in 2A-2, confirm that
        # the reconstructed domain agrees with the
        # previous evidence before upgrading it.
        previous_ids = set()

        if k in ambiguous:

            for field in (
                "supported_physical_domain_id",
                "recovered_physical_domain_id",
                "selected_physical_domain_id",
                "domain_support_physical_domain_id",
            ):

                value = target.get(field, "")

                if value.startswith("NAI3_DOM_"):
                    previous_ids.add(value)

            # Accept a single unambiguous physical-domain
            # identifier in explicitly named ID fields.
            if not previous_ids:

                for field, value in target.items():

                    if (
                        "domain" in field.lower()
                        and field.lower().endswith("_id")
                        and value.startswith("NAI3_DOM_")
                    ):
                        previous_ids.add(value)

        previous_agrees = (
            k in review
            or previous_ids == {did}
        )

        if not previous_agrees:

            result["recovery_status"] = (
                "REVIEW_PREVIOUS_DOMAIN_LINKAGE"
            )

            flags.add(
                "PREVIOUS_DOMAIN_NOT_INDEPENDENTLY_LINKED"
            )

        else:

            result["supported_physical_domain_id"] = did
            result["domain_identity_supported"] = "TRUE"

            result["new_domain_support"] = (
                str(k in review).upper()
            )

            result["source_coverage_min"] = round(
                min(x[0] for x in coverage_values), 8
            )

            result["source_coverage_max"] = round(
                max(x[0] for x in coverage_values), 8
            )

            result["domain_coverage_min"] = round(
                min(x[1] for x in coverage_values), 8
            )

            result["domain_coverage_max"] = round(
                max(x[1] for x in coverage_values), 8
            )

            result["recovery_status"] = (
                "DOMAIN_SUPPORTED_MAPPING_AMBIGUOUS"
            )

    else:

        result["recovery_status"] = (
            "REVIEW_DOMAIN_CANDIDATE_CONFLICT_OR_BOUNDARY"
        )

    # ========================================================
    # 8. Residue correspondence
    # ========================================================

    if "X" in source:
        flags.add("SOURCE_CONTAINS_UNKNOWN_AA")

    if (
        len(candidates) == 1
        and result["domain_identity_supported"]
        == "TRUE"
        and set(source) <= AA20
    ):

        mapping = next(iter(candidates))

        did = result[
            "supported_physical_domain_id"
        ]

        selected = [
            d for d in dd
            if d["physical_domain_id"] == did
        ]

        require(
            len(selected) == 1,
            f"Supported domain linkage mismatch: {k}"
        )

        d = selected[0]

        ds = int(d["domain_start_1based"])
        de = int(d["domain_end_1based"])

        result["conditional_residue_mapping"] = "TRUE"

        result["source_residue_mapping_status"] = (
            "CONDITIONAL_UNIQUE_RECONSTRUCTION"
        )

        result["recovery_status"] = (
            "DOMAIN_AND_CONDITIONAL_MAPPING_SUPPORTED"
        )

        for idx, pos in enumerate(mapping, 1):

            r = pp[pos]

            mapping_rows.append({
                "source_dataset": k[0],
                "v3_source_record_id": k[1],
                "instance": c["instance"],
                "pdb_id": chain[0],
                "label_asym_id": chain[1],
                "physical_domain_id": did,
                "source_sequence_index": idx,
                "source_amino_acid": source[idx - 1],
                "full_sequence_index": pos,
                "label_seq_id": r["label_seq_id"],
                "polymer_amino_acid":
                    r["position_aligned_aa"],
                "numbered_atom_site_present":
                    r["numbered_atom_site_present"],
                "inside_supported_domain":
                    str(ds <= pos <= de).upper(),
                "mapping_evidence_json":
                    encode(sorted(candidates[mapping])),
                "training_eligible": "FALSE",
            })

    elif len(candidates) > 1:

        result["source_residue_mapping_status"] = (
            "MULTIPLE_RECONSTRUCTION_CANDIDATES"
        )

        mappings = list(candidates)

        for idx, values in enumerate(
            zip(*mappings), 1
        ):

            possible = sorted(set(values))

            if len(possible) > 1:

                ambiguous_rows.append({
                    "source_dataset": k[0],
                    "v3_source_record_id": k[1],
                    "pdb_id": chain[0],
                    "label_asym_id": chain[1],
                    "source_sequence_index": idx,
                    "source_amino_acid":
                        source[idx - 1],
                    "candidate_full_positions_json":
                        encode(possible),
                    "candidate_label_seq_ids_json":
                        encode([
                            pp[i]["label_seq_id"]
                            for i in possible
                        ]),
                    "training_eligible": "FALSE",
                })

    elif (
        len(candidates) == 1
        and "X" in source
    ):

        result["source_residue_mapping_status"] = (
            "UNIQUE_SYMBOL_MAPPING_CHEMISTRY_UNRESOLVED"
        )

    result["review_flags_json"] = encode(
        sorted(flags)
    )

    results.append(result)

    if number % 100 == 0:

        print(
            "PROCESSED:",
            number,
            "/",
            len(targets),
            flush=True
        )

# ============================================================
# 9. Final consistency validation
# ============================================================

new_support = [
    r for r in results
    if r["new_domain_support"] == "TRUE"
]

conditional = [
    r for r in results
    if r["conditional_residue_mapping"] == "TRUE"
]

remaining_domain = [
    r for r in results
    if key(r) in review
    and r["new_domain_support"] != "TRUE"
]

remaining_residue = [
    r for r in results
    if r["conditional_residue_mapping"] != "TRUE"
]

require(
    len(results) == 568,
    "Incomplete target processing"
)

require(
    set(map(key, results)) == set(targets),
    "Source record loss"
)

require(
    len(new_support) + len(remaining_domain) == 331,
    "Domain recovery partition mismatch"
)

require(
    len(conditional) + len(remaining_residue) == 568,
    "Residue recovery partition mismatch"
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
        r["distinct_mapping_candidate_count"] == 1
        and r["domain_identity_supported"] == "TRUE"
        for r in conditional
    ),
    "Forced ambiguous mapping detected"
)

for path, expected in EXPECTED.items():

    require(
        sha256(path) == expected,
        f"Input modified: {path}"
    )

print("FINAL_CONSISTENCY_VALIDATION: PASS")

# ============================================================
# 10. Save outputs
# ============================================================

OUT.mkdir(parents=True, exist_ok=True)

result_fields = list(results[0])

outputs = {
    "deepnano_reconstruction_results.csv":
        (results, result_fields),

    "additional_domain_support.csv":
        (new_support, result_fields),

    "remaining_domain_review.csv":
        (remaining_domain, result_fields),

    "conditional_residue_mapping_records.csv":
        (conditional, result_fields),

    "remaining_residue_review.csv":
        (remaining_residue, result_fields),

    "reconstruction_candidates.csv.gz":
        (candidate_rows, [
            "source_dataset",
            "v3_source_record_id",
            "instance",
            "pdb_id",
            "label_asym_id",
            "candidate_id",
            "rules_json",
            "mapping_positions_json",
            "mapping_label_seq_ids_json",
            "overlapping_domain_ids_json",
            "candidate_supported_domain_id",
            "training_eligible",
        ]),

    "candidate_domain_links.csv":
        (domain_links, [
            "source_dataset",
            "v3_source_record_id",
            "candidate_id",
            "physical_domain_id",
            "chain_type",
            "overlap_count",
            "source_coverage",
            "domain_coverage",
            "training_eligible",
        ]),

    "conditional_residue_mapping.csv.gz":
        (mapping_rows, [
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
            "polymer_amino_acid",
            "numbered_atom_site_present",
            "inside_supported_domain",
            "mapping_evidence_json",
            "training_eligible",
        ]),

    "ambiguous_residue_positions.csv.gz":
        (ambiguous_rows, [
            "source_dataset",
            "v3_source_record_id",
            "pdb_id",
            "label_asym_id",
            "source_sequence_index",
            "source_amino_acid",
            "candidate_full_positions_json",
            "candidate_label_seq_ids_json",
            "training_eligible",
        ]),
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
# 11. Summary
# ============================================================

group_counts = defaultdict(Counter)

for r in results:

    group_counts[
        r["target_group"]
    ][r["recovery_status"]] += 1

summary = {
    "target_source_records": len(results),

    "original_domain_unresolved_records":
        len(review),

    "original_domain_supported_residue_ambiguous":
        len(ambiguous),

    "target_physical_chains":
        len(chains),

    "additional_domain_supported_records":
        len(new_support),

    "additional_supported_unique_domains":
        len({
            r["supported_physical_domain_id"]
            for r in new_support
        }),

    "remaining_domain_review_records":
        len(remaining_domain),

    "conditional_residue_mapping_records":
        len(conditional),

    "previously_ambiguous_residue_records_recovered":
        sum(
            key(r) in ambiguous
            for r in conditional
        ),

    "remaining_residue_review_records":
        len(remaining_residue),

    "conditional_residue_mapping_rows":
        len(mapping_rows),

    "conditionally_mapped_domain_external_residues":
        sum(
            r["inside_supported_domain"] == "FALSE"
            for r in mapping_rows
        ),

    "distinct_candidate_count_distribution":
        dict(Counter(
            r["distinct_mapping_candidate_count"]
            for r in results
        )),

    "candidate_rule_record_counts":
        dict(Counter(
            rule
            for r in results
            for rule in json.loads(
                r["candidate_rules_json"]
            )
        )),

    "recovery_status_counts":
        dict(Counter(
            r["recovery_status"]
            for r in results
        )),

    "target_group_recovery_status_counts": {
        k: dict(v)
        for k, v in group_counts.items()
    },

    "review_flag_counts":
        dict(Counter(
            flag
            for r in results
            for flag in json.loads(
                r["review_flags_json"]
            )
        )),

    "ambiguous_residue_position_rows":
        len(ambiguous_rows),

    "raw_canonical_view_unavailable_chains":
        sum(
            bool(flags)
            for flags in chain_flags.values()
        ),

    "combined_domain_supported_records":
        5405 + len(new_support),

    "combined_domain_unresolved_records":
        414 - len(new_support),

    "unrestricted_subsequence_used": False,
    "ambiguous_residue_mappings_forced": 0,
    "chemical_filter_reconstruction_tested": True,
    "chemical_substitution_recovery_applied": False,
    "historical_mapping_recovery_applied": False,
    "original_extraction_algorithm_verified": False,
    "previous_domain_support_revoked": False,
    "existing_registry_modified": False,
    "input_unchanged": True,
    "source_records_dropped": 0,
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

path = OUT / "deepnano_reconstruction_summary.json"
temp = OUT / (path.name + ".tmp")

with temp.open("w") as f:
    json.dump(summary, f, indent=2)

temp.replace(path)

print("\n===== TARGETED EXCEPTION RESULTS =====")

for r in results:

    if r["pdb_id"] in {
        "3g9a",
        "2xv6",
        "4x7c",
        "6ysq",
        "10ne",
        "8xld",
        "21tw",
    }:

        print(encode(r))

print("\n===== DEEPNANO RECONSTRUCTION SUMMARY =====")

print(json.dumps(summary, indent=2))

print("\nDEEPNANO_RECONSTRUCTION_COMPLETE")
