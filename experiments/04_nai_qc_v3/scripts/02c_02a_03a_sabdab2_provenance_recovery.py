import os
import csv
import gzip
import json
import hashlib
import time

from pathlib import Path
from collections import Counter, defaultdict

START = time.perf_counter()

ROOT = Path(os.environ["ROOT"])
DOMAIN = Path(os.environ["DOMAIN"])
PHYSICAL = Path(os.environ["PHYSICAL"])
SOURCE = Path(os.environ["SOURCE_MAP"])
RECOVERY = Path(os.environ["RECOVERY"])
CORE = Path(os.environ["FULL_CORE"])
OUT = Path(os.environ["SB_RECOVERY"])

LEGACY = ROOT / "data_curation/processed/sabdab2"

INST = LEGACY / "sabdab2_full_instance_mapping.csv"
NB = LEGACY / "sabdab2_full_nanobody_residue_mapping.csv"

DOM = PHYSICAL / "physical_domain_registry.csv"
CORR = SOURCE / "source_domain_correspondence.csv"
REV = RECOVERY / "remaining_domain_review.csv"

PROFILE = (
    DOMAIN
    / "02a_02b_01_sequence_discrepancy_profile"
    / "sequence_discrepancy_profile.csv.gz"
)

POS = CORE / "position_aligned_sequence_registry.csv.gz"

EXPECTED = {
    INST:
        "6cf23aa33f5d122db87a81dd50d555d042aeb502a85da8921594d0b471e3919f",
    NB:
        "80d54e60d97bdde48f434377254750fd575c37298e5b0cfa5e54aedcd0d90777",
    DOM:
        "1ffb057af5958da9f4ffa52fd3b50a47d06b8d6cfa51550bfb332553640457a9",
    CORR:
        "5b9fbbdf5d2c8bf896fd3f2dd6b2042cd64a87ee20cf118b146931f32a687119",
    REV:
        "67f3869695799103fca5afdfedbd1b999c673c7229d7c6e72a392f76570053b3",
    PROFILE:
        "ccbbc3e6957da48b6c22cab0699181b2925f30e8778dbeeabffd9ebe371d30ab",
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


def encode(x):
    return json.dumps(
        x,
        ensure_ascii=False,
        separators=(",", ":")
    )


def index(records, fn):
    out = {}

    for r in records:
        k = fn(r)

        require(
            k not in out,
            f"Duplicate key: {k}"
        )

        out[k] = r

    return out


def exact_bounds(source, full):
    earliest = []
    cursor = 0

    for aa in source:
        p = full.find(aa, cursor)

        if p < 0:
            return None, None

        earliest.append(p + 1)
        cursor = p + 1

    latest = []
    cursor = len(full)

    for aa in reversed(source):
        p = full.rfind(aa, 0, cursor)

        if p < 0:
            return None, None

        latest.append(p + 1)
        cursor = p

    return earliest, list(reversed(latest))


def overlap_bounds(source, full, start, end):
    """
    Exact minimum/maximum number of source residues
    mapped inside a domain, over all monotonic
    exact-residue mappings.

    Returns None if no complete exact mapping exists.
    """

    n = len(source)

    mn = [None] * (n + 1)
    mx = [None] * (n + 1)

    mn[0] = mx[0] = 0

    for pos, aa in enumerate(full, 1):

        inside = int(start <= pos <= end)

        for j in range(min(pos, n), 0, -1):

            if source[j - 1] != aa:
                continue

            if mn[j - 1] is None:
                continue

            a = mn[j - 1] + inside
            b = mx[j - 1] + inside

            mn[j] = (
                a if mn[j] is None
                else min(mn[j], a)
            )

            mx[j] = (
                b if mx[j] is None
                else max(mx[j], b)
            )

    if mn[n] is None:
        return None

    return mn[n], mx[n]


print("===== V3-02C-2A-3A SABDAB2 PROVENANCE RECOVERY =====")

# ============================================================
# 1. Frozen input integrity
# ============================================================

for path, expected in EXPECTED.items():

    require(
        sha256(path) == expected,
        f"Input hash mismatch: {path}"
    )

    print("HASH_PASS:", path.name)

# ============================================================
# 2. Select unresolved SAbDab2 records
# ============================================================

review_rows = list(rows(REV))

require(
    len(review_rows) == 770,
    "Unexpected remaining review count"
)

targets = [
    r for r in review_rows
    if r["source_dataset"].lower() == "sabdab2"
    and r["recovery_status"] != "HOLD_CHAIN_UNRESOLVED"
]

require(
    len(targets) == 362,
    "Unexpected SAbDab2 target count"
)

target_keys = {key(r) for r in targets}

require(
    len(target_keys) == len(targets),
    "Duplicate target record"
)

corr = index(
    (r for r in rows(CORR)
     if key(r) in target_keys),
    key
)

profiles = index(
    (r for r in rows(PROFILE)
     if key(r) in target_keys
     and r["chain_role"].upper() in {"NB", "NANOBODY"}),
    key
)

require(
    set(corr) == set(profiles) == target_keys,
    "Target linkage mismatch"
)

instances = {
    corr[k]["instance"]
    for k in target_keys
}

target_chains = {
    ck(corr[k])
    for k in target_keys
}

print("TARGET_SOURCE_RECORDS:", len(targets))
print("TARGET_UNIQUE_INSTANCES:", len(instances))
print("TARGET_PHYSICAL_CHAINS:", len(target_chains))

# ============================================================
# 3. Load historical mapping
# ============================================================

all_inst = list(rows(INST))

require(
    len(all_inst) == 3391,
    "Legacy instance count mismatch"
)

legacy_inst = index(
    (r for r in all_inst
     if r["instance"] in instances),
    lambda r: r["instance"]
)

legacy_res = defaultdict(list)

legacy_scanned = 0

for r in rows(NB):

    legacy_scanned += 1

    if r["instance"] in instances:
        legacy_res[r["instance"]].append(r)

require(
    legacy_scanned == 415716,
    "Legacy residue count mismatch"
)

print("LEGACY_RESIDUE_ROWS_SCANNED:", legacy_scanned)

# ============================================================
# 4. Load V3 domain and polymer positions
# ============================================================

domains_by_chain = defaultdict(list)

domain_count = 0

for d in rows(DOM):

    domain_count += 1

    if ck(d) in target_chains:
        domains_by_chain[ck(d)].append(d)

require(
    domain_count == 3469,
    "Physical domain count mismatch"
)

positions = defaultdict(dict)
scanned = 0

for r in rows(POS):

    scanned += 1
    chain = ck(r)

    if chain not in target_chains:
        continue

    label = r["label_seq_id"]

    require(
        label not in positions[chain],
        f"Duplicate polymer position: {chain}, {label}"
    )

    positions[chain][label] = r

require(
    scanned == 2857330,
    "Position registry count mismatch"
)

print("POLYMER_ROWS_SCANNED:", scanned)

# ============================================================
# 5. Validate historical mapping per source record
# ============================================================

results = []
residue_results = []
candidate_links = []

for number, target in enumerate(targets, 1):

    k = key(target)

    c = corr[k]
    p = profiles[k]

    instance = c["instance"]
    chain = ck(c)

    source = p["source_sequence"]
    full = p["full_sequence"]

    inst = legacy_inst.get(instance)
    rr = legacy_res.get(instance, [])

    dd = domains_by_chain[chain]

    flags = set()
    mapped = []
    residue_local = []

    result = {
        "source_dataset": c["source_dataset"],
        "v3_source_record_id": c["v3_source_record_id"],
        "source_record_id": c["source_record_id"],
        "instance": instance,
        "pdb_id": chain[0],
        "label_asym_id": chain[1],
        "source_length": len(source),
        "original_recovery_status":
            target["recovery_status"],
        "legacy_mapping_status":
            inst["nanobody_mapping_status"] if inst else "",
        "legacy_mapped_residue_count": 0,
        "legacy_exact_residue_count": 0,
        "legacy_unaligned_count": 0,
        "legacy_invalid_residue_count": 0,
        "legacy_mapping_reproduced": "FALSE",
        "exact_sequence_mapping_unique": "FALSE",
        "source_residue_mapping_resolved": "FALSE",
        "legacy_candidate_domain_id": "",
        "supported_physical_domain_id": "",
        "domain_identity_supported": "FALSE",
        "recovery_status": "HOLD",
        "review_flags_json": "[]",
        "domain_evidence_json": "[]",
        "vhh_identity_status": "PENDING",
        "biological_partner_status": "PENDING",
        "training_eligible": "FALSE",
    }

    if not inst:
        flags.add("LEGACY_INSTANCE_NOT_FOUND")

    elif inst["nanobody_mapping_status"] != "MAPPED":
        flags.add("LEGACY_CHAIN_MAPPING_NOT_MAPPED")

    if inst:

        if inst["pdb_id"] != chain[0]:
            flags.add("LEGACY_INSTANCE_PDB_MISMATCH")

        if inst["nanobody_label_chain"] != chain[1]:
            flags.add("LEGACY_INSTANCE_CHAIN_MISMATCH")

        if inst["error"]:
            flags.add("LEGACY_INSTANCE_ERROR")

        if int(inst["vh_length"]) != len(source):
            flags.add("LEGACY_VH_LENGTH_MISMATCH")

    rr = sorted(
        rr,
        key=lambda r: int(r["vh_sequence_index"])
    )

    legacy_indices = [
        int(r["vh_sequence_index"])
        for r in rr
    ]

    if legacy_indices != list(
        range(1, len(source) + 1)
    ):
        flags.add("LEGACY_SOURCE_INDEX_MISMATCH")

    if "".join(
        r["vh_amino_acid"] for r in rr
    ) != source:
        flags.add("LEGACY_SOURCE_SEQUENCE_MISMATCH")

    pp = positions[chain]

    polymer_reconstructed = "".join(
        r["position_aligned_aa"]
        for r in sorted(
            pp.values(),
            key=lambda r: int(r["sequence_index"])
        )
    )

    require(
        polymer_reconstructed == full,
        f"Frozen polymer reconstruction mismatch: {chain}"
    )

    # Record-level identity must pass before using
    # any historical residue identifier.

    if flags:

        result["recovery_status"] = (
            "HOLD_LEGACY_RECORD_LINKAGE"
        )

        result["review_flags_json"] = encode(
            sorted(flags)
        )

        results.append(result)
        continue

    for r in rr:

        idx = int(r["vh_sequence_index"])
        aa = r["vh_amino_acid"]
        label = r["original_label_seq_id"]

        pr = pp.get(label) if label else None

        state = "PENDING"
        full_idx = None
        v3_aa = ""

        if (
            r["pdb_id"] != chain[0]
            or r["original_label_chain"] != chain[1]
            or r["original_entity_id"] != p["entity_id"]
        ):

            state = "HOLD_RESIDUE_IDENTITY_MISMATCH"

        elif not label:

            state = "LEGACY_UNALIGNED"

        elif pr is None:

            state = "HOLD_LABEL_SEQ_ID_NOT_FOUND"

        elif pr["entity_id"] != p["entity_id"]:

            state = "HOLD_V3_ENTITY_MISMATCH"

        else:

            full_idx = int(pr["sequence_index"])
            v3_aa = pr["position_aligned_aa"]

            if r["original_reference_amino_acid"] != v3_aa:

                state = "HOLD_LEGACY_REFERENCE_DIFFERENCE"

            elif aa != v3_aa:

                state = "HOLD_SOURCE_AMINO_ACID_DIFFERENCE"

            elif aa == "X":

                state = "HOLD_UNKNOWN_AMINO_ACID"

            else:

                state = "LEGACY_POSITION_EXACT_AA"

                mapped.append(
                    (idx, full_idx)
                )

        if state == "LEGACY_UNALIGNED":

            result["legacy_unaligned_count"] += 1

        elif state != "LEGACY_POSITION_EXACT_AA":

            result["legacy_invalid_residue_count"] += 1

        if label:
            result["legacy_mapped_residue_count"] += 1

        residue_local.append({
            "source_dataset": c["source_dataset"],
            "v3_source_record_id": c["v3_source_record_id"],
            "instance": instance,
            "pdb_id": chain[0],
            "label_asym_id": chain[1],
            "source_sequence_index": idx,
            "source_amino_acid": aa,
            "legacy_label_seq_id": label,
            "legacy_reference_amino_acid":
                r["original_reference_amino_acid"],
            "legacy_observed_amino_acid":
                r["original_observed_amino_acid"],
            "legacy_residue_status":
                r["mapping_status"],
            "v3_full_sequence_index":
                full_idx if full_idx is not None else "",
            "v3_polymer_amino_acid": v3_aa,
            "v3_atom_site_present":
                pr["numbered_atom_site_present"]
                if pr else "",
            "residue_validation_status": state,
            "legacy_mapping_is_independent_ground_truth":
                "FALSE",
            "training_eligible": "FALSE",
        })

    result["legacy_exact_residue_count"] = len(mapped)

    mapped_positions = [x[1] for x in mapped]

    monotonic = all(
        a < b
        for a, b in zip(
            mapped_positions,
            mapped_positions[1:]
        )
    )

    if not monotonic:
        flags.add("LEGACY_MAPPING_NONMONOTONIC")

    if result["legacy_unaligned_count"]:
        flags.add("LEGACY_UNALIGNED_RESIDUES")

    if result["legacy_invalid_residue_count"]:
        flags.add("LEGACY_RESIDUE_VALIDATION_FAILURE")

    if result["legacy_mapped_residue_count"] != int(
        inst["vh_mapped_positions"]
    ):
        flags.add("LEGACY_MAPPED_COUNT_MISMATCH")

    complete = (
        len(mapped) == len(source)
        and bool(source)
        and monotonic
        and not flags
    )

    result["legacy_mapping_reproduced"] = (
        str(complete).upper()
    )

    # ========================================================
    # 6. Independent sequence ambiguity and domain evidence
    # ========================================================

    earliest, latest = exact_bounds(source, full)

    unique = (
        earliest is not None
        and earliest == latest
    )

    result["exact_sequence_mapping_unique"] = (
        str(unique).upper()
    )

    if complete and unique:

        require(
            mapped_positions == earliest,
            f"Unique exact mapping contradiction: {instance}"
        )

        result["source_residue_mapping_resolved"] = "TRUE"

    if complete and not unique:
        flags.add("LEGACY_ALIGNMENT_AMBIGUITY_REMAINS")

    evidence = []
    mapped_set = set(mapped_positions)

    for d in dd:

        start = int(d["domain_start_1based"])
        end = int(d["domain_end_1based"])

        legacy_overlap = sum(
            start <= x <= end
            for x in mapped_set
        )

        bounds = overlap_bounds(
            source, full, start, end
        )

        minimum = bounds[0] if bounds else None
        maximum = bounds[1] if bounds else None

        item = {
            "physical_domain_id":
                d["physical_domain_id"],
            "chain_type": d["chain_type"],
            "domain_start": start,
            "domain_end": end,
            "domain_length": end - start + 1,
            "legacy_overlap_count": legacy_overlap,
            "minimum_exact_mapping_overlap": minimum,
            "maximum_exact_mapping_overlap": maximum,
        }

        evidence.append(item)

        candidate_links.append({
            "source_dataset": c["source_dataset"],
            "v3_source_record_id":
                c["v3_source_record_id"],
            "instance": instance,
            "pdb_id": chain[0],
            "label_asym_id": chain[1],
            **item,
            "training_eligible": "FALSE",
        })

    result["domain_evidence_json"] = encode(evidence)

    legacy_overlapping = [
        e for e in evidence
        if e["legacy_overlap_count"] > 0
    ]

    if (
        monotonic
        and len(legacy_overlapping) == 1
        and legacy_overlapping[0]["chain_type"] == "H"
    ):

        result["legacy_candidate_domain_id"] = (
            legacy_overlapping[0]["physical_domain_id"]
        )

    # Domain support without requiring all source residues
    # to be inside the domain:
    #
    # A single H domain must overlap every possible exact
    # mapping, while no other detected variable domain
    # may overlap any possible exact mapping.
    #
    # This is correspondence evidence, not VHH approval.

    possible = [
        e for e in evidence
        if e["maximum_exact_mapping_overlap"] is not None
        and e["maximum_exact_mapping_overlap"] > 0
    ]

    invariant = [
        e for e in possible
        if e["chain_type"] == "H"
        and e["minimum_exact_mapping_overlap"] > 0
    ]

    if (
        len(possible) == 1
        and len(invariant) == 1
    ):

        e = invariant[0]

        # Conservative automatic support:
        # require every possible exact mapping to cover
        # the entire detected H domain.

        if (
            e["minimum_exact_mapping_overlap"]
            == e["domain_length"]
        ):

            result["supported_physical_domain_id"] = (
                e["physical_domain_id"]
            )

            result["domain_identity_supported"] = "TRUE"

            result["recovery_status"] = (
                "INVARIANT_COMPLETE_DOMAIN_SUPPORT"
            )

        else:

            result["recovery_status"] = (
                "REVIEW_INVARIANT_PARTIAL_DOMAIN"
            )

    elif len(possible) > 1:

        result["recovery_status"] = (
            "HOLD_MULTIPLE_POSSIBLE_DOMAINS"
        )

    elif complete:

        result["recovery_status"] = (
            "LEGACY_MAPPING_REPRODUCED_REVIEW"
        )

    elif mapped:

        result["recovery_status"] = (
            "PARTIAL_LEGACY_MAPPING_REVIEW"
        )

    else:

        result["recovery_status"] = (
            "HOLD_LEGACY_MAPPING_UNRESOLVED"
        )

    result["review_flags_json"] = encode(
        sorted(flags)
    )

    results.append(result)
    residue_results.extend(residue_local)

    if number % 50 == 0:

        print(
            "PROCESSED:", number, "/", len(targets),
            flush=True
        )

# ============================================================
# 7. Check repeated-instance mapping collisions
# ============================================================

instance_maps = defaultdict(set)

for r in residue_results:

    if (
        r["residue_validation_status"]
        == "LEGACY_POSITION_EXACT_AA"
    ):

        instance_maps[
            (
                r["pdb_id"],
                r["label_asym_id"],
                r["instance"]
            )
        ].add((
            int(r["source_sequence_index"]),
            int(r["v3_full_sequence_index"])
        ))

map_groups = defaultdict(set)

for (pdb, chain, instance), mapping in instance_maps.items():

    signature = tuple(sorted(mapping))

    map_groups[
        (pdb, chain, signature)
    ].add(instance)

collisions = []

for (pdb, chain, signature), names in map_groups.items():

    if len(names) > 1:

        collisions.append({
            "pdb_id": pdb,
            "label_asym_id": chain,
            "instances_json": encode(sorted(names)),
            "mapped_position_count": len(signature),
            "mapping_json": encode(signature),
            "status": "SHARED_LEGACY_MAPPING_REVIEW",
        })

# ============================================================
# 8. Final validation and output
# ============================================================

require(
    len(results) == 362,
    "Incomplete target processing"
)

require(
    set(map(key, results)) == target_keys,
    "Source record loss"
)

for path, expected in EXPECTED.items():

    require(
        sha256(path) == expected,
        f"Input modified: {path}"
    )

print("FINAL_CONSISTENCY_VALIDATION: PASS")

OUT.mkdir(parents=True, exist_ok=True)

supported = [
    r for r in results
    if r["domain_identity_supported"] == "TRUE"
]

remaining = [
    r for r in results
    if r["domain_identity_supported"] != "TRUE"
]

outputs = {
    "sabdab2_provenance_recovery.csv":
        (results, list(results[0])),
    "sabdab2_legacy_residue_validation.csv.gz":
        (residue_results, list(residue_results[0])
         if residue_results else [
             "v3_source_record_id"
         ]),
    "sabdab2_domain_overlap_evidence.csv":
        (candidate_links, list(candidate_links[0])
         if candidate_links else [
             "v3_source_record_id"
         ]),
    "sabdab2_additional_domain_support.csv":
        (supported, list(results[0])),
    "sabdab2_remaining_domain_review.csv":
        (remaining, list(results[0])),
    "sabdab2_shared_legacy_mapping_review.csv":
        (collisions, [
            "pdb_id",
            "label_asym_id",
            "instances_json",
            "mapped_position_count",
            "mapping_json",
            "status",
        ]),
}

manifest = {}

for name, (records, fields) in outputs.items():

    path = OUT / name
    temp = OUT / (name + ".tmp")

    opener = gzip.open if name.endswith(".gz") else open

    with opener(temp, "wt", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(records)

    temp.replace(path)

    manifest[name] = {
        "rows": len(records),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }

    print("SAVED:", name, "ROWS:", len(records))

summary = {
    "target_source_records": len(results),
    "target_unique_instances": len(instances),
    "target_physical_chains": len(target_chains),
    "legacy_mapping_reproduced_records": sum(
        r["legacy_mapping_reproduced"] == "TRUE"
        for r in results
    ),
    "source_residue_mapping_resolved_records": sum(
        r["source_residue_mapping_resolved"] == "TRUE"
        for r in results
    ),
    "additional_domain_supported_records": len(supported),
    "remaining_domain_review_records": len(remaining),
    "recovery_status_counts": dict(Counter(
        r["recovery_status"] for r in results
    )),
    "review_flag_counts": dict(Counter(
        flag
        for r in results
        for flag in json.loads(r["review_flags_json"])
    )),
    "residue_validation_status_counts": dict(Counter(
        r["residue_validation_status"]
        for r in residue_results
    )),
    "shared_legacy_mapping_groups": len(collisions),
    "legacy_mapping_used_as_independent_ground_truth": False,
    "ambiguous_residue_mappings_forced": 0,
    "existing_registry_modified": False,
    "input_unchanged": True,
    "vhh_identity_adjudicated": False,
    "biological_partner_adjudicated": False,
    "training_approved_count": 0,
    "source_records_dropped": 0,
    "input_hashes": {
        str(p): h
        for p, h in EXPECTED.items()
    },
    "output_files": manifest,
    "elapsed_seconds": round(
        time.perf_counter() - START, 3
    ),
}

path = OUT / "sabdab2_provenance_recovery_summary.json"
temp = OUT / (path.name + ".tmp")

with temp.open("w") as f:
    json.dump(summary, f, indent=2)

temp.replace(path)

print("\n===== TARGETED EXCEPTION RESULTS =====")

for r in results:

    if r["pdb_id"] in {
        "21tw", "4gft", "5wb2", "8xld", "10ne"
    }:

        print(encode(r))

print("\n===== SHARED LEGACY MAPPING GROUPS =====")

for r in collisions:

    print(encode({
        k: v for k, v in r.items()
        if k != "mapping_json"
    }))

print("\n===== SABDAB2 PROVENANCE RECOVERY SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\nSABDAB2_PROVENANCE_RECOVERY_COMPLETE")
