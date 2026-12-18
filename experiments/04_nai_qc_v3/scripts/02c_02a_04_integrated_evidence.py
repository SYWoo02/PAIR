import os
import csv
import gzip
import json
import hashlib
import time

from pathlib import Path
from collections import Counter, defaultdict

START = time.perf_counter()

BASE = Path(os.environ["DOMAIN_MAP"])
PHYSICAL = Path(os.environ["PHYSICAL"])
SOURCE = Path(os.environ["SOURCE_MAP"])
RECOVERY = Path(os.environ["RECOVERY"])
SB = Path(os.environ["SB_RECOVERY"])
DN = Path(os.environ["DN_RECOVERY"])
BOUNDARY = Path(os.environ["DN_BOUNDARY"])
OUT = Path(os.environ["INTEGRATED"])

DOM = PHYSICAL / "physical_domain_registry.csv"
DOM_RES = PHYSICAL / "physical_domain_residue_registry.csv.gz"

CORR = SOURCE / "source_domain_correspondence.csv"
SRC_RES = SOURCE / "source_polymer_residue_mapping.csv.gz"

AMB = RECOVERY / "domain_ambiguity_resolution.csv"
AMB_SUP = RECOVERY / "additional_domain_support.csv"

DN_RESULT = DN / "deepnano_reconstruction_results.csv"
DN_SUP = DN / "additional_domain_support.csv"
DN_RES = DN / "conditional_residue_mapping.csv.gz"

BD_RESULT = BOUNDARY / "deepnano_boundary_results.csv"
BD_SUP = BOUNDARY / "additional_domain_support.csv"
BD_RES = BOUNDARY / "conditional_residue_mapping.csv.gz"

EXPECTED = {
    DOM:
        "1ffb057af5958da9f4ffa52fd3b50a47d06b8d6cfa51550bfb332553640457a9",
    DOM_RES:
        "57dc8a741ef3e0197c9f45be18ab0e88a3794302043e153708f88c61ae508b14",
    CORR:
        "5b9fbbdf5d2c8bf896fd3f2dd6b2042cd64a87ee20cf118b146931f32a687119",
    SRC_RES:
        "25ddd143b727a1b9202713f313eaa52b2a937703e0f8194fab08fa05c6697c32",
    AMB:
        "bf6c9cca811a005b49c2eaa025f670a40ee1ed0f9d0438681752778215f4bc40",
    AMB_SUP:
        "9cb31d7a02082fcad94a93345412c5c7682048e2f9455c4f142dae81f61ae45f",
    BD_RESULT:
        "ec9b89a7781d9c50bed3600e1eaa20d3ffb309ce33400782733f367daf56a41f",
    BD_SUP:
        "2cc3c4ee4f5c70088912487fb7c0586dfe820de7c807aaec11b3d733b3bd56ba",
    BD_RES:
        "3072948ca1a38b0e6b0a3c7d525099ddedb63be14b0081bd34ab3a504158919e",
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
    opener = (
        gzip.open
        if path.name.endswith(".gz")
        else open
    )

    with opener(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def header(path):
    opener = (
        gzip.open
        if path.name.endswith(".gz")
        else open
    )

    with opener(path, "rt", newline="") as f:
        return set(
            csv.DictReader(f).fieldnames or []
        )


def key(r):
    return (
        r["source_dataset"].lower(),
        r["v3_source_record_id"]
    )


def ck(r):
    return (
        r["pdb_id"].lower(),
        r["label_asym_id"]
    )


def yes(value):
    return str(value).upper() in {
        "TRUE", "1"
    }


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


def domain_id(r):
    ids = {
        r.get(field, "")
        for field in (
            "selected_physical_domain_id",
            "supported_physical_domain_id",
        )
        if r.get(field, "")
    }

    require(
        len(ids) <= 1,
        f"Conflicting domain fields: {r}"
    )

    return next(iter(ids), "")


print(
    "===== V3-02C-2A-4 "
    "INTEGRATED SOURCE DOMAIN EVIDENCE ====="
)

# ============================================================
# 1. Verify known input hashes
# ============================================================

input_hashes = {}
hash_modes = {}


def register_input(path, expected=None):

    path = path.resolve(strict=True)
    actual = sha256(path)

    if expected is not None:

        require(
            actual == expected,
            f"Input hash mismatch: {path}"
        )

        mode = "PREVIOUSLY_PINNED"

    else:

        mode = "CURRENT_EXECUTION_SNAPSHOT"

    if path in input_hashes:

        require(
            input_hashes[path] == actual,
            f"Input changed: {path}"
        )

        return

    input_hashes[path] = actual
    hash_modes[path] = mode

    print(
        "HASH_PASS:"
        if expected else "HASH_CAPTURED:",
        path.name,
        actual
    )


for path, expected in EXPECTED.items():
    register_input(path, expected)

for path in (DN_RESULT, DN_SUP, DN_RES):
    register_input(path)

# ============================================================
# 2. Load initial source and physical domain registries
# ============================================================

sources = index(rows(CORR))

domains = index(
    rows(DOM),
    lambda r: r["physical_domain_id"]
)

require(
    len(sources) == 5819,
    "Unexpected source cardinality"
)

require(
    len(domains) == 3469,
    "Unexpected physical domain cardinality"
)

require(
    Counter(k[0] for k in sources)
    == {
        "sabdab2": 4635,
        "deepnano": 1184,
    },
    "Source dataset partition mismatch"
)

selected = {}
first_support_stage = {}
source_evidence = defaultdict(list)

stage_counts = Counter()
stage_members = defaultdict(set)


def add_evidence(stage, path, r):

    k = key(r)

    require(
        k in sources,
        f"Unknown source record: {k}"
    )

    require(
        ck(r) == ck(sources[k]),
        f"Source physical chain conflict: {k}"
    )

    source_evidence[k].append({
        "stage": stage,
        "file": str(path),
        "record": r,
    })


def support(stage, path, r):

    k = key(r)
    did = domain_id(r)

    require(
        k in sources,
        f"Unknown support record: {k}"
    )

    require(
        did in domains,
        f"Unknown physical domain: {did}"
    )

    d = domains[did]

    require(
        d["chain_type"] == "H",
        f"Non-heavy domain selected: {did}"
    )

    require(
        ck(d) == ck(sources[k]) == ck(r),
        f"Domain chain mismatch: {k}"
    )

    if k in selected:

        require(
            selected[k] == did,
            f"Domain evidence conflict: {k}"
        )

    else:

        selected[k] = did
        first_support_stage[k] = stage
        stage_counts[stage] += 1
        stage_members[stage].add(k)

    add_evidence(stage, path, r)


for k, r in sources.items():

    if domain_id(r):
        support("2A-1", CORR, r)
    else:
        add_evidence("2A-1", CORR, r)

require(
    stage_counts["2A-1"] == 4647,
    "Initial support count mismatch"
)

# ============================================================
# 3. Integrate 2A-2 evidence
# ============================================================

amb_all = index(rows(AMB))
amb_support = index(rows(AMB_SUP))

require(
    len(amb_all) == 1172
    and len(amb_support) == 402,
    "2A-2 cardinality mismatch"
)

for k, r in amb_all.items():

    if k in amb_support:

        require(
            domain_id(r)
            == domain_id(amb_support[k]),
            f"2A-2 support conflict: {k}"
        )

        support("2A-2", AMB, r)

    else:

        add_evidence("2A-2", AMB, r)

require(
    stage_counts["2A-2"] == 402,
    "2A-2 support count mismatch"
)

# ============================================================
# 4. Discover and integrate SAbDab2 recovery
# ============================================================

# Exact output paths of the follow-up SAbDab2 recovery
# are not all available in the current execution context.
#
# Discover only files with explicit source/domain fields.
# Do not infer a domain from sequence similarity.

sb_dirs = sorted({
    p.resolve()
    for p in BASE.iterdir()
    if p.is_dir()
    and p.name.startswith("02a_03a")
} | (
    {SB.resolve()}
    if SB.is_dir() else set()
))

require(
    bool(sb_dirs),
    "SAbDab2 recovery directory not found"
)

sb_tables = []
sb_residue_tables = []

for directory in sb_dirs:

    for path in sorted(directory.rglob("*")):

        if not path.is_file():
            continue

        if not (
            path.name.endswith(".csv")
            or path.name.endswith(".csv.gz")
        ):
            continue

        fields = header(path)

        if not {
            "source_dataset",
            "v3_source_record_id",
        } <= fields:
            continue

        if (
            "source_sequence_index" in fields
            and "source_amino_acid" in fields
            and (
                "full_sequence_index" in fields
                or "v3_full_sequence_index" in fields
            )
        ):

            sb_residue_tables.append(path)
            continue

        if {
            "pdb_id",
            "label_asym_id",
            "domain_identity_supported",
            "supported_physical_domain_id",
        } <= fields:

            sb_tables.append(path)

require(
    bool(sb_tables),
    "No explicit SAbDab2 domain evidence tables"
)

sb_supported = defaultdict(set)
sb_evidence_count = 0

for path in sb_tables:

    register_input(path)

    for r in rows(path):

        k = key(r)

        require(
            k[0] == "sabdab2",
            f"Unexpected dataset in {path}"
        )

        require(
            k in sources,
            f"Unknown SAbDab2 source: {k}"
        )

        if yes(r["domain_identity_supported"]):

            did = domain_id(r)

            require(
                bool(did),
                f"Supported domain ID missing: {k}"
            )

            sb_supported[k].add(did)
            support("3A", path, r)

        else:

            add_evidence("3A", path, r)

        sb_evidence_count += 1

require(
    all(
        len(ids) == 1
        for ids in sb_supported.values()
    ),
    "SAbDab2 support conflict"
)

require(
    stage_counts["3A"] == 356,
    (
        "Expected 356 additional SAbDab2 records; "
        f"found {stage_counts['3A']}"
    )
)

print(
    "SABDAB2_DOMAIN_EVIDENCE_FILES:",
    len(sb_tables)
)

print(
    "SABDAB2_RESIDUE_EVIDENCE_FILES:",
    len(sb_residue_tables)
)

# ============================================================
# 5. Integrate DeepNano recovery
# ============================================================

def integrate_recovery(
    stage,
    result_path,
    support_path,
    expected_results,
    expected_new
):

    result = index(rows(result_path))
    additions = index(rows(support_path))

    require(
        len(result) == expected_results,
        f"{stage}: result cardinality mismatch"
    )

    require(
        len(additions) == expected_new,
        f"{stage}: support cardinality mismatch"
    )

    require(
        set(additions) <= set(result),
        f"{stage}: missing result linkage"
    )

    for k, r in result.items():

        require(
            k[0] == "deepnano",
            f"{stage}: unexpected dataset"
        )

        if k in additions:

            require(
                yes(r["new_domain_support"])
                and yes(r["domain_identity_supported"])
                and domain_id(r)
                == domain_id(additions[k]),
                f"{stage}: new support mismatch: {k}"
            )

            require(
                k not in selected,
                f"{stage}: duplicate new support: {k}"
            )

            support(stage, result_path, r)

        elif yes(r["domain_identity_supported"]):

            require(
                k in selected,
                f"{stage}: previous support missing: {k}"
            )

            support(stage, result_path, r)

        else:

            add_evidence(stage, result_path, r)

    require(
        stage_counts[stage] == expected_new,
        f"{stage}: new support count mismatch"
    )

    return result


dn_results = integrate_recovery(
    "3B-1",
    DN_RESULT,
    DN_SUP,
    568,
    222
)

bd_results = integrate_recovery(
    "3B-2",
    BD_RESULT,
    BD_SUP,
    111,
    107
)

require(
    len(selected) == 5734,
    "Combined support count mismatch"
)

require(
    dict(stage_counts) == {
        "2A-1": 4647,
        "2A-2": 402,
        "3A": 356,
        "3B-1": 222,
        "3B-2": 107,
    },
    "Stage support partition mismatch"
)

supported_by_dataset = Counter(
    k[0] for k in selected
)

require(
    supported_by_dataset == {
        "sabdab2": 4552,
        "deepnano": 1182,
    },
    "Dataset support count mismatch"
)

print(
    "DOMAIN_SUPPORT_INTEGRATION: PASS"
)

print(
    "SUPPORTED_SOURCE_RECORDS:",
    len(selected)
)

# ============================================================
# 6. Physical domain residue index
# ============================================================

# Load only the positions belonging to supported domains.
# ANARCII numbering is not repeated.

used_domains = set(selected.values())

domain_positions = defaultdict(dict)
domain_residue_count = 0

for r in rows(DOM_RES):

    domain_residue_count += 1
    did = r["physical_domain_id"]

    if did not in used_domains:
        continue

    pos = int(r["full_sequence_index"])

    require(
        pos not in domain_positions[did],
        f"Duplicate physical domain position: {did}, {pos}"
    )

    domain_positions[did][pos] = r

require(
    domain_residue_count == 424853,
    "Physical domain residue count mismatch"
)

for did in used_domains:

    d = domains[did]

    start = int(d["domain_start_1based"])
    end = int(d["domain_end_1based"])

    require(
        set(domain_positions[did])
        == set(range(start, end + 1)),
        f"Physical domain boundary mismatch: {did}"
    )

print(
    "UNIQUE_SUPPORTED_PHYSICAL_DOMAINS:",
    len(used_domains)
)

# ============================================================
# 7. Collect residue mapping evidence
# ============================================================

# Each evidence table is retained separately by source file.
# A historical or conditional mapping is not promoted to
# independently verified biological ground truth.

residue_tables = [
    (
        "2A-1",
        "INITIAL_POLYMER_MAPPING",
        SRC_RES
    ),
    (
        "3B-1",
        "CONDITIONAL_RECONSTRUCTION",
        DN_RES
    ),
    (
        "3B-2",
        "CONDITIONAL_OBSERVABLE_MAPPING",
        BD_RES
    ),
]

for path in sorted(set(sb_residue_tables)):

    residue_tables.append((
        "3A",
        "LEGACY_PROVENANCE_MAPPING",
        path
    ))

mapping_candidates = defaultdict(
    lambda: defaultdict(list)
)

residue_evidence_rows = []
residue_evidence_counts = Counter()
residue_table_manifest = []

for stage, evidence_type, path in residue_tables:

    register_input(
        path,
        EXPECTED.get(path)
    )

    table_rows = 0
    usable_rows = 0

    for r in rows(path):

        table_rows += 1
        k = key(r)

        require(
            k in sources,
            f"Unknown residue source: {k}"
        )

        require(
            ck(r) == ck(sources[k]),
            f"Residue chain mismatch: {k}"
        )

        idx = int(r["source_sequence_index"])

        require(
            1 <= idx
            <= int(sources[k]["source_length"]),
            f"Invalid source residue index: {k}, {idx}"
        )

        source_aa = r["source_amino_acid"]

        full_pos = (
            r.get("full_sequence_index", "")
            or r.get("v3_full_sequence_index", "")
        )

        label_pos = (
            r.get("label_seq_id", "")
            or r.get("legacy_label_seq_id", "")
        )

        polymer_aa = (
            r.get("polymer_amino_acid", "")
            or r.get("v3_polymer_amino_acid", "")
        )

        validation_status = r.get(
            "residue_validation_status", ""
        )

        mapping_status = r.get(
            "polymer_mapping_status", ""
        )

        usable = False
        pos = None

        # Legacy rows are preserved as provenance evidence.
        # They are not automatically promoted to a selected
        # residue mapping without explicit adjudication.

        if (
            stage != "3A"
            and full_pos
            and label_pos
            and source_aa == polymer_aa
            and source_aa in "ARNDCQEGHILKMFPSTWYV"
            and not mapping_status.startswith("HOLD")
        ):

            pos = int(full_pos)
            usable = pos > 0

        did = selected.get(k, "")
        domain_residue = None

        if usable and did:

            domain_residue = (
                domain_positions[did].get(pos)
            )

            if domain_residue is not None:

                require(
                    str(domain_residue["label_seq_id"])
                    == str(label_pos),
                    f"Domain residue label conflict: {k}, {idx}"
                )

                require(
                    domain_residue["amino_acid"]
                    == polymer_aa,
                    f"Domain residue AA conflict: {k}, {idx}"
                )

        evidence = {
            "source_dataset":
                sources[k]["source_dataset"],
            "v3_source_record_id": k[1],
            "pdb_id": sources[k]["pdb_id"],
            "label_asym_id":
                sources[k]["label_asym_id"],
            "source_sequence_index": idx,
            "source_amino_acid": source_aa,
            "full_sequence_index": full_pos,
            "label_seq_id": label_pos,
            "polymer_amino_acid": polymer_aa,
            "supported_physical_domain_id": did,
            "evidence_stage": stage,
            "evidence_type": evidence_type,
            "evidence_file": str(path),
            "original_validation_status":
                validation_status,
            "original_mapping_status":
                mapping_status,
            "usable_mapping_candidate":
                str(usable).upper(),
            "original_evidence_json":
                encode(r),
            "training_eligible": "FALSE",
        }

        residue_evidence_rows.append(evidence)

        residue_evidence_counts[
            evidence_type
        ] += 1

        if usable:

            mapping_candidates[k][idx].append(
                evidence
            )

            usable_rows += 1

    residue_table_manifest.append({
        "stage": stage,
        "evidence_type": evidence_type,
        "path": str(path),
        "rows": table_rows,
        "usable_candidate_rows": usable_rows,
    })

    print(
        "RESIDUE_EVIDENCE_LOADED:",
        stage,
        path.name,
        "ROWS:",
        table_rows,
        "USABLE:",
        usable_rows
    )

# ============================================================
# 8. Reconcile residue positions without forced selection
# ============================================================

integrated_mapping = []
mapping_conflicts = []
mapping_record_status = {}

for k, source in sources.items():

    n = int(source["source_length"])
    did = selected.get(k, "")

    chosen = []
    conflict_count = 0

    for idx, evidence in sorted(
        mapping_candidates[k].items()
    ):

        signatures = {
            (
                int(r["full_sequence_index"]),
                str(r["label_seq_id"]),
                r["source_amino_acid"],
                r["polymer_amino_acid"],
            )
            for r in evidence
        }

        if len(signatures) != 1:

            conflict_count += 1

            mapping_conflicts.append({
                "source_dataset":
                    source["source_dataset"],
                "v3_source_record_id": k[1],
                "source_sequence_index": idx,
                "candidate_signatures_json":
                    encode(sorted(signatures)),
                "evidence_json": encode([
                    {
                        "stage": r["evidence_stage"],
                        "file": r["evidence_file"],
                    }
                    for r in evidence
                ]),
                "training_eligible": "FALSE",
            })

            continue

        pos, label, saa, paa = next(
            iter(signatures)
        )

        dr = (
            domain_positions[did].get(pos)
            if did else None
        )

        chosen.append({
            "source_dataset":
                source["source_dataset"],
            "v3_source_record_id": k[1],
            "pdb_id": source["pdb_id"],
            "label_asym_id":
                source["label_asym_id"],
            "physical_domain_id": did,
            "source_sequence_index": idx,
            "source_amino_acid": saa,
            "full_sequence_index": pos,
            "label_seq_id": label,
            "polymer_amino_acid": paa,
            "inside_supported_domain": (
                str(dr is not None).upper()
                if did else ""
            ),
            "imgt_label":
                dr["imgt_label"] if dr else "",
            "imgt_region":
                dr["region"] if dr else "",
            "evidence_types_json": encode(
                sorted({
                    r["evidence_type"]
                    for r in evidence
                })
            ),
            "evidence_stages_json": encode(
                sorted({
                    r["evidence_stage"]
                    for r in evidence
                })
            ),
            "mapping_is_independent_ground_truth":
                "FALSE",
            "training_eligible": "FALSE",
        })

    monotonic = all(
        a["full_sequence_index"]
        < b["full_sequence_index"]
        for a, b in zip(chosen, chosen[1:])
    )

    complete = (
        len(chosen) == n
        and conflict_count == 0
        and monotonic
    )

    if conflict_count or not monotonic:

        status = "HOLD_MAPPING_CONFLICT"

    elif complete:

        status = "COMPLETE_CONDITIONAL_MAPPING"

    elif chosen:

        status = "PARTIAL_MAPPING_EVIDENCE"

    else:

        status = "NO_SELECTED_RESIDUE_MAPPING"

    # Conflicting record-level mappings are retained
    # in evidence tables, not in the selected mapping.

    if status != "HOLD_MAPPING_CONFLICT":
        integrated_mapping.extend(chosen)

    mapping_record_status[k] = {
        "residue_mapping_status": status,
        "source_length": n,
        "nonconflicting_candidate_positions":
            len(chosen),
        "selected_mapping_positions": (
            len(chosen)
            if status != "HOLD_MAPPING_CONFLICT"
            else 0
        ),
        "conflicting_source_positions":
            conflict_count,
        "mapping_monotonic":
            str(monotonic).upper(),
    }

print("RESIDUE_RECONCILIATION: COMPLETE")

# ============================================================
# 9. Integrated source registry
# ============================================================

source_registry = []
source_domain_links = []
hold_registry = []
evidence_registry = []

domain_sources = defaultdict(list)

for k, source in sources.items():

    did = selected.get(k, "")
    d = domains.get(did, {})

    evidence = source_evidence[k]

    status_history = [
        {
            "stage": e["stage"],
            "status": (
                e["record"].get("recovery_status")
                or e["record"].get(
                    "domain_correspondence_status", ""
                )
            ),
            "file": e["file"],
        }
        for e in evidence
    ]

    row = {
        "source_dataset":
            source["source_dataset"],
        "v3_source_record_id": k[1],
        "source_record_id":
            source["source_record_id"],
        "unified_record_id":
            source["unified_record_id"],
        "instance": source["instance"],
        "pdb_id": source["pdb_id"],
        "label_asym_id":
            source["label_asym_id"],
        "source_sequence_id":
            source["source_sequence_id"],
        "source_length":
            source["source_length"],
        "physical_domain_id": did,
        "physical_domain_sequence_id":
            d.get("sequence_id", ""),
        "chain_type":
            d.get("chain_type", ""),
        "domain_start_1based":
            d.get("domain_start_1based", ""),
        "domain_end_1based":
            d.get("domain_end_1based", ""),
        "domain_identity_supported":
            str(bool(did)).upper(),
        "domain_correspondence_status": (
            "SUPPORTED"
            if did else "HOLD"
        ),
        "first_support_stage":
            first_support_stage.get(k, ""),
        "evidence_record_count":
            len(evidence),
        "evidence_status_history_json":
            encode(status_history),
        **mapping_record_status[k],
        "vhh_identity_status": "PENDING",
        "structural_qc_status": "PENDING",
        "biological_partner_status": "PENDING",
        "training_eligible": "FALSE",
    }

    source_registry.append(row)

    if did:

        domain_sources[did].append(row)

        source_domain_links.append({
            "source_dataset":
                source["source_dataset"],
            "v3_source_record_id": k[1],
            "source_record_id":
                source["source_record_id"],
            "physical_domain_id": did,
            "pdb_id": source["pdb_id"],
            "label_asym_id":
                source["label_asym_id"],
            "first_support_stage":
                first_support_stage[k],
            "training_eligible": "FALSE",
        })

    else:

        hold_registry.append(row)

    for e in evidence:

        evidence_registry.append({
            "source_dataset":
                source["source_dataset"],
            "v3_source_record_id": k[1],
            "evidence_stage": e["stage"],
            "evidence_file": e["file"],
            "evidence_json":
                encode(e["record"]),
            "training_eligible": "FALSE",
        })

# ============================================================
# 10. Physical domain deduplication
# ============================================================

physical_registry = []

for did, d in sorted(domains.items()):

    linked = domain_sources.get(did, [])

    dataset_counts = Counter(
        r["source_dataset"]
        for r in linked
    )

    physical_registry.append({
        **d,
        "linked_source_record_count":
            len(linked),
        "linked_source_dataset_count":
            len(dataset_counts),
        "linked_source_dataset_counts_json":
            encode(dict(dataset_counts)),
        "linked_source_record_ids_json":
            encode(sorted(
                r["v3_source_record_id"]
                for r in linked
            )),
        "cross_dataset_supported":
            str(len(dataset_counts) > 1).upper(),
        "source_domain_mapping_status": (
            "SUPPORTED"
            if linked else "NO_SUPPORTED_SOURCE_LINK"
        ),
        "vhh_identity_status": "PENDING",
        "training_eligible": "FALSE",
    })

supported_physical = [
    r for r in physical_registry
    if r["linked_source_record_count"] > 0
]

cross_dataset = [
    r for r in supported_physical
    if yes(r["cross_dataset_supported"])
]

# ============================================================
# 11. Final consistency validation
# ============================================================

require(
    len(source_registry) == 5819,
    "Source registry cardinality mismatch"
)

require(
    len(source_domain_links) == 5734,
    "Source-domain link cardinality mismatch"
)

require(
    len(hold_registry) == 85,
    "HOLD registry cardinality mismatch"
)

require(
    len(physical_registry) == 3469,
    "Physical domain registry loss"
)

require(
    len(supported_physical)
    == len(used_domains),
    "Physical domain deduplication mismatch"
)

require(
    sum(
        r["linked_source_record_count"]
        for r in physical_registry
    ) == 5734,
    "Physical domain linkage count mismatch"
)

require(
    Counter(
        r["source_dataset"].lower()
        for r in hold_registry
    ) == {
        "sabdab2": 83,
        "deepnano": 2,
    },
    "HOLD dataset partition mismatch"
)

require(
    len(integrated_mapping)
    == sum(
        r["selected_mapping_positions"]
        for r in source_registry
    ),
    "Integrated residue mapping count mismatch"
)

require(
    len({
        (
            key(r),
            r["source_sequence_index"]
        )
        for r in integrated_mapping
    }) == len(integrated_mapping),
    "Duplicate selected residue mapping"
)

require(
    all(
        r["training_eligible"] == "FALSE"
        for r in source_registry
    ),
    "Premature training approval"
)

for path, expected in input_hashes.items():

    require(
        sha256(path) == expected,
        f"Input modified: {path}"
    )

print("FINAL_CONSISTENCY_VALIDATION: PASS")

# ============================================================
# 12. Save outputs
# ============================================================

OUT.mkdir(parents=True, exist_ok=True)

manifest = {}


def save(name, data, fields=None):

    path = OUT / name
    temp = OUT / (name + ".tmp")

    if fields is None:

        require(
            bool(data),
            f"Empty table requires schema: {name}"
        )

        fields = list(data[0])

    opener = (
        gzip.open
        if name.endswith(".gz")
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

    print(
        "SAVED:",
        name,
        "ROWS:",
        len(data)
    )


save(
    "integrated_source_domain_registry.csv",
    source_registry
)

save(
    "source_domain_links.csv",
    source_domain_links
)

save(
    "integrated_physical_domain_registry.csv",
    physical_registry
)

save(
    "supported_physical_domains.csv",
    supported_physical
)

save(
    "cross_dataset_physical_domains.csv",
    cross_dataset,
    list(physical_registry[0])
)

save(
    "unresolved_source_domain_registry.csv",
    hold_registry
)

save(
    "source_domain_evidence.csv.gz",
    evidence_registry
)

save(
    "source_residue_mapping_evidence.csv.gz",
    residue_evidence_rows
)

save(
    "integrated_source_residue_mapping.csv.gz",
    integrated_mapping
)

save(
    "residue_mapping_conflicts.csv.gz",
    mapping_conflicts,
    [
        "source_dataset",
        "v3_source_record_id",
        "source_sequence_index",
        "candidate_signatures_json",
        "evidence_json",
        "training_eligible",
    ]
)

save(
    "residue_mapping_review.csv",
    [
        r for r in source_registry
        if r["residue_mapping_status"]
        != "COMPLETE_CONDITIONAL_MAPPING"
    ],
    list(source_registry[0])
)

# ============================================================
# 13. Summary
# ============================================================

domain_dataset_distribution = Counter()

for r in supported_physical:

    datasets = json.loads(
        r["linked_source_dataset_counts_json"]
    )

    label = "+".join(sorted(datasets))

    domain_dataset_distribution[label] += 1

summary = {
    "source_records": len(source_registry),

    "domain_supported_source_records":
        len(selected),

    "domain_unresolved_source_records":
        len(hold_registry),

    "source_domain_support_fraction":
        round(len(selected) / len(sources), 8),

    "new_support_by_stage":
        dict(stage_counts),

    "supported_source_records_by_dataset":
        dict(supported_by_dataset),

    "physical_domain_registry_count":
        len(physical_registry),

    "unique_supported_physical_domains":
        len(supported_physical),

    "physical_domains_without_supported_source":
        len(physical_registry)
        - len(supported_physical),

    "cross_dataset_supported_physical_domains":
        len(cross_dataset),

    "supported_physical_domain_dataset_distribution":
        dict(domain_dataset_distribution),

    "unique_supported_domain_sequences":
        len({
            r["domain_sequence"]
            for r in supported_physical
        }),

    "source_records_per_physical_domain_distribution":
        dict(Counter(
            r["linked_source_record_count"]
            for r in supported_physical
        )),

    "source_domain_evidence_rows":
        len(evidence_registry),

    "residue_mapping_evidence_rows":
        len(residue_evidence_rows),

    "integrated_selected_residue_mapping_rows":
        len(integrated_mapping),

    "residue_mapping_status_counts":
        dict(Counter(
            r["residue_mapping_status"]
            for r in source_registry
        )),

    "supported_domain_residue_mapping_status_counts":
        dict(Counter(
            r["residue_mapping_status"]
            for r in source_registry
            if r["domain_identity_supported"]
            == "TRUE"
        )),

    "residue_mapping_conflict_rows":
        len(mapping_conflicts),

    "residue_evidence_type_counts":
        dict(residue_evidence_counts),

    "residue_table_manifest":
        residue_table_manifest,

    "sabdab2_domain_evidence_files": [
        str(p) for p in sb_tables
    ],

    "sabdab2_residue_evidence_files": [
        str(p) for p in sb_residue_tables
    ],

    "sabdab2_evidence_records_read":
        sb_evidence_count,

    "input_hash_verification_modes":
        dict(Counter(hash_modes.values())),

    "input_hashes": {
        str(p): h
        for p, h in input_hashes.items()
    },

    "input_hash_modes": {
        str(p): mode
        for p, mode in hash_modes.items()
    },

    "output_files": manifest,

    "domain_evidence_conflicts": 0,
    "source_records_dropped": 0,
    "physical_domains_dropped": 0,
    "forced_residue_mapping_conflicts": 0,

    "legacy_residue_evidence_auto_promoted":
        False,

    "additional_alignment_performed": False,
    "anarcii_numbering_repeated": False,
    "domain_boundaries_modified": False,
    "existing_registry_modified": False,
    "input_unchanged": True,

    "vhh_identity_adjudicated": False,
    "structural_qc_completed": False,
    "biological_partner_adjudicated": False,
    "training_approved_count": 0,

    "elapsed_seconds":
        round(time.perf_counter() - START, 3),
}

path = OUT / "integrated_evidence_summary.json"
temp = OUT / (path.name + ".tmp")

with temp.open("w") as f:
    json.dump(summary, f, indent=2)

temp.replace(path)

print("\n===== TARGETED EXCEPTION RESULTS =====")

for r in source_registry:

    if r["pdb_id"] in {
        "21tw",
        "4gft",
        "5wb2",
        "6ysq",
        "3g9a",
        "2xv6",
        "10ne",
        "8xld",
    }:

        print(encode({
            field: r[field]
            for field in (
                "source_dataset",
                "source_record_id",
                "pdb_id",
                "label_asym_id",
                "physical_domain_id",
                "domain_correspondence_status",
                "first_support_stage",
                "residue_mapping_status",
                "selected_mapping_positions",
                "conflicting_source_positions",
            )
        }))

print("\n===== INTEGRATED EVIDENCE SUMMARY =====")

print(json.dumps(summary, indent=2))

print("\nINTEGRATED_SOURCE_DOMAIN_EVIDENCE_COMPLETE")
