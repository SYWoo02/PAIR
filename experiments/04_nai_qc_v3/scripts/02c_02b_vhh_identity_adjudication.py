import os
import csv
import gzip
import json
import re
import time
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

START = time.perf_counter()

PHYSICAL = Path(os.environ["PHYSICAL"])
INTEGRATED = Path(os.environ["INTEGRATED"])
AUX = Path(os.environ["FULL_AUX"])
OUT = Path(os.environ["IDENTITY"])

DOM = INTEGRATED / "integrated_physical_domain_registry.csv"
SRC = INTEGRATED / "integrated_source_domain_registry.csv"
LINK = INTEGRATED / "source_domain_links.csv"

RES = PHYSICAL / "physical_domain_residue_registry.csv.gz"
CHAIN = AUX / "polymer_chain_registry.csv.gz"

EXPECTED = {
    DOM:
        "bbbb4f7171a204839ca2ed838fc8ef3d3d250a06855f66fca51696ce4e4f0716",
    SRC:
        "ed6e810f48a6277b98f57db588f965f2947d2ec621911741ac5de845cd2bf560",
    LINK:
        "550c1fbbd33546ca16ed1a7ab591a3697d6f1ff85fe6224194f6e3a4e495771b",
    RES:
        "57dc8a741ef3e0197c9f45be18ab0e88a3794302043e153708f88c61ae508b14",
    CHAIN:
        "aa83c9ab0814e8fa5b4b6cfc045f4cf55e0ad8289b17e19091c94456c8f96048",
}

AA = set("ACDEFGHIKLMNPQRSTVWY")

VHH_HALLMARKS = {
    42: set("FY"),
    49: set("E"),
    50: set("R"),
    52: set("GF"),
}

VH_HALLMARKS = {
    42: set("V"),
    49: set("G"),
    50: set("L"),
    52: set("W"),
}

SUPPORTED_STATUSES = {
    "VHH_STRONGLY_SUPPORTED",
    "VHH_SUPPORTED",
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


def encode(obj):
    return json.dumps(
        obj,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True
    )


def yes(value):
    return str(value).upper() in {
        "TRUE", "1"
    }


def flag(value):
    return str(bool(value)).upper()


def chain_key(r):
    return (
        r["pdb_id"].lower(),
        r["label_asym_id"]
    )


def source_key(r):
    return (
        r["source_dataset"].lower(),
        r["v3_source_record_id"]
    )


def unique_index(records, key_fn):
    result = {}

    for r in records:
        k = key_fn(r)

        require(
            k not in result,
            f"Duplicate registry key: {k}"
        )

        result[k] = r

    return result


def parse_json(value):
    if not value:
        return None

    try:
        return json.loads(value)

    except (TypeError, ValueError):
        return None


print(
    "===== V3-02C-2B "
    "VHH IDENTITY ADJUDICATION ====="
)

# ============================================================
# 1. Input integrity
# ============================================================

input_hashes = {}

for path, expected in EXPECTED.items():

    path = path.resolve(strict=True)
    actual = sha256(path)

    require(
        actual == expected,
        f"Input hash mismatch: {path}"
    )

    input_hashes[path] = actual

    print("HASH_PASS:", path.name)

# ============================================================
# 2. Load integrated registries
# ============================================================

domains = unique_index(
    rows(DOM),
    lambda r: r["physical_domain_id"]
)

sources = unique_index(
    rows(SRC),
    source_key
)

links = unique_index(
    rows(LINK),
    source_key
)

chains = unique_index(
    rows(CHAIN),
    chain_key
)

require(len(domains) == 3469,
        "Physical domain count mismatch")

require(len(sources) == 5819,
        "Source record count mismatch")

require(len(links) == 5734,
        "Source link count mismatch")

require(len(chains) == 9756,
        "Polymer chain count mismatch")

require(
    Counter(
        r["chain_type"]
        for r in domains.values()
    ) == {"H": 3464, "L": 3, "K": 2},
    "Domain chain-type mismatch"
)

domain_sources = defaultdict(list)
chain_domains = defaultdict(list)
pdb_domains = defaultdict(list)

for did, d in domains.items():

    ck = chain_key(d)

    require(
        ck in chains,
        f"Missing polymer chain: {ck}"
    )

    chain_domains[ck].append(d)
    pdb_domains[ck[0]].append(d)

for k, link in links.items():

    require(k in sources,
            f"Unknown source link: {k}")

    did = link["physical_domain_id"]

    require(did in domains,
            f"Unknown linked domain: {did}")

    require(
        sources[k]["physical_domain_id"] == did,
        f"Source-domain conflict: {k}"
    )

    require(
        chain_key(sources[k])
        == chain_key(domains[did])
        == chain_key(link),
        f"Physical chain conflict: {k}"
    )

    require(
        domains[did]["chain_type"] == "H",
        f"Non-heavy linked domain: {did}"
    )

    domain_sources[did].append(sources[k])

for did, d in domains.items():

    require(
        len(domain_sources[did])
        == int(d["linked_source_record_count"]),
        f"Domain source count mismatch: {did}"
    )

supported_domains = {
    did for did in domains
    if domain_sources[did]
}

require(
    len(supported_domains) == 3457,
    "Supported domain count mismatch"
)

require(
    len({
        domains[did]["domain_sequence"]
        for did in supported_domains
    }) == 1073,
    "Supported sequence count mismatch"
)

print("REGISTRY_LINKAGE_VALIDATION: PASS")

# ============================================================
# 3. Reconstruct IMGT sequence evidence
# ============================================================

domain_residues = defaultdict(list)

residue_count = 0

for r in rows(RES):

    residue_count += 1
    did = r["physical_domain_id"]

    require(
        did in domains,
        f"Unknown residue domain: {did}"
    )

    require(
        chain_key(r) == chain_key(domains[did]),
        f"Residue chain conflict: {did}"
    )

    domain_residues[did].append(r)

require(
    residue_count == 424853,
    "Physical domain residue count mismatch"
)

sequence_cache = {}
sequence_groups = defaultdict(list)

domain_sequence_evidence = {}

for did, d in domains.items():

    rr = sorted(
        domain_residues[did],
        key=lambda r: int(
            r["domain_sequence_index"]
        )
    )

    n = int(d["domain_length"])

    require(
        len(rr) == n,
        f"Domain residue length mismatch: {did}"
    )

    require(
        [
            int(r["domain_sequence_index"])
            for r in rr
        ] == list(range(1, n + 1)),
        f"Domain index mismatch: {did}"
    )

    seq = "".join(
        r["amino_acid"] for r in rr
    )

    require(
        seq == d["domain_sequence"],
        f"Domain sequence mismatch: {did}"
    )

    start = int(d["domain_start_1based"])
    end = int(d["domain_end_1based"])

    require(
        [
            int(r["full_sequence_index"])
            for r in rr
        ] == list(range(start, end + 1)),
        f"Domain boundary mismatch: {did}"
    )

    imgt = {}

    for r in rr:

        label = r["imgt_label"]

        require(
            label not in imgt,
            f"Duplicate IMGT label: {did}, {label}"
        )

        imgt[label] = r["amino_acid"]

    # Identical sequence alone is insufficient to
    # guarantee identical numbering.
    #
    # Cache using sequence + numbering + chain type.

    signature = (
        d["chain_type"],
        seq,
        tuple(
            (
                r["imgt_label"],
                r["region"],
                r["amino_acid"]
            )
            for r in rr
        )
    )

    evidence_id = (
        "NAI3_IDSEQ_"
        + hashlib.sha256(
            encode(signature).encode()
        ).hexdigest()
    )

    if evidence_id not in sequence_cache:

        hallmark = {
            str(p): imgt.get(str(p), "")
            for p in VHH_HALLMARKS
        }

        vhh_count = sum(
            hallmark[str(p)] in allowed
            for p, allowed
            in VHH_HALLMARKS.items()
        )

        vh_count = sum(
            hallmark[str(p)] in allowed
            for p, allowed
            in VH_HALLMARKS.items()
        )

        known_count = sum(
            a in AA
            for a in hallmark.values()
        )

        cdr3 = "".join(
            r["amino_acid"]
            for r in rr
            if r["region"].upper() == "CDR3"
        )

        region_counts = Counter(
            r["region"] for r in rr
        )

        missing_regions = sorted(
            {
                "FR1", "CDR1", "FR2",
                "CDR2", "FR3", "CDR3", "FR4"
            } - {
                r["region"].upper()
                for r in rr
            }
        )

        sequence_cache[evidence_id] = {
            "identity_sequence_evidence_id":
                evidence_id,

            "domain_sequence_sha256":
                hashlib.sha256(
                    seq.encode()
                ).hexdigest(),

            "chain_type": d["chain_type"],
            "domain_sequence": seq,
            "domain_length": n,

            "imgt_42": hallmark["42"],
            "imgt_49": hallmark["49"],
            "imgt_50": hallmark["50"],
            "imgt_52": hallmark["52"],

            "vhh_hallmark_count": vhh_count,
            "vh_hallmark_count": vh_count,
            "known_hallmark_position_count":
                known_count,

            "strong_vhh_fr2_evidence":
                flag(vhh_count >= 3),

            "strong_vh_fr2_evidence":
                flag(vh_count >= 3),

            "cdr3_sequence": cdr3,
            "cdr3_length": len(cdr3),
            "cdr3_cysteine_count":
                cdr3.count("C"),

            "domain_cysteine_count":
                seq.count("C"),

            "imgt_23": imgt.get("23", ""),
            "imgt_104": imgt.get("104", ""),

            "conserved_cysteine_pair_present":
                flag(
                    imgt.get("23") == "C"
                    and imgt.get("104") == "C"
                ),

            "domain_x_count": seq.count("X"),

            "domain_x_fraction":
                round(seq.count("X") / n, 8),

            "region_counts_json":
                encode(dict(region_counts)),

            "missing_regions_json":
                encode(missing_regions),

            "sequence_identity_classifier":
                "HEURISTIC_EVIDENCE_ONLY",

            "training_eligible": "FALSE",
        }

    domain_sequence_evidence[did] = evidence_id
    sequence_groups[evidence_id].append(did)

print(
    "IMGT_EVIDENCE_RECONSTRUCTION: PASS"
)

print(
    "UNIQUE_NUMBERED_SEQUENCE_EVIDENCE:",
    len(sequence_cache)
)

# ============================================================
# 4. Entity description and organism evidence
# ============================================================

VHH_PATTERN = re.compile(
    r"\b(?:nanobodies|nanobody|vhh|"
    r"camelid single[- ]domain antibody)\b",
    re.I
)

SDA_PATTERN = re.compile(
    r"\b(?:single[- ]domain antibod(?:y|ies)|"
    r"sdab|single[- ]domain vh|"
    r"isolated vh domain|"
    r"engineered vh|human vh domain)\b",
    re.I
)

CONVENTIONAL_PATTERN = re.compile(
    r"\b(?:conventional antibody|"
    r"conventional vh|"
    r"conventional heavy[- ]chain "
    r"variable domain)\b",
    re.I
)

ENGINEERED_PATTERN = re.compile(
    r"\b(?:humanized|humanised|"
    r"engineered|synthetic|"
    r"chimeric|mutant|"
    r"fusion|tandem|bispecific|"
    r"multivalent)\b",
    re.I
)

CAMELID_PATTERN = re.compile(
    r"\b(?:camelidae|camelus|"
    r"vicugna|lama|"
    r"alpaca|llama|camel|"
    r"dromedary|guanaco|vicuna|vicuña)\b",
    re.I
)

# Explicit biological-source fields only.
# Do not interpret expression-host fields as
# source organism evidence.

SOURCE_ORGANISM_FIELDS = {
    "pdbx_gene_src_scientific_name",
    "pdbx_gene_src_ncbi_taxonomy_id",
    "pdbx_organism_scientific",
    "pdbx_ncbi_taxonomy_id",
    "gene_src_common_name",
    "organism_scientific",
    "organism_common_name",
    "gene_src_scientific_name",
}

HOST_FIELDS = {
    "pdbx_host_org_scientific_name",
    "pdbx_host_org_ncbi_taxonomy_id",
    "host_org_common_name",
    "host_org_scientific_name",
}

KNOWN_CAMELID_TAXIDS = {
    "9835",  # Camelus dromedarius
    "9837",  # Camelus bactrianus
    "9844",  # Lama glama
    "30538", # Vicugna pacos
}


def walk_json(obj, prefix=""):

    if isinstance(obj, dict):

        for k, v in obj.items():

            path = (
                f"{prefix}.{k}"
                if prefix else str(k)
            )

            yield from walk_json(v, path)

    elif isinstance(obj, list):

        for i, v in enumerate(obj):

            yield from walk_json(
                v, f"{prefix}[{i}]"
            )

    elif obj is not None:

        yield prefix, str(obj)


def field_name(path):

    return (
        path.split(".")[-1]
        .split("[")[0]
        .lower()
    )


def metadata_evidence(chain):

    description = chain.get(
        "entity_description", ""
    )

    source_raw = chain.get(
        "source_metadata_json", ""
    )

    source_obj = parse_json(source_raw)

    source_organisms = []
    expression_hosts = []
    unclassified_metadata = []

    for path, value in walk_json(source_obj):

        if value.strip() in {
            "", ".", "?", "None"
        }:
            continue

        name = field_name(path)
        low_path = path.lower()

        evidence = {
            "path": path,
            "value": value
        }

        if (
            name in HOST_FIELDS
            or "host_org" in low_path
            or "expression_host" in low_path
        ):

            expression_hosts.append(evidence)

        elif (
            name in SOURCE_ORGANISM_FIELDS
            and "host" not in low_path
        ):

            source_organisms.append(evidence)

        else:

            unclassified_metadata.append(evidence)

    camelid_hits = [
        e for e in source_organisms
        if (
            CAMELID_PATTERN.search(e["value"])
            or e["value"].strip()
            in KNOWN_CAMELID_TAXIDS
        )
    ]

    return {
        "entity_description": description,

        "explicit_vhh_annotation":
            flag(VHH_PATTERN.search(description)),

        "explicit_sda_annotation":
            flag(SDA_PATTERN.search(description)),

        "explicit_conventional_vh_annotation":
            flag(
                CONVENTIONAL_PATTERN.search(
                    description
                )
            ),

        "engineered_construct_annotation":
            flag(
                ENGINEERED_PATTERN.search(
                    description
                )
            ),

        "camelid_description_annotation":
            flag(
                CAMELID_PATTERN.search(
                    description
                )
            ),

        "camelid_source_organism_evidence":
            flag(camelid_hits),

        "source_organism_metadata_available":
            flag(source_organisms),

        "source_metadata_json_parse_status":
            (
                "PARSED"
                if source_obj is not None
                else "UNAVAILABLE_OR_UNPARSED"
            ),

        "source_organism_evidence_json":
            encode(source_organisms),

        "camelid_source_evidence_json":
            encode(camelid_hits),

        "expression_host_evidence_json":
            encode(expression_hosts),

        "unclassified_source_metadata_json":
            encode(unclassified_metadata),

        "original_source_metadata_json":
            source_raw,
    }


metadata_cache = {}

for did, d in domains.items():

    ck = chain_key(d)

    if ck not in metadata_cache:

        metadata_cache[ck] = metadata_evidence(
            chains[ck]
        )

print(
    "ENTITY_METADATA_EXTRACTION: COMPLETE"
)

# ============================================================
# 5. Physical chain architecture
# ============================================================

def architecture_evidence(d):

    ck = chain_key(d)
    same_chain = chain_domains[ck]
    same_pdb = pdb_domains[ck[0]]

    heavy_count = sum(
        x["chain_type"] == "H"
        for x in same_chain
    )

    light_count = sum(
        x["chain_type"] in {"L", "K"}
        for x in same_chain
    )

    other_chain_light = [
        x["physical_domain_id"]
        for x in same_pdb
        if (
            x["chain_type"] in {"L", "K"}
            and chain_key(x) != ck
        )
    ]

    full_length = int(
        chains[ck]["position_count"]
    )

    if heavy_count > 1 and light_count:

        architecture = (
            "MULTI_HEAVY_WITH_LIGHT_DOMAIN"
        )

    elif heavy_count > 1:

        architecture = "MULTI_HEAVY_DOMAIN"

    elif heavy_count == 1 and light_count:

        architecture = (
            "HEAVY_LIGHT_SAME_CHAIN"
        )

    elif heavy_count == 1:

        architecture = "SINGLE_DETECTED_HEAVY"

    else:

        architecture = "NO_DETECTED_HEAVY"

    return {
        "chain_architecture": architecture,

        "full_polymer_length": full_length,

        "same_chain_heavy_domain_count":
            heavy_count,

        "same_chain_light_domain_count":
            light_count,

        "same_chain_domain_count":
            len(same_chain),

        "other_chain_detected_light_count":
            len(other_chain_light),

        "other_chain_detected_light_ids_json":
            encode(other_chain_light),

        "domain_fraction_of_polymer":
            round(
                int(d["domain_length"])
                / full_length,
                8
            ),

        "architecture_review_required":
            flag(
                light_count > 0
                and heavy_count > 0
            ),

        # Existing numbering was not performed
        # on every protein chain in the PDB.
        "whole_pdb_light_chain_screen_complete":
            "FALSE",

        "biological_vh_vl_pairing_verified":
            "FALSE",
    }

# ============================================================
# 6. Conflict-aware identity adjudication
# ============================================================

def adjudicate(d, seq, meta, arch, linked):

    flags = []
    reasons = []

    explicit_vhh = yes(
        meta["explicit_vhh_annotation"]
    )

    explicit_sda = yes(
        meta["explicit_sda_annotation"]
    )

    explicit_vh = yes(
        meta["explicit_conventional_vh_annotation"]
    )

    camelid = yes(
        meta["camelid_source_organism_evidence"]
    )

    strong_vhh = yes(
        seq["strong_vhh_fr2_evidence"]
    )

    strong_vh = yes(
        seq["strong_vh_fr2_evidence"]
    )

    mixed_arch = yes(
        arch["architecture_review_required"]
    )

    engineered = yes(
        meta["engineered_construct_annotation"]
    )

    if explicit_vhh:
        reasons.append("EXPLICIT_VHH_ANNOTATION")

    if explicit_sda:
        reasons.append("EXPLICIT_SDA_ANNOTATION")

    if explicit_vh:
        reasons.append(
            "EXPLICIT_CONVENTIONAL_VH_ANNOTATION"
        )

    if camelid:
        reasons.append("CAMELID_SOURCE_ORGANISM")

    if strong_vhh:
        reasons.append("VHH_FR2_HALLMARK_GE_3")

    if strong_vh:
        reasons.append("VH_FR2_HALLMARK_GE_3")

    if linked:
        reasons.append("NANOBODY_SOURCE_LINK")

    if engineered:
        flags.append("ENGINEERED_CONSTRUCT")

    if mixed_arch:
        flags.append(
            "SAME_CHAIN_HEAVY_LIGHT_CONTEXT"
        )

    if arch["same_chain_heavy_domain_count"] > 1:
        flags.append("MULTI_HEAVY_DOMAIN_CONTEXT")

    if arch["other_chain_detected_light_count"]:
        flags.append(
            "OTHER_CHAIN_LIGHT_DOMAIN_CONTEXT"
        )

    if seq["known_hallmark_position_count"] < 4:
        flags.append("INCOMPLETE_FR2_EVIDENCE")

    if seq["domain_x_count"]:
        flags.append("UNKNOWN_DOMAIN_RESIDUES")

    if parse_json(seq["missing_regions_json"]):
        flags.append("MISSING_IMGT_REGIONS")

    if not yes(
        meta["source_organism_metadata_available"]
    ):
        flags.append(
            "SOURCE_ORGANISM_METADATA_UNAVAILABLE"
        )

    if explicit_vhh and strong_vh:
        flags.append(
            "VHH_ANNOTATION_VH_LIKE_FR2"
        )

    if explicit_vh and strong_vhh:
        flags.append(
            "VH_ANNOTATION_VHH_LIKE_FR2"
        )

    if d["chain_type"] != "H":

        status = "NON_HEAVY_DOMAIN"

    elif not linked:

        status = "HOLD_NO_SOURCE_LINK"

    elif explicit_vhh and explicit_vh:

        status = "HOLD_IDENTITY_CONFLICT"

        flags.append(
            "CONFLICTING_EXPLICIT_ANNOTATIONS"
        )

    elif explicit_vh and strong_vhh:

        status = "HOLD_IDENTITY_CONFLICT"

    elif explicit_vhh:

        if camelid or strong_vhh:

            status = "VHH_STRONGLY_SUPPORTED"

        else:

            status = "VHH_SUPPORTED"

    elif explicit_vh and strong_vh:

        status = "CONVENTIONAL_VH_SUPPORTED"

        flags.append(
            "SOURCE_ANNOTATION_IDENTITY_DISAGREEMENT"
        )

    elif explicit_vh:

        status = "VH_VHH_AMBIGUOUS"

        flags.append(
            "CONVENTIONAL_VH_REQUIRES_REVIEW"
        )

    elif camelid and strong_vhh:

        status = "VHH_SUPPORTED"

    elif explicit_sda:

        status = "ENGINEERED_SDA_REVIEW"

    elif strong_vhh:

        status = "VHH_SEQUENCE_SUPPORTED_REVIEW"

    else:

        status = "VH_VHH_AMBIGUOUS"

    # Architecture is not an automatic exclusion.
    # Mixed H/L context is routed to review.

    if status in SUPPORTED_STATUSES:

        if mixed_arch:

            route = "ARCHITECTURE_REVIEW"

        elif explicit_vhh and strong_vh:

            route = "IDENTITY_REVIEW"

        else:

            route = "PRIMARY_STRUCTURAL_QC"

    elif status in {
        "VHH_SEQUENCE_SUPPORTED_REVIEW",
        "ENGINEERED_SDA_REVIEW",
        "VH_VHH_AMBIGUOUS",
    }:

        route = "IDENTITY_REVIEW"

    elif status == "CONVENTIONAL_VH_SUPPORTED":

        route = "NON_VHH_REVIEW"

    else:

        route = "HOLD"

    return {
        "vhh_identity_status": status,

        "vhh_identity_supported":
            flag(status in SUPPORTED_STATUSES),

        "identity_evidence_reasons_json":
            encode(sorted(set(reasons))),

        "identity_review_flags_json":
            encode(sorted(set(flags))),

        "next_stage_route": route,

        "identity_adjudication_method":
            "RULE_BASED_PROVISIONAL_V1",

        "biological_vhh_identity_verified":
            "FALSE",

        "structural_qc_status": "PENDING",

        "biological_partner_status": "PENDING",

        "training_eligible": "FALSE",
    }

# ============================================================
# 7. Build domain identity registry
# ============================================================

identity_registry = []

for did, d in sorted(domains.items()):

    eid = domain_sequence_evidence[did]
    seq = sequence_cache[eid]
    meta = metadata_cache[chain_key(d)]
    arch = architecture_evidence(d)
    linked = domain_sources[did]

    result = adjudicate(
        d, seq, meta, arch, linked
    )

    dataset_counts = Counter(
        r["source_dataset"]
        for r in linked
    )

    row = {
        **d,
        **seq,
        **meta,
        **arch,

        "linked_source_record_count":
            len(linked),

        "linked_source_dataset_counts_json":
            encode(dict(dataset_counts)),

        "source_annotation_supported":
            flag(linked),

        "cross_dataset_annotation":
            flag(len(dataset_counts) > 1),

        "cross_dataset_independence_verified":
            "FALSE",

        **result,
    }

    identity_registry.append(row)

identity_index = unique_index(
    identity_registry,
    lambda r: r["physical_domain_id"]
)

print("DOMAIN_IDENTITY_ADJUDICATION: COMPLETE")

# ============================================================
# 8. Propagate identity to source records
# ============================================================

source_identity_registry = []

for k, source in sources.items():

    did = source["physical_domain_id"]

    if did:

        require(
            did in identity_index,
            f"Missing identity domain: {did}"
        )

        d = identity_index[did]

        identity_status = d["vhh_identity_status"]
        identity_supported = d["vhh_identity_supported"]
        route = d["next_stage_route"]
        evidence_id = d["identity_sequence_evidence_id"]

    else:

        identity_status = "HOLD_NO_SOURCE_LINK"
        identity_supported = "FALSE"
        route = "HOLD"
        evidence_id = ""

    source_identity_registry.append({
        **source,

        "identity_sequence_evidence_id":
            evidence_id,

        "vhh_identity_status":
            identity_status,

        "vhh_identity_supported":
            identity_supported,

        "next_stage_route": route,

        "structural_qc_status": "PENDING",

        "biological_partner_status": "PENDING",

        "training_eligible": "FALSE",
    })

# ============================================================
# 9. Sequence-level identity consistency review
# ============================================================

sequence_identity_registry = []

sequence_context_disagreements = []

for eid, seq in sorted(sequence_cache.items()):

    dids = sequence_groups[eid]

    linked_dids = [
        did for did in dids
        if did in supported_domains
    ]

    status_counts = Counter(
        identity_index[did]["vhh_identity_status"]
        for did in linked_dids
    )

    route_counts = Counter(
        identity_index[did]["next_stage_route"]
        for did in linked_dids
    )

    sequence_row = {
        **seq,

        "physical_domain_count":
            len(dids),

        "supported_physical_domain_count":
            len(linked_dids),

        "physical_domain_ids_json":
            encode(sorted(dids)),

        "identity_status_counts_json":
            encode(dict(status_counts)),

        "identity_route_counts_json":
            encode(dict(route_counts)),

        "physical_context_status_disagreement":
            flag(len(status_counts) > 1),

        "identity_support_and_conventional_vh":
            flag(
                bool(
                    SUPPORTED_STATUSES
                    & set(status_counts)
                )
                and "CONVENTIONAL_VH_SUPPORTED"
                in status_counts
            ),

        "training_eligible": "FALSE",
    }

    sequence_identity_registry.append(sequence_row)

    if len(status_counts) > 1:

        sequence_context_disagreements.append(
            sequence_row
        )

# ============================================================
# 10. Route domains for downstream QC
# ============================================================

primary_qc = [
    r for r in identity_registry
    if r["next_stage_route"]
    == "PRIMARY_STRUCTURAL_QC"
]

identity_review = [
    r for r in identity_registry
    if r["next_stage_route"] in {
        "IDENTITY_REVIEW",
        "ARCHITECTURE_REVIEW",
        "NON_VHH_REVIEW",
    }
]

hold_domains = [
    r for r in identity_registry
    if r["next_stage_route"] == "HOLD"
]

# Geometry QC is independent of identity certainty.
# Preserve all linked heavy domains as candidates.

all_linked_heavy_qc = [
    r for r in identity_registry
    if (
        r["chain_type"] == "H"
        and r["physical_domain_id"]
        in supported_domains
    )
]

# ============================================================
# 11. Final consistency validation
# ============================================================

require(
    len(identity_registry) == 3469,
    "Physical domain registry loss"
)

require(
    len(source_identity_registry) == 5819,
    "Source registry loss"
)

require(
    len(all_linked_heavy_qc) == 3457,
    "Linked heavy QC candidate loss"
)

require(
    len(primary_qc)
    + len(identity_review)
    + len(hold_domains) == 3469,
    "Identity routing partition mismatch"
)

require(
    sum(
        int(r["linked_source_record_count"])
        for r in identity_registry
    ) == 5734,
    "Source linkage loss"
)

require(
    sum(
        int(r["physical_domain_count"])
        for r in sequence_identity_registry
    ) == 3469,
    "Sequence evidence partition mismatch"
)

require(
    all(
        r["chain_type"] == "H"
        and r["physical_domain_id"]
        in supported_domains
        and yes(r["vhh_identity_supported"])
        for r in primary_qc
    ),
    "Invalid primary QC routing"
)

require(
    all(
        not yes(r["vhh_identity_supported"])
        for r in identity_registry
        if r["chain_type"] != "H"
    ),
    "Non-heavy domain promoted to VHH"
)

require(
    all(
        r["training_eligible"] == "FALSE"
        for r in identity_registry
        + source_identity_registry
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
# 12. Save registries
# ============================================================

OUT.mkdir(parents=True, exist_ok=True)

manifest = {}


def save(name, data, fields=None):

    path = OUT / name
    temp = OUT / (name + ".tmp")

    if fields is None:

        require(
            bool(data),
            f"Missing output schema: {name}"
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


domain_fields = list(identity_registry[0])
sequence_fields = list(sequence_identity_registry[0])

save(
    "physical_domain_identity_registry.csv",
    identity_registry
)

save(
    "source_identity_registry.csv",
    source_identity_registry
)

save(
    "sequence_identity_evidence.csv",
    sequence_identity_registry
)

save(
    "primary_structural_qc_candidates.csv",
    primary_qc,
    domain_fields
)

save(
    "all_linked_heavy_qc_candidates.csv",
    all_linked_heavy_qc,
    domain_fields
)

save(
    "identity_review_registry.csv",
    identity_review,
    domain_fields
)

save(
    "identity_hold_registry.csv",
    hold_domains,
    domain_fields
)

save(
    "sequence_context_disagreements.csv",
    sequence_context_disagreements,
    sequence_fields
)

# ============================================================
# 13. Summary
# ============================================================

supported_rows = [
    identity_index[did]
    for did in sorted(supported_domains)
]


def count_field(records, field):

    return dict(Counter(
        str(r[field]) for r in records
    ))


def count_true(records, field):

    return sum(
        yes(r[field]) for r in records
    )


dataset_identity_counts = defaultdict(Counter)

for r in source_identity_registry:

    dataset_identity_counts[
        r["source_dataset"]
    ][r["vhh_identity_status"]] += 1

fr2_patterns = Counter(
    "|".join(
        r[f"imgt_{p}"] or "-"
        for p in (42, 49, 50, 52)
    )
    for r in supported_rows
)

supported_sequence_rows = [
    r for r in sequence_identity_registry
    if r["supported_physical_domain_count"] > 0
]

summary = {
    "physical_domain_count": len(domains),

    "heavy_domain_count": 3464,

    "supported_physical_domain_count":
        len(supported_domains),

    "source_record_count": len(sources),

    "source_domain_link_count": len(links),

    "unique_supported_exact_sequences": 1073,

    "unique_numbered_sequence_evidence_count":
        len(sequence_cache),

    "supported_numbered_sequence_evidence_count":
        len(supported_sequence_rows),

    "all_domain_identity_status_counts":
        count_field(
            identity_registry,
            "vhh_identity_status"
        ),

    "supported_domain_identity_status_counts":
        count_field(
            supported_rows,
            "vhh_identity_status"
        ),

    "source_identity_status_counts":
        count_field(
            source_identity_registry,
            "vhh_identity_status"
        ),

    "source_identity_status_by_dataset": {
        dataset: dict(counts)
        for dataset, counts
        in dataset_identity_counts.items()
    },

    "vhh_identity_supported_domains":
        count_true(
            supported_rows,
            "vhh_identity_supported"
        ),

    "explicit_vhh_annotation_domains":
        count_true(
            supported_rows,
            "explicit_vhh_annotation"
        ),

    "explicit_sda_annotation_domains":
        count_true(
            supported_rows,
            "explicit_sda_annotation"
        ),

    "explicit_conventional_vh_domains":
        count_true(
            supported_rows,
            "explicit_conventional_vh_annotation"
        ),

    "camelid_source_evidence_domains":
        count_true(
            supported_rows,
            "camelid_source_organism_evidence"
        ),

    "source_organism_metadata_available_domains":
        count_true(
            supported_rows,
            "source_organism_metadata_available"
        ),

    "source_metadata_parse_status_counts":
        count_field(
            supported_rows,
            "source_metadata_json_parse_status"
        ),

    "vhh_hallmark_count_distribution":
        count_field(
            supported_rows,
            "vhh_hallmark_count"
        ),

    "vh_hallmark_count_distribution":
        count_field(
            supported_rows,
            "vh_hallmark_count"
        ),

    "known_hallmark_position_distribution":
        count_field(
            supported_rows,
            "known_hallmark_position_count"
        ),

    "unique_numbered_sequence_vhh_hallmark_distribution":
        count_field(
            supported_sequence_rows,
            "vhh_hallmark_count"
        ),

    "top_20_fr2_patterns":
        dict(fr2_patterns.most_common(20)),

    "chain_architecture_counts":
        count_field(
            supported_rows,
            "chain_architecture"
        ),

    "identity_review_flag_counts":
        dict(Counter(
            f
            for r in supported_rows
            for f in json.loads(
                r["identity_review_flags_json"]
            )
        )),

    "next_stage_route_counts":
        count_field(
            identity_registry,
            "next_stage_route"
        ),

    "primary_structural_qc_candidates":
        len(primary_qc),

    "all_linked_heavy_qc_candidates":
        len(all_linked_heavy_qc),

    "identity_review_domains":
        len(identity_review),

    "identity_hold_domains":
        len(hold_domains),

    "sequence_context_disagreement_groups":
        len(sequence_context_disagreements),

    "sequence_support_vs_conventional_vh_groups":
        count_true(
            sequence_identity_registry,
            "identity_support_and_conventional_vh"
        ),

    "identity_policy": {
        "version": "RULE_BASED_PROVISIONAL_V1",
        "strong_vhh_hallmark_threshold": 3,
        "strong_vh_hallmark_threshold": 3,
        "hallmark_only_final_approval": False,
        "source_annotation_only_final_approval": False,
        "camelid_only_final_approval": False,
        "cross_dataset_independence_assumed": False,
        "missing_metadata_is_negative_evidence": False,
        "light_chain_presence_auto_exclusion": False,
        "cdr3_length_hard_filter": False,
        "unknown_residue_hard_filter": False,
    },

    "whole_pdb_light_chain_screen_complete":
        False,

    "biological_vh_vl_pairing_verified":
        False,

    "identity_rules_externally_calibrated":
        False,

    "biological_vhh_identity_independently_verified":
        False,

    "source_records_dropped": 0,
    "physical_domains_dropped": 0,

    "source_domain_links_modified": False,
    "residue_mapping_modified": False,
    "domain_boundaries_modified": False,

    "anarcii_numbering_repeated": False,
    "additional_alignment_performed": False,

    "existing_registry_modified": False,
    "input_unchanged": True,

    "structural_qc_completed": False,
    "biological_partner_adjudicated": False,

    "training_approved_count": 0,

    "input_hashes": {
        str(p): h
        for p, h in input_hashes.items()
    },

    "output_files": manifest,

    "elapsed_seconds":
        round(time.perf_counter() - START, 3),
}

path = OUT / "vhh_identity_summary.json"
temp = OUT / (path.name + ".tmp")

with temp.open("w") as f:
    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False
    )

temp.replace(path)

# ============================================================
# 14. Targeted examples
# ============================================================

print("\n===== TARGETED IDENTITY RESULTS =====")

for r in identity_registry:

    if r["pdb_id"] in {
        "10ne",
        "21tw",
        "8xld",
        "8fis",
        "8h3m",
        "6ysq",
        "4gft",
        "5wb2",
    }:

        print(encode({
            field: r[field]
            for field in (
                "physical_domain_id",
                "pdb_id",
                "label_asym_id",
                "chain_type",
                "entity_description",
                "linked_source_record_count",
                "imgt_42",
                "imgt_49",
                "imgt_50",
                "imgt_52",
                "vhh_hallmark_count",
                "vh_hallmark_count",
                "camelid_source_organism_evidence",
                "chain_architecture",
                "vhh_identity_status",
                "identity_review_flags_json",
                "next_stage_route",
            )
        }))

print("\n===== VHH IDENTITY SUMMARY =====")

print(json.dumps(
    summary,
    indent=2,
    ensure_ascii=False
))

print("\nVHH_IDENTITY_ADJUDICATION_COMPLETE")
