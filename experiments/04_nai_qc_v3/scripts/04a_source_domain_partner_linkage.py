#!/usr/bin/env python3

import os
import csv
import json
import hashlib
import time

from pathlib import Path
from collections import Counter, defaultdict

START = time.time()

REG = Path(os.environ["REG"])
DOMAIN = Path(os.environ["DOMAIN"])
INTEGRATED = Path(os.environ["INTEGRATED"])
IDENTITY = Path(os.environ["IDENTITY"])
QC = Path(os.environ["QC"])
CORR = Path(os.environ["CORR"])
OUT = Path(os.environ["PARTNER_A"])

OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. Input files and pinned hashes
# ============================================================

INPUTS = {
    "source": (
        INTEGRATED / "integrated_source_domain_registry.csv",
        "ed6e810f48a6277b98f57db588f965f2947d2ec621911741ac5de845cd2bf560",
    ),
    "links": (
        INTEGRATED / "source_domain_links.csv",
        "550c1fbbd33546ca16ed1a7ab591a3697d6f1ff85fe6224194f6e3a4e495771b",
    ),
    "physical": (
        INTEGRATED / "integrated_physical_domain_registry.csv",
        "bbbb4f7171a204839ca2ed838fc8ef3d3d250a06855f66fca51696ce4e4f0716",
    ),
    "identity": (
        IDENTITY / "physical_domain_identity_registry.csv",
        "c859c2b8f2b18ecc5332fa2e62dd739ddf88969344e34f277076e4dc72dad04c",
    ),
    "structural": (
        QC / "domain_structural_qc_registry.csv",
        "8c99ba8e517b08b5e5139991c41d55c16b461374aeac33190f84b4d4ae1a6318",
    ),
    "correction_summary": (
        CORR / "geometry_correction_summary.json",
        "413f349637b68c544bbb899bd8aad15358d02d2e675ce44c0022cda0d4576571",
    ),
    "structure": (
        REG / "00f_structure_registry.csv",
        "413c2932e8bb05fc51ef797acf78aafdaf942cc62aac76ae59067e48324a12c2",
    ),
    "chain": (
        DOMAIN / "02a_chain_resolution" /
        "02a_source_chain_resolution.csv",
        None,
    ),
    "chain_summary": (
        DOMAIN / "02a_chain_resolution" /
        "02a_chain_resolution_summary.json",
        "119d7d97316207e3b232d3a1b9c293d8a1dcde346d4cc38c60230636ff70b039",
    ),
}


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def clean(value):
    value = str(value or "").strip()
    return "" if value in {".", "?"} else value


def read_csv(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames, path
        return list(reader)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


input_hashes = {}

for name, (path, expected) in INPUTS.items():

    assert path.is_file(), ("MISSING_INPUT", name, str(path))

    actual = sha256(path)

    if expected is not None:
        assert actual == expected, (
            "PINNED_HASH_MISMATCH",
            name,
            actual,
            expected,
        )

    input_hashes[name] = actual

    print(
        "INPUT_HASH",
        name,
        "PINNED_PASS" if expected else "RECORDED",
        actual,
    )


# Recover chain-registry hash from the pinned summary
# when its provenance is explicitly available.

chain_summary = read_json(INPUTS["chain_summary"][0])

def find_named_hashes(obj, filename):

    matches = set()

    if isinstance(obj, dict):

        for key, value in obj.items():

            if Path(str(key)).name == filename:

                if isinstance(value, str) and len(value) == 64:
                    matches.add(value)

                elif isinstance(value, dict):
                    for tag in ("sha256", "file_sha256"):
                        candidate = value.get(tag)
                        if isinstance(candidate, str) and len(candidate) == 64:
                            matches.add(candidate)

            matches.update(find_named_hashes(value, filename))

    elif isinstance(obj, list):

        for value in obj:
            matches.update(find_named_hashes(value, filename))

    return matches


chain_expected = find_named_hashes(
    chain_summary,
    INPUTS["chain"][0].name,
)

assert len(chain_expected) <= 1, (
    "AMBIGUOUS_CHAIN_HASH",
    chain_expected,
)

if chain_expected:

    assert input_hashes["chain"] in chain_expected

    chain_hash_status = "VERIFIED_AGAINST_PINNED_SUMMARY"

else:

    chain_hash_status = "CURRENT_HASH_RECORDED_ONLY"

print("CHAIN_HASH_STATUS:", chain_hash_status)


# ============================================================
# 2. Load registries
# ============================================================

data = {}

for name, (path, _) in INPUTS.items():

    if path.suffix == ".csv":

        data[name] = read_csv(path)

        print("LOADED", name, len(data[name]))


expected_counts = {
    "source": 5819,
    "links": 5734,
    "physical": 3469,
    "identity": 3469,
    "structural": 3457,
    "structure": 1930,
    "chain": 5819,
}

for name, expected in expected_counts.items():

    assert len(data[name]) == expected, (
        "ROW_COUNT_MISMATCH",
        name,
        len(data[name]),
        expected,
    )


correction = read_json(
    INPUTS["correction_summary"][0]
)

assert correction["stage"] == "V3-03C"
assert correction["final_consistency_pass"] is True
assert correction["input_integrity_pass"] is True
assert correction["counts"]["domains"] == 3457
assert correction["training_eligible_count"] == 0


# ============================================================
# 3. Explicit schema resolution
# ============================================================

def resolve_column(rows, aliases, semantic):

    assert rows, ("EMPTY_TABLE", semantic)

    columns = set(rows[0])

    # V3 record identifiers and original source identifiers
    # are distinct namespaces, not equivalent aliases.
    if semantic.endswith(".record_id"):
        if "v3_source_record_id" in columns:
            print(
                "EXPLICIT_SCHEMA_SELECTION",
                semantic,
                "v3_source_record_id",
            )
            return "v3_source_record_id"

    found = [name for name in aliases if name in columns]

    if not found:

        raise RuntimeError(
            f"SCHEMA_UNRESOLVED: {semantic}\n"
            f"EXPECTED_ALIASES: {aliases}\n"
            f"ACTUAL_COLUMNS: {list(rows[0])}"
        )

    if len(found) > 1:

        for row in rows:

            values = {clean(row[name]) for name in found}

            if len(values) > 1:

                raise RuntimeError(
                    f"SCHEMA_AMBIGUOUS: {semantic}: {found}"
                )

    return found[0]


SOURCE_ID = (
    "v3_source_record_id",
    "source_record_id",
)

SOURCE_DATASET = (
    "source_dataset",
    "dataset",
)

DOMAIN_ID = (
    "physical_domain_id",
)

PDB_ID = (
    "pdb_id",
    "pdb",
)

NB_LABEL = (
    "nb_label_asym_id",
    "nanobody_label_asym_id",
    "resolved_nb_label_asym_id",
    "resolved_nanobody_label_asym_id",
    "nb_resolved_label_asym_id",
    "nanobody_resolved_label_asym_id",
)

AG_LABEL = (
    "ag_label_asym_id",
    "antigen_label_asym_id",
    "resolved_ag_label_asym_id",
    "resolved_antigen_label_asym_id",
    "ag_resolved_label_asym_id",
    "antigen_resolved_label_asym_id",
)


schema = {}

for name in ("source", "links", "chain"):

    rows = data[name]

    schema[name] = {
        "record_id": resolve_column(
            rows, SOURCE_ID, name + ".record_id"
        ),
        "dataset": resolve_column(
            rows, SOURCE_DATASET, name + ".dataset"
        ),
        "pdb": resolve_column(
            rows, PDB_ID, name + ".pdb"
        ),
    }


schema["links"]["domain"] = resolve_column(
    data["links"], DOMAIN_ID, "links.domain"
)

schema["chain"]["nb"] = resolve_column(
    data["chain"], NB_LABEL, "chain.nb"
)

schema["chain"]["ag"] = resolve_column(
    data["chain"], AG_LABEL, "chain.ag"
)


for name in ("physical", "identity", "structural"):

    schema[name] = {
        "domain": resolve_column(
            data[name], DOMAIN_ID, name + ".domain"
        ),
        "pdb": resolve_column(
            data[name], PDB_ID, name + ".pdb"
        ),
        "chain": resolve_column(
            data[name],
            ("label_asym_id",),
            name + ".chain",
        ),
    }


print("SCHEMA_RESOLUTION: PASS")
print(json.dumps(schema, indent=2))


# ============================================================
# 4. Registry indexing and foreign-key checks
# ============================================================

def source_key(name, row):

    s = schema[name]

    return (
        clean(row[s["dataset"]]),
        clean(row[s["record_id"]]),
    )


def unique_index(rows, key_function, name):

    result = {}

    for row in rows:

        key = key_function(row)

        assert key not in result, (
            "DUPLICATE_KEY", name, key
        )

        result[key] = row

    return result


source_idx = unique_index(
    data["source"],
    lambda r: source_key("source", r),
    "source",
)

chain_idx = unique_index(
    data["chain"],
    lambda r: source_key("chain", r),
    "chain",
)

link_idx = unique_index(
    data["links"],
    lambda r: source_key("links", r),
    "links",
)

domain_indices = {}

for name in ("physical", "identity", "structural"):

    domain_indices[name] = unique_index(
        data[name],
        lambda r: clean(r["physical_domain_id"]),
        name,
    )


physical_idx = domain_indices["physical"]
identity_idx = domain_indices["identity"]
structural_idx = domain_indices["structural"]

structure_idx = unique_index(
    data["structure"],
    lambda r: clean(r["pdb_id"]).lower(),
    "structure",
)


assert set(source_idx) == set(chain_idx)
assert set(link_idx).issubset(source_idx)

assert set(physical_idx) == set(identity_idx)
assert set(structural_idx).issubset(physical_idx)

linked_domains = {
    clean(row[schema["links"]["domain"]])
    for row in link_idx.values()
}

assert linked_domains == set(structural_idx)

print("REGISTRY_FOREIGN_KEYS: PASS")


# ============================================================
# 5. Build source-level partner candidate registry
# ============================================================

counts = Counter()
groups = defaultdict(list)

records = []
hold_records = []

def make_pair_id(pdb, domain, antigen):

    payload = json.dumps(
        [pdb, domain, antigen],
        separators=(",", ":"),
        ensure_ascii=True,
    )

    return "PC_" + hashlib.sha256(
        payload.encode()
    ).hexdigest()[:24]


for key, source in sorted(source_idx.items()):

    chain = chain_idx[key]
    link = link_idx.get(key)

    pdb = clean(
        source[schema["source"]["pdb"]]
    ).lower()

    chain_pdb = clean(
        chain[schema["chain"]["pdb"]]
    ).lower()

    assert pdb == chain_pdb, (
        "SOURCE_CHAIN_PDB_MISMATCH", key
    )

    assert pdb in structure_idx, (
        "STRUCTURE_NOT_REGISTERED", pdb
    )

    nb = clean(chain[schema["chain"]["nb"]])
    ag = clean(chain[schema["chain"]["ag"]])

    did = ""
    domain_row = {}
    identity_row = {}
    qc_row = {}

    flags = []

    if not nb:
        flags.append("NB_CHAIN_UNRESOLVED")

    if not ag:
        flags.append("AG_CHAIN_UNRESOLVED")

    if nb and ag and nb == ag:
        flags.append("SAME_PHYSICAL_CHAIN_REVIEW")

    if link is None:

        flags.append("DOMAIN_LINK_UNRESOLVED")

    else:

        did = clean(link[schema["links"]["domain"]])

        assert did in physical_idx, (
            "DOMAIN_NOT_REGISTERED", key, did
        )

        domain_row = physical_idx[did]
        identity_row = identity_idx[did]
        qc_row = structural_idx[did]

        link_pdb = clean(
            link[schema["links"]["pdb"]]
        ).lower()

        assert link_pdb == pdb, (
            "LINK_PDB_MISMATCH", key
        )

        for name, row in (
            ("physical", domain_row),
            ("identity", identity_row),
            ("structural", qc_row),
        ):

            s = schema[name]

            assert clean(row[s["pdb"]]).lower() == pdb, (
                "DOMAIN_PDB_MISMATCH", name, key, did
            )

            if nb and clean(row[s["chain"]]) != nb:

                flags.append(
                    "DOMAIN_CHAIN_MISMATCH_" + name.upper()
                )

    pair_id = ""

    if not flags:

        pair_id = make_pair_id(pdb, did, ag)

        status = "LINKED_PARTNER_CANDIDATE"

    else:

        status = "HOLD_PARTNER_LINKAGE"

    record = {
        "source_dataset": key[0],
        "v3_source_record_id": key[1],
        "pdb_id": pdb,
        "physical_domain_id": did,
        "nb_label_asym_id": nb,
        "ag_label_asym_id": ag,
        "physical_pair_candidate_id": pair_id,
        "partner_linkage_status": status,
        "linkage_review_flags_json": json.dumps(flags),
        "vhh_identity_status": clean(
            identity_row.get("vhh_identity_status")
        ),
        "identity_next_stage_route": clean(
            qc_row.get("identity_next_stage_route")
        ),
        "structural_qc_status": clean(
            qc_row.get("structural_qc_status")
        ),
        "ca_available_fraction": clean(
            qc_row.get("ca_available_fraction")
        ),
        "backbone_frame_valid_fraction": clean(
            qc_row.get("backbone_frame_valid_fraction")
        ),
        "selected_model": clean(
            qc_row.get("selected_model")
        ),
        "source_annotation_validated": "FALSE",
        "antigen_identity_validated": "FALSE",
        "biological_assembly_validated": "FALSE",
        "physical_interaction_validated": "FALSE",
        "biological_partner_validated": "FALSE",
        "training_eligible": "FALSE",
    }

    records.append(record)

    counts[status] += 1

    for flag in flags:
        counts["FLAG_" + flag] += 1

    if pair_id:

        groups[pair_id].append(record)

    else:

        hold_records.append(record)


# ============================================================
# 6. Group physical pair candidates
# ============================================================

pair_records = []

domain_partners = defaultdict(set)
chain_domains = defaultdict(set)

for pair_id, members in sorted(groups.items()):

    pair_keys = {
        (
            r["pdb_id"],
            r["physical_domain_id"],
            r["nb_label_asym_id"],
            r["ag_label_asym_id"],
        )
        for r in members
    }

    assert len(pair_keys) == 1, (
        "PAIR_GROUP_CONFLICT", pair_id
    )

    pdb, did, nb, ag = next(iter(pair_keys))

    datasets = sorted({
        r["source_dataset"] for r in members
    })

    domain_partners[did].add(ag)
    chain_domains[(pdb, nb)].add(did)

    first = members[0]

    pair_records.append({
        "physical_pair_candidate_id": pair_id,
        "pdb_id": pdb,
        "physical_domain_id": did,
        "nb_label_asym_id": nb,
        "ag_label_asym_id": ag,
        "source_record_count": len(members),
        "source_dataset_count": len(datasets),
        "source_datasets_json": json.dumps(datasets),
        "source_records_json": json.dumps([
            [
                r["source_dataset"],
                r["v3_source_record_id"],
            ]
            for r in members
        ]),
        "cross_dataset_support": (
            "TRUE" if len(datasets) > 1 else "FALSE"
        ),
        "vhh_identity_status": first["vhh_identity_status"],
        "structural_qc_status": first["structural_qc_status"],
        "selected_model": first["selected_model"],
        "partner_linkage_status": "LINKED_PARTNER_CANDIDATE",
        "biological_partner_validated": "FALSE",
        "training_eligible": "FALSE",
    })


# ============================================================
# 7. Multi-partner and multi-domain evidence
# ============================================================

multi_partner_records = []

for did, antigens in sorted(domain_partners.items()):

    if len(antigens) > 1:

        multi_partner_records.append({
            "physical_domain_id": did,
            "antigen_chain_count": len(antigens),
            "antigen_label_asym_ids_json": json.dumps(
                sorted(antigens)
            ),
            "biological_partner_validated": "FALSE",
            "training_eligible": "FALSE",
        })


multi_domain_records = []

for (pdb, nb), domains in sorted(chain_domains.items()):

    if len(domains) > 1:

        multi_domain_records.append({
            "pdb_id": pdb,
            "nb_label_asym_id": nb,
            "linked_domain_count": len(domains),
            "physical_domain_ids_json": json.dumps(
                sorted(domains)
            ),
            "biological_partner_validated": "FALSE",
            "training_eligible": "FALSE",
        })


# ============================================================
# 8. Final consistency checks
# ============================================================

assert len(records) == len(source_idx)

assert len(records) == (
    counts["LINKED_PARTNER_CANDIDATE"]
    + counts["HOLD_PARTNER_LINKAGE"]
)

assert len(hold_records) == counts["HOLD_PARTNER_LINKAGE"]

assert sum(
    r["source_record_count"] for r in pair_records
) == counts["LINKED_PARTNER_CANDIDATE"]

assert len(pair_records) == len(groups)

assert len({
    r["physical_pair_candidate_id"]
    for r in pair_records
}) == len(pair_records)

assert all(
    r["training_eligible"] == "FALSE"
    for r in records + pair_records
)

for name, (path, _) in INPUTS.items():

    assert sha256(path) == input_hashes[name], (
        "INPUT_CHANGED_DURING_EXECUTION", name
    )


print("FINAL_CONSISTENCY: PASS")
print("INPUT_INTEGRITY: PASS")


# ============================================================
# 9. Export
# ============================================================

source_fields = list(records[0])

pair_fields = [
    "physical_pair_candidate_id",
    "pdb_id",
    "physical_domain_id",
    "nb_label_asym_id",
    "ag_label_asym_id",
    "source_record_count",
    "source_dataset_count",
    "source_datasets_json",
    "source_records_json",
    "cross_dataset_support",
    "vhh_identity_status",
    "structural_qc_status",
    "selected_model",
    "partner_linkage_status",
    "biological_partner_validated",
    "training_eligible",
]

outputs = {
    "source_partner_candidate_registry.csv": (
        records,
        source_fields,
    ),
    "physical_pair_candidate_registry.csv": (
        pair_records,
        pair_fields,
    ),
    "partner_linkage_hold_registry.csv": (
        hold_records,
        source_fields,
    ),
    "multi_antigen_domain_registry.csv": (
        multi_partner_records,
        [
            "physical_domain_id",
            "antigen_chain_count",
            "antigen_label_asym_ids_json",
            "biological_partner_validated",
            "training_eligible",
        ],
    ),
    "multi_domain_chain_registry.csv": (
        multi_domain_records,
        [
            "pdb_id",
            "nb_label_asym_id",
            "linked_domain_count",
            "physical_domain_ids_json",
            "biological_partner_validated",
            "training_eligible",
        ],
    ),
}

output_hashes = {}

for filename, (rows, fields) in outputs.items():

    path = OUT / filename

    write_csv(path, rows, fields)

    output_hashes[filename] = sha256(path)

    print("OUTPUT", filename, len(rows))


summary = {
    "stage": "V3-04A",
    "policy": "SOURCE_DOMAIN_PARTNER_LINKAGE_V1",
    "dataset_role": "NAI_FINE_TUNING_AND_EVALUATION",
    "pretraining_dataset": "PPIRef50K",
    "input_hashes": input_hashes,
    "chain_hash_status": chain_hash_status,
    "resolved_schema": schema,
    "output_hashes": output_hashes,
    "source_record_count": len(records),
    "linked_source_record_count": counts[
        "LINKED_PARTNER_CANDIDATE"
    ],
    "hold_source_record_count": len(hold_records),
    "physical_pair_candidate_count": len(pair_records),
    "unique_linked_domain_count": len(domain_partners),
    "unique_candidate_pdb_count": len({
        r["pdb_id"] for r in pair_records
    }),
    "cross_dataset_pair_count": sum(
        r["cross_dataset_support"] == "TRUE"
        for r in pair_records
    ),
    "multi_antigen_domain_count": len(
        multi_partner_records
    ),
    "multi_domain_chain_count": len(
        multi_domain_records
    ),
    "source_records_per_pair_distribution": dict(
        Counter(
            r["source_record_count"]
            for r in pair_records
        )
    ),
    "source_dataset_counts": dict(
        Counter(r["source_dataset"] for r in records)
    ),
    "linkage_counts": dict(counts),
    "source_records_removed": 0,
    "coordinates_modified": False,
    "domain_boundaries_modified": False,
    "source_labels_modified": False,
    "source_annotation_validated": False,
    "antigen_identity_validated": False,
    "biological_assembly_validated": False,
    "physical_interaction_validated": False,
    "biological_partner_validated_count": 0,
    "training_eligible_count": 0,
    "final_consistency_pass": True,
    "input_integrity_pass": True,
    "elapsed_seconds": round(time.time() - START, 3),
}

with open(OUT / "partner_linkage_summary.json", "w") as f:
    json.dump(summary, f, indent=2)


print(json.dumps(summary, indent=2))


# ============================================================
# 10. Representative cases
# ============================================================

targets = {
    "10ne", "21tw", "6ysq", "8fis", "8h3m",
    "8xld", "4gft", "5wb2", "3g9a", "2xv6",
}

print("=== REPRESENTATIVE CASES ===")

for r in records:

    if r["pdb_id"] in targets:

        print(
            r["pdb_id"],
            r["source_dataset"],
            r["v3_source_record_id"],
            "NB=" + r["nb_label_asym_id"],
            "AG=" + r["ag_label_asym_id"],
            "DOMAIN=" + r["physical_domain_id"],
            r["partner_linkage_status"],
            r["linkage_review_flags_json"],
        )

print("=== V3-04A COMPLETE ===")
