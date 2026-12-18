#!/usr/bin/env python3
"""
QC-R3M-25A-v2
Primary Dataset v1 Candidate Gate

PAIR-3D:
Partner-Conditioned Multimodal Representation Learning
for Nanobody–Antigen Interfaces

Purpose
-------
1. Integrate prior QC evidence for all 3391 instances.
2. Assign provisional candidate gates.
3. Preserve NB–AG chain/entity provenance.
4. Preserve source structures for future graph/iDist work.
5. Never approve training or biological partners.

Python 3.8 compatible.
Read-only for data_curation/.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]

BASE = (
    ROOT
    / "experiments/02_nai_qc_revalidation"
    / "outputs/mapping_qc"
)

SRC = (
    ROOT
    / "data_curation/processed/sabdab2"
)

GATE_VERSION = "QC-R3M-25A-v2"

STRUCTURAL_STATUSES = {
    "GEOMETRY_CANDIDATE",
    "MISSINGNESS_UNRESOLVED",
    "LOW_CONTACT_REVIEW",
    "INTERFACE_MISSINGNESS_HOLD",
    "STRUCTURAL_HOLD",
}

# Provisional screening thresholds.
# Not biological or training approval criteria.
VH_LOW_THRESHOLD = 0.95
VH_SEVERE_THRESHOLD = 0.50


# ============================================================
# Utility
# ============================================================

def clean(value):
    value = str(value or "").strip()
    if value in ("?", "."):
        return ""
    return value


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(str(path))

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def index_unique(rows, name):
    result = {}

    for row in rows:
        inst = clean(row.get("instance"))

        if not inst:
            raise RuntimeError(
                "Empty instance in {}".format(name)
            )

        if inst in result:
            raise RuntimeError(
                "Duplicate instance in {}: {}".format(
                    name, inst
                )
            )

        result[inst] = row

    return result


def write_csv(path, rows, fields):
    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="raise"
        )

        writer.writeheader()
        writer.writerows(rows)


def pipe(values):
    return "|".join(
        sorted({
            clean(value)
            for value in values
            if clean(value)
        })
    )


def split_pipe(value):
    return [
        clean(x)
        for x in str(value or "").split("|")
        if clean(x)
    ]


def get_int(row, name):
    value = clean(row.get(name))

    if not value:
        raise RuntimeError(
            "Missing numeric field: {}".format(name)
        )

    return int(value)


def normalize_path(value):
    value = clean(value)

    if not value:
        return ""

    path = Path(value)

    if path.is_absolute():
        return str(path)

    return str(ROOT / path)


def structural_status(row):
    """Resolve structural readiness without guessing a column."""

    matches = {
        clean(value)
        for value in row.values()
        if clean(value) in STRUCTURAL_STATUSES
    }

    if len(matches) != 1:
        raise RuntimeError(
            "Cannot resolve structural status: {} / {}"
            .format(
                row.get("instance"),
                sorted(matches)
            )
        )

    return next(iter(matches))


# ============================================================
# 1. Load previous QC evidence
# ============================================================

instances = index_unique(
    read_csv(
        SRC / "sabdab2_full_instance_mapping.csv"
    ),
    "source_instance"
)

geometry = index_unique(
    read_csv(
        BASE / "52_structural_readiness_manifest.csv"
    ),
    "geometry"
)

expansion = index_unique(
    read_csv(
        BASE / "53_antigen_expansion_manifest.csv"
    ),
    "expansion"
)

vh_screen = index_unique(
    read_csv(
        BASE / "58_expansion_vh_completeness_screen.csv"
    ),
    "vh_screen"
)

namespace = index_unique(
    read_csv(
        BASE / "60_namespace_token_reconciliation.csv"
    ),
    "namespace"
)


# ============================================================
# 2. Validate dataset membership
# ============================================================

assert len(instances) == 3391, len(instances)
assert len(geometry) == 1730, len(geometry)
assert len(expansion) == 1584, len(expansion)
assert len(vh_screen) == 1584, len(vh_screen)
assert len(namespace) == 683, len(namespace)

allset = set(instances)
gset = set(geometry)
eset = set(expansion)

if gset.intersection(eset):
    raise RuntimeError(
        "Geometry and expansion groups overlap"
    )

if not gset.union(eset).issubset(allset):
    raise RuntimeError(
        "QC instance absent from source manifest"
    )

if set(vh_screen) != eset:
    raise RuntimeError(
        "VH screen does not match expansion"
    )

if not set(namespace).issubset(eset):
    raise RuntimeError(
        "Namespace reconciliation outside expansion"
    )

if len(allset - gset - eset) != 77:
    raise RuntimeError(
        "Unexpected out-of-scope instance count"
    )


# ============================================================
# 3. Validate previously assigned geometry status
# ============================================================

gstatus = {
    inst: structural_status(row)
    for inst, row in geometry.items()
}

gcounts = Counter(gstatus.values())

assert gcounts["GEOMETRY_CANDIDATE"] == 1708, gcounts
assert sum(gcounts.values()) == 1730


# ============================================================
# 4. Collect AG residue-level chain provenance
# ============================================================

ag_chain = defaultdict(
    lambda: {
        "mapped_labels": set(),
        "mapped_auths": set(),
        "mapped_entities": set(),
        "all_labels": set(),
        "all_auths": set(),
        "all_entities": set(),
        "status_counts": Counter(),
        "mapped_records": 0,
        "all_records": 0,
    }
)

AG_PATH = (
    SRC
    / "sabdab2_full_antigen_residue_mapping.csv"
)

with AG_PATH.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)

    for row in reader:
        inst = clean(row.get("instance"))

        if inst not in instances:
            continue

        record = ag_chain[inst]

        status = clean(row.get("mapping_status"))
        label = clean(row.get("original_label_chain"))
        auth = clean(row.get("original_auth_chain"))
        entity = clean(row.get("original_entity_id"))

        record["all_records"] += 1
        record["status_counts"][status] += 1

        if label:
            record["all_labels"].add(label)

        if auth:
            record["all_auths"].add(auth)

        if entity:
            record["all_entities"].add(entity)

        if status == "MAPPED":

            record["mapped_records"] += 1

            if label:
                record["mapped_labels"].add(label)

            if auth:
                record["mapped_auths"].add(auth)

            if entity:
                record["mapped_entities"].add(entity)


# ============================================================
# 5. Candidate Gate
# ============================================================

outrows = []

for inst in sorted(instances):

    source = instances[inst]

    flags = []
    completed = []
    pending = []

    geo = ""
    expansion_group = ""

    vh_fraction = ""
    vh_priority = ""

    namespace_status = ""

    # --------------------------------------------------------
    # Structure file provenance
    # --------------------------------------------------------

    structure_value = clean(
        source.get("source_structure_path")
    )

    if not structure_value and inst in expansion:
        structure_value = clean(
            expansion[inst].get("source_structure_path")
        )

    if not structure_value and inst in geometry:
        structure_value = clean(
            geometry[inst].get("source_structure_path")
        )

    structure_path = normalize_path(structure_value)

    # --------------------------------------------------------
    # Pair provenance
    # --------------------------------------------------------

    ag = ag_chain.get(inst)

    if ag is None:
        ag = {
            "mapped_labels": set(),
            "mapped_auths": set(),
            "mapped_entities": set(),
            "all_labels": set(),
            "all_auths": set(),
            "all_entities": set(),
            "status_counts": Counter(),
            "mapped_records": 0,
            "all_records": 0,
        }

    antigen_labels = pipe(ag["mapped_labels"])
    antigen_auths = pipe(ag["mapped_auths"])
    antigen_entities = pipe(ag["mapped_entities"])

    all_ag_labels = pipe(ag["all_labels"])
    all_ag_auths = pipe(ag["all_auths"])
    all_ag_entities = pipe(ag["all_entities"])

    original_tokens = clean(
        source.get("antigen_tokens")
    )

    nb_label = clean(
        source.get("nanobody_label_chain")
    )

    nb_auth = clean(
        source.get("nanobody_auth_chain")
    )

    # --------------------------------------------------------
    # Initial geometry group
    # --------------------------------------------------------

    if inst in geometry:

        source_group = "INITIAL_GEOMETRY_QC"

        geo = gstatus[inst]

        completed.append(
            "INITIAL_GEOMETRY_QC"
        )

        if geo == "GEOMETRY_CANDIDATE":

            gate = "PROVISIONAL_PRIMARY_POOL"

            flags.append(
                "INITIAL_GEOMETRY_CANDIDATE"
            )

        elif geo in (
            "STRUCTURAL_HOLD",
            "INTERFACE_MISSINGNESS_HOLD",
        ):

            gate = "HOLD"

            flags.append(geo)

        else:

            gate = "EXTENDED_REVIEW"

            flags.append(geo)

        pending.extend([
            "FULL_VH_COMPLETENESS",
            "BIOLOGICAL_PARTNER_PROVENANCE",
            "FINAL_INTERFACE_GRAPH_VALIDATION",
        ])

    # --------------------------------------------------------
    # Antigen expansion group
    # --------------------------------------------------------

    elif inst in expansion:

        source_group = "ANTIGEN_EXPANSION"

        r = expansion[inst]
        v = vh_screen[inst]

        expansion_group = clean(
            r.get("qc_priority")
        )

        vh_fraction = clean(
            v.get("vh_mapped_fraction")
        )

        vh_priority = clean(
            v.get("screening_priority")
        )

        completed.extend([
            "RESIDUE_MAPPING_SCREEN",
            "EXPANSION_VH_SCREEN",
        ])

        pending.extend([
            "FULL_GEOMETRY_QC",
            "INTERFACE_MISSINGNESS_QC",
            "BIOLOGICAL_PARTNER_PROVENANCE",
        ])

        fraction = float(vh_fraction)

        x_count = get_int(
            v, "vh_x_count"
        )

        noncanonical_count = get_int(
            v, "noncanonical_count"
        )

        unobserved_count = get_int(
            v, "unobserved_count"
        )

        if (
            x_count > 0
            or noncanonical_count > 0
        ):

            gate = "HOLD"

            flags.append(
                "VH_IDENTITY_UNRESOLVED"
            )

        elif fraction < VH_SEVERE_THRESHOLD:

            gate = "HOLD"

            flags.append(
                "SEVERE_VH_INCOMPLETENESS"
            )

        else:

            gate = "EXTENDED_REVIEW"

        if fraction < VH_LOW_THRESHOLD:

            flags.append(
                "LOW_VH_MAPPING_FRACTION"
            )

        if unobserved_count > 0:

            flags.append(
                "VH_UNOBSERVED_PRESENT"
            )

        if expansion_group == "COMPONENT_PROVENANCE_HOLD":

            gate = "HOLD"

            flags.append(
                "COMPONENT_PROVENANCE_HOLD"
            )

        if expansion_group == "NAMESPACE_CONFLICT_REVIEW":

            flags.append(
                "NAMESPACE_CONFLICT_ORIGIN"
            )

        # ----------------------------------------------------
        # Namespace token reconciliation
        # ----------------------------------------------------

        if inst in namespace:

            n = namespace[inst]

            namespace_status = clean(
                n.get("token_reconciliation_status")
            )

            completed.append(
                "AUTH_LABEL_TOKEN_RECONCILIATION"
            )

            if namespace_status == "EXACT_UNIQUE_AUTH_MATCH":

                flags.append(
                    "AUTH_LABEL_TOKEN_EXACT"
                )

            else:

                flags.append(
                    "AUTH_TOKEN_SET_MISMATCH"
                )

                if clean(
                    n.get("pdb_id")
                ).lower() in (
                    "9g6v",
                    "pdb_00009g6v",
                ):

                    gate = "HOLD"

                    flags.append(
                        "MIXED_NAMESPACE_9G6V"
                    )

                else:

                    flags.append(
                        "NONPROTEIN_COMPONENT_REVIEW"
                    )

            if clean(
                n.get("multiple_ag_entities")
            ).upper() == "TRUE":

                flags.append(
                    "MULTI_ENTITY_ANTIGEN"
                )

            if clean(
                n.get("same_entity_alternatives")
            ):

                flags.append(
                    "SAME_ENTITY_COPY_PRESENT"
                )

    # --------------------------------------------------------
    # Outside current residue QC candidate set
    # --------------------------------------------------------

    else:

        source_group = (
            "OUTSIDE_RESIDUE_QC_CANDIDATES"
        )

        gate = "OUT_OF_SCOPE_HOLD"

        flags.append(
            "NOT_IN_3314_RESIDUE_QC_CANDIDATES"
        )

        pending.append(
            "RESIDUE_MAPPING_RESOLUTION"
        )

    # --------------------------------------------------------
    # Provenance completeness flags
    # These do NOT change gate classification.
    # --------------------------------------------------------

    if not structure_path:
        flags.append(
            "SOURCE_STRUCTURE_PATH_MISSING"
        )

    if not nb_label:
        flags.append(
            "NB_LABEL_CHAIN_NOT_RECORDED"
        )

    if ag["mapped_records"] == 0:
        flags.append(
            "NO_MAPPED_AG_RESIDUE_RECORDS"
        )

    if (
        ag["mapped_records"] > 0
        and not antigen_labels
    ):
        flags.append(
            "AG_LABEL_CHAIN_NOT_RECORDED"
        )

    # Namespace reconciliation may provide an additional
    # cross-check. Never silently replace residue mapping.
    namespace_ag_labels = ""
    namespace_ag_auths = ""

    if inst in namespace:

        n = namespace[inst]

        namespace_ag_labels = clean(
            n.get("mapped_label_chains")
        )

        namespace_ag_auths = clean(
            n.get("mapped_auth_chains")
        )

        if (
            set(split_pipe(namespace_ag_labels))
            != set(split_pipe(antigen_labels))
        ):
            flags.append(
                "AG_LABEL_PROVENANCE_DISAGREEMENT"
            )

        if (
            set(split_pipe(namespace_ag_auths))
            != set(split_pipe(antigen_auths))
        ):
            flags.append(
                "AG_AUTH_PROVENANCE_DISAGREEMENT"
            )

    # --------------------------------------------------------
    # Output row
    # --------------------------------------------------------

    outrows.append({

        # Identity
        "instance": inst,
        "pair_instance_id": inst,
        "pdb_id": clean(source.get("pdb_id")),

        # Structure provenance
        "source_structure_path": structure_path,

        # Nanobody provenance
        "sabdab2_hchain": clean(
            source.get("sabdab2_hchain")
        ),
        "nanobody_label_chain": nb_label,
        "nanobody_auth_chain": nb_auth,

        # Original antigen annotation
        "original_antigen_tokens": original_tokens,
        "antigen_mapping_status": clean(
            source.get("antigen_mapping_status")
        ),

        # Selected/mapped antigen provenance
        "antigen_label_chains": antigen_labels,
        "antigen_auth_chains": antigen_auths,
        "antigen_entity_ids": antigen_entities,

        # All AG mapping records, including non-MAPPED
        "all_recorded_antigen_label_chains": all_ag_labels,
        "all_recorded_antigen_auth_chains": all_ag_auths,
        "all_recorded_antigen_entity_ids": all_ag_entities,

        "antigen_mapped_residue_records":
            ag["mapped_records"],

        "antigen_all_residue_records":
            ag["all_records"],

        "antigen_mapping_status_counts":
            json.dumps(
                dict(ag["status_counts"]),
                sort_keys=True
            ),

        # Independent namespace verification
        "namespace_verified_ag_label_chains":
            namespace_ag_labels,

        "namespace_verified_ag_auth_chains":
            namespace_ag_auths,

        # Existing QC evidence
        "source_group": source_group,
        "geometry_status": geo,
        "expansion_qc_group": expansion_group,
        "vh_mapped_fraction": vh_fraction,
        "vh_screening_priority": vh_priority,
        "namespace_reconciliation_status":
            namespace_status,

        # Candidate decision
        "candidate_gate": gate,
        "gate_flags": pipe(flags),
        "completed_qc": pipe(completed),
        "pending_qc": pipe(pending),

        # No approval changes
        "biological_partner_approved": "FALSE",
        "training_eligible": "FALSE",

        # Version
        "gate_version": GATE_VERSION,
    })


# ============================================================
# 6. Final integrity checks
# ============================================================

assert len(outrows) == 3391

assert len({
    r["instance"]
    for r in outrows
}) == 3391

assert all(
    r["training_eligible"] == "FALSE"
    for r in outrows
)

assert all(
    r["biological_partner_approved"] == "FALSE"
    for r in outrows
)

assert all(
    r["pair_instance_id"] == r["instance"]
    for r in outrows
)


# ============================================================
# 7. Summary statistics
# ============================================================

gate_counts = Counter(
    r["candidate_gate"]
    for r in outrows
)

source_gate = {}

for group in sorted({
    r["source_group"]
    for r in outrows
}):

    subset = [
        r for r in outrows
        if r["source_group"] == group
    ]

    source_gate[group] = dict(
        Counter(
            r["candidate_gate"]
            for r in subset
        )
    )


pending_counts = Counter()
flag_counts = Counter()

for r in outrows:

    pending_counts.update(
        split_pipe(r["pending_qc"])
    )

    flag_counts.update(
        split_pipe(r["gate_flags"])
    )


provenance_summary = {
    "instances_with_structure_path": sum(
        bool(r["source_structure_path"])
        for r in outrows
    ),
    "instances_with_nb_label_chain": sum(
        bool(r["nanobody_label_chain"])
        for r in outrows
    ),
    "instances_with_ag_mapped_labels": sum(
        bool(r["antigen_label_chains"])
        for r in outrows
    ),
    "instances_with_ag_mapped_entities": sum(
        bool(r["antigen_entity_ids"])
        for r in outrows
    ),
    "instances_with_original_ag_tokens": sum(
        bool(r["original_antigen_tokens"])
        for r in outrows
    ),
    "ag_label_provenance_disagreements": (
        flag_counts["AG_LABEL_PROVENANCE_DISAGREEMENT"]
    ),
    "ag_auth_provenance_disagreements": (
        flag_counts["AG_AUTH_PROVENANCE_DISAGREEMENT"]
    ),
}


summary = {

    "audit": "QC-R3M-25A",
    "version": GATE_VERSION,

    "total_instances": len(outrows),

    "unique_pdb": len({
        r["pdb_id"]
        for r in outrows
    }),

    "geometry_qc_status": dict(gcounts),

    "candidate_gate_counts": dict(gate_counts),

    "source_group_gate_counts": source_gate,

    "pending_qc_counts": dict(pending_counts),

    "gate_flag_counts": dict(flag_counts),

    "pair_provenance_coverage": provenance_summary,

    "primary_pool_is_final": False,

    "full_expansion_geometry_completed": False,

    "biological_partner_approvals": 0,

    "training_approvals": 0,

    "idist_calculated": False,

    "graph_construction_completed": False,
}


# ============================================================
# 8. Save output
# ============================================================

out = (
    BASE
    / "63_primary_v1_candidate_gate.csv"
)

summary_out = (
    BASE
    / "63_primary_v1_candidate_gate_summary.json"
)

write_csv(
    out,
    outrows,
    list(outrows[0].keys())
)

summary_out.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


# ============================================================
# 9. Console report
# ============================================================

print(
    "===== QC-R3M-25A PRIMARY V1 CANDIDATE GATE ====="
)

print("Version:", GATE_VERSION)
print("Total instances:", len(outrows))
print("Unique PDB:", summary["unique_pdb"])


print("\nCANDIDATE GATE COUNTS:")

for name, n in gate_counts.most_common():
    print(name, n)


print("\nBY SOURCE GROUP:")

for name, counts in source_gate.items():
    print(name, counts)


print("\nPAIR PROVENANCE COVERAGE:")

for name, count in provenance_summary.items():
    print(name, count)


print("\nPENDING QC COUNTS:")

for name, count in pending_counts.most_common():
    print(name, count)


print("\nIMPORTANT FLAGS:")

important_flags = [
    "VH_IDENTITY_UNRESOLVED",
    "SEVERE_VH_INCOMPLETENESS",
    "MIXED_NAMESPACE_9G6V",
    "AG_LABEL_PROVENANCE_DISAGREEMENT",
    "AG_AUTH_PROVENANCE_DISAGREEMENT",
    "SOURCE_STRUCTURE_PATH_MISSING",
    "NO_MAPPED_AG_RESIDUE_RECORDS",
]

for name in important_flags:
    print(name, flag_counts[name])


print("\nSAVED:", out)
print("SAVED:", summary_out)

print("\nIDIST CALCULATED: NO")
print("BIOLOGICAL PARTNER APPROVALS: 0")
print("TRAINING APPROVAL CHANGES: NONE")
