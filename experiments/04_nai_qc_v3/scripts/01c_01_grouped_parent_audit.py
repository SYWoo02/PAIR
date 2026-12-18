import csv
import json
import hashlib

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]

OUT = (
    ROOT / "experiments/04_nai_qc_v3/"
    "outputs/01_residue_chemistry"
)

REG = OUT.parent / "00_input_registry"

SUMMARY = OUT / "01b_component_inventory_summary.json"
FREEZE = REG / "00f_input_registry_freeze.json"

CANONICAL = set(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE "
    "LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    tmp = path.with_suffix(path.suffix + ".tmp")

    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    tmp.replace(path)


def parent_tokens(raw):
    # Preserve order and multiplicity.
    return [
        p.strip().upper()
        for p in raw.split(",")
        if p.strip() not in ("", ".", "?")
    ]


# ==========================================
# 1. Upstream integrity
# ==========================================

summary = json.loads(SUMMARY.read_text())

assert summary["polymer_component_inventory_complete"]
assert summary["inventory_errors"] == 0
assert summary["input_registry_freeze_sha256"] == sha256(FREEZE)

freeze = json.loads(FREEZE.read_text())

for section in ("input_files", "output_files"):
    for rel, expected in freeze[section].items():
        assert sha256(ROOT / rel) == expected, rel

for name, expected in summary["output_sha256"].items():
    assert sha256(OUT / name) == expected, name

assert sha256(
    OUT / "01a_ccd_component_registry.csv"
) == summary["ccd_registry_sha256"]

print("UPSTREAM_HASH_AUDIT_PASS")

inventory = read_csv(
    OUT / "01b_component_usage_inventory.csv"
)

evidence = read_csv(
    OUT / "01b_modification_evidence.csv"
)

assert len(inventory) == 83
assert len(evidence) == 437

by_comp = {
    r["raw_component_id"]: r
    for r in inventory
}

assert len(by_comp) == 83


# ==========================================
# 2. Group annotation rows
# ==========================================

groups = defaultdict(list)

for row in evidence:

    key = (
        row["pdb_id"],
        row["label_asym_id"],
        row["label_seq_id"],
        row["raw_component_id"]
    )

    groups[key].append(row)

results = []

for key, rows in sorted(groups.items()):

    pdb, asym, pos, comp = key

    assert comp in by_comp

    ccd_raw = by_comp[comp]["ccd_parent_raw"]
    ccd_tokens = parent_tokens(ccd_raw)

    assert all(
        parent_tokens(r["ccd_parent_component"])
        == ccd_tokens
        for r in rows
    )

    local_tokens = []

    for row in rows:
        local_tokens.extend(
            parent_tokens(row["mmcif_parent_component"])
        )

    ccd_counter = Counter(ccd_tokens)
    local_counter = Counter(local_tokens)

    if not ccd_tokens and not local_tokens:

        status = "BOTH_PARENT_ABSENT"

    elif not ccd_tokens:

        status = "MMCIF_PARENT_ONLY"

    elif not local_tokens:

        status = "CCD_PARENT_ONLY"

    elif ccd_counter == local_counter:

        status = "PARENT_MULTISET_AGREEMENT"

    elif all(
        local_counter[p] <= ccd_counter[p]
        for p in local_counter
    ):

        status = "LOCAL_PARENT_SUBMULTISET"

    elif all(
        ccd_counter[p] <= local_counter[p]
        for p in ccd_counter
    ):

        status = "LOCAL_PARENT_SUPERMULTISET"

    elif set(ccd_tokens) & set(local_tokens):

        status = "PARENT_MULTISET_DIFFERENCE"

    else:

        status = "DISJOINT_PARENT_EVIDENCE"

    position_status = (
        "NUMERIC"
        if pos.isdigit()
        else "UNRESOLVED"
    )

    results.append({

        "pdb_id": pdb,
        "label_asym_id": asym,
        "label_seq_id": pos,
        "raw_component_id": comp,

        "position_status": position_status,

        "canonical_component": (
            "TRUE" if comp in CANONICAL else "FALSE"
        ),

        "annotation_row_count": len(rows),

        "ccd_parent_raw": ccd_raw,

        "ccd_parent_tokens": "|".join(ccd_tokens),

        "mmcif_parent_tokens_in_row_order":
            "|".join(local_tokens),

        "ccd_parent_count": len(ccd_tokens),

        "mmcif_parent_count": len(local_tokens),

        "ccd_parent_multiset":
            json.dumps(dict(ccd_counter), sort_keys=True),

        "mmcif_parent_multiset":
            json.dumps(dict(local_counter), sort_keys=True),

        "parent_evidence_status": status,

        "biological_parent_sequence_verified": "FALSE",

        "normalization_approved": "FALSE",

        "training_eligible": "FALSE"
    })


# ==========================================
# 3. Audit and output
# ==========================================

assert sum(
    r["annotation_row_count"]
    for r in results
) == len(evidence)

counts = Counter(
    r["parent_evidence_status"]
    for r in results
)

by_component = defaultdict(Counter)

for r in results:

    by_component[r["raw_component_id"]][
        r["parent_evidence_status"]
    ] += 1

reviews = [
    r for r in results
    if (
        r["parent_evidence_status"]
        != "PARENT_MULTISET_AGREEMENT"
        or r["ccd_parent_count"] > 1
        or r["canonical_component"] == "TRUE"
        or r["position_status"] != "NUMERIC"
    )
]

fields = list(results[0])

write_csv(
    OUT / "01c_01_grouped_parent_evidence.csv",
    results,
    fields
)

write_csv(
    OUT / "01c_01_grouped_parent_reviews.csv",
    reviews,
    fields
)

report = {

    "audit_version": "V3-01C-1",

    "generated_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "input_summary_sha256": sha256(SUMMARY),

    "annotation_rows": len(evidence),

    "grouped_residue_component_keys": len(results),

    "numeric_position_groups": sum(
        r["position_status"] == "NUMERIC"
        for r in results
    ),

    "unresolved_position_groups": sum(
        r["position_status"] != "NUMERIC"
        for r in results
    ),

    "grouped_parent_status_counts": dict(counts),

    "component_parent_status_counts": {
        comp: dict(statuses)
        for comp, statuses in sorted(
            by_component.items()
        )
    },

    "canonical_component_annotation_groups": sum(
        r["canonical_component"] == "TRUE"
        for r in results
    ),

    "multiple_ccd_parent_groups": sum(
        r["ccd_parent_count"] > 1
        for r in results
    ),

    "review_groups": len(reviews),

    "grouped_parent_audit_complete": True,

    "biological_parent_sequence_verified": False,

    "canonical_parent_resolution_complete": False,

    "residue_normalization_complete": False,

    "new_training_approvals": 0
}

report["output_sha256"] = {
    name: sha256(OUT / name)
    for name in [
        "01c_01_grouped_parent_evidence.csv",
        "01c_01_grouped_parent_reviews.csv"
    ]
}

path = OUT / "01c_01_grouped_parent_summary.json"

tmp = path.with_suffix(".json.tmp")
tmp.write_text(json.dumps(report, indent=2))
tmp.replace(path)

print(json.dumps(report, indent=2))

print("\nV3_01C_01_GROUPED_PARENT_AUDIT_FINISHED")
