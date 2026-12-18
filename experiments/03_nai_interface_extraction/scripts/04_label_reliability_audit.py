#!/usr/bin/env python3
"""NAI-04: Label reliability and dataset utilization audit.

Python 3.8. No changes to source graphs or QC files.
Sequence-gap proximity is a screening heuristic,
not validated CDR numbering or complete missingness QC.

No training approvals are granted.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NAI = ROOT / "experiments/03_nai_interface_extraction"
QC = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"
OUT = NAI / "outputs/reliability_04"
OUT.mkdir(parents=True, exist_ok=True)

WINDOW = 3


def load(name, directory, expected):
    result = {}
    with (directory / name).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        for row in csv.DictReader(f):
            k = row["instance"]
            if k in result:
                raise RuntimeError("Duplicate instance " + k)
            result[k] = row
    assert len(result) == expected, (name, len(result))
    return result


def write_csv(name, rows, fields):
    path = OUT / name
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def number(x):
    try:
        return int(str(x))
    except (ValueError, TypeError):
        return None


extraction = load(
    "02_extraction_manifest.csv",
    NAI / "outputs/full_02", 3314
)
validation = load(
    "03_graph_integrity_report.csv",
    NAI / "outputs/validation_03", 3314
)
primary = load(
    "78_primary_v2_evidence_manifest.csv", QC, 3314
)
policy = load(
    "75_primary_v2_policy_audit.csv", QC, 3314
)

assert set(extraction) == set(validation) == set(primary) == set(policy)

instance_rows = []
mask_counts = Counter()
pool_counts = Counter()

MASK_FIELDS = [
    "node_id", "role", "label_chain", "label_seq_id",
    "binary_contact_label", "screening_mask",
    "screening_reasons"
]

for index, inst in enumerate(sorted(extraction), 1):
    er = extraction[inst]
    vr = validation[inst]
    pr = primary[inst]
    pol = policy[inst]

    if vr["validation_status"] != "PASS":
        continue

    path = Path(er["graph_path"])
    if not path.is_absolute():
        path = ROOT / path

    with path.open(encoding="utf-8") as f:
        graph = json.load(f)

    assert graph["instance"] == inst

    nodes = graph["input_graph"]["nodes"]
    supervision = graph["supervision"]

    contact_labels = {}
    for item in supervision["paratope_labels"]:
        contact_labels[item["node_id"]] = item["label"]
    for item in supervision["epitope_labels"]:
        contact_labels[item["node_id"]] = item["label"]

    assert len(contact_labels) == len(nodes)

    chain_sequences = defaultdict(set)
    for n in nodes:
        seq = number(n["label_seq_id"])
        if seq is not None:
            chain_sequences[n["label_chain"]].add(seq)

    # Only internal gaps between observed label_seq_id values.
    gaps = {}
    for chain, observed in chain_sequences.items():
        ordered = sorted(observed)
        if not ordered:
            gaps[chain] = set()
            continue
        gaps[chain] = (
            set(range(ordered[0], ordered[-1] + 1))
            - observed
        )

    row_masks = []
    risky_nb = 0
    risky_ag = 0
    nb_gap_count = 0
    ag_gap_count = 0

    chain_roles = {
        n["label_chain"]: n["role"] for n in nodes
    }
    for chain, missing in gaps.items():
        if chain_roles.get(chain) == "NB":
            nb_gap_count += len(missing)
        elif chain_roles.get(chain) == "AG":
            ag_gap_count += len(missing)

    for node in nodes:
        nid = node["node_id"]
        role = node["role"]
        chain = node["label_chain"]
        seq = number(node["label_seq_id"])
        label = int(contact_labels[nid])

        reasons = []

        if seq is None:
            reasons.append("NONNUMERIC_SEQUENCE_ID")

        if node["aa"] == "X":
            reasons.append("UNKNOWN_OR_MODIFIED_AA")

        if node["coordinate_type"] != "CA":
            reasons.append("CENTROID_COORDINATE")

        if (
            seq is not None
            and label == 0
            and any(
                abs(seq - missing) <= WINDOW
                for missing in gaps.get(chain, set())
            )
        ):
            reasons.append("NEGATIVE_NEAR_INTERNAL_GAP")

        mask = 0 if reasons else 1

        if mask == 0:
            mask_counts.update(reasons)
            if role == "NB":
                risky_nb += 1
            else:
                risky_ag += 1

        row_masks.append({
            "node_id": nid,
            "role": role,
            "label_chain": chain,
            "label_seq_id": node["label_seq_id"],
            "binary_contact_label": label,
            "screening_mask": mask,
            "screening_reasons": "|".join(reasons),
        })

    assert len(row_masks) == len(nodes)

    # Retain existing 790-member candidate membership.
    is_primary = (
        pr["primary_v2_status"] in (
            "PRIMARY_V2_RETAINED",
            "PRIMARY_V2_ADDED",
        )
    )

    partner_supported = (
        pr["partner_v2_operational_approved"] == "TRUE"
    )

    fraction = float(pol["vh_mapped_fraction"] or 0)

    all_labels_usable = all(
        x["screening_mask"] == 1 for x in row_masks
    )

    if is_primary:
        pool = "PRIMARY_V2_PRESERVED"
    elif (
        er["dataset_tier"] != "HOLD"
        and partner_supported
        and fraction >= 0.95
    ):
        pool = "SILVER_REVIEW_CANDIDATE"
    elif er["dataset_tier"] == "HOLD":
        pool = "HOLD_QUARANTINE"
    else:
        pool = "PARTNER_OR_LABEL_REVIEW_POOL"

    # This is NOT an approval decision. Gold and Silver
    # require independent partner, coverage and CDR audit.
    mask_path = OUT / "node_masks" / (inst + ".json")
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    with mask_path.open("w", encoding="utf-8") as f:
        json.dump({
            "instance": inst,
            "schema_version": "NAI-04-screening-v1",
            "mask_rule": "Internal sequence gaps +/-3; X; centroid",
            "limitations": [
                "Missing terminal residues are not detected",
                "CDR boundaries have not been validated",
                "Partner approval is not inferred from masks",
            ],
            "node_masks": row_masks
        }, f, ensure_ascii=False, separators=(",", ":"))

    pool_counts[pool] += 1

    instance_rows.append({
        "instance": inst,
        "pdb_id": er["pdb_id"],
        "previous_primary_v2_status":
            pr["primary_v2_status"],
        "utilization_screening_pool": pool,
        "partner_operational_supported":
            str(partner_supported).upper(),
        "vh_mapped_fraction": fraction,
        "nb_internal_gap_positions": nb_gap_count,
        "ag_internal_gap_positions": ag_gap_count,
        "nb_screening_masked_nodes": risky_nb,
        "ag_screening_masked_nodes": risky_ag,
        "nodes_all_screening_clear":
            str(all_labels_usable).upper(),
        "graph_path": str(path),
        "node_mask_path": str(mask_path),
        "independent_cdr_and_terminal_audit": "PENDING",
        "final_gold_silver_approval": "PENDING",
        "training_eligible": "FALSE",
    })

    if index % 500 == 0:
        print("AUDITED", index, "/ 3314", flush=True)

assert len(instance_rows) == 3311

fields = list(instance_rows[0])
csv_path = write_csv(
    "04_utilization_screening_manifest.csv",
    instance_rows, fields
)

summary = {
    "graph_integrity_pass": len(instance_rows),
    "pool_counts": dict(pool_counts),
    "masked_node_reasons": dict(mask_counts),
    "primary_v2_preserved": pool_counts["PRIMARY_V2_PRESERVED"],
    "new_training_approvals": 0,
    "screening_not_final_approval": True,
}

summary_path = OUT / "04_reliability_summary.json"
summary_path.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n===== NAI-04 LABEL RELIABILITY AUDIT =====")
print("Graph instances:", len(instance_rows))

print("\nUTILIZATION SCREENING POOLS:")
for name, n in pool_counts.most_common():
    print(name, n)

print("\nMASKED NODE REASONS:")
for name, n in mask_counts.most_common():
    print(name, n)

print("\nSAVED:", csv_path)
print("SAVED:", summary_path)
print("NEW TRAINING APPROVALS: 0")
