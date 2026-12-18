#!/usr/bin/env python3
"""NAI-06: Supervised label retention audit.

Checks existing NAI-04 masks for Primary v2 and Silver
review candidates. Read-only; no new approvals.
Python 3.8 compatible.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/03_nai_interface_extraction"
SOURCE = BASE / "outputs/reliability_04"
OUT = BASE / "outputs/supervised_06"
OUT.mkdir(parents=True, exist_ok=True)

TARGET_POOLS = {
    "PRIMARY_V2_PRESERVED",
    "SILVER_REVIEW_CANDIDATE",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        raise ValueError("No output rows")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


rows = read_csv(
    SOURCE / "04_utilization_screening_manifest.csv"
)
assert len(rows) == 3311

targets = [
    r for r in rows
    if r["utilization_screening_pool"] in TARGET_POOLS
]
assert len(targets) == 1294, len(targets)

report = []
aggregate = defaultdict(Counter)

for i, r in enumerate(targets, 1):
    path = Path(r["node_mask_path"])
    if not path.is_absolute():
        path = ROOT / path

    with path.open(encoding="utf-8") as f:
        obj = json.load(f)

    if obj["instance"] != r["instance"]:
        raise RuntimeError("Mask instance mismatch")

    masks = obj["node_masks"]
    pool = r["utilization_screening_pool"]

    result = {
        "instance": r["instance"],
        "pdb_id": r["pdb_id"],
        "pool": pool,
        "nb_total": 0,
        "ag_total": 0,
        "nb_positive": 0,
        "ag_positive": 0,
        "nb_usable_positive": 0,
        "ag_usable_positive": 0,
        "nb_usable_negative": 0,
        "ag_usable_negative": 0,
        "nb_masked": 0,
        "ag_masked": 0,
    }

    for node in masks:
        role = node["role"]
        if role not in ("NB", "AG"):
            raise RuntimeError("Unexpected role")

        prefix = role.lower()
        label = int(node["binary_contact_label"])
        usable = int(node["screening_mask"])

        if label not in (0, 1) or usable not in (0, 1):
            raise RuntimeError("Invalid label/mask")

        result[prefix + "_total"] += 1

        if label == 1:
            result[prefix + "_positive"] += 1

        if usable == 0:
            result[prefix + "_masked"] += 1
        elif label == 1:
            result[prefix + "_usable_positive"] += 1
        else:
            result[prefix + "_usable_negative"] += 1

    result["both_tasks_have_positive"] = str(
        result["nb_usable_positive"] > 0
        and result["ag_usable_positive"] > 0
    ).upper()

    result["both_tasks_have_both_classes"] = str(
        result["nb_usable_positive"] > 0
        and result["ag_usable_positive"] > 0
        and result["nb_usable_negative"] > 0
        and result["ag_usable_negative"] > 0
    ).upper()

    result["supervised_approval"] = "PENDING"

    report.append(result)

    for key, value in result.items():
        if isinstance(value, int):
            aggregate[pool][key] += value

    aggregate[pool]["instances"] += 1
    if result["both_tasks_have_positive"] == "TRUE":
        aggregate[pool]["both_positive_instances"] += 1
    if result["both_tasks_have_both_classes"] == "TRUE":
        aggregate[pool]["both_classes_instances"] += 1

    if i % 250 == 0:
        print(
            "AUDITED", i, "/", len(targets),
            flush=True
        )

write_csv(
    OUT / "06_supervised_label_retention.csv",
    report
)

summary = {
    "audit": "NAI-06-label-retention-v1",
    "total_candidates": len(report),
    "pools": {
        name: dict(counter)
        for name, counter in aggregate.items()
    },
    "interpretation": (
        "Usability is based on preliminary NAI-04 masks; "
        "not final CDR, terminal coverage or partner approval."
    ),
    "new_training_approvals": 0,
}

summary_path = OUT / "06_label_retention_summary.json"
summary_path.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n===== NAI-06 SUPERVISED LABEL RETENTION =====")
print("Total candidate graphs:", len(report))

for name, count in sorted(aggregate.items()):
    print("\nPOOL:", name)
    print("Instances:", count["instances"])
    print("Both-task positives retained:",
          count["both_positive_instances"])
    print("Both-task two classes retained:",
          count["both_classes_instances"])
    print("Usable Paratope positives:",
          count["nb_usable_positive"])
    print("Usable Epitope positives:",
          count["ag_usable_positive"])
    print("Usable Paratope negatives:",
          count["nb_usable_negative"])
    print("Usable Epitope negatives:",
          count["ag_usable_negative"])
    print("Masked NB nodes:", count["nb_masked"])
    print("Masked AG nodes:", count["ag_masked"])

print("\nSAVED:", OUT / "06_supervised_label_retention.csv")
print("SAVED:", summary_path)
print("NEW TRAINING APPROVALS: 0")
