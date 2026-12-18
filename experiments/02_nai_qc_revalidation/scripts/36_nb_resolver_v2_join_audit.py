#!/usr/bin/env python3
"""QC-R3M-21C: Instance-level NB resolver v2 join audit.

No remapping, automatic approvals, or source modifications.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = (
    ROOT / "experiments/02_nai_qc_revalidation/"
    "outputs/mapping_qc"
)

ORIGINAL = BASE / "34_nb_antigen_joint_audit.csv"
RESOLVER = BASE / "09_chain_resolver_v2_adjudication.csv"

OUT = BASE / "36_nb_resolver_v2_join_audit.csv"
SUMMARY = BASE / "36_nb_resolver_v2_join_summary.json"


def read(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)
        return list(reader), reader.fieldnames


def index_unique(rows):
    result = {}
    for row in rows:
        instance = row["instance"].strip()
        if instance in result:
            raise ValueError(
                f"Duplicate instance: {instance}"
            )
        result[instance] = row
    return result


original, original_fields = read(ORIGINAL)
resolver, resolver_fields = read(RESOLVER)

required = {
    "instance",
    "legacy_mapping_status",
    "legacy_selected_chain",
    "resolver_v2_status",
}

assert required.issubset(set(resolver_fields)), (
    "Missing resolver fields: "
    + repr(required - set(resolver_fields))
)

orig = index_unique(original)
v2 = index_unique(resolver)

print("===== QC-R3M-21C RESOLVER V2 JOIN =====")
print("Original rows:", len(original))
print("Resolver v2 rows:", len(resolver))
print("Resolver v2 columns:", resolver_fields)

missing = sorted(set(orig) - set(v2))
extra = sorted(set(v2) - set(orig))

print("\nJOIN COMPLETENESS:")
print("Original-only:", len(missing))
print("Resolver-only:", len(extra))
print("Matched:", len(set(orig) & set(v2)))

print("\nRESOLVER V2 STATUS DISTRIBUTION:")
status_counts = Counter(
    r["resolver_v2_status"].strip()
    for r in resolver
)

for status, count in status_counts.most_common():
    print(repr(status), count)

joined = []
status_cross = Counter()
legacy_disagreements = []
selection_disagreements = []

for instance in sorted(set(orig) & set(v2)):
    a = orig[instance]
    b = v2[instance]

    original_status = (
        a["original_nb_mapping_status"].strip()
    )
    legacy_status = (
        b["legacy_mapping_status"].strip()
    )
    v2_status = (
        b["resolver_v2_status"].strip()
    )

    original_label = a[
        "nanobody_label_chain"
    ].strip()
    legacy_selection = b[
        "legacy_selected_chain"
    ].strip()

    status_equal = (
        original_status == legacy_status
    )

    # Compare as a diagnostic only; the resolver's
    # selected-chain namespace must be confirmed.
    selection_equal = (
        original_label == legacy_selection
    )

    if not status_equal:
        legacy_disagreements.append(instance)

    if not selection_equal:
        selection_disagreements.append(instance)

    status_cross[
        (original_status, v2_status)
    ] += 1

    hchain = a["sabdab2_hchain"].strip()
    auth = a["nanobody_auth_chain"].strip()

    alias_review = (
        original_status == "MAPPED"
        and hchain != auth
    )

    if original_status == "NO_AUTH_MATCH_REVIEW":
        qc_class = "ORIGINAL_NB_REVIEW"
    elif alias_review:
        qc_class = "NB_ALIAS_OR_COPY_REVIEW"
    else:
        qc_class = "ORIGINAL_NB_MAPPED_CANDIDATE"

    joined.append({
        "instance": instance,
        "pdb_id": a["pdb_id"],
        "original_hchain": hchain,
        "original_nb_label": original_label,
        "original_nb_auth": auth,
        "original_nb_status": original_status,
        "v2_legacy_status": legacy_status,
        "v2_legacy_selected_chain":
            legacy_selection,
        "resolver_v2_status": v2_status,
        "legacy_status_equal":
            str(status_equal).upper(),
        "selected_chain_string_equal":
            str(selection_equal).upper(),
        "nb_qc_class": qc_class,
        "antigen_qc_priority":
            a["antigen_qc_priority"],
        "nb_copy_identity_verified": "FALSE",
        "training_approved": "FALSE",
    })

with OUT.open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(joined[0])
    )
    writer.writeheader()
    writer.writerows(joined)

print("\nORIGINAL NB STATUS x RESOLVER V2:")
for (old, new), count in sorted(
    status_cross.items()
):
    print(
        f"{old:26} {new:36} {count}"
    )

print("\nLEGACY STATUS DISAGREEMENTS:")
print("Count:", len(legacy_disagreements))
for x in legacy_disagreements[:30]:
    print(x)

print("\nLEGACY SELECTED CHAIN STRING DISAGREEMENTS:")
print("Count:", len(selection_disagreements))

for x in selection_disagreements[:30]:
    a = orig[x]
    b = v2[x]
    print(
        x,
        "original_label:",
        repr(a["nanobody_label_chain"]),
        "v2_legacy_selection:",
        repr(b["legacy_selected_chain"]),
    )

print("\n===== 13 NB ALIAS/COPY CASES =====")

for r in joined:
    if r["nb_qc_class"] != "NB_ALIAS_OR_COPY_REVIEW":
        continue

    print(
        r["instance"],
        "Hchain:", r["original_hchain"],
        "Auth:", r["original_nb_auth"],
        "v2:", r["resolver_v2_status"],
    )

print("\n===== NB REVIEW CASES OUTSIDE 9DC3 =====")

for r in joined:
    if (
        r["original_nb_status"]
        != "NO_AUTH_MATCH_REVIEW"
        or r["pdb_id"] == "9dc3"
    ):
        continue

    print(
        r["instance"],
        "v2:", r["resolver_v2_status"],
        "AG:", r["antigen_qc_priority"],
    )

summary = {
    "original_instances": len(orig),
    "resolver_instances": len(v2),
    "matched": len(joined),
    "original_only": missing,
    "resolver_only": extra,
    "resolver_v2_status_counts":
        dict(status_counts),
    "legacy_status_disagreements":
        legacy_disagreements,
    "selection_string_disagreements":
        selection_disagreements,
    "training_approved": 0,
}

SUMMARY.write_text(
    json.dumps(
        summary, ensure_ascii=False, indent=2
    ),
    encoding="utf-8"
)

print("\nSAVED:", OUT)
print("SAVED:", SUMMARY)
print("TRAINING APPROVAL CHANGES: NONE")
