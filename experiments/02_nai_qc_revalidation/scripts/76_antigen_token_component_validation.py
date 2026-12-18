#!/usr/bin/env python3
"""QC-R3M-25F-2: Antigen token/component evidence.

Python 3.8 compatible.
Read-only with respect to previous QC outputs.
Does not automatically approve biological partners.
"""
import ast
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
BASE = (
    ROOT / "experiments/02_nai_qc_revalidation"
    / "outputs/mapping_qc"
)


def clean(x):
    s = str(x if x is not None else "").strip()
    return "" if s in ("", ".", "?") else s


def col(d, key):
    x = d.get(key, [])
    return x if isinstance(x, list) else [x]


def parse_tokens(raw):
    s = clean(raw)
    if not s:
        return None
    if s.startswith(("[", "(")):
        try:
            obj = ast.literal_eval(s)
            if not isinstance(obj, (list, tuple, set)):
                return None
            tokens = [clean(x) for x in obj]
        except (ValueError, SyntaxError):
            return None
    else:
        tokens = [
            clean(x) for x in re.split(r"[,;|]", s)
        ]
    if not tokens or any(
        not x or re.search(r"\s", x) for x in tokens
    ):
        return None
    return list(dict.fromkeys(tokens))


def read_cif(path):
    if str(path).lower().endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def inventory(data):
    asym = col(data, "_struct_asym.id")
    asym_ent = col(data, "_struct_asym.entity_id")
    if len(asym) != len(asym_ent):
        raise ValueError("struct_asym length mismatch")

    entity_of = dict(zip(asym, asym_ent))

    ep_ids = col(data, "_entity_poly.entity_id")
    ep_types = col(data, "_entity_poly.type")
    if len(ep_ids) != len(ep_types):
        raise ValueError("entity_poly length mismatch")

    poly_type = dict(zip(ep_ids, ep_types))

    e_ids = col(data, "_entity.id")
    e_types = col(data, "_entity.type")
    if len(e_ids) != len(e_types):
        raise ValueError("entity length mismatch")
    entity_type = dict(zip(e_ids, e_types))

    atom_labels = col(data, "_atom_site.label_asym_id")
    atom_auths = col(data, "_atom_site.auth_asym_id")
    if len(atom_labels) != len(atom_auths):
        raise ValueError("atom_site length mismatch")

    auth_to_labels = defaultdict(set)
    label_to_auths = defaultdict(set)

    for label, auth in zip(atom_labels, atom_auths):
        label, auth = clean(label), clean(auth)
        if label and auth:
            auth_to_labels[auth].add(label)
            label_to_auths[label].add(auth)

    return (
        entity_of, poly_type, entity_type,
        auth_to_labels, label_to_auths
    )


def component_type(label, entity_of, poly_type, entity_type):
    entity = clean(entity_of.get(label))
    ptype = clean(poly_type.get(entity)).lower()
    etype = clean(entity_type.get(entity)).lower()
    if ptype.startswith("polypeptide"):
        return "PROTEIN"
    if ptype:
        return "OTHER_POLYMER"
    if etype == "non-polymer":
        return "NONPOLYMER"
    if etype == "branched":
        return "BRANCHED"
    return "OTHER_OR_UNKNOWN"


with (
    BASE / "74_partner_final_adjudication.csv"
).open(encoding="utf-8-sig", newline="") as f:
    all_rows = list(csv.DictReader(f))

targets = [
    r for r in all_rows
    if "SOURCE_AUTH_TOKEN_MISMATCH" in
    r["partner_decision_reasons"].split("|")
]

assert len(targets) == 692, len(targets)

grouped = defaultdict(list)

for row in targets:
    path = Path(row["source_structure_path"])
    if not path.is_absolute():
        path = ROOT / path
    grouped[str(path)].append(row)

output = []

for idx, (filename, rows) in enumerate(
    sorted(grouped.items()), 1
):
    error = ""
    try:
        inv = inventory(read_cif(filename))
    except Exception as exc:
        inv = None
        error = "{}: {}".format(
            type(exc).__name__, exc
        )[:300]

    for row in rows:
        tokens = parse_tokens(
            row["original_antigen_tokens"]
        )

        selected_auth = set(filter(
            None,
            row["resolved_ag_auth_chains"].split("|")
        ))

        selected_labels = set(filter(
            None,
            row["selected_ag_label_chains"].split("|")
        ))

        token_records = []
        counts = Counter()

        if inv and tokens is not None:
            (
                entity_of, poly_type, entity_type,
                auth_to_labels, label_to_auths
            ) = inv

            for token in tokens:
                auth_labels = sorted(
                    auth_to_labels.get(token, set())
                )
                label_labels = (
                    [token] if token in entity_of else []
                )

                auth_types = sorted({
                    component_type(
                        l, entity_of, poly_type, entity_type
                    ) for l in auth_labels
                })
                label_types = sorted({
                    component_type(
                        l, entity_of, poly_type, entity_type
                    ) for l in label_labels
                })

                if token in selected_auth:
                    status = "MATCHED_SELECTED_AUTH"
                elif token in selected_labels:
                    status = "MATCHED_SELECTED_LABEL"
                elif auth_labels:
                    status = "AUTH_EXISTS_OUTSIDE_SELECTED"
                elif label_labels:
                    status = "LABEL_EXISTS_OUTSIDE_SELECTED"
                else:
                    status = "TOKEN_NOT_LOCATED"

                counts[status] += 1
                token_records.append({
                    "token": token,
                    "status": status,
                    "auth_label_candidates": auth_labels,
                    "auth_component_types": auth_types,
                    "label_component_types": label_types,
                    "label_auth_candidates": sorted(
                        label_to_auths.get(token, set())
                    ),
                })

        if error:
            classification = "MMCIF_READ_ERROR"
        elif tokens is None:
            classification = "TOKEN_PARSE_REVIEW"
        elif any(
            x["status"] == "TOKEN_NOT_LOCATED"
            for x in token_records
        ):
            classification = "TOKEN_NOT_LOCATED_REVIEW"
        elif any(
            x["status"] in (
                "AUTH_EXISTS_OUTSIDE_SELECTED",
                "LABEL_EXISTS_OUTSIDE_SELECTED",
            )
            and "PROTEIN" in (
                x["auth_component_types"] +
                x["label_component_types"]
            )
            for x in token_records
        ):
            classification = "OMITTED_PROTEIN_COMPONENT_REVIEW"
        elif any(
            x["status"] == "MATCHED_SELECTED_LABEL"
            for x in token_records
        ):
            classification = "LABEL_AUTH_NAMESPACE_REVIEW"
        else:
            classification = "COMPONENT_COMPOSITION_REVIEW"

        output.append({
            "instance": row["instance"],
            "pdb_id": row["pdb_id"],
            "original_antigen_tokens":
                row["original_antigen_tokens"],
            "selected_ag_label_chains":
                row["selected_ag_label_chains"],
            "selected_ag_auth_chains":
                row["resolved_ag_auth_chains"],
            "component_review_class": classification,
            "token_details_json": json.dumps(
                token_records, ensure_ascii=False
            ),
            "read_error": error,
            "biological_partner_approved_v2": "PENDING",
        })

    if idx % 100 == 0:
        print(
            "PROCESSED STRUCTURES",
            idx, "/", len(grouped),
            flush=True
        )

assert len(output) == 692
assert len(set(x["instance"] for x in output)) == 692

fields = list(output[0])
out_csv = BASE / "76_antigen_token_component_evidence.csv"

with out_csv.open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(output)

counts = Counter(
    r["component_review_class"] for r in output
)

summary = {
    "total": len(output),
    "classification_counts": dict(counts),
    "new_partner_approvals": 0,
}

out_json = BASE / "76_antigen_token_component_summary.json"
out_json.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n===== QC-R3M-25F-2 TOKEN COMPONENT EVIDENCE =====")
print("Instances:", len(output))
for key, n in counts.most_common():
    print(key, n)
print("SAVED:", out_csv)
print("SAVED:", out_json)
print("NEW APPROVALS: 0")
