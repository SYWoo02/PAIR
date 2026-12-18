import csv
import json
import gzip
import hashlib
import re

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]

OUT = (
    ROOT / "experiments/04_nai_qc_v3/"
    "outputs/01_residue_chemistry"
)

REG = OUT.parent / "00_input_registry"

MULTI = {
    "CRO", "CH6", "CR2", "GYS",
    "CRQ", "NRQ", "QYG"
}

SPECIAL = MULTI | {
    "6E4", "ACE", "NH2", "MPT",
    "0QE", "DKA", "NIT",
    "DAL", "DAR", "DLE", "DPN",
    "DPR", "DSN", "DTR", "4J2",
    "B3A", "GGL", "A1MF6",
    "A1CM8", "A1CM9", "A1EUR",
    "XCP", "004", "AR7"
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    tmp = path.with_suffix(path.suffix + ".tmp")

    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    tmp.replace(path)


def category_rows(cif, prefix):

    cols = {
        k[len(prefix):]: v if isinstance(v, list) else [v]
        for k, v in cif.items()
        if k.startswith(prefix)
    }

    if not cols:
        return []

    lengths = {len(v) for v in cols.values()}

    if len(lengths) != 1:
        raise ValueError(
            f"Inconsistent category: {prefix}, {lengths}"
        )

    n = next(iter(lengths))

    return [
        {k: v[i] for k, v in cols.items()}
        for i in range(n)
    ]


def load_cif(path):
    opener = gzip.open if path.suffix == ".gz" else open

    with opener(path, "rt", encoding="utf-8") as f:
        return MMCIF2Dict(f)


def content_hash(path):
    opener = gzip.open if path.suffix == ".gz" else open
    h = hashlib.sha256()

    with opener(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


# ==========================================
# 1. Upstream integrity
# ==========================================

freeze_path = REG / "00f_input_registry_freeze.json"
freeze = json.loads(freeze_path.read_text())

for section in ("input_files", "output_files"):
    for rel, expected in freeze[section].items():
        assert sha256(ROOT / rel) == expected, rel

b_summary_path = OUT / "01b_component_inventory_summary.json"
b_summary = json.loads(b_summary_path.read_text())

assert b_summary["input_registry_freeze_sha256"] == sha256(
    freeze_path
)

for name, expected in b_summary["output_sha256"].items():
    assert sha256(OUT / name) == expected, name

c_summary_path = OUT / "01c_01_grouped_parent_summary.json"
c_summary = json.loads(c_summary_path.read_text())

assert c_summary["input_summary_sha256"] == sha256(
    b_summary_path
)

for name, expected in c_summary["output_sha256"].items():
    assert sha256(OUT / name) == expected, name

print("UPSTREAM_HASH_AUDIT_PASS")


# ==========================================
# 2. Select structures
# ==========================================

structures = read_csv(
    REG / "00f_structure_registry.csv"
)

manifest = read_csv(
    OUT / "01b_structure_component_manifest.csv"
)

grouped = read_csv(
    OUT / "01c_01_grouped_parent_evidence.csv"
)

assert len(structures) == 1930
assert len(manifest) == 1930
assert len(grouped) == 348

by_pdb = {r["pdb_id"]: r for r in structures}

assert len(by_pdb) == 1930

manifest_ids = {r["pdb_id"] for r in manifest}

assert manifest_ids == set(by_pdb)

asn_keys = {
    (
        r["pdb_id"],
        r["label_asym_id"],
        r["label_seq_id"]
    )
    for r in grouped
    if r["raw_component_id"] == "ASN"
}

assert len(asn_keys) == 76

targets = set()

for row in manifest:

    components = set(re.findall(
        r"[A-Za-z0-9]+",
        row["noncanonical_components"]
    ))

    if components & SPECIAL:
        targets.add(row["pdb_id"])

targets.update(pdb for pdb, _, _ in asn_keys)
targets.add("7a5v")

assert targets <= set(by_pdb)

print("TARGET_STRUCTURES:", len(targets))


# ==========================================
# 3. Extract raw structural context
# ==========================================

contexts = []
entity_contexts = {}
errors = []
success = []

for pdb in sorted(targets):

    local_contexts = []
    local_entities = {}

    try:

        row = by_pdb[pdb]
        path = ROOT / row["selected_structure_path"]

        assert content_hash(path) == row["content_sha256"], pdb

        cif = load_cif(path)

        scheme = category_rows(
            cif, "_pdbx_poly_seq_scheme."
        )

        entity_poly = category_rows(
            cif, "_entity_poly."
        )

        entity_seq = category_rows(
            cif, "_entity_poly_seq."
        )

        modifications = category_rows(
            cif, "_pdbx_struct_mod_residue."
        )

        connections = category_rows(
            cif, "_struct_conn."
        )

        atoms = category_rows(
            cif, "_atom_site."
        )

        asym_rows = category_rows(
            cif, "_struct_asym."
        )

        entity_by_asym = {
            r["id"]: r["entity_id"]
            for r in asym_rows
        }

        poly_by_entity = {
            r["entity_id"]: r
            for r in entity_poly
        }

        protein_entities = {
            r["entity_id"]
            for r in entity_poly
            if r.get("type", "").lower() == "polypeptide(l)"
        }

        seq_by_entity = defaultdict(list)
        scheme_by_chain = defaultdict(list)
        mod_by_position = defaultdict(list)
        conn_by_position = defaultdict(list)
        atom_by_position = defaultdict(list)

        for r in entity_seq:
            seq_by_entity[r["entity_id"]].append(r)

        for r in scheme:
            scheme_by_chain[r["asym_id"]].append(r)

        for r in modifications:

            key = (
                r.get("label_asym_id", ""),
                r.get("label_seq_id", "")
            )

            mod_by_position[key].append(r)

        for r in connections:

            for side in ("ptnr1", "ptnr2"):

                key = (
                    r.get(f"{side}_label_asym_id", ""),
                    r.get(f"{side}_label_seq_id", "")
                )

                conn_by_position[key].append(r)

        selected = defaultdict(set)

        for r in scheme:

            asym = r["asym_id"]
            pos = r["seq_id"]
            comp = r["mon_id"]

            if entity_by_asym.get(asym) not in protein_entities:
                continue

            if comp in SPECIAL:
                selected[(asym, pos)].add(comp)

            if (
                comp == "ASN"
                and (pdb, asym, pos) in asn_keys
            ):
                selected[(asym, pos)].add(comp)

            if (
                pdb == "7a5v"
                and asym == "A"
                and pos == "334"
            ):
                selected[(asym, pos)].add(comp)

        for r in atoms:

            asym = r.get("label_asym_id", "")
            pos = r.get("label_seq_id", "")

            if (asym, pos) not in selected:
                continue

            atom_by_position[(asym, pos)].append(r)

        for (asym, pos), comps in sorted(selected.items()):

            entity = entity_by_asym[asym]

            poly = poly_by_entity[entity]

            entity_key = f"{pdb}|{entity}"

            local_entities[entity_key] = {

                "pdb_id": pdb,
                "entity_id": entity,

                "entity_poly_raw": poly,

                "entity_poly_seq_rows":
                    seq_by_entity[entity]
            }

            chain_rows = [
                r for r in scheme_by_chain[asym]
                if r["seq_id"] == pos
            ]

            entity_rows = [
                r for r in seq_by_entity[entity]
                if r["num"] == pos
            ]

            neighbors = []

            if pos.isdigit():

                neighbors = [
                    r for r in scheme_by_chain[asym]
                    if r["seq_id"].isdigit()
                    and abs(int(r["seq_id"]) - int(pos)) <= 4
                ]

            mod_rows = mod_by_position[(asym, pos)]

            conn_rows = conn_by_position[(asym, pos)]

            atom_rows = atom_by_position[(asym, pos)]

            atom_counts = Counter(
                (
                    r.get("label_comp_id", ""),
                    r.get("label_alt_id", ""),
                    r.get("pdbx_PDB_model_num", ""),
                    r.get("occupancy", "")
                )
                for r in atom_rows
            )

            for comp in sorted(comps):

                local_contexts.append({

                    "pdb_id": pdb,
                    "entity_id": entity,
                    "label_asym_id": asym,
                    "label_seq_id": pos,
                    "raw_component_id": comp,

                    "entity_context_key": entity_key,

                    "component_alternatives":
                        "|".join(sorted({
                            r["mon_id"] for r in chain_rows
                        })),

                    "entity_position_rows_json":
                        json.dumps(entity_rows),

                    "chain_position_rows_json":
                        json.dumps(chain_rows),

                    "neighbor_scheme_rows_json":
                        json.dumps(neighbors),

                    "modification_annotation_count":
                        len(mod_rows),

                    "modification_rows_json":
                        json.dumps(mod_rows),

                    "connection_count":
                        len(conn_rows),

                    "connection_rows_json":
                        json.dumps(conn_rows),

                    "atom_site_row_count":
                        len(atom_rows),

                    "atom_component_altloc_counts_json":
                        json.dumps([
                            {
                                "component": k[0],
                                "altloc": k[1],
                                "model": k[2],
                                "occupancy": k[3],
                                "atom_rows": n
                            }
                            for k, n in sorted(atom_counts.items())
                        ]),

                    "sequence_projection_approved": "FALSE",

                    "training_eligible": "FALSE"
                })

        contexts.extend(local_contexts)
        entity_contexts.update(local_entities)
        success.append(pdb)

    except Exception as exc:

        errors.append({
            "pdb_id": pdb,
            "error": repr(exc)
        })

    attempted = len(success) + len(errors)

    if attempted % 20 == 0 or attempted == len(targets):

        print(
            "AUDITED", attempted, "/", len(targets),
            "ERROR", len(errors),
            "CONTEXTS", len(contexts),
            flush=True
        )


# ==========================================
# 4. Coverage audit
# ==========================================

keys = {
    (
        r["pdb_id"],
        r["label_asym_id"],
        r["label_seq_id"],
        r["raw_component_id"]
    )
    for r in contexts
}

assert len(keys) == len(contexts)

expected_multi = {
    "CRO": 17,
    "CH6": 9,
    "CR2": 8,
    "GYS": 8,
    "CRQ": 6,
    "NRQ": 6,
    "QYG": 3
}

counts = Counter(
    r["raw_component_id"]
    for r in contexts
)

multi_counts = {
    comp: counts[comp]
    for comp in sorted(MULTI)
}

multi_coverage_pass = (
    multi_counts == expected_multi
)

expected_group_keys = {
    (
        r["pdb_id"],
        r["label_asym_id"],
        r["label_seq_id"],
        r["raw_component_id"]
    )
    for r in grouped
    if r["raw_component_id"] in MULTI | {"ASN", "6E4"}
}

missing_group_keys = sorted(
    expected_group_keys - keys
)

micro_keys = {
    ("7a5v", "A", "334", "THR"),
    ("7a5v", "A", "334", "LYS")
}

micro_coverage_pass = micro_keys <= keys

complete = (
    not errors
    and multi_coverage_pass
    and not missing_group_keys
    and micro_coverage_pass
    and counts["ASN"] == 76
    and counts["6E4"] == 1
)


# ==========================================
# 5. Output
# ==========================================

assert contexts, "No residue contexts extracted"

write_csv(
    OUT / "01c_02_special_component_contexts.csv",
    contexts,
    list(contexts[0])
)

write_csv(
    OUT / "01c_02_context_errors.csv",
    errors,
    ["pdb_id", "error"]
)

entity_path = OUT / "01c_02_entity_sequence_contexts.json"

entity_path.write_text(
    json.dumps(entity_contexts, indent=2),
    encoding="utf-8"
)

report = {

    "audit_version": "V3-01C-2",

    "generated_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "input_registry_freeze_sha256":
        sha256(freeze_path),

    "component_inventory_summary_sha256":
        sha256(b_summary_path),

    "grouped_parent_summary_sha256":
        sha256(c_summary_path),

    "target_structures": len(targets),

    "audited_structures": len(success),

    "context_errors": len(errors),

    "residue_component_contexts": len(contexts),

    "entity_sequence_contexts": len(entity_contexts),

    "component_context_counts": dict(counts),

    "expected_multiple_parent_counts":
        expected_multi,

    "observed_multiple_parent_counts":
        multi_counts,

    "multiple_parent_coverage_pass":
        multi_coverage_pass,

    "missing_grouped_evidence_keys":
        missing_group_keys,

    "microheterogeneity_coverage_pass":
        micro_coverage_pass,

    "special_component_context_audit_complete":
        complete,

    "biological_parent_sequence_verified": False,

    "canonical_parent_resolution_complete": False,

    "residue_normalization_complete": False,

    "new_training_approvals": 0
}

report["output_sha256"] = {
    name: sha256(OUT / name)
    for name in [
        "01c_02_special_component_contexts.csv",
        "01c_02_context_errors.csv",
        "01c_02_entity_sequence_contexts.json"
    ]
}

summary_path = OUT / "01c_02_context_summary.json"

summary_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))

if not complete:
    raise SystemExit("V3_01C_02_CONTEXT_COVERAGE_REVIEW")

print("\nV3_01C_02_CONTEXT_AUDIT_FINISHED")
