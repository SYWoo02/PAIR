import os
import csv
import json
import gzip
import io
import hashlib

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

CHEM = Path(os.environ["CHEM"])
REG = Path(os.environ["REG"])

VERSION = "V3-01C-3C-2B-2"

# ============================================================
# 1. Utilities
# ============================================================

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(
        newline="", encoding="utf-8"
    ) as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):

    assert rows

    with path.open(
        "x", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return (
        row["pdb_id"].lower(),
        row["label_asym_id"],
        row["label_seq_id"],
        row["raw_component_id"],
    )


def category(d, prefix):

    cols = {
        k[len(prefix):]: (
            v if isinstance(v, list) else [v]
        )
        for k, v in d.items()
        if k.startswith(prefix)
    }

    if not cols:
        return []

    lengths = {len(v) for v in cols.values()}

    assert len(lengths) == 1, prefix

    return [
        {k: v[i] for k, v in cols.items()}
        for i in range(next(iter(lengths)))
    ]


# ============================================================
# 2. Upstream hash validation
# ============================================================

freeze_path = REG / "00f_input_registry_freeze.json"

freeze_hash = sha256(freeze_path)

assert freeze_hash == (
    "e22f37122d7881c46e3eb991ebcdf7590"
    "ffe537394640d9584b5c576aacf967e"
)

freeze = read_json(freeze_path)

for group in ("input_files", "output_files"):

    for filename, expected in freeze[group].items():

        assert sha256(Path(filename)) == expected, filename

summary_path = CHEM / (
    "01c_03c_02a_remaining_context_summary.json"
)

summary = read_json(summary_path)

assert summary["input_registry_freeze_sha256"] == freeze_hash
assert summary["remaining_context_coverage_pass"] is True
assert summary["extracted_contexts"] == 117
assert summary["normalization_policy_frozen"] is False

verified_summaries = {
    summary_path.name: sha256(summary_path)
}

for name, expected in summary[
    "upstream_summary_sha256"
].items():

    assert sha256(CHEM / name) == expected, name

    verified_summaries[name] = expected

for name in verified_summaries:

    s = read_json(CHEM / name)

    for filename, expected in s["output_sha256"].items():

        assert sha256(CHEM / filename) == expected, filename

print("UPSTREAM_HASH_AUDIT_PASS")


# ============================================================
# 3. Load remaining contexts and base policies
# ============================================================

contexts = read_csv(
    CHEM / "01c_03c_02a_remaining_contexts.csv"
)

assert len(contexts) == 117
assert len({key(r) for r in contexts}) == 117

base_rows = read_csv(
    CHEM / "01c_03b_component_policy_candidate.csv"
)

base = {
    r["raw_component_id"]: r
    for r in base_rows
}

assert len(base_rows) == len(base) == 83

registry = {
    r["pdb_id"].lower(): r
    for r in read_csv(
        REG / "00f_structure_registry.csv"
    )
}

assert len(registry) == 1930


def load_structure(pdb):

    r = registry[pdb]

    path = Path(r["selected_structure_path"])

    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            raw = f.read()
    else:
        raw = path.read_bytes()

    assert hashlib.sha256(raw).hexdigest() == (
        r["content_sha256"]
    ), pdb

    return MMCIF2Dict(
        io.StringIO(raw.decode("utf-8"))
    )


# ============================================================
# 4. Verify FC0 residue-specific context
# ============================================================

fc0 = [
    r for r in contexts
    if r["raw_component_id"] == "FC0"
]

assert len(fc0) == 1

fc0 = fc0[0]

assert key(fc0) == ("8xiq", "F", "2", "FC0")

assert fc0["terminal_position_status"] == (
    "INTERNAL_POSITION"
)

assert fc0["position_aligned_aa"] == "X"

d = load_structure("8xiq")

entity = [
    r for r in category(d, "_entity.")
    if r["id"] == "6"
]

assert len(entity) == 1
assert entity[0]["src_method"] == "syn"

scheme = [
    r for r in category(d, "_pdbx_poly_seq_scheme.")
    if r["asym_id"] == "F"
]

scheme_map = {
    r["seq_id"]: r["mon_id"]
    for r in scheme
}

assert len(scheme) == 4

assert scheme_map == {
    "1": "NIT",
    "2": "FC0",
    "3": "NLE",
    "4": "A1D5B",
}

expected_links = {
    frozenset({
        ("1", "NIT", "N1"),
        ("2", "FC0", "C"),
    }),
    frozenset({
        ("2", "FC0", "C1"),
        ("3", "NLE", "N"),
    }),
    frozenset({
        ("3", "NLE", "C"),
        ("4", "A1D5B", "N"),
    }),
}

observed_links = set()

for r in category(d, "_struct_conn."):

    if r.get("conn_type_id") != "covale":
        continue

    if not all(
        r.get(f"ptnr{i}_label_asym_id") == "F"
        for i in (1, 2)
    ):
        continue

    if not all(
        r.get(f"ptnr{i}_symmetry") == "1_555"
        for i in (1, 2)
    ):
        continue

    link = frozenset(
        (
            r[f"ptnr{i}_label_seq_id"],
            r[f"ptnr{i}_label_comp_id"],
            r[f"ptnr{i}_label_atom_id"],
        )
        for i in (1, 2)
    )

    observed_links.add(link)

assert expected_links <= observed_links

assert {
    r["auth_seq_num"] for r in scheme
} == {"401"}

assert {
    r["auth_mon_id"] for r in scheme
} == {"LIG"}

print("FC0_COVALENT_CONTEXT_VERIFIED")
print("FC0_SYNTHETIC_ENTITY_VERIFIED")
print("AUTHOR_MAPPING_MANY_TO_ONE_VERIFIED")

del d


# ============================================================
# 5. Verify absent polymer positions
# ============================================================

absent = [
    r for r in contexts
    if int(r["atom_site_row_count"]) == 0
]

assert len(absent) == 16

assert Counter(
    r["raw_component_id"] for r in absent
) == Counter({
    "MSE": 12,
    "SEP": 2,
    "TPO": 2,
})

absent_groups = defaultdict(list)

for r in absent:
    absent_groups[r["pdb_id"]].append(r)

verified_absent = set()

for pdb, members in sorted(absent_groups.items()):

    d = load_structure(pdb)

    chains = d["_atom_site.label_asym_id"]
    positions = d["_atom_site.label_seq_id"]

    assert len(chains) == len(positions)

    observed_positions = set(zip(chains, positions))

    for r in members:

        pos = (
            r["label_asym_id"],
            r["label_seq_id"],
        )

        assert pos not in observed_positions, key(r)

        verified_absent.add(key(r))

    del d

assert len(verified_absent) == 16

print("ABSENT_POLYMER_POSITIONS_VERIFIED:", 16)


# ============================================================
# 6. Chemical subtype decisions
# ============================================================

subtypes = {
    "2ML": "ALPHA_METHYLATED_AMINO_ACID",
    "AIB": "ALPHA_ALPHA_DISUBSTITUTED_AMINO_ACID",
    "MLE": "BACKBONE_N_METHYLATED_AMINO_ACID",
    "MVA": "BACKBONE_N_METHYLATED_AMINO_ACID",
    "SAR": "N_METHYLGLYCINE",
    "BMT": "N_METHYLATED_SIDECHAIN_MODIFIED_AA",
    "MSE": "SELENIUM_SUBSTITUTED_AA",
    "MLY": "SIDECHAIN_DIMETHYLATED_AA",
    "SEP": "PHOSPHORYLATED_AA",
    "TPO": "PHOSPHORYLATED_AA",
    "TYS": "SULFATED_AA",
    "TY5": "O_BENZYL_MODIFIED_AA",
    "4PH": "SIDECHAIN_METHYLATED_AA",
    "ABA": "NONCANONICAL_ALPHA_AMINO_ACID",
    "HRG": "SIDECHAIN_EXTENDED_AA",
    "NLE": "NONCANONICAL_ALPHA_AMINO_ACID",
    "PCA": "CYCLIZED_GLUTAMATE_GLUTAMINE_DERIVATIVE",
    "N7P": "N_ACETYLATED_PROLINE",
    "LPD": "C_TERMINAL_PROLINAMIDE",
    "A1D5B": "CARBOXYL_METHYL_ESTER",
    "FC0": "N_CARBOXYLATED_PHENYLALANINE",
    "A1D5E": "SIDECHAIN_MODIFIED_PROLINE",
    "LE1": "SULFANYL_MODIFIED_VALINE",
}

expected_counts = {
    comp: int(n)
    for comp, n in summary[
        "component_context_counts"
    ].items()
}

assert set(subtypes) == set(expected_counts)
assert len(subtypes) == 23


# ============================================================
# 7. Construct adjudication records
# ============================================================

rows = []

for r in sorted(contexts, key=key):

    comp = r["raw_component_id"]
    old = base[comp]

    old_aa = old["position_aligned_aa"]
    old_class = old["normalization_class"]

    assert old_aa == r["position_aligned_aa"]
    assert old_class == r["normalization_class"]

    new_aa = old_aa
    new_class = old_class

    decision = "RETAIN_BASE_PROJECTION"

    if comp == "FC0":

        assert key(r) == key(fc0)

        new_class = "NONSTANDARD_LINKAGE_CONTEXT"

        decision = (
            "RETAIN_PROJECTION_REFINE_RESIDUE_CLASS"
        )

    if key(r) in verified_absent:

        atom_status = (
            "POSITION_ABSENT_FROM_NUMBERED_ATOM_SITE"
        )

        observed_node_status = (
            "NO_NUMBERED_OBSERVED_NODE"
        )

    else:

        assert int(r["atom_site_row_count"]) > 0

        atom_status = "COMPONENT_ATOM_SITE_PRESENT"

        observed_node_status = (
            "PENDING_STRUCTURAL_QC"
        )

    rows.append({
        "pdb_id": r["pdb_id"],
        "entity_id": r["entity_id"],
        "label_asym_id": r["label_asym_id"],
        "label_seq_id": r["label_seq_id"],
        "raw_component_id": comp,
        "base_normalization_class": old_class,
        "adjudicated_normalization_class": new_class,
        "chemical_subtype": subtypes[comp],
        "chemical_subtype_evidence": (
            "CCD_NAME_AND_COMPONENT_CONTEXT"
        ),
        "base_position_aligned_aa": old_aa,
        "adjudicated_position_aligned_aa": new_aa,
        "parent_aa_candidate": r[
            "parent_aa_candidate"
        ],
        "terminal_position_status": r[
            "terminal_position_status"
        ],
        "atom_site_status": atom_status,
        "observed_node_status": observed_node_status,
        "adjudication_decision": decision,
        "preserve_polymer_position": "TRUE",
        "preserve_raw_chemistry": "TRUE",
        "allow_sequence_expansion": "FALSE",
        "backbone_geometry_verified": "FALSE",
        "atom_bond_topology_verified": "FALSE",
        "biological_precursor_verified": "FALSE",
        "normalization_policy_frozen": "FALSE",
        "training_eligible": "FALSE",
    })


# ============================================================
# 8. Validate decisions
# ============================================================

assert len(rows) == 117
assert len({key(r) for r in rows}) == 117

assert {key(r) for r in rows} == {
    key(r) for r in contexts
}

assert Counter(
    r["raw_component_id"] for r in rows
) == Counter(expected_counts)

aa_changes = [
    r for r in rows
    if r["base_position_aligned_aa"]
    != r["adjudicated_position_aligned_aa"]
]

class_changes = [
    r for r in rows
    if r["base_normalization_class"]
    != r["adjudicated_normalization_class"]
]

assert len(aa_changes) == 0
assert len(class_changes) == 1
assert key(class_changes[0]) == key(fc0)

assert all(
    r["training_eligible"] == "FALSE"
    for r in rows
)

print("\n===== ADJUDICATION COUNTS =====")

for name, n in sorted(Counter(
    r["adjudication_decision"]
    for r in rows
).items()):

    print(name, n)

print("\nAA_CHANGES:", len(aa_changes))
print("RESIDUE_CLASS_CHANGES:", len(class_changes))

print("\n===== STRUCTURAL AVAILABILITY =====")

for name, n in sorted(Counter(
    r["atom_site_status"]
    for r in rows
).items()):

    print(name, n)


# ============================================================
# 9. Save outputs
# ============================================================

output_path = CHEM / (
    "01c_03c_02b_02_chemical_adjudication.csv"
)

summary_out = CHEM / (
    "01c_03c_02b_02_chemical_adjudication_summary.json"
)

for path in (output_path, summary_out):

    assert not path.exists(), (
        f"OUTPUT ALREADY EXISTS: {path}"
    )

write_csv(output_path, rows)

result = {
    "audit_version": VERSION,
    "generated_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "input_registry_freeze_sha256": freeze_hash,
    "upstream_summary_sha256": verified_summaries,
    "adjudicated_components": len(subtypes),
    "adjudicated_residue_component_entries": len(rows),
    "position_aligned_aa_changes": len(aa_changes),
    "residue_class_changes": len(class_changes),
    "fc0_covalent_context_verified": True,
    "fc0_residue_class_refined": True,
    "fc0_projection_retained": True,
    "verified_absent_numbered_positions": len(
        verified_absent
    ),
    "author_mapping_many_to_one_example_verified": True,
    "remaining_context_adjudication_complete": True,
    "chemical_policy_adjudication_complete": False,
    "integrated_policy_validation_complete": False,
    "atom_bond_topology_verified": False,
    "backbone_geometry_verified": False,
    "normalization_policy_frozen": False,
    "residue_normalization_complete": False,
    "biological_precursor_verified": False,
    "new_training_approvals": 0,
    "output_sha256": {
        output_path.name: sha256(output_path)
    },
}

with summary_out.open("x", encoding="utf-8") as f:

    json.dump(
        result, f,
        indent=2,
        ensure_ascii=False
    )

    f.write("\n")

print("\n===== CHEMICAL ADJUDICATION SUMMARY =====")

print(json.dumps(
    result,
    indent=2,
    ensure_ascii=False
))

print("\nV3_01C_03C_02B_02_ADJUDICATION_FINISHED")
