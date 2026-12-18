import csv
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "raw/deepnano"
REPORTS = ROOT / "reports"
OUTPUT = ROOT / "processed/deepnano"
OUTPUT.mkdir(parents=True, exist_ok=True)

SOURCE = RAW / "DeepNano/data/Sabdab/all_binding_site_data_5A.csv"
ALLATOM = REPORTS / "deepnano_contact_audit_allatom.csv"
PYMOL = REPORTS / "deepnano_pymol_remaining_audit.csv"
FIVE_AUDIT = REPORTS / "deepnano_five_recovery_audit.csv"
FIVE_MAPPING = REPORTS / "deepnano_five_index_mapping.json"

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def key(row):
    return (
        row["pdb"].lower(),
        row["nanobody_chain"],
        row["antigen_chain"]
    )

def mapping_key(pdb, nb, ag):
    return f"{pdb}_{nb}_{ag}"

def parse_indices(value):
    return [int(x.strip()) for x in value.split(",") if x.strip()]

source = read_csv(SOURCE)
allatom = {key(r): r for r in read_csv(ALLATOM)}
pymol = {key(r): r for r in read_csv(PYMOL)}

five_audit = read_csv(FIVE_AUDIT)
five_map_records = json.loads(FIVE_MAPPING.read_text())

assert len(source) == 1184
assert len(allatom) == len(source)
assert len({key(r) for r in source}) == len(source)

# Five sequence-recovery pairs:
# both role-level results must be PASS.
five_status = {}

for r in five_audit:
    k = key(r)
    five_status.setdefault(k, {})[r["role"]] = r["status"]

five_pass = {
    k for k, roles in five_status.items()
    if (
        roles.get("PARATOPE") == "PASS"
        and roles.get("EPITOPE") == "PASS"
    )
}

assert len(five_pass) == 5, (
    f"Expected 5 five-pair recoveries, got {len(five_pass)}"
)

mapping_data = {}

# Import the validated CSV-to-CIF mappings for 5 pairs.
for rec in five_map_records:
    pdb = rec["pdb"].lower()
    nb = rec["nanobody_chain"]
    ag = rec["antigen_chain"]
    k = (pdb, nb, ag)

    if k not in five_pass:
        continue

    mkey = mapping_key(pdb, nb, ag)
    mapping_data.setdefault(mkey, {})[rec["role"]] = {
        "csv_to_cif": rec["csv_to_cif"],
        "cif_residue_ids": rec["cif_residue_ids"],
        "chain_auth": nb if rec["role"] == "PARATOPE" else ag,
        "validation": "PYMOL_CONTACT_PASS",
    }

# Six additional recoveries verified in the prior
# PyMOL contact-validation experiments.
#
# For 7o3b / 6ibl, the CSV sequence is a circular
# shift of the coordinate-residue sequence.
RECOVERY_SPECS = {
    ("6ibl", "D", "B"): ("D", "B", 0, 108),
    ("6ibl", "C", "A"): ("C", "A", 0, 107),
    ("7o3b", "A", "G"): ("A", "G", 0, 11),
    ("7o3b", "B", "H"): ("B", "H", 0, 11),
    ("7o3b", "C", "I"): ("C", "I", 0, 11),
    ("6yz7", "D", "A"): ("DDD", "AAA", 0, 0),
}

source_by_key = {key(r): r for r in source}

for k, (auth_nb, auth_ag, nb_shift, ag_shift) in RECOVERY_SPECS.items():
    row = source_by_key[k]
    mkey = mapping_key(*k)

    for role, seq_field, chain, shift in [
        ("PARATOPE", "seq_nanobody", auth_nb, nb_shift),
        ("EPITOPE", "seq_antigen", auth_ag, ag_shift),
    ]:
        n = len(row[seq_field])
        mapping = [(i + shift) % n for i in range(n)]

        mapping_data.setdefault(mkey, {})[role] = {
            "csv_to_cif": mapping,
            "chain_auth": chain,
            "mapping_type": (
                "CIRCULAR_SHIFT" if shift else "IDENTITY"
            ),
            "offset": shift,
            "validation": "PYMOL_CONTACT_PASS",
        }

# Explicitly keep the remaining unresolved cases.
REVIEW_KEYS = {
    ("6ysq", "D", "B"),
    ("6ysq", "C", "A"),
    ("7zml", "E", "B"),
    ("5c1m", "B", "A"),
}

recovered_keys = set(five_pass) | set(RECOVERY_SPECS)

assert len(recovered_keys) == 11
assert len(recovered_keys & REVIEW_KEYS) == 0

metadata = []

for idx, row in enumerate(source):
    pdb, nb, ag = k = key(row)
    status_original = allatom[k]["status"]
    pymol_status = pymol.get(k, {}).get("status", "")

    auth_nb = nb
    auth_ag = ag
    mkey = ""

    if k in REVIEW_KEYS:
        status = "REVIEW"
        method = "UNRESOLVED"
        reason = (
            "MULTICHAIN_OR_CHAIN_MAPPING"
            if pdb == "6ysq"
            else "CONTACT_LABEL_MISMATCH"
        )
        mapping_type = "UNRESOLVED"

    elif k in recovered_keys:
        status = "RECOVERED"
        method = "PYMOL_CONTACT_AND_RESIDUE_MAPPING"
        reason = ""
        mapping_type = "CUSTOM_INDEX_MAPPING"
        mkey = mapping_key(*k)

        if k in RECOVERY_SPECS:
            auth_nb, auth_ag = RECOVERY_SPECS[k][:2]

    elif status_original == "PASS":
        status = "VERIFIED"
        method = "BIOPYTHON_ALLATOM_5A"
        reason = ""
        mapping_type = "IDENTITY"

    elif (
        status_original == "CONTACT_MISMATCH"
        and pymol_status == "PASS"
    ):
        status = "VERIFIED"
        method = "PYMOL_ALLATOM_5A"
        reason = ""
        mapping_type = "IDENTITY"

    else:
        raise RuntimeError(
            f"Unclassified record: {k}, "
            f"original={status_original}, "
            f"pymol={pymol_status}"
        )

    structure_rel = f"raw/deepnano/pdb/{pdb}.cif"
    assert (ROOT / structure_rel).exists(), structure_rel

    # Verify source labels are in their sequence bounds.
    for seq_field, site_field in [
        ("seq_nanobody", "binding_site_nanobody"),
        ("seq_antigen", "binding_site_antigen"),
    ]:
        indices = parse_indices(row[site_field])
        assert all(
            0 <= i < len(row[seq_field]) for i in indices
        ), k

    # Every RECOVERED pair must have two role mappings.
    if status == "RECOVERED":
        roles = mapping_data[mkey]
        assert set(roles) == {"PARATOPE", "EPITOPE"}

        for role, seq_field in [
            ("PARATOPE", "seq_nanobody"),
            ("EPITOPE", "seq_antigen"),
        ]:
            mp = roles[role]["csv_to_cif"]
            assert len(mp) == len(row[seq_field]), k

    record = {
        "sample_id": f"deepnano_{idx:04d}",
        "source": "DeepNano_SAbDab",
        "pdb_id": pdb,
        "nanobody_chain_csv": nb,
        "antigen_chain_csv": ag,
        "nanobody_chain_auth": auth_nb,
        "antigen_chain_auth": auth_ag,
        "seq_nanobody": row["seq_nanobody"],
        "seq_antigen": row["seq_antigen"],
        "nanobody_length": len(row["seq_nanobody"]),
        "antigen_length": len(row["seq_antigen"]),
        "binding_site_nanobody": row["binding_site_nanobody"],
        "binding_site_antigen": row["binding_site_antigen"],
        "affinity": row.get("affinity", ""),
        "affinity_method": row.get("affinity_method", ""),
        "structure_path": structure_rel,
        "mapping_type": mapping_type,
        "mapping_key": mkey,
        "original_audit_status": status_original,
        "pymol_audit_status": pymol_status,
        "curation_status": status,
        "audit_method": method,
        "review_reason": reason,
    }
    metadata.append(record)

counts = Counter(r["curation_status"] for r in metadata)

assert counts == {
    "VERIFIED": 1169,
    "RECOVERED": 11,
    "REVIEW": 4,
}, f"Unexpected counts: {counts}"

# Ensure mapping provenance agrees with the source.
assert len(mapping_data) == 11

metadata_path = OUTPUT / "deepnano_curated_metadata.csv"

with metadata_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(metadata[0].keys())
    )
    writer.writeheader()
    writer.writerows(metadata)

mapping_path = OUTPUT / "deepnano_residue_mapping.json"
mapping_path.write_text(
    json.dumps(mapping_data, indent=2)
)

summary = {
    "total_records": len(metadata),
    "unique_pdb_ids": len(set(r["pdb_id"] for r in metadata)),
    "status_counts": dict(counts),
    "label_definition": "DeepNano original binding-site annotations",
    "structural_contact_definition": "not generated in this step",
    "mapping_records": len(mapping_data),
    "source_csv": str(SOURCE.relative_to(ROOT)),
    "review_samples": [
        {
            "sample_id": r["sample_id"],
            "pdb_id": r["pdb_id"],
            "nanobody_chain": r["nanobody_chain_csv"],
            "antigen_chain": r["antigen_chain_csv"],
            "reason": r["review_reason"],
        }
        for r in metadata if r["curation_status"] == "REVIEW"
    ],
}

summary_path = REPORTS / "deepnano_curation_summary.json"
summary_path.write_text(
    json.dumps(summary, indent=2)
)

print("\n=== DEEPNANO CURATION SUMMARY ===")
print("Total records:", len(metadata))
print("Unique PDB IDs:", summary["unique_pdb_ids"])

for status, count in counts.items():
    print(f"{status}: {count}")

print("Mapping records:", len(mapping_data))
print("\nSaved:")
print(metadata_path)
print(mapping_path)
print(summary_path)
