import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from Bio.PDB import MMCIFParser, MMCIF2Dict
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "processed/deepnano"
REPORTS = ROOT / "reports"

META = PROCESSED / "deepnano_curated_metadata.csv"
MAPPING = PROCESSED / "deepnano_residue_mapping.json"
OUT_CSV = PROCESSED / "deepnano_structure_qc.csv"
OUT_JSON = REPORTS / "deepnano_structure_qc_summary.json"

# These thresholds produce review flags, not exclusions.
RESOLUTION_REVIEW = 3.0
MIN_NB_LENGTH = 90
MAX_AG_LENGTH = 1000

STANDARD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN",
    "GLU", "GLY", "HIS", "ILE", "LEU", "LYS",
    "MET", "PHE", "PRO", "SER", "THR", "TRP",
    "TYR", "VAL",
}

parser = MMCIFParser(QUIET=True, auth_chains=True)

def load_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def scalar(data, field):
    value = data.get(field)
    if isinstance(value, list):
        value = next(
            (v for v in value if v not in (".", "?", "")),
            ""
        )
    if value in (None, ".", "?"):
        return ""
    return str(value)

def resolution_value(data):
    for field in [
        "_refine.ls_d_res_high",
        "_em_3d_reconstruction.resolution",
        "_reflns.d_resolution_high",
    ]:
        raw = scalar(data, field)
        try:
            value = float(raw)
            if np.isfinite(value) and value > 0:
                return value, field
        except (ValueError, TypeError):
            pass
    return None, ""

def residues_for_chain(chain):
    # Include amino-acid residues even if CA is absent.
    return [r for r in chain if is_aa(r, standard=False)]

def residue_sequence(residues):
    return "".join(
        seq1(r.resname, custom_map={"MSE": "M"})
        for r in residues
    )

def atom_statistics(residues):
    missing_ca = 0
    missing_backbone = 0
    nonstandard = Counter()
    altloc_residues = 0
    incomplete_occupancy = 0
    b_factors = []

    for residue in residues:
        if "CA" not in residue:
            missing_ca += 1

        if not all(name in residue for name in ("N", "CA", "C", "O")):
            missing_backbone += 1

        name = residue.resname.upper()
        if name not in STANDARD_AA:
            nonstandard[name] += 1

        atoms = list(residue.get_atoms())

        if any(a.is_disordered() for a in atoms):
            altloc_residues += 1

        if any(
            a.get_occupancy() is not None
            and a.get_occupancy() < 0.999
            for a in atoms
        ):
            incomplete_occupancy += 1

        b_factors.extend(
            float(a.get_bfactor())
            for a in atoms
            if a.get_bfactor() is not None
            and np.isfinite(a.get_bfactor())
        )

    return {
        "missing_ca": missing_ca,
        "missing_backbone": missing_backbone,
        "nonstandard": dict(nonstandard),
        "altloc_residues": altloc_residues,
        "partial_occupancy_residues": incomplete_occupancy,
        "mean_bfactor": (
            round(float(np.mean(b_factors)), 3)
            if b_factors else None
        ),
    }

def check_sequence(csv_seq, structural_seq, index_map):
    if index_map is None:
        if len(csv_seq) != len(structural_seq):
            return False, None
        index_map = list(range(len(csv_seq)))

    if len(index_map) != len(csv_seq):
        return False, None

    aligned = []
    used = set()

    for i, j in enumerate(index_map):
        if j is None:
            return False, None

        if not isinstance(j, int):
            return False, None

        if not 0 <= j < len(structural_seq) or j in used:
            return False, None

        used.add(j)
        aligned.append((csv_seq[i], structural_seq[j]))

    differences = sum(a != b for a, b in aligned)

    return True, differences

metadata = load_csv(META)
mapping_data = json.loads(MAPPING.read_text())

assert len(metadata) == 1184, (
    f"Expected 1184 rows, got {len(metadata)}"
)

groups = defaultdict(list)

for row in metadata:
    groups[row["pdb_id"]].append(row)

results = []

print(
    f"[START] {len(groups)} PDB files / "
    f"{len(metadata)} chain pairs",
    flush=True
)

for index, (pdb, rows) in enumerate(sorted(groups.items()), 1):
    path = ROOT / rows[0]["structure_path"]

    try:
        cif_dict = MMCIF2Dict.MMCIF2Dict(str(path))
        method = scalar(cif_dict, "_exptl.method")
        resolution, resolution_source = resolution_value(cif_dict)

        structure = parser.get_structure(pdb, str(path))
        model = structure[0]
        load_error = ""

    except Exception as exc:
        model = None
        method = ""
        resolution = None
        resolution_source = ""
        load_error = repr(exc)

    for row in rows:
        nb_chain = row["nanobody_chain_auth"]
        ag_chain = row["antigen_chain_auth"]

        flags = []
        chain_info = {}

        if load_error:
            flags.append("STRUCTURE_PARSE_ERROR")
        elif row["curation_status"] == "REVIEW":
            # A REVIEW sample may still have a wrong chain mapping.
            # Retain it, but do not trust its quality measurements
            # as representing the intended biological pair.
            flags.append("CURATION_REVIEW")

        if resolution is None:
            flags.append("RESOLUTION_UNAVAILABLE")
        elif resolution > RESOLUTION_REVIEW:
            flags.append("RESOLUTION_GT_3A")

        for role, chain_id, seq_field in [
            ("nanobody", nb_chain, "seq_nanobody"),
            ("antigen", ag_chain, "seq_antigen"),
        ]:
            empty = {
                "chain_present": False,
                "observed_length": None,
                "missing_ca": None,
                "missing_backbone": None,
                "nonstandard": {},
                "altloc_residues": None,
                "partial_occupancy_residues": None,
                "mean_bfactor": None,
                "mapping_valid": None,
                "mapped_substitutions": None,
            }

            if model is None or chain_id not in model:
                chain_info[role] = empty
                if row["curation_status"] != "REVIEW":
                    flags.append(f"{role.upper()}_CHAIN_MISSING")
                continue

            residues = residues_for_chain(model[chain_id])
            # Mapping indices were built using CA-bearing residues.
            # QC statistics still inspect all observed amino-acid residues.
            mapped_residues = [
                r for r in model[chain_id]
                if r.id[0] == " " and "CA" in r
            ]
            structural_seq = residue_sequence(mapped_residues)
            stats = atom_statistics(residues)

            map_value = None
            if row["mapping_key"]:
                mkey = row["mapping_key"]
                role_key = (
                    "PARATOPE" if role == "nanobody"
                    else "EPITOPE"
                )
                map_value = (
                    mapping_data.get(mkey, {})
                    .get(role_key, {})
                    .get("csv_to_cif")
                )

            mapping_valid, substitutions = check_sequence(
                row[seq_field],
                structural_seq,
                map_value
            )

            chain_info[role] = {
                "chain_present": True,
                "observed_length": len(residues),
                **stats,
                "mapping_valid": mapping_valid,
                "mapped_substitutions": substitutions,
            }

            if row["curation_status"] != "REVIEW":
                if not mapping_valid:
                    flags.append(f"{role.upper()}_MAPPING_INVALID")

                if stats["missing_ca"]:
                    flags.append(f"{role.upper()}_MISSING_CA")

                if stats["missing_backbone"]:
                    flags.append(f"{role.upper()}_BACKBONE_INCOMPLETE")

                if stats["nonstandard"]:
                    flags.append(f"{role.upper()}_NONSTANDARD_RESIDUE")

                if substitutions is not None and substitutions > 1:
                    flags.append(f"{role.upper()}_SEQUENCE_DIFFERENCES")

        nb_len = len(row["seq_nanobody"])
        ag_len = len(row["seq_antigen"])

        if nb_len < MIN_NB_LENGTH:
            flags.append("SHORT_NANOBODY")

        if ag_len > MAX_AG_LENGTH:
            flags.append("LONG_ANTIGEN")

        if row["curation_status"] == "REVIEW":
            qc_status = "CURATION_REVIEW"
        elif (
            "STRUCTURE_PARSE_ERROR" in flags
            or any(f.endswith("_CHAIN_MISSING") for f in flags)
            or any(f.endswith("_MAPPING_INVALID") for f in flags)
        ):
            qc_status = "FAIL"
        elif flags:
            qc_status = "CHECK"
        else:
            qc_status = "PASS"

        record = {
            "sample_id": row["sample_id"],
            "pdb_id": pdb,
            "nanobody_chain_auth": nb_chain,
            "antigen_chain_auth": ag_chain,
            "curation_status": row["curation_status"],
            "experimental_method": method,
            "resolution_angstrom": (
                resolution if resolution is not None else ""
            ),
            "resolution_source": resolution_source,
            "nanobody_csv_length": nb_len,
            "antigen_csv_length": ag_len,
            "nanobody_observed_length":
                chain_info["nanobody"]["observed_length"],
            "antigen_observed_length":
                chain_info["antigen"]["observed_length"],
            "nanobody_missing_ca":
                chain_info["nanobody"]["missing_ca"],
            "antigen_missing_ca":
                chain_info["antigen"]["missing_ca"],
            "nanobody_missing_backbone":
                chain_info["nanobody"]["missing_backbone"],
            "antigen_missing_backbone":
                chain_info["antigen"]["missing_backbone"],
            "nanobody_nonstandard": json.dumps(
                chain_info["nanobody"]["nonstandard"]
            ),
            "antigen_nonstandard": json.dumps(
                chain_info["antigen"]["nonstandard"]
            ),
            "nanobody_altloc_residues":
                chain_info["nanobody"]["altloc_residues"],
            "antigen_altloc_residues":
                chain_info["antigen"]["altloc_residues"],
            "nanobody_partial_occupancy":
                chain_info["nanobody"]["partial_occupancy_residues"],
            "antigen_partial_occupancy":
                chain_info["antigen"]["partial_occupancy_residues"],
            "nanobody_mean_bfactor":
                chain_info["nanobody"]["mean_bfactor"],
            "antigen_mean_bfactor":
                chain_info["antigen"]["mean_bfactor"],
            "nanobody_mapping_valid":
                chain_info["nanobody"]["mapping_valid"],
            "antigen_mapping_valid":
                chain_info["antigen"]["mapping_valid"],
            "nanobody_mapped_substitutions":
                chain_info["nanobody"]["mapped_substitutions"],
            "antigen_mapped_substitutions":
                chain_info["antigen"]["mapped_substitutions"],
            "qc_status": qc_status,
            "qc_flags": ";".join(sorted(set(flags))),
            "load_error": load_error,
        }
        results.append(record)

    if index % 50 == 0 or index == len(groups):
        print(
            f"[PROGRESS] {index}/{len(groups)} PDBs, "
            f"{len(results)}/{len(metadata)} pairs",
            flush=True
        )

assert len(results) == len(metadata)

with OUT_CSV.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

status_counts = Counter(r["qc_status"] for r in results)
method_counts = Counter(
    r["experimental_method"] or "UNKNOWN" for r in results
)
flag_counts = Counter(
    flag
    for r in results
    for flag in r["qc_flags"].split(";")
    if flag
)

summary = {
    "total_chain_pairs": len(results),
    "unique_pdb_ids": len(groups),
    "qc_status_counts": dict(status_counts),
    "method_counts": dict(method_counts),
    "flag_counts": dict(flag_counts),
    "thresholds": {
        "resolution_review_angstrom": RESOLUTION_REVIEW,
        "min_nanobody_length": MIN_NB_LENGTH,
        "max_antigen_length": MAX_AG_LENGTH,
    },
    "notes": [
        "No samples were removed",
        "Resolution thresholds are review flags only",
        "Observed residue length is not full biological-sequence coverage",
        "Original curation status is preserved",
        "No contact matrix or model graph was generated",
    ],
}

OUT_JSON.write_text(json.dumps(summary, indent=2))

print("\n=== STRUCTURE QC SUMMARY ===", flush=True)
print("QC status:", dict(status_counts), flush=True)
print("Methods:", dict(method_counts), flush=True)
print("Flags:", dict(flag_counts), flush=True)
print("Saved:", OUT_CSV, flush=True)
print("Saved:", OUT_JSON, flush=True)
