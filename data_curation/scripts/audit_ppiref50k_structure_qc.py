import argparse
import csv
import json
import math
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"
REPORT = ROOT / "reports"

MANIFEST = PROC / "ppiref50k_curation_manifest.csv"
OUTPUT = PROC / "ppiref50k_structure_qc.csv"
SUMMARY = REPORT / "ppiref50k_structure_qc_summary.json"

PATH_COLUMNS = (
    "interface_structure_path",
    "structure_path",
    "pdb_path",
    "interface_pdb_path",
)

def find_path(value, extra_root=None):
    if not value:
        return None

    p = Path(value).expanduser()
    candidates = [p]

    if not p.is_absolute():
        candidates += [
            ROOT / p,
            ROOT / "raw" / p,
            ROOT / "processed" / p,
            ROOT / "raw/ppiref" / p,
        ]

    if extra_root:
        candidates += [
            extra_root / p.name,
            extra_root / p,
        ]

        # Allow rebasing old absolute PPIRef paths.
        parts = p.parts
        for marker in ("ppi_6A", "ppiref"):
            if marker in parts:
                i = parts.index(marker)
                candidates.append(
                    extra_root.joinpath(*parts[i:])
                )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return None

def atom_is_hydrogen(element, atom_name):
    e = element.upper().strip()
    if e:
        return e in {"H", "D"}

    name = atom_name.strip().upper().lstrip("0123456789")
    return name.startswith(("H", "D"))

def parse_structure(path):
    residues = defaultdict(lambda: defaultdict(dict))
    total_atom_records = 0
    bad_coordinates = 0
    alternate_locations = 0
    multiple_models = False

    # Only the first model is evaluated.
    seen_model = False

    with path.open("rt", errors="replace") as f:
        for line in f:
            record = line[:6].strip()

            if record == "MODEL":
                if seen_model:
                    multiple_models = True
                    break
                seen_model = True
                continue

            if record == "ENDMDL":
                break

            if record not in {"ATOM", "HETATM"}:
                continue

            total_atom_records += 1

            try:
                chain = line[21:22].strip()
                atom_name = line[12:16].strip()
                altloc = line[16:17].strip()
                resname = line[17:20].strip()
                resseq = line[22:26].strip()
                icode = line[26:27].strip()
                xyz = (
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                )

                if not all(math.isfinite(x) for x in xyz):
                    raise ValueError("Non-finite coordinate")

                occupancy_text = line[54:60].strip()
                occupancy = (
                    float(occupancy_text)
                    if occupancy_text else 0.0
                )
                element = line[76:78].strip()

            except (ValueError, IndexError):
                bad_coordinates += 1
                continue

            if altloc:
                alternate_locations += 1

            key = (resseq, icode, resname)
            atom_key = atom_name

            # Prefer blank/A altloc when occupancy is tied.
            preference = (
                occupancy,
                2 if not altloc else 1 if altloc == "A" else 0
            )

            candidate = (
                preference,
                np.asarray(xyz, dtype=np.float64),
                element,
                record,
            )

            old = residues[chain][key].get(atom_key)
            if old is None or preference > old[0]:
                residues[chain][key][atom_key] = candidate

    chains = {}

    for chain, all_residues in residues.items():
        accepted = {}

        for rid, atoms in all_residues.items():
            has_atom_record = any(
                item[3] == "ATOM" for item in atoms.values()
            )
            backbone = sum(
                name in atoms for name in ("N", "CA", "C")
            )

            # Exclude ligands/ions. Retain modified residues
            # with recognizable protein backbone geometry.
            if has_atom_record or backbone >= 2:
                accepted[rid] = atoms

        coords = []
        atom_residue_ids = []
        missing_ca = 0

        for rid, atoms in accepted.items():
            if "CA" not in atoms:
                missing_ca += 1

            for atom_name, item in atoms.items():
                _, xyz, element, _ = item

                if atom_is_hydrogen(element, atom_name):
                    continue

                coords.append(xyz)
                atom_residue_ids.append(rid)

        chains[chain] = {
            "residues": len(accepted),
            "missing_ca": missing_ca,
            "coords": np.asarray(coords).reshape(-1, 3),
            "atom_residue_ids": atom_residue_ids,
        }

    return {
        "chains": chains,
        "total_atom_records": total_atom_records,
        "bad_coordinates": bad_coordinates,
        "alternate_locations": alternate_locations,
        "multiple_models": multiple_models,
    }

def analyze(ppi_id, path, cutoff):
    result = {
        "ppi_id": ppi_id,
        "structure_path": str(path) if path else "",
        "expected_chain_1": "",
        "expected_chain_2": "",
        "residues_chain_1": 0,
        "residues_chain_2": 0,
        "heavy_atoms_chain_1": 0,
        "heavy_atoms_chain_2": 0,
        "missing_ca_chain_1": 0,
        "missing_ca_chain_2": 0,
        "contact_pairs_6a": 0,
        "contact_residues_chain_1": 0,
        "contact_residues_chain_2": 0,
        "minimum_distance": "",
        "bad_coordinates": 0,
        "alternate_locations": 0,
        "total_atom_records": 0,
        "flags": "",
        "structure_qc": "",
    }

    if path is None:
        result["structure_qc"] = "STRUCTURE_QC_REVIEW"
        result["flags"] = "FILE_MISSING"
        return result

    parts = ppi_id.rsplit("_", 2)

    if len(parts) != 3:
        result["structure_qc"] = "STRUCTURE_QC_REVIEW"
        result["flags"] = "INVALID_PPI_ID"
        return result

    _, chain_a, chain_b = parts
    result["expected_chain_1"] = chain_a
    result["expected_chain_2"] = chain_b

    try:
        structure = parse_structure(path)
    except Exception as exc:
        result["structure_qc"] = "STRUCTURE_QC_REVIEW"
        result["flags"] = "PARSE_ERROR:" + str(exc)[:100]
        return result

    flags = []

    result["bad_coordinates"] = structure["bad_coordinates"]
    result["alternate_locations"] = structure["alternate_locations"]
    result["total_atom_records"] = structure["total_atom_records"]

    if structure["bad_coordinates"]:
        flags.append("INVALID_COORDINATES")

    if structure["alternate_locations"]:
        flags.append("ALTERNATE_LOCATIONS")

    if structure["multiple_models"]:
        flags.append("MULTIPLE_MODELS_FIRST_ONLY")

    chains = structure["chains"]

    if chain_a == chain_b:
        flags.append("DUPLICATE_CHAIN_IDS")

    if chain_a not in chains or chain_b not in chains:
        flags.append("EXPECTED_CHAIN_MISSING")
    else:
        a = chains[chain_a]
        b = chains[chain_b]

        result["residues_chain_1"] = a["residues"]
        result["residues_chain_2"] = b["residues"]
        result["heavy_atoms_chain_1"] = len(a["coords"])
        result["heavy_atoms_chain_2"] = len(b["coords"])
        result["missing_ca_chain_1"] = a["missing_ca"]
        result["missing_ca_chain_2"] = b["missing_ca"]

        if not a["residues"] or not b["residues"]:
            flags.append("EMPTY_PROTEIN_CHAIN")

        if len(a["coords"]) == 0 or len(b["coords"]) == 0:
            flags.append("EMPTY_HEAVY_ATOMS")

        if a["missing_ca"] or b["missing_ca"]:
            flags.append("MISSING_CA")

        if (
            len(a["coords"]) > 0
            and len(b["coords"]) > 0
            and chain_a != chain_b
        ):
            ta = cKDTree(a["coords"])
            tb = cKDTree(b["coords"])

            nearest, _ = ta.query(b["coords"], k=1)
            result["minimum_distance"] = round(
                float(nearest.min()), 4
            )

            contact_neighbors = ta.query_ball_tree(
                tb, r=cutoff
            )

            pair_count = 0
            contact_res_a = set()
            contact_res_b = set()

            for i, neighbors in enumerate(contact_neighbors):
                if not neighbors:
                    continue

                pair_count += len(neighbors)
                contact_res_a.add(a["atom_residue_ids"][i])

                for j in neighbors:
                    contact_res_b.add(b["atom_residue_ids"][j])

            result["contact_pairs_6a"] = pair_count
            result["contact_residues_chain_1"] = len(contact_res_a)
            result["contact_residues_chain_2"] = len(contact_res_b)

            if pair_count == 0:
                flags.append("NO_CONTACT_WITHIN_6A")

    fatal = {
        "INVALID_COORDINATES",
        "DUPLICATE_CHAIN_IDS",
        "EXPECTED_CHAIN_MISSING",
        "EMPTY_PROTEIN_CHAIN",
        "EMPTY_HEAVY_ATOMS",
        "NO_CONTACT_WITHIN_6A",
    }

    # A chain with zero CA cannot support residue-level
    # geometric encoding.
    if (
        chain_a in chains and chain_b in chains
        and (
            result["missing_ca_chain_1"] == result["residues_chain_1"]
            or result["missing_ca_chain_2"] == result["residues_chain_2"]
        )
    ):
        fatal.add("MISSING_CA")

    if any(flag in fatal for flag in flags):
        status = "STRUCTURE_QC_REVIEW"
    elif flags:
        status = "STRUCTURE_QC_PASS_WITH_FLAGS"
    else:
        status = "STRUCTURE_QC_PASS"

    result["flags"] = ";".join(flags)
    result["structure_qc"] = status
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--structure-root", type=Path, default=None,
        help="Optional root containing PPIRef interface PDBs"
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cutoff", type=float, default=6.0)
    parser.add_argument(
        "--output", type=Path, default=OUTPUT
    )
    args = parser.parse_args()

    if args.cutoff <= 0:
        parser.error("--cutoff must be positive")

    with MANIFEST.open(newline="") as f:
        reader = csv.DictReader(f)
        field = next(
            (c for c in PATH_COLUMNS if c in reader.fieldnames),
            None
        )
        if field is None:
            raise RuntimeError(
                f"No structure path column: {reader.fieldnames}"
            )
        manifest_rows = list(reader)

    if args.limit is not None:
        manifest_rows = manifest_rows[:args.limit]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    fields = list(analyze("dummy_A_B", None, args.cutoff))
    counts = Counter()
    flag_counts = Counter()

    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for n, row in enumerate(manifest_rows, 1):
            path = find_path(
                row.get(field, ""),
                args.structure_root
            )
            result = analyze(row["ppi_id"], path, args.cutoff)
            writer.writerow(result)

            counts[result["structure_qc"]] += 1
            for flag in result["flags"].split(";"):
                if flag:
                    flag_counts[flag.split(":")[0]] += 1

            if n % 1000 == 0 or n == len(manifest_rows):
                print(
                    f"PROGRESS {n}/{len(manifest_rows)} "
                    f"status={dict(counts)}",
                    flush=True
                )

    summary = {
        "total_interfaces": len(manifest_rows),
        "contact_cutoff_angstrom": args.cutoff,
        "status_counts": dict(counts),
        "flag_counts": dict(flag_counts),
        "structure_qc_completed": True,
        "sequence_qc_changed": False,
        "original_structures_modified": False,
    }

    summary_path = (
        REPORT / "ppiref50k_structure_qc_summary.json"
        if args.limit is None
        else REPORT / "ppiref50k_structure_qc_smoke_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )

    print("\n=== PPIREF50K STRUCTURE QC ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Saved:", args.output)
    print("Summary:", summary_path)

if __name__ == "__main__":
    main()
