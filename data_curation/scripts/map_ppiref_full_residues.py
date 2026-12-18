import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "processed/ppiref/ppiref_interface_metadata.csv"
CIF_DIR = ROOT / "raw/ppiref/original_cif"
OUT = ROOT / "processed/ppiref"
REPORTS = ROOT / "reports"

OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

RES_FIELDS = [
    "ppi_id", "pdb_id", "interface_chain_id",
    "interface_residue_number", "insertion_code",
    "amino_acid", "original_auth_chain_id",
    "original_label_chain_id", "full_sequence_index",
    "mapping_status", "candidate_count", "ca_distance",
]
SUM_FIELDS = [
    "ppi_id", "pdb_id", "total_residues",
    "mapped_residues", "duplicate_atom_residues",
    "unmatched_residues", "ambiguous_residues",
    "mapping_status",
]


def vals(cif, key):
    x = cif[key]
    return x if isinstance(x, list) else [x]


def load_cif(pdb):
    plain = CIF_DIR / f"{pdb}.cif"
    if plain.exists():
        return MMCIF2Dict(str(plain))
    with gzip.open(CIF_DIR / f"{pdb}.cif.gz", "rt") as f:
        return MMCIF2Dict(f)


def make_index(cif):
    fields = [
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_atom_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
    ]
    columns = [vals(cif, field) for field in fields]
    if len(set(map(len, columns))) != 1:
        raise ValueError("ATOM_SITE_COLUMN_LENGTH_MISMATCH")

    exact_index = defaultdict(list)
    folded_index = defaultdict(list)

    for auth, num, ins, label, seqid, resname, atom, x, y, z in zip(*columns):
        if atom != "CA" or seqid in (".", "?"):
            continue

        ins = "" if ins in (".", "?") else ins
        entry = (
            auth, label, int(seqid) - 1,
            seq1(resname, custom_map={"MSE": "M"}),
            np.array([float(x), float(y), float(z)]),
        )

        exact_index[(auth, num, ins)].append(entry)
        folded_index[(auth.casefold(), num, ins)].append(entry)

    return exact_index, folded_index


def map_residue(chain_id, residue, exact_index, folded_index):
    num = str(residue.id[1])
    ins = residue.id[2].strip()
    aa = seq1(residue.resname, custom_map={"MSE": "M"})
    xyz = residue["CA"].coord

    def compatible(items):
        return [
            c for c in items
            if c[3] == aa
            and np.linalg.norm(xyz - c[4]) < 0.2
        ]

    # Prefer exact author-chain identity. Case-insensitive fallback
    # is allowed only when no exact-coordinate match exists.
    candidates = compatible(exact_index.get((chain_id, num, ins), []))
    if not candidates:
        candidates = compatible(
            folded_index.get((chain_id.casefold(), num, ins), [])
        )

    positions = {(c[1], c[2]) for c in candidates}

    if len(positions) == 0:
        return "", "", "", "UNMATCHED", 0, ""
    if len(positions) > 1:
        return "", "", "", "AMBIGUOUS", len(candidates), ""

    c = candidates[0]
    status = (
        "MAPPED_DUPLICATE_ATOM"
        if len(candidates) > 1 else "MAPPED"
    )
    distance = float(np.linalg.norm(xyz - c[4]))
    return c[0], c[1], c[2], status, len(candidates), round(distance, 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0,
                    help="Limit number of source PDBs")
    args = ap.parse_args()

    with META.open(newline="") as f:
        rows = list(csv.DictReader(f))

    grouped = defaultdict(list)
    for r in rows:
        grouped[r["original_pdb_id"].lower()].append(r)

    pdb_ids = sorted(grouped)
    if args.limit:
        pdb_ids = pdb_ids[:args.limit]

    suffix = f"_test{args.limit}" if args.limit else ""
    residue_file = OUT / f"ppiref_residue_mapping{suffix}.csv"
    summary_file = OUT / f"ppiref_mapping_summary{suffix}.csv"
    report_file = REPORTS / f"ppiref_mapping_report{suffix}.json"

    parser = PDBParser(QUIET=True)
    global_counts = Counter()
    errors = []

    with residue_file.open("w", newline="") as rf, \
         summary_file.open("w", newline="") as sf:

        rw = csv.DictWriter(rf, fieldnames=RES_FIELDS)
        sw = csv.DictWriter(sf, fieldnames=SUM_FIELDS)
        rw.writeheader()
        sw.writeheader()

        for i, pdb in enumerate(pdb_ids, 1):
            try:
                cif = load_cif(pdb)
                exact_index, folded_index = make_index(cif)
                del cif
            except Exception as exc:
                global_counts["PDB_ERROR"] += len(grouped[pdb])
                for row in grouped[pdb]:
                    errors.append({"ppi_id": row["ppi_id"],
                                   "error": repr(exc)})
                continue

            for row in grouped[pdb]:
                ppi_id = row["ppi_id"]
                counts = Counter()

                try:
                    model = parser.get_structure(
                        ppi_id, row["interface_structure_path"]
                    )[0]

                    for role in ("a", "b"):
                        chain_id = row[f"interface_chain_{role}"]
                        chain = model[chain_id]

                        for residue in chain:
                            if residue.id[0] != " " or "CA" not in residue:
                                continue

                            auth, label, index, status, nc, dist = map_residue(
                                chain_id, residue, exact_index, folded_index
                            )
                            counts["total"] += 1
                            counts[status] += 1
                            global_counts[status] += 1

                            rw.writerow({
                                "ppi_id": ppi_id,
                                "pdb_id": pdb,
                                "interface_chain_id": chain_id,
                                "interface_residue_number": residue.id[1],
                                "insertion_code": residue.id[2].strip(),
                                "amino_acid": seq1(
                                    residue.resname,
                                    custom_map={"MSE": "M"}
                                ),
                                "original_auth_chain_id": auth,
                                "original_label_chain_id": label,
                                "full_sequence_index": index,
                                "mapping_status": status,
                                "candidate_count": nc,
                                "ca_distance": dist,
                            })

                    mapped = counts["MAPPED"] + counts["MAPPED_DUPLICATE_ATOM"]
                    status = (
                        "PASS" if counts["total"] > 0
                        and mapped == counts["total"]
                        else "REVIEW"
                    )
                    global_counts[f"INTERFACE_{status}"] += 1

                    sw.writerow({
                        "ppi_id": ppi_id,
                        "pdb_id": pdb,
                        "total_residues": counts["total"],
                        "mapped_residues": mapped,
                        "duplicate_atom_residues":
                            counts["MAPPED_DUPLICATE_ATOM"],
                        "unmatched_residues": counts["UNMATCHED"],
                        "ambiguous_residues": counts["AMBIGUOUS"],
                        "mapping_status": status,
                    })

                except Exception as exc:
                    global_counts["INTERFACE_ERROR"] += 1
                    errors.append({
                        "ppi_id": ppi_id,
                        "error": repr(exc)
                    })

            if i % 100 == 0 or i == len(pdb_ids):
                rf.flush()
                sf.flush()
                print(
                    f"[PROGRESS] {i}/{len(pdb_ids)} "
                    f"PASS={global_counts['INTERFACE_PASS']} "
                    f"REVIEW={global_counts['INTERFACE_REVIEW']} "
                    f"ERROR={global_counts['INTERFACE_ERROR']}",
                    flush=True
                )

    report = {
        "source_pdb_count": len(pdb_ids),
        "interface_count": sum(len(grouped[p]) for p in pdb_ids),
        "counts": dict(global_counts),
        "error_examples": errors[:50],
    }
    report_file.write_text(json.dumps(report, indent=2))

    print("\n=== FULL MAPPING SUMMARY ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
