import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"
REPORT = ROOT / "reports"
CIF_DIR = ROOT / "raw/ppiref/original_cif"

REPORT.mkdir(parents=True, exist_ok=True)

def load_cif(pdb):
    plain = CIF_DIR / f"{pdb}.cif"
    if plain.exists():
        return MMCIF2Dict(str(plain))

    with gzip.open(CIF_DIR / f"{pdb}.cif.gz", "rt") as f:
        return MMCIF2Dict(f)

def vals(cif, key):
    v = cif[key]
    return v if isinstance(v, list) else [v]

def normalize_ins(x):
    return "" if x in ("", ".", "?") else x.strip()

# Read review interfaces.
with (PROC / "ppiref_mapping_summary.csv").open(newline="") as f:
    review = {
        r["ppi_id"]
        for r in csv.DictReader(f)
        if r["mapping_status"] == "REVIEW"
    }

# Collect the currently unmatched residues.
unmatched = defaultdict(list)

with (PROC / "ppiref_residue_mapping.csv").open(newline="") as f:
    for r in csv.DictReader(f):
        if r["ppi_id"] in review and r["mapping_status"] == "UNMATCHED":
            unmatched[r["pdb_id"].lower()].append(r)

# Read only full sequences from relevant source PDBs.
full_sequences = {}

with (PROC / "ppiref_full_chain_sequences.csv").open(newline="") as f:
    for r in csv.DictReader(f):
        pdb = r["pdb_id"].lower()
        if pdb in unmatched:
            full_sequences[(pdb, r["label_chain_id"])] = (
                r["full_sequence"]
            )

def build_index(cif):
    index = defaultdict(set)

    columns = [
        vals(cif, "_atom_site.auth_asym_id"),
        vals(cif, "_atom_site.auth_seq_id"),
        vals(cif, "_atom_site.pdbx_PDB_ins_code"),
        vals(cif, "_atom_site.label_asym_id"),
        vals(cif, "_atom_site.label_seq_id"),
        vals(cif, "_atom_site.label_comp_id"),
        vals(cif, "_atom_site.label_atom_id"),
    ]

    if len({len(c) for c in columns}) != 1:
        raise ValueError("ATOM_SITE_COLUMN_LENGTH_MISMATCH")

    for auth, num, ins, label, seqid, resname, atom in zip(*columns):
        if atom != "CA" or seqid in ("?", "."):
            continue

        key = (auth, num, normalize_ins(ins))
        index[key].add((
            auth,
            label,
            int(seqid) - 1,
            seq1(resname, custom_map={"MSE": "M"})
        ))

    return index

results = []
counts = Counter()

for n, (pdb, residues) in enumerate(sorted(unmatched.items()), 1):
    try:
        cif = load_cif(pdb)
        index = build_index(cif)
        del cif

        auth_ids = {key[0] for key in index}

        for r in residues:
            chain = r["interface_chain_id"]
            num = r["interface_residue_number"]
            ins = normalize_ins(r["insertion_code"])
            aa = r["amino_acid"]

            # Exact chain identity has priority.
            if chain in auth_ids:
                candidates = index.get((chain, num, ins), set())
                mode = "EXACT"
            else:
                candidates = set()
                for (auth, pos, insertion), items in index.items():
                    if (
                        auth.casefold() == chain.casefold()
                        and pos == num
                        and insertion == ins
                    ):
                        candidates.update(items)
                mode = "CASEFOLD"

            valid = set()

            for auth, label, full_idx, original_aa in candidates:
                sequence = full_sequences.get((pdb, label), "")

                if (
                    original_aa == aa
                    and 0 <= full_idx < len(sequence)
                    and sequence[full_idx] == aa
                ):
                    valid.add((auth, label, full_idx))

            if len(valid) == 1:
                auth, label, full_idx = next(iter(valid))
                status = "SEQUENCE_VERIFIED"
            elif len(valid) > 1:
                auth, label, full_idx = "", "", ""
                status = "AMBIGUOUS_SEQUENCE_MAPPING"
            else:
                auth, label, full_idx = "", "", ""
                status = (
                    "NO_ID_CANDIDATE"
                    if not candidates else "AA_OR_SEQUENCE_MISMATCH"
                )

            counts[status] += 1

            results.append({
                "ppi_id": r["ppi_id"],
                "pdb_id": pdb,
                "interface_chain_id": chain,
                "interface_residue_number": num,
                "insertion_code": ins,
                "amino_acid": aa,
                "original_auth_chain_id": auth,
                "original_label_chain_id": label,
                "full_sequence_index": full_idx,
                "recovery_status": status,
                "lookup_mode": mode,
                "candidate_count": len(candidates),
                "valid_position_count": len(valid),
            })

    except Exception as exc:
        counts["PDB_ERROR"] += len(residues)
        for r in residues:
            results.append({
                "ppi_id": r["ppi_id"],
                "pdb_id": pdb,
                "interface_chain_id": r["interface_chain_id"],
                "interface_residue_number": r["interface_residue_number"],
                "insertion_code": r["insertion_code"],
                "amino_acid": r["amino_acid"],
                "original_auth_chain_id": "",
                "original_label_chain_id": "",
                "full_sequence_index": "",
                "recovery_status": "PDB_ERROR",
                "lookup_mode": "",
                "candidate_count": 0,
                "valid_position_count": 0,
            })
        print(f"[ERROR] {pdb}: {exc}", flush=True)

    print(f"[PROGRESS] {n}/{len(unmatched)} {pdb}", flush=True)

out = PROC / "ppiref_sequence_recovery.csv"

fields = [
    "ppi_id", "pdb_id",
    "interface_chain_id", "interface_residue_number",
    "insertion_code", "amino_acid",
    "original_auth_chain_id", "original_label_chain_id",
    "full_sequence_index", "recovery_status",
    "lookup_mode", "candidate_count", "valid_position_count",
]

with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

interface_stats = defaultdict(Counter)
for r in results:
    interface_stats[r["ppi_id"]][r["recovery_status"]] += 1

report = {
    "target_review_interfaces": len(review),
    "target_unmatched_residues": sum(map(len, unmatched.values())),
    "processed_residues": len(results),
    "recovery_status": dict(counts),
    "fully_sequence_recovered_interfaces": sum(
        sum(c.values()) == c["SEQUENCE_VERIFIED"]
        for c in interface_stats.values()
    ),
}

report_path = REPORT / "ppiref_sequence_recovery_summary.json"
report_path.write_text(json.dumps(report, indent=2))

print("\n=== SEQUENCE RECOVERY SUMMARY ===")
print(json.dumps(report, indent=2))
print("Saved:", out)
