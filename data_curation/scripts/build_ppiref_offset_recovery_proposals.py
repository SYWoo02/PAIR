import csv
import gzip
import json
from collections import defaultdict, Counter
from pathlib import Path

from Bio.PDB import PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"
REPORTS = ROOT / "reports"
CIF_DIR = ROOT / "raw/ppiref/original_cif"

REPORTS.mkdir(exist_ok=True)

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def vals(cif, key):
    x = cif[key]
    return x if isinstance(x, list) else [x]

def load_cif(pdb):
    path = CIF_DIR / f"{pdb}.cif"
    if path.exists():
        return MMCIF2Dict(str(path))
    with gzip.open(CIF_DIR / f"{pdb}.cif.gz", "rt") as f:
        return MMCIF2Dict(f)

# 25 chains with consistent index signatures.
validation = read_csv(
    REPORTS / "ppiref_offset_candidate_validation.csv"
)
targets = {
    (r["ppi_id"], r["chain_id"])
    for r in validation
    if r["validation_status"] == "CONSISTENT_SEQUENCE_INDEX"
}

# Tested offsets, not just the first candidate chain.
offsets = defaultdict(set)
for r in read_csv(
    REPORTS / "ppiref_chain_identity_candidates.csv"
):
    key = (r["ppi_id"], r["interface_chain"])
    if key in targets and (
        int(r["matched"]) == int(r["interface_total"])
    ):
        offsets[key].add(int(r["offset"]))

metadata = {
    r["ppi_id"]: r
    for r in read_csv(PROC / "ppiref_interface_metadata.csv")
    if r["ppi_id"] in {x[0] for x in targets}
}

pdbs = {
    metadata[ppi]["original_pdb_id"].lower()
    for ppi, chain in targets
}

full = {
    (r["pdb_id"].lower(), r["label_chain_id"]):
    r["full_sequence"]
    for r in read_csv(PROC / "ppiref_full_chain_sequences.csv")
    if r["pdb_id"].lower() in pdbs
}

# Previously mapped residues are consistency anchors.
anchors = defaultdict(dict)
unmatched = defaultdict(set)

with (PROC / "ppiref_residue_mapping.csv").open(newline="") as f:
    for r in csv.DictReader(f):
        key = (r["ppi_id"], r["interface_chain_id"])
        if key not in targets:
            continue

        residue_id = (
            int(r["interface_residue_number"]),
            r["insertion_code"].strip()
        )
        status = r["mapping_status"]

        if status in ("MAPPED", "MAPPED_DUPLICATE_ATOM"):
            anchors[key][residue_id] = int(
                r["full_sequence_index"]
            )
        elif status == "UNMATCHED":
            unmatched[key].add(residue_id)

def build_index(cif):
    keys = [
        "_atom_site.label_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.label_seq_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_atom_id",
    ]
    cols = [vals(cif, key) for key in keys]

    if len(set(map(len, cols))) != 1:
        raise ValueError("ATOM_SITE_COLUMN_MISMATCH")

    idx = defaultdict(set)

    for label, num, ins, seqid, res, atom in zip(*cols):
        if atom != "CA" or seqid in ("?", "."):
            continue

        ins = "" if ins in ("?", ".") else ins

        idx[(label, num, ins)].add((
            int(seqid) - 1,
            seq1(res, custom_map={"MSE": "M"})
        ))

    return idx

parser = PDBParser(QUIET=True)
index_cache = {}
model_cache = {}

chain_results = []
residue_proposals = []
status_counts = Counter()

for key in sorted(targets):
    ppi, chain = key
    pdb = metadata[ppi]["original_pdb_id"].lower()

    try:
        if pdb not in index_cache:
            index_cache[pdb] = build_index(load_cif(pdb))

        if ppi not in model_cache:
            model_cache[ppi] = parser.get_structure(
                ppi,
                metadata[ppi]["interface_structure_path"]
            )[0]

        residues = [
            r for r in model_cache[ppi][chain]
            if r.id[0] == " " and "CA" in r
        ]

        candidates = []
        labels = sorted({
            label for source_pdb, label in full
            if source_pdb == pdb
        })

        # Evaluate ALL polymer labels at the proposed offsets.
        for label in labels:
            sequence = full[(pdb, label)]

            for offset in sorted(offsets[key]):
                positions = []
                consistent = True

                for residue in residues:
                    rid = (
                        residue.id[1],
                        residue.id[2].strip()
                    )
                    aa = seq1(
                        residue.resname,
                        custom_map={"MSE": "M"}
                    )

                    found = {
                        pos for pos, original_aa
                        in index_cache[pdb].get((
                            label,
                            str(rid[0] + offset),
                            rid[1]
                        ), set())
                        if original_aa == aa
                        and 0 <= pos < len(sequence)
                        and sequence[pos] == aa
                    }

                    if len(found) != 1:
                        consistent = False
                        break

                    pos = next(iter(found))

                    if (
                        rid in anchors[key]
                        and anchors[key][rid] != pos
                    ):
                        consistent = False
                        break

                    positions.append(pos)

                if consistent and len(positions) == len(residues):
                    candidates.append({
                        "label": label,
                        "offset": offset,
                        "sequence": sequence,
                        "indices": tuple(positions),
                    })

        signatures = {
            (c["sequence"], c["indices"])
            for c in candidates
        }

        if len(signatures) == 1:
            status = "SEQUENCE_INDEX_CONSISTENT"
        elif len(signatures) > 1:
            status = "MULTIPLE_SEQUENCE_SIGNATURES"
        else:
            status = "NO_VALID_CANDIDATE"

        status_counts[status] += 1

        chain_results.append({
            "ppi_id": ppi,
            "chain_id": chain,
            "status": status,
            "valid_candidate_count": len(candidates),
            "signature_count": len(signatures),
            "candidate_labels": ",".join(sorted({
                c["label"] for c in candidates
            })),
            "candidate_offsets": ",".join(
                map(str, sorted({c["offset"] for c in candidates}))
            ),
            "unmatched_residues": len(unmatched[key]),
        })

        if status == "SEQUENCE_INDEX_CONSISTENT":
            indices = candidates[0]["indices"]

            for residue, pos in zip(residues, indices):
                rid = (
                    residue.id[1],
                    residue.id[2].strip()
                )

                if rid not in unmatched[key]:
                    continue

                residue_proposals.append({
                    "ppi_id": ppi,
                    "pdb_id": pdb,
                    "interface_chain_id": chain,
                    "interface_residue_number": rid[0],
                    "insertion_code": rid[1],
                    "amino_acid": seq1(
                        residue.resname,
                        custom_map={"MSE": "M"}
                    ),
                    "full_sequence_index": pos,
                    "full_sequence": candidates[0]["sequence"],
                    "candidate_labels": ",".join(sorted({
                        c["label"] for c in candidates
                    })),
                    "recovery_status": "OFFSET_SEQUENCE_PROPOSAL",
                })

        print(
            f"{ppi} chain={chain} "
            f"status={status} "
            f"candidates={len(candidates)} "
            f"unmatched={len(unmatched[key])}",
            flush=True
        )

    except Exception as exc:
        status_counts["ERROR"] += 1
        chain_results.append({
            "ppi_id": ppi,
            "chain_id": chain,
            "status": "ERROR",
            "valid_candidate_count": 0,
            "signature_count": 0,
            "candidate_labels": "",
            "candidate_offsets": "",
            "unmatched_residues": len(unmatched[key]),
        })
        print(f"[ERROR] {ppi} {chain}: {exc}", flush=True)

def write_output(path, rows, fields):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

chain_path = REPORTS / "ppiref_offset_recovery_chains.csv"
residue_path = PROC / "ppiref_offset_recovery_proposals.csv"

write_output(
    chain_path, chain_results,
    [
        "ppi_id", "chain_id", "status",
        "valid_candidate_count", "signature_count",
        "candidate_labels", "candidate_offsets",
        "unmatched_residues"
    ]
)

write_output(
    residue_path, residue_proposals,
    [
        "ppi_id", "pdb_id", "interface_chain_id",
        "interface_residue_number", "insertion_code",
        "amino_acid", "full_sequence_index",
        "full_sequence", "candidate_labels",
        "recovery_status"
    ]
)

report = {
    "target_chains": len(targets),
    "status_counts": dict(status_counts),
    "proposed_residues": len(residue_proposals),
    "proposed_interfaces": len({
        r["ppi_id"] for r in residue_proposals
    })
}

report_path = REPORTS / "ppiref_offset_recovery_summary.json"
report_path.write_text(json.dumps(report, indent=2))

print("\n=== OFFSET RECOVERY SUMMARY ===")
print(json.dumps(report, indent=2))
print("Saved:", chain_path)
print("Saved:", residue_path)
