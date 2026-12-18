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
REPORT = ROOT / "reports"
CIF_DIR = ROOT / "raw/ppiref/original_cif"
REPORT.mkdir(parents=True, exist_ok=True)

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

metadata = {
    r["ppi_id"]: r
    for r in read_csv(PROC / "ppiref_interface_metadata.csv")
}

candidate_rows = read_csv(
    REPORT / "ppiref_chain_identity_candidates.csv"
)

# Group perfect-match candidates (top-5 candidates only).
groups = defaultdict(list)
for r in candidate_rows:
    if int(r["matched"]) == int(r["interface_total"]):
        groups[(r["ppi_id"], r["interface_chain"])].append(r)

targets = set(groups)

full = {
    (r["pdb_id"].lower(), r["label_chain_id"]): r["full_sequence"]
    for r in read_csv(PROC / "ppiref_full_chain_sequences.csv")
}

# Existing successful mapping, used as consistency anchors.
anchors = defaultdict(dict)
with (PROC / "ppiref_residue_mapping.csv").open(newline="") as f:
    for r in csv.DictReader(f):
        key = (r["ppi_id"], r["interface_chain_id"])
        if key not in targets:
            continue
        if r["mapping_status"] not in (
            "MAPPED", "MAPPED_DUPLICATE_ATOM"
        ):
            continue
        resid = (
            int(r["interface_residue_number"]),
            r["insertion_code"].strip()
        )
        anchors[key][resid] = int(r["full_sequence_index"])

def vals(cif, key):
    v = cif[key]
    return v if isinstance(v, list) else [v]

def load_cif(pdb):
    plain = CIF_DIR / f"{pdb}.cif"
    if plain.exists():
        return MMCIF2Dict(str(plain))
    with gzip.open(CIF_DIR / f"{pdb}.cif.gz", "rt") as f:
        return MMCIF2Dict(f)

def build_index(cif):
    keys = [
        "_atom_site.label_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.label_seq_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_atom_id",
    ]
    cols = [vals(cif, k) for k in keys]
    if len(set(map(len, cols))) != 1:
        raise ValueError("ATOM_SITE_COLUMN_MISMATCH")

    index = defaultdict(set)

    for label, num, ins, seqid, res, atom in zip(*cols):
        if atom != "CA" or seqid in (".", "?"):
            continue
        ins = "" if ins in (".", "?") else ins
        index[(label, num, ins)].add((
            int(seqid) - 1,
            seq1(res, custom_map={"MSE": "M"})
        ))

    return index

parser = PDBParser(QUIET=True)
index_cache = {}
results = []
summary = Counter()

for (ppi, chain), candidates in sorted(groups.items()):
    pdb = metadata[ppi]["original_pdb_id"].lower()

    if pdb not in index_cache:
        index_cache[pdb] = build_index(load_cif(pdb))

    index = index_cache[pdb]
    model = parser.get_structure(
        ppi, metadata[ppi]["interface_structure_path"]
    )[0]

    residues = [
        r for r in model[chain]
        if r.id[0] == " " and "CA" in r
    ]

    valid_candidates = []
    for c in candidates:
        label = c["original_label_chain"]
        offset = int(c["offset"])
        sequence = full.get((pdb, label), "")
        positions = []
        valid = True
        anchor_conflicts = 0

        for r in residues:
            residue_id = (r.id[1], r.id[2].strip())
            aa = seq1(r.resname, custom_map={"MSE": "M"})

            found = {
                idx for idx, original_aa in index.get(
                    (
                        label,
                        str(r.id[1] + offset),
                        r.id[2].strip()
                    ),
                    set()
                )
                if original_aa == aa
                and 0 <= idx < len(sequence)
                and sequence[idx] == aa
            }

            if len(found) != 1:
                valid = False
                break

            idx = next(iter(found))
            positions.append(idx)

            old_index = anchors[(ppi, chain)].get(residue_id)
            if old_index is not None and old_index != idx:
                anchor_conflicts += 1

        if valid:
            valid_candidates.append({
                "label": label,
                "offset": offset,
                "sequence": sequence,
                "indices": tuple(positions),
                "anchor_conflicts": anchor_conflicts
            })

    # Distinct sequence-index signatures across valid candidates.
    signatures = {
        (c["sequence"], c["indices"])
        for c in valid_candidates
        if c["anchor_conflicts"] == 0
    }

    if not valid_candidates:
        status = "NO_VALID_CANDIDATE"
    elif not signatures:
        status = "ANCHOR_CONFLICT"
    elif len(signatures) == 1:
        status = "CONSISTENT_SEQUENCE_INDEX"
    else:
        status = "MULTIPLE_SEQUENCE_INDEX_CANDIDATES"

    summary[status] += 1

    results.append({
        "ppi_id": ppi,
        "chain_id": chain,
        "interface_residues": len(residues),
        "valid_candidates": len(valid_candidates),
        "consistent_signatures": len(signatures),
        "candidate_labels": ",".join(
            f"{c['label']}:{c['offset']:+d}"
            for c in valid_candidates
        ),
        "anchor_conflicts": sum(
            c["anchor_conflicts"] for c in valid_candidates
        ),
        "validation_status": status,
    })

    print(
        f"{ppi} chain={chain} "
        f"valid={len(valid_candidates)} "
        f"signatures={len(signatures)} "
        f"status={status}",
        flush=True
    )

out = REPORT / "ppiref_offset_candidate_validation.csv"
fields = [
    "ppi_id", "chain_id", "interface_residues",
    "valid_candidates", "consistent_signatures",
    "candidate_labels", "anchor_conflicts",
    "validation_status"
]

with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

print("\n=== OFFSET VALIDATION SUMMARY ===")
print("Target chains:", len(groups))
print("Status:", dict(summary))
print("Saved:", out)
