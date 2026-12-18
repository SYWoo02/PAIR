import csv
import gzip
from collections import defaultdict, Counter
from pathlib import Path
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"
REPORT = ROOT / "reports"
CIF_DIR = ROOT / "raw/ppiref/original_cif"

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def col(cif, name):
    v = cif.get(name, [])
    return v if isinstance(v, list) else [v]

def load_cif(pdb):
    plain = CIF_DIR / f"{pdb}.cif"
    if plain.exists():
        return MMCIF2Dict(str(plain))
    with gzip.open(CIF_DIR / f"{pdb}.cif.gz", "rt") as f:
        return MMCIF2Dict(f)

metadata = {
    r["ppi_id"]: r
    for r in read_csv(PROC / "ppiref_interface_metadata.csv")
}

targets = [
    r for r in read_csv(REPORT / "ppiref_partial_mapping_diagnosis.csv")
    if r["diagnosis_status"] == "NO_RESIDUE_MATCH"
    and r["ppi_id"].split("_")[0] in {"7qe7", "7zp9", "8gwg"}
]
assert len(targets) == 7, ("UNEXPECTED_TARGETS", len(targets))

sequences = {
    (r["pdb_id"].lower(), r["label_chain_id"]): r["full_sequence"]
    for r in read_csv(PROC / "ppiref_full_chain_sequences.csv")
}

candidates = defaultdict(list)
for r in read_csv(REPORT / "ppiref_chain_identity_candidates.csv"):
    candidates[(r["ppi_id"], r["interface_chain"])].append(r)

cache = {}
output = []
counts = Counter()

for r in targets:
    ppi = r["ppi_id"]
    chain = r["interface_chain_id"]
    num = int(r["interface_residue_number"])
    ins = r["insertion_code"].strip()
    aa = r["amino_acid"]
    pdb = metadata[ppi]["original_pdb_id"].lower()

    if pdb not in cache:
        cache[pdb] = load_cif(pdb)
    cif = cache[pdb]

    scheme_cols = [
        col(cif, "_pdbx_poly_seq_scheme.asym_id"),
        col(cif, "_pdbx_poly_seq_scheme.seq_id"),
        col(cif, "_pdbx_poly_seq_scheme.pdb_seq_num"),
        col(cif, "_pdbx_poly_seq_scheme.pdb_ins_code"),
    ]
    if not scheme_cols[3]:
        raise ValueError(f"{pdb}: missing insertion-code column")
    assert len(set(map(len, scheme_cols))) == 1

    group = candidates[(ppi, chain)]
    best_score = max(int(c["matched"]) for c in group)
    best = [c for c in group if int(c["matched"]) == best_score]

    matches = set()
    for c in best:
        label = c["original_label_chain"]
        offset = int(c["offset"])
        seq = sequences.get((pdb, label), "")
        number = str(num + offset)

        for lab, seqid, pdbnum, icode in zip(*scheme_cols):
            if lab != label or pdbnum != number:
                continue
            norm_ins = "" if icode in (".", "?") else icode
            if norm_ins != ins:
                continue

            try:
                idx = int(seqid) - 1
            except ValueError:
                continue

            if 0 <= idx < len(seq) and seq[idx] == aa:
                matches.add((seq, idx, label, offset))

    signatures = {(seq, idx) for seq, idx, _, _ in matches}

    if len(signatures) == 1:
        status = "SEQUENCE_ONLY_PROPOSAL"
        index = next(iter(signatures))[1]
    elif len(signatures) > 1:
        status = "AMBIGUOUS_REVIEW"
        index = ""
    else:
        status = "UNRESOLVED_REVIEW"
        index = ""

    counts[status] += 1

    output.append({
        "ppi_id": ppi,
        "interface_chain_id": chain,
        "interface_residue_number": num,
        "insertion_code": ins,
        "amino_acid": aa,
        "full_sequence_index": index,
        "candidate_labels": ",".join(sorted({
            m[2] for m in matches
        })),
        "mapping_status": status,
    })

    print(f"{ppi} {chain}:{num} -> {index} [{status}]")

path = PROC / "ppiref_sequence_only_proposals.csv"
with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(output[0]))
    writer.writeheader()
    writer.writerows(output)

print("\n=== SEQUENCE-ONLY RECOVERY ===")
print("Targets:", len(targets))
print("Status:", dict(counts))
print("Saved:", path)
