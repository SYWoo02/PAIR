import csv
import gzip
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"
REPORT = ROOT / "reports"
CIF_DIR = ROOT / "raw/ppiref/original_cif"

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def key(r):
    return (
        r["ppi_id"],
        r["interface_chain_id"],
        int(r["interface_residue_number"]),
        r["insertion_code"].strip(),
    )

def col(cif, name):
    x = cif[name]
    return x if isinstance(x, list) else [x]

def load_cif(pdb):
    plain = CIF_DIR / f"{pdb}.cif"
    if plain.exists():
        return MMCIF2Dict(str(plain))
    with gzip.open(CIF_DIR / f"{pdb}.cif.gz", "rt") as f:
        return MMCIF2Dict(f)

def build_index(cif):
    fields = [
        "_atom_site.label_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.label_seq_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_atom_id",
    ]
    columns = [col(cif, x) for x in fields]
    assert len(set(map(len, columns))) == 1

    index = defaultdict(set)
    for label, num, ins, seqid, comp, atom in zip(*columns):
        if atom != "CA" or seqid in (".", "?"):
            continue
        try:
            num = int(num)
            pos = int(seqid) - 1
        except ValueError:
            continue

        ins = "" if ins in (".", "?") else ins
        aa = seq1(comp, custom_map={"MSE": "M"})
        index[(label, num, ins)].add((pos, aa))

    return index

metadata = {
    r["ppi_id"]: r
    for r in read_csv(PROC / "ppiref_interface_metadata.csv")
}

diagnosis = [
    r for r in read_csv(
        REPORT / "ppiref_partial_mapping_diagnosis.csv"
    )
    if r["diagnosis_status"] == "PARTIAL_INDEX_CANDIDATE"
]
assert len(diagnosis) == 49

original_unmatched = {
    key(r)
    for r in read_csv(PROC / "ppiref_residue_mapping.csv")
    if r["mapping_status"] == "UNMATCHED"
}

# Prevent duplication with all existing recovery sources.
already_proposed = set()

for filename, status_field, valid_statuses in [
    (
        "ppiref_sequence_recovery.csv",
        "recovery_status",
        {"SEQUENCE_VERIFIED"},
    ),
    (
        "ppiref_offset_recovery_proposals.csv",
        "recovery_status",
        {"OFFSET_SEQUENCE_PROPOSAL"},
    ),
    (
        "ppiref_sequence_only_proposals.csv",
        "mapping_status",
        {"SEQUENCE_ONLY_PROPOSAL"},
    ),
]:
    for r in read_csv(PROC / filename):
        if r[status_field] in valid_statuses:
            already_proposed.add(key(r))

for r in read_csv(PROC / "ppiref_modified_residue_proposals.csv"):
    if r["status"] == "MODIFIED_RESIDUE_SEQUENCE_PROPOSAL":
        already_proposed.add((
            r["ppi_id"],
            r["interface_chain_id"],
            int(r["interface_residue_number"]),
            "",
        ))

candidates = defaultdict(list)
for r in read_csv(REPORT / "ppiref_chain_identity_candidates.csv"):
    candidates[(r["ppi_id"], r["interface_chain"])].append(r)

pdbs = {
    metadata[r["ppi_id"]]["original_pdb_id"].lower()
    for r in diagnosis
}
sequences = {
    (r["pdb_id"].lower(), r["label_chain_id"]): r["full_sequence"]
    for r in read_csv(PROC / "ppiref_full_chain_sequences.csv")
    if r["pdb_id"].lower() in pdbs
}

cif_cache = {}
output = []
counts = Counter()

for r in diagnosis:
    k = key(r)
    ppi, chain, num, ins = k
    aa = r["amino_acid"]
    pdb = metadata[ppi]["original_pdb_id"].lower()

    assert k in original_unmatched

    if k in already_proposed:
        status = "EXISTING_PROPOSAL_REVIEW"
        matches = set()
        signatures = set()
    else:
        if pdb not in cif_cache:
            cif_cache[pdb] = build_index(load_cif(pdb))

        group = candidates[(ppi, chain)]
        best_score = max(int(c["matched"]) for c in group)
        total = int(group[0]["interface_total"])

        assert best_score / total >= 0.80

        best = [
            c for c in group
            if int(c["matched"]) == best_score
        ]

        matches = set()

        for c in best:
            label = c["original_label_chain"]
            offset = int(c["offset"])
            seq = sequences.get((pdb, label), "")

            for pos, observed_aa in cif_cache[pdb].get(
                (label, num + offset, ins), set()
            ):
                if (
                    observed_aa == aa
                    and 0 <= pos < len(seq)
                    and seq[pos] == aa
                ):
                    matches.add((seq, pos, label, offset))

        signatures = {(seq, pos) for seq, pos, _, _ in matches}

        if len(signatures) == 1:
            status = "PARTIAL_SEQUENCE_PROPOSAL"
        elif len(signatures) > 1:
            status = "AMBIGUOUS_REVIEW"
        else:
            status = "NO_VALID_CANDIDATE"

        if status == "PARTIAL_SEQUENCE_PROPOSAL":
            pos = next(iter(signatures))[1]
            previous_indices = {
                int(x)
                for x in r["candidate_indices"].split(",")
                if x.strip()
            }
            if previous_indices != {pos}:
                status = "DIAGNOSIS_DISAGREEMENT_REVIEW"

    counts[status] += 1

    seq, pos = next(iter(signatures)) if (
        status == "PARTIAL_SEQUENCE_PROPOSAL"
    ) else ("", None)

    output.append({
        "ppi_id": ppi,
        "interface_chain_id": chain,
        "interface_residue_number": num,
        "insertion_code": ins,
        "amino_acid": aa,
        "full_sequence_index": "" if pos is None else pos,
        "full_sequence_sha256": (
            hashlib.sha256(seq.encode()).hexdigest()
            if seq else ""
        ),
        "candidate_labels": ",".join(sorted({
            label for _, _, label, _ in matches
        })),
        "candidate_offsets": ",".join(map(str, sorted({
            offset for _, _, _, offset in matches
        }))),
        "valid_candidate_count": len(matches),
        "status": status,
    })

path = PROC / "ppiref_partial_recovery_proposals.csv"
fields = list(output[0])

with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(output)

print("=== PARTIAL RECOVERY VALIDATION ===")
print("Targets:", len(diagnosis))
print("Status counts:", dict(counts))
print("Saved:", path)
