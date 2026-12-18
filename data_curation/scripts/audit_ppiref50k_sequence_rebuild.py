import csv
import gzip
from pathlib import Path
from collections import defaultdict, Counter

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"
REPORT = ROOT / "reports"
CIF_DIR = ROOT / "raw/ppiref/original_cif"
REPORT.mkdir(parents=True, exist_ok=True)

MAPPED = {"MAPPED", "MAPPED_DUPLICATE_ATOM"}

def rows(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)

def col(cif, key):
    value = cif.get(key, [])
    return value if isinstance(value, list) else [value]

def load_cif(pdb):
    plain = CIF_DIR / f"{pdb}.cif"
    if plain.exists():
        return MMCIF2Dict(str(plain))
    with gzip.open(CIF_DIR / f"{pdb}.cif.gz", "rt") as f:
        return MMCIF2Dict(f)

review = {
    r["ppi_id"]
    for r in rows(PROC / "ppiref50k_final_sequence_qc.csv")
    if r["final_sequence_qc"] == "SEQUENCE_QC_REVIEW"
}

target_pdbs = {ppi.split("_")[0].lower() for ppi in review}

saved = {
    (r["pdb_id"].lower(), r["label_chain_id"]):
        r["full_sequence"].upper()
    for r in rows(PROC / "ppiref_full_chain_sequences.csv")
    if r["pdb_id"].lower() in target_pdbs
}

# Include mapped residues from every interface sharing
# each affected PDB, not only the REVIEW interfaces.
observations = defaultdict(list)

for r in rows(PROC / "ppiref_residue_mapping.csv"):
    pdb = r["pdb_id"].lower()
    if pdb not in target_pdbs:
        continue
    if r["mapping_status"] not in MAPPED:
        continue

    observations[(pdb, r["original_label_chain_id"])].append((
        int(r["full_sequence_index"]),
        r["amino_acid"].upper()
    ))

def score(sequence, residues):
    correct = 0
    for idx, aa in residues:
        if 0 <= idx < len(sequence):
            correct += sequence[idx] == aa
    return correct

results = []
counts = Counter()

for pdb in sorted(target_pdbs):
    cif = load_cif(pdb)

    asym_entity = dict(zip(
        col(cif, "_struct_asym.id"),
        col(cif, "_struct_asym.entity_id")
    ))

    entity_parts = defaultdict(dict)
    invalid_entities = set()

    for entity, num, mon in zip(
        col(cif, "_entity_poly_seq.entity_id"),
        col(cif, "_entity_poly_seq.num"),
        col(cif, "_entity_poly_seq.mon_id")
    ):
        try:
            pos = int(num) - 1
        except ValueError:
            invalid_entities.add(entity)
            continue

        aa = seq1(mon, custom_map={"MSE": "M"})
        if len(aa) != 1 or pos in entity_parts[entity]:
            invalid_entities.add(entity)
        else:
            entity_parts[entity][pos] = aa.upper()

    for (source_pdb, label), old_seq in sorted(saved.items()):
        if source_pdb != pdb:
            continue

        entity = asym_entity.get(label)
        parts = entity_parts.get(entity, {})
        old_length = len(old_seq)

        if (
            not parts
            or entity in invalid_entities
            or set(parts) != set(range(len(parts)))
        ):
            new_seq = ""
            status = "ENTITY_SEQUENCE_REVIEW"
        else:
            new_seq = "".join(parts[i] for i in range(len(parts)))
            status = "UNCHANGED"

        obs = observations.get((pdb, label), [])
        old_score = score(old_seq, obs)
        new_score = score(new_seq, obs) if new_seq else 0

        if status != "ENTITY_SEQUENCE_REVIEW":
            if new_seq == old_seq:
                status = "UNCHANGED"
            elif new_score > old_score:
                status = "REBUILD_IMPROVES"
            elif new_score == old_score:
                status = "REBUILD_NO_GAIN"
            else:
                status = "REBUILD_REGRESSION"

        counts[status] += 1

        results.append({
            "pdb_id": pdb,
            "label_chain_id": label,
            "entity_id": entity or "",
            "old_length": old_length,
            "new_length": len(new_seq),
            "length_difference": len(new_seq) - old_length,
            "mapped_residues": len(obs),
            "old_aa_matches": old_score,
            "new_aa_matches": new_score,
            "status": status,
            "rebuilt_sequence": new_seq,
        })

out = REPORT / "ppiref50k_sequence_rebuild_candidates.csv"

with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)

print("=== SEQUENCE REBUILD AUDIT ===")
print("Target review interfaces:", len(review))
print("Target original PDBs:", len(target_pdbs))
print("Analyzed polymer chains:", len(results))
print("Status:", dict(counts))

print("\n=== OVERALL AA AGREEMENT ===")
print("Original:", sum(r["old_aa_matches"] for r in results))
print("Rebuilt :", sum(r["new_aa_matches"] for r in results))

print("\n=== TOP IMPROVEMENTS ===")
for r in sorted(
    results,
    key=lambda x: x["new_aa_matches"] - x["old_aa_matches"],
    reverse=True
)[:20]:
    print(
        f"{r['pdb_id']} label={r['label_chain_id']} "
        f"length={r['old_length']}->{r['new_length']} "
        f"AA={r['old_aa_matches']}/{r['mapped_residues']}"
        f"->{r['new_aa_matches']}/{r['mapped_residues']} "
        f"status={r['status']}"
    )

print("\nSaved:", out)
