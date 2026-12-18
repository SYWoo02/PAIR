import csv
import gzip
import json
import time
from pathlib import Path
from collections import defaultdict, Counter

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"
REPORT = ROOT / "reports"
CIF_DIR = ROOT / "raw/ppiref/original_cif"

INPUT = PROC / "ppiref_full_chain_sequences_rebuilt_test.csv"
OUTPUT = REPORT / "ppiref50k_all_polymer_sequence_audit.csv"
SUMMARY = REPORT / "ppiref50k_all_polymer_sequence_audit_summary.json"

REPORT.mkdir(parents=True, exist_ok=True)

def col(cif, name):
    value = cif.get(name, [])
    return value if isinstance(value, list) else [value]

def load_cif(pdb):
    path = CIF_DIR / f"{pdb}.cif"
    if path.exists():
        return MMCIF2Dict(str(path))

    path = CIF_DIR / f"{pdb}.cif.gz"
    with gzip.open(path, "rt") as f:
        return MMCIF2Dict(f)

def convert_monomer(mon):
    # Each polymer position must produce exactly one character.
    aa = seq1(mon, custom_map={"MSE": "M"}).upper()
    if len(aa) != 1:
        return "X"
    return aa

def build_reference(cif):
    asym_entity = dict(zip(
        col(cif, "_struct_asym.id"),
        col(cif, "_struct_asym.entity_id")
    ))

    entity_types = dict(zip(
        col(cif, "_entity_poly.entity_id"),
        col(cif, "_entity_poly.type")
    ))

    positions = defaultdict(lambda: defaultdict(set))
    monomers = defaultdict(lambda: defaultdict(set))
    invalid_entities = set()

    for ent, num, mon in zip(
        col(cif, "_entity_poly_seq.entity_id"),
        col(cif, "_entity_poly_seq.num"),
        col(cif, "_entity_poly_seq.mon_id")
    ):
        try:
            idx = int(num) - 1
            if idx < 0:
                raise ValueError
        except (ValueError, TypeError):
            invalid_entities.add(ent)
            continue

        positions[ent][idx].add(convert_monomer(mon))
        monomers[ent][idx].add(mon.upper())

    return (
        asym_entity,
        entity_types,
        positions,
        monomers,
        invalid_entities
    )

def audit_chain(row, ref):
    pdb = row["pdb_id"].lower()
    label = row["label_chain_id"]
    saved = row["full_sequence"].upper()
    actual_length = len(saved)

    asym_entity, entity_types, positions, monomers, invalid = ref

    entity = asym_entity.get(label)
    ptype = entity_types.get(entity, "UNKNOWN")
    poly_positions = positions.get(entity, {})

    result = {
        "pdb_id": pdb,
        "label_chain_id": label,
        "entity_id": entity or "",
        "polymer_type": ptype,
        "saved_length": actual_length,
        "declared_full_length": row["full_length"],
        "reference_length": "",
        "length_difference": "",
        "matched_positions": 0,
        "mismatched_positions": 0,
        "ambiguous_aa_positions": 0,
        "variant_monomer_positions": 0,
        "unknown_reference_positions": 0,
        "noncanonical_saved_positions": sum(
            aa not in "ACDEFGHIKLMNPQRSTVWY"
            for aa in saved
        ),
        "mismatch_examples": "",
        "status": "",
    }

    if not entity or not poly_positions:
        result["status"] = "REVIEW_ENTITY_MISSING"
        return result

    if entity in invalid:
        result["status"] = "REVIEW_INVALID_ENTITY_INDEX"
        return result

    reference_length = max(poly_positions) + 1
    result["reference_length"] = reference_length
    result["length_difference"] = actual_length - reference_length

    if set(poly_positions) != set(range(reference_length)):
        result["status"] = "REVIEW_POSITION_GAP"
        return result

    ambiguous = 0
    variant_monomers = 0
    unknown = 0
    mismatches = []
    matches = 0

    for idx in range(reference_length):
        aas = poly_positions[idx]
        mons = monomers[entity][idx]

        if len(aas) > 1:
            ambiguous += 1
        if len(mons) > 1:
            variant_monomers += 1
        if "X" in aas:
            unknown += 1

        observed = saved[idx] if idx < actual_length else None

        # Exact membership, without using X as a wildcard.
        if observed is not None and observed in aas:
            matches += 1
        else:
            mismatches.append((
                idx,
                observed if observed is not None else "OUT",
                "/".join(sorted(aas))
            ))

    result["matched_positions"] = matches
    result["mismatched_positions"] = len(mismatches)
    result["ambiguous_aa_positions"] = ambiguous
    result["variant_monomer_positions"] = variant_monomers
    result["unknown_reference_positions"] = unknown
    result["mismatch_examples"] = ";".join(
        f"{i}:{saved_aa}!={ref_aa}"
        for i, saved_aa, ref_aa in mismatches[:5]
    )

    try:
        metadata_length_ok = (
            int(row["full_length"]) == actual_length
        )
    except (ValueError, TypeError):
        metadata_length_ok = False

    if "polypeptide" not in ptype.lower():
        status = "REVIEW_NON_PROTEIN"
    elif not metadata_length_ok:
        status = "REVIEW_LENGTH_METADATA"
    elif actual_length != reference_length:
        status = "REVIEW_LENGTH_MISMATCH"
    elif mismatches:
        status = "REVIEW_AA_MISMATCH"
    elif ambiguous:
        status = "PASS_AMBIGUOUS"
    elif variant_monomers:
        status = "PASS_MONOMER_VARIANT"
    elif unknown or result["noncanonical_saved_positions"]:
        status = "PASS_NONCANONICAL"
    else:
        status = "PASS_EXACT"

    result["status"] = status
    return result

# Read sequence metadata once; process structures one at a time.
by_pdb = defaultdict(list)
duplicate_keys = 0
seen = set()

with INPUT.open(newline="") as f:
    for row in csv.DictReader(f):
        pdb = row["pdb_id"].lower()
        key = (pdb, row["label_chain_id"])

        if key in seen:
            duplicate_keys += 1
        seen.add(key)

        by_pdb[pdb].append(row)

total_pdbs = len(by_pdb)
total_chains = sum(len(v) for v in by_pdb.values())

print("=== PPIREF50K ALL POLYMER SEQUENCE AUDIT ===", flush=True)
print("Input:", INPUT, flush=True)
print("Original PDBs:", total_pdbs, flush=True)
print("Polymer chains:", total_chains, flush=True)
print("Duplicate sequence keys:", duplicate_keys, flush=True)

counts = Counter()
failed_pdbs = []
length_mismatch = 0
aa_mismatch = 0
ambiguous_chains = 0
nonprotein_chains = 0
started = time.time()

fields = [
    "pdb_id",
    "label_chain_id",
    "entity_id",
    "polymer_type",
    "saved_length",
    "declared_full_length",
    "reference_length",
    "length_difference",
    "matched_positions",
    "mismatched_positions",
    "ambiguous_aa_positions",
    "variant_monomer_positions",
    "unknown_reference_positions",
    "noncanonical_saved_positions",
    "mismatch_examples",
    "status",
]

with OUTPUT.open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()

    for n, pdb in enumerate(sorted(by_pdb), start=1):
        try:
            cif = load_cif(pdb)
            ref = build_reference(cif)
        except Exception as exc:
            failed_pdbs.append({
                "pdb_id": pdb,
                "error": str(exc)[:300],
            })

            for row in by_pdb[pdb]:
                writer.writerow({
                    "pdb_id": pdb,
                    "label_chain_id": row["label_chain_id"],
                    "status": "REVIEW_CIF_READ_ERROR",
                })
                counts["REVIEW_CIF_READ_ERROR"] += 1
            continue

        for row in by_pdb[pdb]:
            result = audit_chain(row, ref)
            writer.writerow(result)

            counts[result["status"]] += 1
            length_mismatch += (
                result["status"] == "REVIEW_LENGTH_MISMATCH"
            )
            aa_mismatch += (
                result["status"] == "REVIEW_AA_MISMATCH"
            )
            ambiguous_chains += (
                result["ambiguous_aa_positions"] > 0
            )
            nonprotein_chains += (
                result["status"] == "REVIEW_NON_PROTEIN"
            )

        if n % 1000 == 0 or n == total_pdbs:
            print(
                f"PROGRESS {n}/{total_pdbs} PDBs "
                f"elapsed={time.time()-started:.0f}s "
                f"status={dict(counts)}",
                flush=True
            )
            out.flush()

summary = {
    "total_original_pdbs": total_pdbs,
    "total_polymer_chains": total_chains,
    "duplicate_sequence_keys": duplicate_keys,
    "status_counts": dict(counts),
    "length_mismatch_chains": length_mismatch,
    "aa_mismatch_chains": aa_mismatch,
    "chains_with_ambiguous_aa": ambiguous_chains,
    "nonprotein_chains": nonprotein_chains,
    "failed_pdb_count": len(failed_pdbs),
    "failed_pdb_examples": failed_pdbs[:20],
    "elapsed_seconds": round(time.time() - started, 2),
    "audit_completed": True,
    "original_files_modified": False,
}

SUMMARY.write_text(json.dumps(
    summary, indent=2, ensure_ascii=False
))

print("\n=== FINAL AUDIT SUMMARY ===")
print(json.dumps(summary, indent=2, ensure_ascii=False))
print("\nSaved:", OUTPUT)
print("Saved:", SUMMARY)
