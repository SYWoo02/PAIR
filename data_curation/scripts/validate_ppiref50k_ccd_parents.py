import csv
import gzip
import io
import json
from pathlib import Path
from collections import Counter, defaultdict

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"
REPORT = ROOT / "reports"
CIF_DIR = ROOT / "raw/ppiref/original_cif"
CCD_FILE = ROOT / "raw/ccd/components.cif.gz"

DIAG = REPORT / "ppiref50k_monomer_mismatch_diagnosis.csv"
SEQ = PROC / "ppiref_full_chain_sequences_rebuilt_test.csv"

OUT_MON = REPORT / "ppiref50k_ccd_parent_validation.csv"
OUT_CHAIN = REPORT / "ppiref50k_ccd_parent_chain_qc.csv"
OUT_SUM = REPORT / "ppiref50k_ccd_parent_summary.json"

STANDARD = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D",
    "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

def rows(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)

def col(cif, key):
    v = cif.get(key, [])
    return v if isinstance(v, list) else [v]

def scalar(cif, key):
    values = col(cif, key)
    return values[0].strip() if values else ""

def load_cif(pdb):
    path = CIF_DIR / f"{pdb}.cif"
    if path.exists():
        return MMCIF2Dict(str(path))
    with gzip.open(CIF_DIR / f"{pdb}.cif.gz", "rt") as f:
        return MMCIF2Dict(f)

# 1. Target only X-only chains used by PPIRef.
targets = {
    (r["pdb_id"].lower(), r["label_chain_id"])
    for r in rows(DIAG)
    if r["chain_category"] == "X_ONLY_CHAIN"
}
assert len(targets) == 4308, len(targets)

by_pdb = defaultdict(set)
for pdb, label in targets:
    by_pdb[pdb].add(label)

sequences = {}
for r in rows(SEQ):
    key = (r["pdb_id"].lower(), r["label_chain_id"])
    if key in targets:
        sequences[key] = r["full_sequence"].upper()

assert set(sequences) == targets

# 2. Gather exact monomer IDs at the X-only mismatches.
# Pair counts represent occurrences across polymer chains.
pair_counts = Counter()
chain_pairs = defaultdict(Counter)
unexpected = Counter()

for n, (pdb, labels) in enumerate(sorted(by_pdb.items()), 1):
    cif = load_cif(pdb)
    asym_to_entity = dict(zip(
        col(cif, "_struct_asym.id"),
        col(cif, "_struct_asym.entity_id")
    ))

    entity_pos = defaultdict(lambda: defaultdict(set))
    for ent, num, mon in zip(
        col(cif, "_entity_poly_seq.entity_id"),
        col(cif, "_entity_poly_seq.num"),
        col(cif, "_entity_poly_seq.mon_id")
    ):
        try:
            idx = int(num) - 1
            if idx < 0:
                continue
        except ValueError:
            continue

        entity_pos[ent][idx].add(mon.upper())

    for label in labels:
        key = (pdb, label)
        seq = sequences[key]
        ent = asym_to_entity.get(label)

        for idx, mons in entity_pos.get(ent, {}).items():
            if idx >= len(seq):
                unexpected["OUT_OF_RANGE"] += 1
                continue

            saved = seq[idx]

            # Replicate the original global audit conversion.
            ref_aas = {
                seq1(
                    mon, custom_map={"MSE": "M"}
                ).upper()
                for mon in mons
            }
            ref_aas = {
                aa if len(aa) == 1 else "X"
                for aa in ref_aas
            }

            if saved in ref_aas:
                continue

            if ref_aas != {"X"}:
                unexpected["NON_X_MISMATCH"] += 1
                continue

            for mon in mons:
                pair = (mon, saved)
                pair_counts[pair] += 1
                chain_pairs[key][pair] += 1

    if n % 500 == 0:
        print(
            f"SCANNED {n}/{len(by_pdb)} PDBs",
            flush=True
        )

needed = {mon for mon, aa in pair_counts}

print("\n=== CCD COMPONENT LOOKUP ===", flush=True)
print("Unique monomers:", len(needed), flush=True)
print("Monomer-AA pairs:", len(pair_counts), flush=True)
print("X-only mismatch observations:", sum(pair_counts.values()), flush=True)

# 3. Stream the CCD and parse only required blocks.
ccd = {}

def extract_component(block):
    try:
        data = MMCIF2Dict(io.StringIO("".join(block)))
    except Exception as exc:
        return {"parse_error": str(exc)[:150]}

    return {
        "parent": scalar(
            data, "_chem_comp.mon_nstd_parent_comp_id"
        ),
        "one_letter": scalar(
            data, "_chem_comp.one_letter_code"
        ),
        "type": scalar(data, "_chem_comp.type"),
        "name": scalar(data, "_chem_comp.name"),
    }

current_id = None
block = []

with gzip.open(CCD_FILE, "rt", errors="replace") as f:
    for line in f:
        if line.startswith("data_"):
            if current_id in needed:
                ccd[current_id] = extract_component(block)

            current_id = line[5:].strip().upper()
            block = [line] if current_id in needed else []
        elif current_id in needed:
            block.append(line)

    if current_id in needed:
        ccd[current_id] = extract_component(block)

print("CCD components found:", len(ccd), flush=True)

# 4. Evaluate parent identities.
def classify(mon, saved):
    entry = ccd.get(mon)
    if entry is None:
        return "CCD_NOT_FOUND", "", "", ""

    parent_raw = entry.get("parent", "")
    one_letter = entry.get("one_letter", "")

    if "parse_error" in entry:
        return "CCD_PARSE_ERROR", parent_raw, "", one_letter

    if parent_raw in ("", ".", "?"):
        return "PARENT_UNAVAILABLE", parent_raw, "", one_letter

    parents = [
        x.strip().upper()
        for x in parent_raw.split(",")
        if x.strip()
    ]

    if len(parents) != 1:
        return "MULTIPLE_PARENTS", parent_raw, "", one_letter

    parent = parents[0]
    parent_aa = STANDARD.get(parent)

    if parent_aa is None:
        return "NONSTANDARD_PARENT", parent_raw, "", one_letter

    if parent_aa != saved:
        return "PARENT_MISMATCH", parent_raw, parent_aa, one_letter

    # A CCD parent relationship gives a canonical representation,
    # not proof that chemical modifications are equivalent.
    return "VERIFIED_PARENT", parent_raw, parent_aa, one_letter

records = []
status_counts = Counter()
parent_results = {}

for (mon, saved), count in sorted(
    pair_counts.items(),
    key=lambda x: -x[1]
):
    status, parent, aa, code = classify(mon, saved)
    entry = ccd.get(mon, {})

    parent_results[(mon, saved)] = status
    status_counts[status] += count

    records.append({
        "monomer_id": mon,
        "saved_aa": saved,
        "occurrences": count,
        "ccd_parent": parent,
        "ccd_parent_aa": aa,
        "ccd_one_letter": code,
        "ccd_type": entry.get("type", ""),
        "ccd_name": entry.get("name", ""),
        "status": status,
    })

fields = [
    "monomer_id", "saved_aa", "occurrences",
    "ccd_parent", "ccd_parent_aa",
    "ccd_one_letter", "ccd_type", "ccd_name",
    "status"
]

with OUT_MON.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)

# 5. Chain-level result.
chain_records = []
chain_counts = Counter()

for key in sorted(targets):
    pairs = chain_pairs.get(key, {})
    verified = sum(
        n for pair, n in pairs.items()
        if parent_results.get(pair) == "VERIFIED_PARENT"
    )
    unresolved = sum(pairs.values()) - verified

    if not pairs:
        status = "REVIEW_NO_REPRODUCED_MISMATCH"
    elif unresolved == 0:
        status = "PARENT_VERIFIED_WITH_MODIFICATION_FLAG"
    else:
        status = "PARENT_REVIEW"

    chain_counts[status] += 1
    chain_records.append({
        "pdb_id": key[0],
        "label_chain_id": key[1],
        "mismatch_occurrences": sum(pairs.values()),
        "verified_occurrences": verified,
        "unresolved_occurrences": unresolved,
        "status": status,
    })

with OUT_CHAIN.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(chain_records[0])
    )
    writer.writeheader()
    writer.writerows(chain_records)

summary = {
    "target_chains": len(targets),
    "unique_monomers": len(needed),
    "ccd_components_found": len(ccd),
    "mismatch_occurrences": sum(pair_counts.values()),
    "parent_status_counts": dict(status_counts),
    "chain_status_counts": dict(chain_counts),
    "unexpected": dict(unexpected),
    "top_25_monomers": records[:25],
    "original_sequences_modified": False,
}

OUT_SUM.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("\n=== CCD PARENT VALIDATION ===")
print("Target chains:", len(targets))
print("Unique monomers:", len(needed))
print("CCD found:", len(ccd))
print("Mismatch occurrences:", sum(pair_counts.values()))

print("\n=== PARENT STATUS ===")
for k, v in status_counts.most_common():
    print(f"{k}: {v}")

print("\n=== CHAIN STATUS ===")
for k, v in chain_counts.most_common():
    print(f"{k}: {v}")

print("\n=== TOP 20 MONOMERS ===")
for r in records[:20]:
    print(
        r["monomer_id"],
        "->", r["saved_aa"],
        "parent=", r["ccd_parent"],
        "parent_aa=", r["ccd_parent_aa"],
        "count=", r["occurrences"],
        "status=", r["status"]
    )

print("\nUnexpected:", dict(unexpected))
print("Saved:", OUT_MON)
print("Saved:", OUT_CHAIN)
print("Saved:", OUT_SUM)
