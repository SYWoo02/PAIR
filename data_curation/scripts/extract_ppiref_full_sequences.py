import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "processed/ppiref/ppiref_source_pdb_manifest.csv"
CIF_DIR = ROOT / "raw/ppiref/original_cif"
OUT = ROOT / "processed/ppiref"
REPORTS = ROOT / "reports"

OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)


def read_cif(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def values(cif, key):
    value = cif.get(key, [])
    return value if isinstance(value, list) else [value]


def clean_sequence(seq):
    # Canonical polymer sequence may contain line breaks.
    return "".join(str(seq).split()).upper()


def extract_chains(pdb, cif):
    # Polymer entity sequences.
    entity_ids = values(cif, "_entity_poly.entity_id")
    sequences = values(
        cif, "_entity_poly.pdbx_seq_one_letter_code_can"
    )

    if len(entity_ids) != len(sequences):
        raise ValueError("ENTITY_SEQUENCE_LENGTH_MISMATCH")

    entity_sequences = dict(zip(
        entity_ids,
        map(clean_sequence, sequences)
    ))

    # label_asym_id -> entity_id
    label_chains = values(cif, "_struct_asym.id")
    chain_entities = values(cif, "_struct_asym.entity_id")

    if len(label_chains) != len(chain_entities):
        raise ValueError("STRUCT_ASYM_LENGTH_MISMATCH")

    label_to_entity = dict(zip(label_chains, chain_entities))

    # Observed atom-site identifiers.
    atom_label = values(cif, "_atom_site.label_asym_id")
    atom_auth = values(cif, "_atom_site.auth_asym_id")
    atom_seq = values(cif, "_atom_site.label_seq_id")

    if not (
        len(atom_label) == len(atom_auth) == len(atom_seq)
    ):
        raise ValueError("ATOM_SITE_LENGTH_MISMATCH")

    auth_by_label = defaultdict(set)
    observed_by_label = defaultdict(set)

    for label, auth, seq_id in zip(
        atom_label, atom_auth, atom_seq
    ):
        if label not in label_to_entity:
            continue

        if label_to_entity[label] not in entity_sequences:
            continue

        auth_by_label[label].add(auth)

        if seq_id not in ("?", ".", ""):
            observed_by_label[label].add(seq_id)

    records = []

    for label, entity in label_to_entity.items():
        if entity not in entity_sequences:
            continue

        seq = entity_sequences[entity]
        auth_ids = sorted(auth_by_label.get(label, []))

        # Do not guess when author-chain assignment is absent
        # or ambiguous.
        if len(auth_ids) == 1:
            chain_status = "MAPPED"
            auth = auth_ids[0]
        elif not auth_ids:
            chain_status = "NO_ATOM_SITE_MAPPING"
            auth = ""
        else:
            chain_status = "AMBIGUOUS_AUTH_CHAIN"
            auth = ""

        observed_indices = {
            int(x) for x in observed_by_label.get(label, set())
            if str(x).isdigit()
        }
        observed_indices = {
            x for x in observed_indices
            if 1 <= x <= len(seq)
        }

        records.append({
            "pdb_id": pdb,
            "entity_id": entity,
            "label_chain_id": label,
            "auth_chain_id": auth,
            "full_sequence": seq,
            "full_length": len(seq),
            "observed_positions": len(observed_indices),
            "observed_coverage": round(
                len(observed_indices) / len(seq), 6
            ) if seq else 0,
            "chain_mapping_status": chain_status,
        })

    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    with MANIFEST.open(newline="") as f:
        pdbs = sorted({
            r["original_pdb_id"].lower()
            for r in csv.DictReader(f)
        })

    if args.limit > 0:
        pdbs = pdbs[:args.limit]

    suffix = f"_test{args.limit}" if args.limit else ""
    output = OUT / f"ppiref_full_chain_sequences{suffix}.csv"
    error_output = REPORTS / f"ppiref_full_chain_errors{suffix}.csv"
    summary_output = REPORTS / f"ppiref_full_chain_summary{suffix}.json"

    fields = [
        "pdb_id", "entity_id", "label_chain_id",
        "auth_chain_id", "full_sequence", "full_length",
        "observed_positions", "observed_coverage",
        "chain_mapping_status",
    ]

    errors = []
    stats = Counter()
    chain_stats = Counter()

    print(f"[START] {len(pdbs)} original PDBs", flush=True)

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for idx, pdb in enumerate(pdbs, 1):
            cif = CIF_DIR / f"{pdb}.cif"
            gz = CIF_DIR / f"{pdb}.cif.gz"

            path = cif if cif.is_file() else gz

            try:
                if not path.is_file():
                    raise FileNotFoundError(pdb)

                data = read_cif(path)
                records = extract_chains(pdb, data)

                if not records:
                    raise ValueError("NO_POLYMER_CHAINS")

                writer.writerows(records)
                stats["PASS"] += 1
                stats["chains"] += len(records)

                for rec in records:
                    chain_stats[rec["chain_mapping_status"]] += 1

                del data

            except Exception as exc:
                stats["ERROR"] += 1
                errors.append({
                    "pdb_id": pdb,
                    "error": repr(exc),
                })

            if idx % 100 == 0 or idx == len(pdbs):
                f.flush()
                print(
                    f"[PROGRESS] {idx}/{len(pdbs)} "
                    f"PASS={stats['PASS']} "
                    f"ERROR={stats['ERROR']} "
                    f"chains={stats['chains']}",
                    flush=True
                )

    with error_output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["pdb_id", "error"]
        )
        writer.writeheader()
        writer.writerows(errors)

    summary = {
        "total_pdb": len(pdbs),
        "parsed_pdb": stats["PASS"],
        "error_pdb": stats["ERROR"],
        "total_polymer_chains": stats["chains"],
        "chain_mapping_status": dict(chain_stats),
        "error_examples": errors[:30],
    }

    summary_output.write_text(
        json.dumps(summary, indent=2)
    )

    print("\n=== FULL-CHAIN EXTRACTION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("Saved:", output)
    print("Saved:", error_output)
    print("Saved:", summary_output)


if __name__ == "__main__":
    main()
