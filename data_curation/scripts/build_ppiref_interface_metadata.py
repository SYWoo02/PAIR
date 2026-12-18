import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "processed/ppiref/ppiref_pretrain_candidates.csv"
OUTDIR = ROOT / "processed/ppiref"
REPORTS = ROOT / "reports"

def read_manifest():
    with MANIFEST.open(newline="") as f:
        return list(csv.DictReader(f))

def header_metadata(path):
    result = {
        "extraction_kind": "",
        "extraction_radius": "",
        "expansion_radius": "",
        "resolution": "",
        "experimental_method": "",
        "deposition_date": "",
    }

    keys = {
        "KIND": "extraction_kind",
        "EXTRACTION RADIUS": "extraction_radius",
        "EXPANSION RADIUS": "expansion_radius",
        "RESOLUTION": "resolution",
        "STRUCTURE METHOD": "experimental_method",
        "DEPOSITION DATE": "deposition_date",
    }

    with path.open(errors="replace") as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM", "MODEL", "END")):
                break
            if not line.startswith("REMARK"):
                continue
            match = re.match(
                r"^REMARK\s+\d+\s+([^:]+):\s*(.*)$",
                line.rstrip()
            )
            if match:
                name = match.group(1).strip().upper()
                if name in keys:
                    result[keys[name]] = match.group(2).strip()

    return result

def chain_data(chain):
    # Preserve the residue convention used in the
    # existing interface extraction audit.
    residues = [
        r for r in chain
        if r.id[0] == " " and "CA" in r
    ]

    sequence = "".join(
        seq1(r.resname, custom_map={"MSE": "M"})
        for r in residues
    )

    residue_ids = [
        f"{r.id[1]}{r.id[2].strip()}"
        for r in residues
    ]

    return {
        "sequence": sequence,
        "length": len(residues),
        "residue_ids": residue_ids,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = read_manifest()
    if args.limit > 0:
        rows = rows[:args.limit]

    parser = PDBParser(QUIET=True)
    results = []
    errors = []
    chain_mismatches = []
    original_ids = defaultdict(int)

    print(f"[START] {len(rows)} interfaces", flush=True)

    for idx, r in enumerate(rows, 1):
        ppi_id = r["ppi_id"]
        path_text = r["interface_structure_path"]

        # Preserve case from the original split ID.
        fields = ppi_id.split("_")
        if len(fields) != 3:
            errors.append((ppi_id, "UNEXPECTED_PPI_ID_FORMAT"))
            continue

        pdb_id, expected_a, expected_b = fields
        original_ids[pdb_id.lower()] += 1

        if not path_text:
            errors.append((ppi_id, "MISSING_PATH"))
            continue

        path = Path(path_text)

        try:
            head = header_metadata(path)
            model = parser.get_structure(ppi_id, str(path))[0]
            chain_ids = list(model.child_dict)

            # PDB file chain identifiers, rather than filename
            # case, are the authoritative IDs for this file.
            if len(chain_ids) != 2:
                errors.append((
                    ppi_id,
                    f"EXPECTED_2_CHAINS_FOUND_{len(chain_ids)}"
                ))
                continue

            chain_a, chain_b = resolve_chains(
                [expected_a, expected_b],
                chain_ids
            )
            a = chain_data(model[chain_a])
            b = chain_data(model[chain_b])

            # Do not silently reinterpret a chain-name mismatch.
            expected_set = {expected_a, expected_b}
            actual_set = {chain_a, chain_b}
            case_exact = expected_set == actual_set
            casefold_match = {
                x.casefold() for x in expected_set
            } == {
                x.casefold() for x in actual_set
            }

            if not case_exact:
                chain_mismatches.append({
                    "ppi_id": ppi_id,
                    "expected": [expected_a, expected_b],
                    "actual": chain_ids,
                    "casefold_match": casefold_match,
                })

            if a["length"] == 0 or b["length"] == 0:
                errors.append((ppi_id, "EMPTY_CHAIN"))
                continue

            results.append({
                "ppi_id": ppi_id,
                "original_pdb_id": pdb_id.lower(),
                "source_split": r["source_split"],
                "local_file_id": r["local_file_id"],
                "path_match_status": r["match_status"],
                "interface_structure_path": str(path),
                "interface_chain_a": chain_a,
                "interface_chain_b": chain_b,
                "split_chain_a": expected_a,
                "split_chain_b": expected_b,
                "chain_ids_exact_match": case_exact,
                "chain_ids_casefold_match": casefold_match,
                "interface_sequence_a": a["sequence"],
                "interface_sequence_b": b["sequence"],
                "interface_length_a": a["length"],
                "interface_length_b": b["length"],
                "interface_residue_ids_a": json.dumps(a["residue_ids"]),
                "interface_residue_ids_b": json.dumps(b["residue_ids"]),
                **head,
                "curation_status": (
                    "PENDING_FULL_MAPPING"
                    if case_exact
                    else "CHAIN_CASE_REVIEW"
                    if casefold_match
                    else "CHAIN_MAPPING_REVIEW"
                ),
            })

        except Exception as e:
            errors.append((ppi_id, repr(e)))

        if idx % 1000 == 0 or idx == len(rows):
            print(
                f"[PROGRESS] {idx}/{len(rows)} "
                f"valid={len(results)} errors={len(errors)}",
                flush=True
            )

    suffix = f"_test{args.limit}" if args.limit > 0 else ""
    output = OUTDIR / f"ppiref_interface_metadata{suffix}.csv"

    if results:
        with output.open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(results[0].keys())
            )
            writer.writeheader()
            writer.writerows(results)

    source_path = OUTDIR / f"ppiref_source_pdb_manifest{suffix}.csv"
    with source_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "original_pdb_id",
            "interface_count",
            "original_mmcif_status",
        ])
        for pdb_id, count in sorted(original_ids.items()):
            writer.writerow([pdb_id, count, "NOT_CHECKED"])

    summary = {
        "input_count": len(rows),
        "parsed_count": len(results),
        "error_count": len(errors),
        "error_examples": errors[:50],
        "chain_mismatch_count": len(chain_mismatches),
        "chain_mismatch_examples": chain_mismatches[:50],
        "unique_source_pdb_ids": len(original_ids),
        "methods": dict(Counter(
            r["experimental_method"] or "UNKNOWN"
            for r in results
        )),
        "notes": [
            "Interface sequences are not full-chain sequences",
            "Full-chain residue mapping has not been performed",
            "No samples were removed from the original manifest",
        ],
    }

    report = REPORTS / f"ppiref_interface_summary{suffix}.json"
    report.write_text(json.dumps(summary, indent=2))

    print("\n=== SUMMARY ===", flush=True)
    print("Input:", len(rows))
    print("Parsed:", len(results))
    print("Errors:", len(errors))
    print("Chain mismatches:", len(chain_mismatches))
    print("Unique source PDB IDs:", len(original_ids))
    print("Saved:", output)
    print("Saved:", source_path)
    print("Saved:", report)

# Match each split chain to a unique actual chain.
# Exact matching takes precedence over case-insensitive matching.

def resolve_chains(expected, actual):
    if len(actual) != 2 or len(set(actual)) != 2:
        raise ValueError("Expected exactly two distinct chains")

    remaining = list(actual)
    resolved = []

    for chain in expected:
        if chain in remaining:
            resolved.append(chain)
            remaining.remove(chain)
        else:
            resolved.append(None)

    for idx, chain in enumerate(expected):
        if resolved[idx] is not None:
            continue

        candidates = [
            x for x in remaining
            if x.casefold() == chain.casefold()
        ]

        if len(candidates) != 1:
            raise ValueError(
                f"Ambiguous chain mapping: {expected} -> {actual}"
            )

        resolved[idx] = candidates[0]
        remaining.remove(candidates[0])

    return resolved


if __name__ == "__main__":
    main()
