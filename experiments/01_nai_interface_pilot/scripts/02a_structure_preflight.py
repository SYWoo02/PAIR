#!/usr/bin/env python3

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "experiments/01_nai_interface_pilot"

INPUT = PILOT / "outputs/selection/pilot_20_manifest.csv"
OUT = PILOT / "outputs/structure_resolution"


def load_cif(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return MMCIF2Dict(handle)
    return MMCIF2Dict(str(path))


def as_list(dictionary, key):
    value = dictionary.get(key, [])
    if isinstance(value, list):
        return value
    return [value]


def clean(value):
    return str(value or "").strip()


def check_structure(row):
    result = {
        "pilot_id": row["pilot_id"],
        "selection_group": row["selection_group"],
        "source_dataset": row["source_dataset"],
        "pdb_id": row["pdb_id"],
        "instance": row["instance"],
        "expected_nb_chain": row["nb_chain"],
        "expected_ag_chain": row["ag_chain"],
        "structure_path": row["structure_path"],
        "assembly_id_from_manifest": row["assembly_id"],
        "nb_operator_sequence": row["nb_operator_sequence"],
        "ag_operator_sequence": row["ag_operator_sequence"],
    }

    path = Path(row["structure_path"])

    if not path.is_file():
        result["preflight_status"] = "FILE_MISSING"
        return result

    try:
        cif = load_cif(path)

        labels = as_list(cif, "_atom_site.label_asym_id")
        authors = as_list(cif, "_atom_site.auth_asym_id")
        elements = as_list(cif, "_atom_site.type_symbol")
        models = as_list(cif, "_atom_site.pdbx_PDB_model_num")
        altlocs = as_list(cif, "_atom_site.label_alt_id")

        n = len(labels)

        if not n:
            result["preflight_status"] = "NO_ATOM_SITE"
            return result

        if len(authors) != n or len(elements) != n:
            raise ValueError("Inconsistent atom_site column lengths")

        if len(models) != n:
            models = ["1"] * n

        if len(altlocs) != n:
            altlocs = ["."] * n

        model_ids = sorted(set(models))
        first_model = models[0]

        heavy_by_chain = Counter()
        chain_auth = {}
        alternate_locations = 0

        for idx in range(n):
            if models[idx] != first_model:
                continue

            label_chain = labels[idx]
            auth_chain = authors[idx]

            chain_auth.setdefault(label_chain, set()).add(
                auth_chain
            )

            if altlocs[idx] not in (".", "?", ""):
                alternate_locations += 1

            if elements[idx].upper() not in ("H", "D"):
                heavy_by_chain[label_chain] += 1

        nb = clean(row["nb_chain"])
        ag = clean(row["ag_chain"])

        nb_atoms = heavy_by_chain.get(nb, 0)
        ag_atoms = heavy_by_chain.get(ag, 0)

        result.update({
            "atom_site_rows": n,
            "model_count": len(model_ids),
            "model_ids": ",".join(model_ids),
            "inspected_model": first_model,
            "observed_label_chains": ",".join(
                sorted(chain_auth)
            ),
            "nb_auth_chains": ",".join(
                sorted(chain_auth.get(nb, []))
            ),
            "ag_auth_chains": ",".join(
                sorted(chain_auth.get(ag, []))
            ),
            "nb_heavy_atoms": nb_atoms,
            "ag_heavy_atoms": ag_atoms,
            "altloc_atom_rows": alternate_locations,
            "assembly_ids_in_cif": ",".join(
                as_list(cif, "_pdbx_struct_assembly.id")
            ),
            "assembly_gen_ids": ",".join(
                as_list(
                    cif, "_pdbx_struct_assembly_gen.assembly_id"
                )
            ),
            "assembly_operator_expressions": ";".join(
                as_list(
                    cif,
                    "_pdbx_struct_assembly_gen.oper_expression"
                )
            ),
            "assembly_applied": "FALSE",
            "residue_mapping_validated": "FALSE",
        })

        if nb_atoms == 0 or ag_atoms == 0:
            result["preflight_status"] = "CHAIN_OR_ATOMS_MISSING"
        else:
            result["preflight_status"] = "ATOM_CHAIN_FOUND"

    except Exception as exc:
        result["preflight_status"] = "PARSE_ERROR"
        result["error"] = "{}: {}".format(
            type(exc).__name__, str(exc)
        )

    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    with INPUT.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    results = []

    for row in rows:
        result = check_structure(row)
        results.append(result)

        print(
            "{:<15} {:<21} {:<25} NB={:<6} AG={:<6}".format(
                result["pilot_id"],
                result["selection_group"],
                result["preflight_status"],
                result.get("nb_heavy_atoms", 0),
                result.get("ag_heavy_atoms", 0),
            )
        )

    csv_path = OUT / "02a_structure_preflight.csv"

    fields = sorted({
        key
        for result in results
        for key in result.keys()
    })

    with csv_path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "total": len(results),
        "status_counts": dict(Counter(
            r["preflight_status"] for r in results
        )),
        "group_counts": dict(Counter(
            r["selection_group"] for r in results
        )),
        "assembly_transforms_applied": False,
        "residue_mapping_validated": False,
    }

    summary_path = OUT / "02a_preflight_summary.json"
    summary_path.write_text(
        json.dumps(
            summary, indent=2, ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n===== STRUCTURE PREFLIGHT SUMMARY =====")
    print(json.dumps(summary, indent=2))
    print("\nSaved:", csv_path)
    print("Saved:", summary_path)
    print("Source structures were not modified.")


if __name__ == "__main__":
    main()
