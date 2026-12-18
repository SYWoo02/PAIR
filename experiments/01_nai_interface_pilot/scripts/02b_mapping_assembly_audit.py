#!/usr/bin/env python3

import csv
import gzip
import json
from pathlib import Path
from collections import defaultdict, Counter

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data_curation"
PILOT = ROOT / "experiments/01_nai_interface_pilot"

SELECTED = PILOT / "outputs/selection/pilot_20_manifest.csv"
OUT = PILOT / "outputs/structure_resolution"

NB_MAP = DATA / (
    "processed/sabdab2/"
    "sabdab2_full_nanobody_residue_mapping.csv"
)

AG_MAP = DATA / (
    "processed/sabdab2/"
    "sabdab2_full_antigen_residue_mapping.csv"
)


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_cif(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def col(cif, key):
    v = cif.get(key, [])
    return v if isinstance(v, list) else [v]


def valid(x):
    return x not in ("", ".", "?", None)


def mapped_positions(rows, chain):
    result = set()
    for r in rows:
        if r.get("original_label_chain") != chain:
            continue
        pos = r.get("original_label_seq_id", "")
        if valid(pos):
            result.add(str(pos))
    return result


def inspect(row, nb_maps, ag_maps):
    result = {
        "pilot_id": row["pilot_id"],
        "source": row["source_dataset"],
        "group": row["selection_group"],
        "pdb_id": row["pdb_id"],
        "nb_chain": row["nb_chain"],
        "ag_chain": row["ag_chain"],
        "manifest_assembly_id": row.get("assembly_id", ""),
        "manifest_nb_operator": row.get("nb_operator_sequence", ""),
        "manifest_ag_operator": row.get("ag_operator_sequence", ""),
        "status": "PENDING",
    }

    try:
        cif = load_cif(row["structure_path"])

        chains = col(cif, "_atom_site.label_asym_id")
        seq_ids = col(cif, "_atom_site.label_seq_id")
        elements = col(cif, "_atom_site.type_symbol")
        models = col(cif, "_atom_site.pdbx_PDB_model_num")

        n = len(chains)

        if len(seq_ids) != n or len(elements) != n:
            raise ValueError("Inconsistent atom_site columns")

        if len(models) != n:
            models = ["1"] * n

        model = models[0]
        observed = defaultdict(set)

        for i in range(n):
            if models[i] != model:
                continue
            if elements[i].upper() in ("H", "D"):
                continue
            if not valid(seq_ids[i]):
                continue

            observed[chains[i]].add(str(seq_ids[i]))

        nb = row["nb_chain"]
        ag = row["ag_chain"]

        result["nb_observed_residues"] = len(observed[nb])
        result["ag_observed_residues"] = len(observed[ag])

        # Assembly 정보를 확인한다.
        assembly_ids = col(
            cif, "_pdbx_struct_assembly_gen.assembly_id"
        )
        asym_lists = col(
            cif, "_pdbx_struct_assembly_gen.asym_id_list"
        )
        operators = col(
            cif, "_pdbx_struct_assembly_gen.oper_expression"
        )

        assembly_rows = []

        if (
            len(assembly_ids) ==
            len(asym_lists) ==
            len(operators)
        ):
            for aid, asym, op in zip(
                assembly_ids, asym_lists, operators
            ):
                member_chains = [
                    x.strip() for x in asym.split(",")
                ]
                if nb in member_chains or ag in member_chains:
                    assembly_rows.append({
                        "assembly_id": aid,
                        "asym_id_list": asym,
                        "operator_expression": op,
                        "contains_nb": nb in member_chains,
                        "contains_ag": ag in member_chains,
                    })

        result["assembly_rows"] = json.dumps(
            assembly_rows, ensure_ascii=False
        )
        result["assembly_rows_count"] = len(assembly_rows)

        result["shared_assembly_row_count"] = sum(
            a["contains_nb"] and a["contains_ag"]
            for a in assembly_rows
        )

        if row["source_dataset"] == "SAbDab2":
            instance = row["instance"]

            nb_expected = mapped_positions(
                nb_maps.get(instance, []), nb
            )
            ag_expected = mapped_positions(
                ag_maps.get(instance, []), ag
            )

            nb_overlap = nb_expected & observed[nb]
            ag_overlap = ag_expected & observed[ag]

            result.update({
                "nb_mapping_positions": len(nb_expected),
                "ag_mapping_positions": len(ag_expected),
                "nb_mapping_observed_overlap": len(nb_overlap),
                "ag_mapping_observed_overlap": len(ag_overlap),
                "nb_mapping_coverage": round(
                    len(nb_overlap) / len(nb_expected), 4
                ) if nb_expected else None,
                "ag_mapping_coverage": round(
                    len(ag_overlap) / len(ag_expected), 4
                ) if ag_expected else None,
            })

            if not nb_expected or not ag_expected:
                result["status"] = "MAPPING_REVIEW"
            else:
                result["status"] = "AUDITED"
        else:
            result["status"] = "DEEPNANO_MAPPING_PENDING"

    except Exception as exc:
        result["status"] = "ERROR"
        result["error"] = "{}: {}".format(
            type(exc).__name__, str(exc)
        )

    return result


def index_mapping(path, instances):
    result = defaultdict(list)

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            instance = row.get("instance", "")
            if instance in instances:
                result[instance].append(row)

    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    selected = read_csv(SELECTED)

    instances = {
        r["instance"]
        for r in selected
        if r["source_dataset"] == "SAbDab2"
    }

    nb_maps = index_mapping(NB_MAP, instances)
    ag_maps = index_mapping(AG_MAP, instances)

    results = [
        inspect(row, nb_maps, ag_maps)
        for row in selected
    ]

    for r in results:
        print(
            "{:<15} {:<21} {:<27} "
            "NB={:<5} AG={:<5} ASM={}".format(
                r["pilot_id"],
                r["group"],
                r["status"],
                r.get("nb_mapping_coverage", "-"),
                r.get("ag_mapping_coverage", "-"),
                r.get("shared_assembly_row_count", "-"),
            )
        )

    columns = sorted({
        k for row in results for k in row
    })

    csv_path = OUT / "02b_mapping_assembly_audit.csv"

    with csv_path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "total": len(results),
        "status_counts": dict(Counter(
            r["status"] for r in results
        )),
        "assembly_applied": False,
        "mapping_audit_only": True,
        "note": (
            "Mapped-position overlap is diagnostic, "
            "not proof of residue identity or assembly correctness."
        ),
    }

    summary_path = OUT / "02b_audit_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n===== SUMMARY =====")
    print(json.dumps(summary, indent=2))
    print("CSV:", csv_path)


if __name__ == "__main__":
    main()
