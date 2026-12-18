#!/usr/bin/env python3
"""PAIR-3D 02d-1: sequence/structure mapping audit.

Python >= 3.8
Dependencies: biopython
No contact labels or canonical coordinates generated.
"""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from Bio.Align import PairwiseAligner
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data_curation"
PILOT = ROOT / "experiments/01_nai_interface_pilot"
OUT = PILOT / "outputs/structure_resolution"

AA3 = dict(zip(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU "
    "LYS MET PHE PRO SER THR TRP TYR VAL".split(),
    "ARNDCQEGHILKMFPSTWYV"
))
AA3.update({"MSE": "M", "SEC": "U", "PYL": "O"})


def aa(code):
    return AA3.get(str(code).upper(), "X")


def read_csv(path):
    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def column(cif, key):
    x = cif.get(key, [])
    return x if isinstance(x, list) else ([x] if x else [])


def valid(x):
    return x not in ("", ".", "?", None)


def load_cif(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(
            path, "rt", encoding="utf-8"
        ) as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def observed_residues(cif, chains, model):
    names = [
        "label_asym_id",
        "label_seq_id",
        "label_comp_id",
        "type_symbol",
        "pdbx_PDB_model_num",
    ]
    cols = {
        k: column(cif, "_atom_site." + k)
        for k in names
    }
    n = len(cols["label_asym_id"])
    if not cols["pdbx_PDB_model_num"]:
        cols["pdbx_PDB_model_num"] = ["1"] * n

    if any(len(v) != n for v in cols.values()):
        raise ValueError("Inconsistent atom_site columns")

    observed = defaultdict(lambda: defaultdict(set))

    for i in range(n):
        chain = cols["label_asym_id"][i]
        pos = cols["label_seq_id"][i]

        if chain not in chains or not valid(pos):
            continue
        if cols["pdbx_PDB_model_num"][i] != model:
            continue
        if cols["type_symbol"][i].upper() in ("H", "D"):
            continue

        observed[chain][str(pos)].add(
            cols["label_comp_id"][i]
        )

    return observed


def polymer_sequences(cif):
    asym = column(cif, "_struct_asym.id")
    entity = column(cif, "_struct_asym.entity_id")

    entity_for_chain = dict(zip(asym, entity))

    eids = column(cif, "_entity_poly_seq.entity_id")
    positions = column(cif, "_entity_poly_seq.num")
    residues = column(cif, "_entity_poly_seq.mon_id")

    if not (
        len(eids) == len(positions) == len(residues)
    ):
        raise ValueError("Incomplete entity_poly_seq")

    polymer = defaultdict(dict)

    for eid, pos, mon in zip(
        eids, positions, residues
    ):
        if pos in polymer[eid] and polymer[eid][pos] != mon:
            raise ValueError("Conflicting polymer residue")
        polymer[eid][pos] = mon

    return {
        chain: polymer.get(eid, {})
        for chain, eid in entity_for_chain.items()
    }


def alignment_qc(sequence, polymer):
    keys = sorted(polymer, key=int)
    reference = "".join(aa(polymer[k]) for k in keys)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -3.0
    aligner.open_gap_score = -8.0
    aligner.extend_gap_score = -0.5

    # Curated sequence may be a fragment of the polymer.
    aligner.target_end_gap_score = 0.0
    aligner.query_end_gap_score = 0.0

    alignments = aligner.align(reference, sequence)
    aln = alignments[0]

    matched = 0
    mapped = 0

    for (a0, a1), (b0, b1) in zip(*aln.aligned):
        for ia, ib in zip(
            range(a0, a1), range(b0, b1)
        ):
            mapped += 1
            if reference[ia] == sequence[ib]:
                matched += 1

    return {
        "alignment_coverage": round(
            mapped / max(len(sequence), 1), 5
        ),
        "alignment_identity": round(
            matched / max(mapped, 1), 5
        ),
        "alignment_ambiguous": len(alignments) > 1,
    }


def save_csv(path, data):
    fields = sorted({
        k for row in data for k in row
    }) or ["pilot_id"]

    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(data)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    selected = read_csv(
        PILOT / "outputs/selection/pilot_20_manifest.csv"
    )
    candidates = defaultdict(list)

    for r in read_csv(
        OUT / "02c_assembly_candidates.csv"
    ):
        candidates[r["pilot_id"]].append(r)

    instances = {
        r["instance"]
        for r in selected
        if r["source_dataset"] == "SAbDab2"
    }

    mappings = {}

    for role, filename in [
        ("nb", "sabdab2_full_nanobody_residue_mapping.csv"),
        ("ag", "sabdab2_full_antigen_residue_mapping.csv"),
    ]:
        indexed = defaultdict(list)
        path = DATA / "processed/sabdab2" / filename

        with path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as f:
            for r in csv.DictReader(f):
                if r.get("instance") in instances:
                    indexed[r["instance"]].append(r)

        mappings[role] = indexed

    dn_binding = defaultdict(list)

    dn_path = (
        DATA / "raw/deepnano/DeepNano-data/"
        "all_binding_site_data_5A.csv"
    )

    for r in read_csv(dn_path):
        dn_binding[r["pdb"].lower()].append(r)

    results = []
    details = []

    for sample in selected:
        pid = sample["pilot_id"]
        nb = sample["nb_chain"]
        ag = sample["ag_chain"]

        result = {
            "pilot_id": pid,
            "source": sample["source_dataset"],
            "group": sample["selection_group"],
            "pdb_id": sample["pdb_id"],
            "status": "DIAGNOSTIC_ONLY",
        }

        if len(candidates[pid]) != 1:
            result["status"] = "ASSEMBLY_REVIEW"
            results.append(result)
            print(pid, result["status"])
            continue

        try:
            cif = load_cif(sample["structure_path"])
            model = candidates[pid][0]["model_id"]

            observed = observed_residues(
                cif, {nb, ag}, model
            )
            polymer = polymer_sequences(cif)

            if not polymer.get(nb) or not polymer.get(ag):
                raise ValueError(
                    "Selected chain missing polymer sequence"
                )

            if sample["source_dataset"] == "SAbDab2":

                for role, chain in [
                    ("nb", nb), ("ag", ag)
                ]:
                    mapped_rows = mappings[role][
                        sample["instance"]
                    ]

                    expected = defaultdict(list)

                    for row in mapped_rows:
                        pos = row.get(
                            "original_label_seq_id"
                        )
                        if (
                            row.get("original_label_chain") == chain
                            and valid(pos)
                        ):
                            expected[str(pos)].append(row)

                    exp_ids = set(expected)
                    obs_ids = set(observed[chain])

                    missing = exp_ids - obs_ids
                    extra = obs_ids - exp_ids
                    shared = exp_ids & obs_ids

                    mismatch = 0
                    unchecked = 0

                    for pos in shared:
                        ref = aa(
                            polymer[chain].get(pos, "UNK")
                        )
                        obs_aa = {
                            aa(x)
                            for x in observed[chain][pos]
                        }

                        if ref == "X" or "X" in obs_aa:
                            unchecked += 1
                        elif obs_aa != {ref}:
                            mismatch += 1

                    prefix = role + "_"

                    result[prefix + "expected"] = len(exp_ids)
                    result[prefix + "matched_positions"] = len(shared)
                    result[prefix + "missing_coordinates"] = len(missing)
                    result[prefix + "extra_observed"] = len(extra)
                    result[prefix + "identity_mismatch"] = mismatch
                    result[prefix + "identity_unchecked"] = unchecked

                    for pos in sorted(missing, key=int):
                        details.append({
                            "pilot_id": pid,
                            "role": role,
                            "label_seq_id": pos,
                            "issue": "MISSING_COORDINATES",
                        })

                    for pos in sorted(extra, key=int):
                        details.append({
                            "pilot_id": pid,
                            "role": role,
                            "label_seq_id": pos,
                            "issue": "EXTRA_OBSERVED",
                        })

                    if mismatch:
                        result["status"] = "IDENTITY_REVIEW"

            else:
                # Determine author chain IDs independently.
                labels = column(
                    cif, "_atom_site.label_asym_id"
                )
                authors = column(
                    cif, "_atom_site.auth_asym_id"
                )

                auth_mapping = {}

                for role, chain in [
                    ("nb", nb), ("ag", ag)
                ]:
                    auth = {
                        a for l, a in zip(labels, authors)
                        if l == chain
                    }
                    if len(auth) != 1:
                        raise ValueError(
                            "Ambiguous label/auth chain mapping"
                        )
                    auth_mapping[role] = next(iter(auth))

                hits = [
                    r for r in dn_binding[
                        sample["pdb_id"].lower()
                    ]
                    if (
                        r["nanobody_chain"] == auth_mapping["nb"]
                        and r["antigen_chain"] == auth_mapping["ag"]
                    )
                ]

                if len(hits) != 1:
                    result["status"] = "DEEPNANO_SOURCE_ROW_REVIEW"
                    result["source_match_count"] = len(hits)

                else:
                    source = hits[0]

                    for role, chain, seq_col, site_col in [
                        (
                            "nb", nb,
                            "seq_nanobody",
                            "binding_site_nanobody",
                        ),
                        (
                            "ag", ag,
                            "seq_antigen",
                            "binding_site_antigen",
                        ),
                    ]:
                        sequence = source[seq_col].strip().upper()

                        qc = alignment_qc(
                            sequence, polymer[chain]
                        )

                        for key, val in qc.items():
                            result[role + "_" + key] = val

                        indices = [
                            int(x.strip())
                            for x in source[site_col].split(",")
                            if x.strip()
                        ]

                        result[
                            role + "_binding_index_0base_valid"
                        ] = all(
                            0 <= i < len(sequence)
                            for i in indices
                        )

                        result[
                            role + "_binding_index_1base_valid"
                        ] = all(
                            1 <= i <= len(sequence)
                            for i in indices
                        )

                        if (
                            qc["alignment_ambiguous"]
                            or qc["alignment_identity"] < 0.98
                            or qc["alignment_coverage"] < 0.98
                        ):
                            result["status"] = (
                                "DEEPNANO_ALIGNMENT_REVIEW"
                            )

                    result["binding_index_base"] = (
                        "NOT_VALIDATED"
                    )

            results.append(result)
            print(pid, result["status"])

        except Exception as exc:
            result["status"] = "ERROR"
            result["error"] = "{}: {}".format(
                type(exc).__name__, str(exc)
            )
            results.append(result)
            print(pid, result["status"], str(exc))

    save_csv(
        OUT / "02d_01_residue_mapping_summary.csv",
        results,
    )
    save_csv(
        OUT / "02d_01_mapping_diagnostics.csv",
        details,
    )

    summary = {
        "instances": len(selected),
        "status_counts": dict(Counter(
            r["status"] for r in results
        )),
        "diagnostic_rows": len(details),
        "contact_labels_generated": False,
        "canonical_coordinates_exported": False,
        "automatic_training_approval": False,
    }

    (OUT / "02d_01_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n===== 02D-1 SUMMARY =====")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
