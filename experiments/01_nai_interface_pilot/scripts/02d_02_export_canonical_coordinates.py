#!/usr/bin/env python3
"""PAIR-3D 02d-2: provisional canonical coordinates.

Reads original mmCIF and curated mappings.
Exports label-independent NB/AG residues and heavy atoms.
Does not generate contacts or approve training eligibility.

Requires: Python >= 3.8, numpy, biopython.
"""

import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1


ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "experiments/01_nai_interface_pilot"
DATA = ROOT / "data_curation"
OUT = PILOT / "outputs/structure_resolution"


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows, columns):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def vals(cif, name):
    x = cif.get(name, [])
    if isinstance(x, list):
        return x
    return [x] if x is not None else []


def good(x):
    return str(x).strip() not in ("", ".", "?", "None")


def amino(s):
    if not good(s):
        return "X"

    s = str(s).upper().strip()

    if len(s) == 1:
        return s

    return seq1(
        s,
        custom_map={"MSE": "M"},
        undef_code="X",
    )


def cif_read(path):
    path = Path(path)

    if path.suffix == ".gz":
        with gzip.open(
            path, "rt", encoding="utf-8"
        ) as f:
            return MMCIF2Dict(f)

    return MMCIF2Dict(str(path))


def table(cif, names):
    columns = [vals(cif, n) for n in names]

    if (
        not columns
        or not columns[0]
        or any(
            len(c) != len(columns[0])
            for c in columns
        )
    ):
        raise ValueError(
            "Missing/inconsistent mmCIF columns: "
            + ",".join(names)
        )

    return [
        dict(zip(names, record))
        for record in zip(*columns)
    ]


def polymer_map(cif, chain):
    asym = dict(zip(
        vals(cif, "_struct_asym.id"),
        vals(cif, "_struct_asym.entity_id"),
    ))

    entity = asym.get(chain)

    if entity is None:
        raise ValueError(
            "No polymer entity for chain " + chain
        )

    rows = table(cif, [
        "_entity_poly_seq.entity_id",
        "_entity_poly_seq.num",
        "_entity_poly_seq.mon_id",
    ])

    result = {}

    for r in rows:
        if r["_entity_poly_seq.entity_id"] != entity:
            continue

        k = r["_entity_poly_seq.num"]
        value = amino(r["_entity_poly_seq.mon_id"])

        if k in result and result[k] != value:
            raise ValueError(
                "Conflicting polymer residue " + k
            )

        result[k] = value

    if not result:
        raise ValueError(
            "Empty polymer for chain " + chain
        )

    return result


def structure_atoms(cif, model, chains):
    mandatory = [
        "label_asym_id",
        "label_seq_id",
        "label_comp_id",
        "label_atom_id",
        "type_symbol",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
    ]

    c = {
        name: vals(cif, "_atom_site." + name)
        for name in mandatory
    }

    n = len(c["label_asym_id"])

    if not n or any(len(v) != n for v in c.values()):
        raise ValueError("Incomplete atom_site table")

    optional = {
        "pdbx_PDB_model_num": "1",
        "label_alt_id": ".",
        "occupancy": "1",
        "auth_seq_id": "?",
        "pdbx_PDB_ins_code": "?",
    }

    for key, default in optional.items():
        x = vals(cif, "_atom_site." + key)

        if x and len(x) != n:
            raise ValueError(
                "Invalid atom_site." + key
            )

        c[key] = x if x else [default] * n

    # Provisional, deterministic atom-wise altloc policy.
    picked = {}
    altlocs = Counter()

    for i in range(n):
        ch = c["label_asym_id"][i]
        pos = c["label_seq_id"][i]

        if (
            ch not in chains
            or not good(pos)
            or c["pdbx_PDB_model_num"][i] != model
        ):
            continue

        elem = c["type_symbol"][i].upper()

        if elem in ("H", "D"):
            continue

        xyz = np.array([
            float(c[k][i])
            for k in ("Cartn_x", "Cartn_y", "Cartn_z")
        ])

        if not np.isfinite(xyz).all():
            raise ValueError(
                "Nonfinite atom coordinate"
            )

        alt = c["label_alt_id"][i]

        if good(alt):
            altlocs[ch] += 1

        occ = (
            float(c["occupancy"][i])
            if good(c["occupancy"][i])
            else 0.0
        )

        key = (
            ch,
            pos,
            c["label_comp_id"][i],
            c["label_atom_id"][i],
            c["auth_seq_id"][i],
            c["pdbx_PDB_ins_code"][i],
        )

        rank = (
            occ,
            int(not good(alt)),
            int(alt == "A"),
            str(alt),
        )

        if key not in picked or rank > picked[key][0]:
            picked[key] = (
                rank,
                {
                    "chain": ch,
                    "label_seq_id": pos,
                    "resname": c["label_comp_id"][i],
                    "atom_name": c["label_atom_id"][i],
                    "element": elem,
                    "auth_seq_id": c["auth_seq_id"][i],
                    "ins_code": c["pdbx_PDB_ins_code"][i],
                    "altloc": alt,
                    "occupancy": occ,
                    "xyz": xyz,
                },
            )

    atoms = defaultdict(
        lambda: defaultdict(list)
    )

    for _, atom in picked.values():
        atoms[
            atom["chain"]
        ][
            atom["label_seq_id"]
        ].append(atom)

    return atoms, altlocs


def operators(cif):
    ids = vals(
        cif, "_pdbx_struct_oper_list.id"
    )

    if not ids:
        raise ValueError(
            "No operator definitions"
        )

    result = {}

    for i, operator_id in enumerate(ids):
        keys = [
            "matrix[{}][{}]".format(a, b)
            for a in range(1, 4)
            for b in range(1, 4)
        ]

        R = np.array([
            float(
                vals(
                    cif,
                    "_pdbx_struct_oper_list." + k
                )[i]
            )
            for k in keys
        ]).reshape(3, 3)

        t = np.array([
            float(
                vals(
                    cif,
                    "_pdbx_struct_oper_list.vector[{}]".format(a)
                )[i]
            )
            for a in range(1, 4)
        ])

        orth_error = np.max(
            np.abs(R.T @ R - np.eye(3))
        )

        det = np.linalg.det(R)

        if (
            not np.isfinite(R).all()
            or not np.isfinite(t).all()
            or orth_error > 1e-4
            or abs(abs(det) - 1) > 1e-4
        ):
            raise ValueError(
                "Non-rigid operator " + operator_id
            )

        result[operator_id] = (R, t)

    return result


def transform(x, opids, transforms):
    # Apply rightmost operator first.
    for operator_id in reversed(opids):
        if operator_id not in transforms:
            raise ValueError(
                "Operator not found " + operator_id
            )

        R, t = transforms[operator_id]
        x = x @ R.T + t

    return x


def align_sequence(poly, source):
    """Map curated sequence indices to label_seq_id.

    Ambiguous or nonexact alignments are rejected.
    """

    indices = sorted(poly, key=int)

    reference = "".join(
        poly[k] for k in indices
    )

    source = re.sub(
        r"\s+", "", source.upper()
    )

    if (
        not source
        or not re.fullmatch("[A-Z]+", source)
    ):
        raise ValueError(
            "Invalid curated sequence"
        )

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -3
    aligner.open_gap_score = -8
    aligner.extend_gap_score = -0.5
    aligner.target_end_gap_score = 0
    aligner.query_end_gap_score = 0

    alignments = aligner.align(
        reference, source
    )

    if len(alignments) != 1:
        raise ValueError(
            "Ambiguous DeepNano sequence alignment"
        )

    aligned = alignments[0]

    correspondence = {}

    for (a, b), (c, d) in zip(
        *aligned.aligned
    ):
        for src, tgt in zip(
            range(c, d),
            range(a, b),
        ):
            if (
                source[src] != reference[tgt]
                or source[src] == "X"
            ):
                raise ValueError(
                    "DeepNano sequence identity is not exact"
                )

            correspondence[src] = indices[tgt]

    if len(correspondence) != len(source):
        raise ValueError(
            "DeepNano sequence incompletely aligned"
        )

    return source, correspondence


def main():
    OUT.mkdir(
        parents=True, exist_ok=True
    )

    chosen = read_rows(
        PILOT
        / "outputs/selection/pilot_20_manifest.csv"
    )

    enumerated = defaultdict(list)

    for r in read_rows(
        OUT / "02c_assembly_candidates.csv"
    ):
        enumerated[r["pilot_id"]].append(r)

    geometry = defaultdict(list)

    for r in read_rows(
        OUT / "02c_assembly_geometry_qc.csv"
    ):
        geometry[r["pilot_id"]].append(r)

    mapped = {}

    mapping_sources = [
        (
            "NB",
            "sabdab2_full_nanobody_residue_mapping.csv",
        ),
        (
            "AG",
            "sabdab2_full_antigen_residue_mapping.csv",
        ),
    ]

    wanted = {
        r["instance"]
        for r in chosen
        if r["source_dataset"] == "SAbDab2"
    }

    for role, filename in mapping_sources:
        by_instance = defaultdict(list)

        path = (
            DATA / "processed/sabdab2" / filename
        )

        with open(
            path,
            encoding="utf-8-sig",
            newline="",
        ) as f:
            for r in csv.DictReader(f):
                if r.get("instance") in wanted:
                    by_instance[
                        r["instance"]
                    ].append(r)

        mapped[role] = by_instance

    dn = defaultdict(list)

    dn_path = (
        DATA
        / "raw/deepnano/DeepNano-data/"
          "all_binding_site_data_5A.csv"
    )

    for r in read_rows(dn_path):
        dn[r["pdb"].lower()].append(r)

    residue_out = []
    atom_out = []
    qc_out = []

    for sample in chosen:
        pid = sample["pilot_id"]

        report = {
            "pilot_id": pid,
            "source_dataset": sample["source_dataset"],
            "export_status": "REVIEW",
            "contact_extraction_allowed": "FALSE",
            "biological_partner_confirmed": "NOT_ASSESSED",
            "binding_index_base": "NOT_VALIDATED",
        }

        valid_candidate = (
            len(enumerated[pid]) == 1
            and len(geometry[pid]) == 1
            and geometry[pid][0].get(
                "geometry_status"
            ) == "GEOMETRY_VALIDATED"
        )

        if not valid_candidate:
            report["reason"] = (
                "ASSEMBLY_OR_GEOMETRY_UNRESOLVED"
            )
            qc_out.append(report)

            print(pid, report["reason"])
            continue

        candidate = enumerated[pid][0]

        if (
            candidate["candidate_id"]
            != geometry[pid][0].get("candidate_id")
        ):
            report["reason"] = (
                "GEOMETRY_CANDIDATE_ID_MISMATCH"
            )
            qc_out.append(report)

            print(pid, report["reason"])
            continue

        before_r = len(residue_out)
        before_a = len(atom_out)

        try:
            cif = cif_read(
                sample["structure_path"]
            )

            model = candidate["model_id"]

            chains = {
                "NB": sample["nb_chain"],
                "AG": sample["ag_chain"],
            }

            if chains["NB"] == chains["AG"]:
                raise ValueError(
                    "NB/AG share label_asym_id"
                )

            atoms, altloc = structure_atoms(
                cif,
                model,
                set(chains.values()),
            )

            op = operators(cif)
            selections = {}

            if sample["source_dataset"] == "SAbDab2":
                for role, chain in chains.items():
                    polymer = polymer_map(
                        cif, chain
                    )

                    raw = [
                        r
                        for r in mapped[role][
                            sample["instance"]
                        ]
                        if (
                            r.get("original_label_chain")
                            == chain
                            and good(
                                r.get(
                                    "original_label_seq_id"
                                )
                            )
                        )
                    ]

                    if not raw:
                        raise ValueError(
                            "No curated mapping for " + role
                        )

                    group = defaultdict(list)

                    for r in raw:
                        key = str(
                            r["original_label_seq_id"]
                        )
                        group[key].append(r)

                    for entries in group.values():
                        aa_set = {
                            amino(
                                x.get(
                                    "original_observed_amino_acid"
                                )
                            )
                            for x in entries
                        } - {"X"}

                        if len(aa_set) > 1:
                            raise ValueError(
                                "Conflicting curated amino acids"
                            )

                    if any(
                        k not in polymer
                        for k in group
                    ):
                        raise ValueError(
                            "Curated index absent from polymer"
                        )

                    selections[role] = [
                        (
                            n,
                            k,
                            polymer[k],
                            group[k],
                        )
                        for n, k in enumerate(
                            sorted(group, key=int)
                        )
                    ]

            else:
                labels = vals(
                    cif, "_atom_site.label_asym_id"
                )

                authors = vals(
                    cif, "_atom_site.auth_asym_id"
                )

                if len(labels) != len(authors):
                    raise ValueError(
                        "No label/auth chain correspondence"
                    )

                auth = {}

                for role, chain in chains.items():
                    matches = {
                        a
                        for a, b in zip(
                            authors, labels
                        )
                        if b == chain
                    }

                    if len(matches) != 1:
                        raise ValueError(
                            "Nonunique author chain"
                        )

                    auth[role] = next(iter(matches))

                matches = [
                    r
                    for r in dn[
                        sample["pdb_id"].lower()
                    ]
                    if (
                        r["nanobody_chain"]
                        == auth["NB"]
                        and r["antigen_chain"]
                        == auth["AG"]
                    )
                ]

                if len(matches) != 1:
                    raise ValueError(
                        "DeepNano source row not unique"
                    )

                source = matches[0]

                for role, chain, column in [
                    (
                        "NB",
                        chains["NB"],
                        "seq_nanobody",
                    ),
                    (
                        "AG",
                        chains["AG"],
                        "seq_antigen",
                    ),
                ]:
                    polymer = polymer_map(
                        cif, chain
                    )

                    seq, correspondence = align_sequence(
                        polymer,
                        source[column],
                    )

                    selections[role] = [
                        (
                            i,
                            correspondence[i],
                            seq[i],
                            [],
                        )
                        for i in range(len(seq))
                    ]

            for role, chain in chains.items():
                expected = selections[role]

                expected_positions = {
                    item[1]
                    for item in expected
                }

                extra = len(
                    set(atoms[chain])
                    - expected_positions
                )

                missing = 0
                observed_count = 0
                mismatches = 0

                ops = json.loads(
                    candidate[
                        "{}_operator_sequence_json".format(
                            role.lower()
                        )
                    ]
                )

                for i, pos, aa, curated in expected:
                    entries = atoms[chain].get(
                        pos, []
                    )

                    present = bool(entries)

                    if present:
                        observed_count += 1

                        observed_aa = {
                            amino(a["resname"])
                            for a in entries
                        }

                        if observed_aa != {aa}:
                            mismatches += 1

                        curated_aa = {
                            amino(
                                r.get(
                                    "original_observed_amino_acid"
                                )
                            )
                            for r in curated
                        } - {"X"}

                        if (
                            curated_aa
                            and curated_aa != observed_aa
                        ):
                            mismatches += 1
                    else:
                        missing += 1

                    uid = "{}|{}|{}".format(
                        pid, role, i
                    )

                    residue_out.append({
                        "pilot_id": pid,
                        "source_dataset":
                            sample["source_dataset"],
                        "role": role,
                        "residue_uid": uid,
                        "sequence_index_0base": i,
                        "label_asym_id": chain,
                        "label_seq_id": pos,
                        "amino_acid": aa,
                        "coordinate_mask":
                            str(present).upper(),
                        "heavy_atom_count": len(entries),
                        "model_id": model,
                        "assembly_id":
                            candidate["assembly_id"],
                        "candidate_id":
                            candidate["candidate_id"],
                        "structure_provenance":
                            "BOUND_DERIVED_MONOMER",
                        "label_eligibility":
                            "NOT_ASSESSED",
                    })

                    for atom in entries:
                        xyz = transform(
                            atom["xyz"], ops, op
                        )

                        atom_out.append({
                            "pilot_id": pid,
                            "residue_uid": uid,
                            "role": role,
                            "sequence_index_0base": i,
                            "label_asym_id": chain,
                            "label_seq_id": pos,
                            "atom_name": atom["atom_name"],
                            "element": atom["element"],
                            "resname": atom["resname"],
                            "auth_seq_id":
                                atom["auth_seq_id"],
                            "ins_code": atom["ins_code"],
                            "altloc": atom["altloc"],
                            "occupancy": atom["occupancy"],
                            "x_A": format(xyz[0], ".6f"),
                            "y_A": format(xyz[1], ".6f"),
                            "z_A": format(xyz[2], ".6f"),
                            "model_id": model,
                            "assembly_id":
                                candidate["assembly_id"],
                            "operator_sequence_json":
                                json.dumps(ops),
                        })

                prefix = role.lower() + "_"

                report[prefix + "expected"] = len(expected)
                report[prefix + "observed"] = observed_count
                report[prefix + "missing"] = missing
                report[prefix + "extra_excluded"] = extra
                report[prefix + "identity_mismatch"] = mismatches
                report[prefix + "altloc_source_rows"] = (
                    altloc[chain]
                )

                if mismatches:
                    raise ValueError(
                        "{} residue identity mismatches: {}".format(
                            role, mismatches
                        )
                    )

            report["export_status"] = (
                "EXPORTED_PROVISIONAL"
            )

            report["reason"] = (
                "MAPPING_EXPORTED_NOT_LABEL_APPROVED"
            )

        except Exception as exc:
            # Reject the entire instance, not a partially
            # exported chain.
            del residue_out[before_r:]
            del atom_out[before_a:]

            report["reason"] = (
                "{}: {}".format(
                    type(exc).__name__, exc
                )
            )

        qc_out.append(report)

        print(
            pid,
            report["export_status"],
            report["reason"],
        )

    save(
        OUT / "02d_02_canonical_residues.csv",
        residue_out,
        [
            "pilot_id", "source_dataset", "role",
            "residue_uid", "sequence_index_0base",
            "label_asym_id", "label_seq_id",
            "amino_acid", "coordinate_mask",
            "heavy_atom_count", "model_id",
            "assembly_id", "candidate_id",
            "structure_provenance",
            "label_eligibility",
        ],
    )

    save(
        OUT / "02d_02_canonical_atoms.csv",
        atom_out,
        [
            "pilot_id", "residue_uid", "role",
            "sequence_index_0base", "label_asym_id",
            "label_seq_id", "atom_name", "element",
            "resname", "auth_seq_id", "ins_code",
            "altloc", "occupancy",
            "x_A", "y_A", "z_A",
            "model_id", "assembly_id",
            "operator_sequence_json",
        ],
    )

    save(
        OUT / "02d_02_export_qc.csv",
        qc_out,
        [
            "pilot_id", "source_dataset",
            "export_status", "reason",
            "contact_extraction_allowed",
            "biological_partner_confirmed",
            "binding_index_base",
            "nb_expected", "nb_observed",
            "nb_missing", "nb_extra_excluded",
            "nb_identity_mismatch",
            "nb_altloc_source_rows",
            "ag_expected", "ag_observed",
            "ag_missing", "ag_extra_excluded",
            "ag_identity_mismatch",
            "ag_altloc_source_rows",
        ],
    )

    summary = {
        "instances": len(chosen),
        "export_status_counts": dict(
            Counter(
                r["export_status"]
                for r in qc_out
            )
        ),
        "canonical_residue_rows":
            len(residue_out),
        "canonical_atom_rows":
            len(atom_out),
        "contact_labels_generated": False,
        "training_approved": False,
        "coordinate_provenance":
            "BOUND_DERIVED_MONOMER",
        "note": (
            "Provisional exported coordinates; "
            "no biological partner or label approval."
        ),
    }

    (
        OUT / "02d_02_summary.json"
    ).write_text(
        json.dumps(
            summary, indent=2
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(summary, indent=2)
    )


if __name__ == "__main__":
    main()
