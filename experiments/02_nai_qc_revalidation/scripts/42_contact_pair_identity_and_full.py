#!/usr/bin/env python3
"""QC-R3M-22F: Altloc pair identity and concordant full geometry.

Modes:
  pilot: 8 altloc-flagged instances from QC-R3M-22E
  full: 1730 concordant residue-ready instances

All results are diagnostic, not biological partner approval.
"""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "data_curation/processed/sabdab2"
BASE = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def clean(x):
    v = str(x or "").strip()
    return "" if v in (".", "?") else v


def col(d, name, n=None, default=""):
    v = d.get(name, [])
    if not isinstance(v, list):
        v = [v]
    if n is not None and not v:
        return [default] * n
    if n is not None and len(v) != n:
        raise ValueError("Column size mismatch: " + name)
    return v


def load_cif(path):
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def atom_records(d, needed):
    """Residue -> list of atom name, altloc, occupancy, xyz."""
    labels = col(d, "_atom_site.label_asym_id")
    n = len(labels)
    seqs = col(d, "_atom_site.label_seq_id", n)
    models = col(d, "_atom_site.pdbx_PDB_model_num", n, "1")
    elements = col(d, "_atom_site.type_symbol", n)
    names = col(d, "_atom_site.label_atom_id", n)
    alts = col(d, "_atom_site.label_alt_id", n, ".")
    occs = col(d, "_atom_site.occupancy", n, "1")
    xs = col(d, "_atom_site.Cartn_x", n)
    ys = col(d, "_atom_site.Cartn_y", n)
    zs = col(d, "_atom_site.Cartn_z", n)

    first_model = next(
        (clean(m) for m in models if clean(m)), "1"
    )
    records = defaultdict(list)

    for i in range(n):
        if clean(models[i]) != first_model:
            continue
        if clean(elements[i]).upper() in ("H", "D"):
            continue

        key = (clean(labels[i]), clean(seqs[i]))
        if key not in needed:
            continue

        try:
            occ = float(occs[i])
            xyz = (float(xs[i]), float(ys[i]), float(zs[i]))
        except (ValueError, TypeError):
            continue

        if occ <= 0 or not all(math.isfinite(x) for x in xyz):
            continue

        records[key].append((
            clean(names[i]), clean(alts[i]), occ, xyz
        ))

    return records


def select_coordinates(records):
    """Create all-altloc and representative-altloc coordinates."""
    all_coords = {}
    selected_coords = {}
    altloc_residues = set()

    for key, atoms in records.items():
        all_coords[key] = [a[3] for a in atoms]

        scores = defaultdict(float)
        for name, alt, occ, xyz in atoms:
            if alt:
                scores[alt] += occ

        preferred = ""
        if scores:
            preferred = sorted(
                scores, key=lambda a: (-scores[a], a)
            )[0]
            altloc_residues.add(key)

        compatible = [
            a for a in atoms
            if a[1] in ("", preferred)
        ]

        # One coordinate per atom name, with selected altloc
        # preferred over any duplicated common atom.
        best = {}
        for atom in compatible:
            name, alt, occ, xyz = atom
            rank = (int(bool(alt) and alt == preferred), occ)
            if name not in best or rank > best[name][0]:
                best[name] = (rank, xyz)

        if best:
            selected_coords[key] = [
                item[1] for item in best.values()
            ]

    return all_coords, selected_coords, altloc_residues


def flatten(coords, keys):
    points = []
    residue_ids = []

    for key in sorted(keys):
        for xyz in coords.get(key, []):
            points.append(xyz)
            residue_ids.append(key)

    return np.asarray(points, dtype=float).reshape(-1, 3), residue_ids


def pair_set(a_xyz, a_ids, b_xyz, b_ids, threshold):
    """Unique residue-residue contact pairs."""
    if len(a_xyz) == 0 or len(b_xyz) == 0:
        return set()

    a_tree = cKDTree(a_xyz)
    b_tree = cKDTree(b_xyz)
    neighbors = a_tree.query_ball_tree(b_tree, threshold)

    result = set()

    for i, js in enumerate(neighbors):
        for j in js:
            # Explicit distance check for boundary consistency.
            if np.linalg.norm(a_xyz[i] - b_xyz[j]) <= threshold:
                result.add((a_ids[i], b_ids[j]))

    return result


def labels(pairs):
    return (
        {a for a, b in pairs},
        {b for a, b in pairs},
    )


def compact_pair(pair):
    a, b = pair
    return {
        "nb_chain": a[0],
        "nb_seq_id": a[1],
        "ag_chain": b[0],
        "ag_seq_id": b[1],
    }


def select_instances(mode):
    if mode == "pilot":
        pilot = list(read(BASE / "41_altloc_contact_sensitivity.csv"))
        assert len(pilot) == 8
        ids = {r["instance"] for r in pilot}
        return ids, {r["instance"]: r for r in pilot}

    manifest = {
        r["instance"]: r
        for r in read(BASE / "32_sabdab2_eligibility_manifest.csv")
    }
    integrity = {
        r["instance"]: r
        for r in read(BASE / "38_residue_mapping_integrity.csv")
    }
    resolver = {
        r["instance"]: r
        for r in read(BASE / "09_chain_resolver_v2_adjudication.csv")
    }

    ids = {
        inst for inst, m in manifest.items()
        if m["qc_priority"] == "NAMESPACE_CONCORDANT_CANDIDATE"
        and integrity[inst]["residue_qc_readiness"]
            == "RESIDUE_QC_CANDIDATE"
        and resolver[inst]["resolver_v2_status"]
            == "MAPPED_CANDIDATE"
    }

    assert len(ids) == 1730, len(ids)
    return ids, {}


def load_mapped_keys(selected):
    nb = defaultdict(set)
    ag = defaultdict(set)

    for filename, destination in (
        ("sabdab2_full_nanobody_residue_mapping.csv", nb),
        ("sabdab2_full_antigen_residue_mapping.csv", ag),
    ):
        for r in read(SRC / filename):
            inst = r["instance"]
            if inst not in selected:
                continue
            if r["mapping_status"] != "MAPPED":
                continue

            key = (
                clean(r["original_label_chain"]),
                clean(r["original_label_seq_id"]),
            )
            if not all(key):
                continue

            destination[inst].add(key)

    return nb, ag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["pilot", "full"], required=True
    )
    args = parser.parse_args()

    if args.mode == "full":
        gate_path = BASE / "42_contact_pair_identity_pilot_summary.json"
        if not gate_path.is_file():
            raise RuntimeError("Run --mode pilot first")

        gate = json.loads(gate_path.read_text())
        if (
            gate.get("instances") != 8
            or gate.get("errors") != 0
            or gate.get("baseline_all_mismatches") != 0
            or gate.get("unexpected_added_pairs") != 0
        ):
            raise RuntimeError(
                "Pilot reproduction gate failed; review before full"
            )

    selected, baseline = select_instances(args.mode)
    nb, ag = load_mapped_keys(selected)

    source = {
        r["instance"]: r
        for r in read(SRC / "sabdab2_full_instance_mapping.csv")
        if r["instance"] in selected
    }
    assert set(source) == selected

    # Group by structure so each CIF is loaded once.
    by_path = defaultdict(list)
    for inst in sorted(selected):
        raw = source[inst]["source_structure_path"]
        path = Path(raw)
        if not path.is_absolute():
            path = ROOT / path
        by_path[path].append(inst)

    results = []
    changes = []
    n_done = 0

    for path, instances in sorted(
        by_path.items(), key=lambda kv: str(kv[0])
    ):
        needed = set()
        for inst in instances:
            needed |= nb[inst] | ag[inst]

        error = ""
        records = {}
        try:
            records = atom_records(load_cif(path), needed)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:300]

        if not error:
            all_coords, selected_coords, altloc_keys = \
                select_coordinates(records)
        else:
            all_coords, selected_coords, altloc_keys = {}, {}, set()

        for inst in instances:
            n_done += 1
            nb_keys = nb[inst]
            ag_keys = ag[inst]

            row = {
                "instance": inst,
                "pdb_id": source[inst]["pdb_id"],
                "source_path": str(path),
                "nb_mapped_residues": len(nb_keys),
                "ag_mapped_residues": len(ag_keys),
                "nb_observed_residues": sum(
                    k in selected_coords for k in nb_keys
                ),
                "ag_observed_residues": sum(
                    k in selected_coords for k in ag_keys
                ),
                "interface_altloc_residues": len(
                    (nb_keys | ag_keys) & altloc_keys
                ),
                "all_pairs_5A": 0,
                "selected_pairs_4A": 0,
                "selected_pairs_5A": 0,
                "selected_pairs_6A": 0,
                "removed_pairs_5A": 0,
                "added_pairs_5A": 0,
                "changed_nb_labels_5A": 0,
                "changed_ag_labels_5A": 0,
                "nb_contact_residues_5A": 0,
                "ag_contact_residues_5A": 0,
                "pair_jaccard_5A": "",
                "geometry_status": "",
                "error": error,
                "partner_approved": "FALSE",
                "training_approved": "FALSE",
            }

            if error:
                row["geometry_status"] = "STRUCTURE_ERROR"
            elif {k[0] for k in nb_keys} & {
                k[0] for k in ag_keys
            }:
                row["geometry_status"] = "SELF_CHAIN_REVIEW"
            else:
                a, a_ids = flatten(all_coords, nb_keys)
                b, b_ids = flatten(all_coords, ag_keys)
                sa, sa_ids = flatten(selected_coords, nb_keys)
                sb, sb_ids = flatten(selected_coords, ag_keys)

                if not len(sa) or not len(sb):
                    row["geometry_status"] = "NO_OBSERVED_ATOMS"
                else:
                    old = pair_set(a, a_ids, b, b_ids, 5.0)
                    p4 = pair_set(sa, sa_ids, sb, sb_ids, 4.0)
                    new = pair_set(sa, sa_ids, sb, sb_ids, 5.0)
                    p6 = pair_set(sa, sa_ids, sb, sb_ids, 6.0)

                    removed = old - new
                    added = new - old

                    old_nb, old_ag = labels(old)
                    new_nb, new_ag = labels(new)

                    row.update({
                        "all_pairs_5A": len(old),
                        "selected_pairs_4A": len(p4),
                        "selected_pairs_5A": len(new),
                        "selected_pairs_6A": len(p6),
                        "removed_pairs_5A": len(removed),
                        "added_pairs_5A": len(added),
                        "changed_nb_labels_5A":
                            len(old_nb ^ new_nb),
                        "changed_ag_labels_5A":
                            len(old_ag ^ new_ag),
                        "nb_contact_residues_5A": len(new_nb),
                        "ag_contact_residues_5A": len(new_ag),
                        "pair_jaccard_5A": (
                            len(old & new) / len(old | new)
                            if old | new else 1.0
                        ),
                        "geometry_status": (
                            "CONTACT_FOUND_CANDIDATE"
                            if new else "NO_5A_CONTACT_REVIEW"
                        ),
                    })

                    if removed or added:
                        changes.append({
                            "instance": inst,
                            "pdb_id": row["pdb_id"],
                            "removed_pairs": [
                                compact_pair(p)
                                for p in sorted(removed)
                            ],
                            "added_pairs": [
                                compact_pair(p)
                                for p in sorted(added)
                            ],
                            "changed_nb_labels": [
                                list(k) for k in sorted(
                                    old_nb ^ new_nb
                                )
                            ],
                            "changed_ag_labels": [
                                list(k) for k in sorted(
                                    old_ag ^ new_ag
                                )
                            ],
                        })

            # Reproduce previously reported all-altloc 5A counts.
            if args.mode == "pilot":
                bline = baseline[inst]
                row["baseline_all_5A"] = int(
                    bline["recomputed_all_5A_pairs"]
                )
                row["baseline_selected_5A"] = int(
                    bline["selected_5A_pairs"]
                )
                row["baseline_all_equal"] = (
                    row["all_pairs_5A"] ==
                    row["baseline_all_5A"]
                )
                row["baseline_selected_equal"] = (
                    row["selected_pairs_5A"] ==
                    row["baseline_selected_5A"]
                )

            results.append(row)

            if args.mode == "pilot" or n_done % 50 == 0:
                print(
                    f"{args.mode.upper()} {n_done}/{len(selected)}",
                    inst, row["geometry_status"],
                    "5A:", row["selected_pairs_5A"],
                    "removed:", row["removed_pairs_5A"],
                    "NB flips:", row["changed_nb_labels_5A"],
                    "AG flips:", row["changed_ag_labels_5A"],
                    flush=True,
                )

    prefix = (
        "42_contact_pair_identity_pilot"
        if args.mode == "pilot"
        else "43_concordant_contact_geometry_full"
    )

    out_csv = BASE / f"{prefix}.csv"
    out_json = BASE / f"{prefix}_summary.json"
    out_changes = BASE / f"{prefix}_changed_pairs.json"

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )
        writer.writeheader()
        writer.writerows(results)

    status_counts = Counter(
        r["geometry_status"] for r in results
    )

    summary = {
        "mode": args.mode,
        "instances": len(results),
        "unique_pdb": len({
            r["pdb_id"] for r in results
        }),
        "geometry_status": dict(status_counts),
        "errors": sum(bool(r["error"]) for r in results),
        "mapped_nb_residues": sum(
            r["nb_mapped_residues"] for r in results
        ),
        "observed_nb_residues": sum(
            r["nb_observed_residues"] for r in results
        ),
        "mapped_ag_residues": sum(
            r["ag_mapped_residues"] for r in results
        ),
        "observed_ag_residues": sum(
            r["ag_observed_residues"] for r in results
        ),
        "altloc_affected_instances": sum(
            r["interface_altloc_residues"] > 0
            for r in results
        ),
        "instances_with_pair_changes": len(changes),
        "total_removed_pairs": sum(
            r["removed_pairs_5A"] for r in results
        ),
        "unexpected_added_pairs": sum(
            r["added_pairs_5A"] for r in results
        ),
        "instances_with_nb_label_changes": sum(
            r["changed_nb_labels_5A"] > 0
            for r in results
        ),
        "instances_with_ag_label_changes": sum(
            r["changed_ag_labels_5A"] > 0
            for r in results
        ),
        "baseline_all_mismatches": sum(
            r.get("baseline_all_equal") is False
            for r in results
        ),
        "baseline_selected_mismatches": sum(
            r.get("baseline_selected_equal") is False
            for r in results
        ),
        "training_approved": 0,
    }

    out_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    out_changes.write_text(
        json.dumps(changes, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\n===== QC-R3M-22F {args.mode.upper()} =====")
    for key, value in summary.items():
        print(key, value)

    print("\nSAVED:", out_csv)
    print("SAVED:", out_json)
    print("SAVED:", out_changes)
    print("TRAINING APPROVAL CHANGES: NONE")


if __name__ == "__main__":
    main()
