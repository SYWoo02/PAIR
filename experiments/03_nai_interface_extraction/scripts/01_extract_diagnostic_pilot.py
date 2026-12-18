#!/usr/bin/env python3
"""NAI-01 diagnostic residue interface graph extraction.

Uses the 50-instance QC-R3M-25D diagnostic manifest.
Not a biological-partner approval or training dataset.
Python 3.8 compatible.
"""
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation/outputs/mapping_qc"
SRC = ROOT / "data_curation/processed/sabdab2"
OUT = ROOT / "experiments/03_nai_interface_extraction/outputs/pilot_01"
OUT.mkdir(parents=True, exist_ok=True)


def clean(x):
    s = str(x if x is not None else "").strip()
    return "" if s in ("", ".", "?") else s


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(rows):
    result = {}
    for row in rows:
        key = row["instance"]
        if key in result:
            raise ValueError("Duplicate instance: " + key)
        result[key] = row
    return result


def column(data, name, length=None, default=""):
    value = data.get(name, [])
    if not isinstance(value, list):
        value = [value]
    if length is not None:
        if not value:
            return [default] * length
        if len(value) != length:
            raise ValueError("Column size mismatch: " + name)
    return value


def load_cif(path):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def load_mapping(path, targets):
    result = defaultdict(dict)

    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            inst = row["instance"]
            if inst not in targets:
                continue

            if clean(row["mapping_status"]) != "MAPPED":
                continue

            label = clean(row["original_label_chain"])
            seq = clean(row["original_label_seq_id"])
            if not label or not seq:
                raise ValueError(
                    "MAPPED without label key: " + inst
                )

            key = (label, seq)
            if key in result[inst]:
                raise ValueError(
                    "Duplicate mapped residue key: {} {}".format(
                        inst, key
                    )
                )
            result[inst][key] = row

    return result


def atom_index(data):
    required = [
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.label_atom_id",
        "_atom_site.type_symbol",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
    ]

    a = [column(data, k) for k in required]
    if len(set(map(len, a))) != 1:
        raise ValueError("atom_site column mismatch")

    n = len(a[0])
    models = column(
        data, "_atom_site.pdbx_PDB_model_num", n, "1"
    )
    alts = column(data, "_atom_site.label_alt_id", n, ".")

    first_model = clean(models[0]) if n else "1"
    grouped = defaultdict(list)

    for i in range(n):
        if clean(models[i]) != first_model:
            continue

        label = clean(a[0][i])
        seq = clean(a[1][i])
        atom = clean(a[2][i])
        element = clean(a[3][i]).upper()

        if not label or not seq or not atom:
            continue
        if element in ("", "H", "D"):
            continue

        try:
            xyz = np.array(
                [float(a[4][i]), float(a[5][i]), float(a[6][i])],
                dtype=np.float64
            )
            occupancy = float(a[7][i])
        except (TypeError, ValueError):
            continue

        if (
            not np.isfinite(xyz).all()
            or not math.isfinite(occupancy)
            or occupancy <= 0
        ):
            continue

        grouped[(label, seq)].append(
            (atom, clean(alts[i]), occupancy, xyz)
        )

    result = {}

    for key, rows in grouped.items():
        scores = defaultdict(float)
        for name, alt, occ, xyz in rows:
            if alt:
                scores[alt] += occ

        best_alt = (
            sorted(scores, key=lambda alt: (-scores[alt], alt))[0]
            if scores else ""
        )

        selected = {}
        for name, alt, occ, xyz in rows:
            if alt and alt != best_alt:
                continue

            priority = (int(bool(alt)), occ)
            old = selected.get(name)

            if old is None or priority > old[0]:
                selected[name] = (priority, xyz)

        if selected:
            result[key] = {
                atom: value[1]
                for atom, value in selected.items()
            }

    return result


def make_nodes(mapping, atoms, side):
    nodes = []
    coord_blocks = []
    atom_node_ids = []

    for key in sorted(mapping):
        if key not in atoms:
            continue

        atom_dict = atoms[key]
        if "CA" in atom_dict:
            center = atom_dict["CA"]
            center_source = "CA"
        else:
            center = np.mean(
                np.stack(list(atom_dict.values())), axis=0
            )
            center_source = "HEAVY_ATOM_CENTROID"

        source = mapping[key]

        node = {
            "id": len(nodes),
            "role": side,
            "label_chain": key[0],
            "label_seq_id": key[1],
            "vh_sequence_index": (
                source.get("vh_sequence_index", "")
                if side == "NB" else ""
            ),
            "reference_aa": source.get(
                "original_reference_amino_acid", ""
            ),
            "observed_aa": source.get(
                "original_observed_amino_acid", ""
            ),
            "center_xyz": [
                round(float(v), 6) for v in center
            ],
            "center_source": center_source,
            "heavy_atom_count": len(atom_dict),
        }

        nodes.append(node)

        xyz = np.stack(list(atom_dict.values()))
        coord_blocks.append(xyz)
        atom_node_ids.extend([node["id"]] * len(xyz))

    if coord_blocks:
        coords = np.concatenate(coord_blocks, axis=0)
    else:
        coords = np.empty((0, 3), dtype=np.float64)

    return nodes, coords, np.asarray(
        atom_node_ids, dtype=np.int32
    )


def cross_edges(nxyz, nids, axyz, aids):
    if not len(nxyz) or not len(axyz):
        return []

    nb_tree = cKDTree(nxyz)
    ag_tree = cKDTree(axyz)

    neighbors = nb_tree.query_ball_tree(ag_tree, r=5.0)
    pair_dist = {}

    for atom_i, matches in enumerate(neighbors):
        for atom_j in matches:
            pair = (
                int(nids[atom_i]),
                int(aids[atom_j])
            )
            diff = nxyz[atom_i] - axyz[atom_j]
            dist = float(np.sqrt(np.dot(diff, diff)))

            if pair not in pair_dist or dist < pair_dist[pair]:
                pair_dist[pair] = dist

    return [
        {
            "nb_node_id": pair[0],
            "ag_node_id": pair[1],
            "min_heavy_atom_distance_A": round(dist, 6)
        }
        for pair, dist in sorted(pair_dist.items())
    ]


pilot = read(QC / "69_nai_diagnostic_pilot_manifest.csv")
assert len(pilot) == 50
assert len({r["instance"] for r in pilot}) == 50
assert len({r["pdb_id"] for r in pilot}) == 50

for row in pilot:
    if (
        row["diagnostic_pilot_selected"] != "TRUE"
        or row["biological_partner_approved"] != "FALSE"
        or row["training_eligible"] != "FALSE"
    ):
        raise RuntimeError(
            "Unexpected pilot approval state: " + row["instance"]
        )

targets = {r["instance"] for r in pilot}

nb_map = load_mapping(
    SRC / "sabdab2_full_nanobody_residue_mapping.csv",
    targets
)
ag_map = load_mapping(
    SRC / "sabdab2_full_antigen_residue_mapping.csv",
    targets
)

geometry = index(
    read(QC / "52_structural_readiness_manifest.csv")
)

output_jsonl = OUT / "nai_pilot_graphs.jsonl"
output_csv = OUT / "nai_pilot_validation.csv"

validation = []
failed = 0

with output_jsonl.open(
    "w", encoding="utf-8"
) as graph_file:

    for row in pilot:
        inst = row["instance"]

        try:
            path = Path(row["source_structure_path"])
            if not path.is_absolute():
                path = ROOT / path

            data = load_cif(path)
            atoms = atom_index(data)

            nb_nodes, nxyz, nids = make_nodes(
                nb_map[inst], atoms, "NB"
            )
            ag_nodes, axyz, aids = make_nodes(
                ag_map[inst], atoms, "AG"
            )

            edges = cross_edges(nxyz, nids, axyz, aids)

            expected = int(
                geometry[inst]["contact_pairs_5A"]
            )
            actual = len(edges)

            coverage_ok = (
                len(nb_nodes) == len(nb_map[inst])
                and len(ag_nodes) == len(ag_map[inst])
            )
            edges_match = expected == actual

            # A graph can be saved diagnostically even when
            # counts disagree, but is never marked validated.
            validated = (
                coverage_ok
                and edges_match
                and actual > 0
            )

            graph = {
                "instance": inst,
                "pdb_id": row["pdb_id"],
                "source_structure_path": str(path),
                "graph_type": "NAI_RESIDUE_BIPARTITE_V1",
                "coordinate_policy":
                    "FIRST_MODEL_POSITIVE_OCC_HEAVY_SELECTED_ALTLOC",
                "contact_threshold_A": 5.0,
                "nanobody_nodes": nb_nodes,
                "antigen_nodes": ag_nodes,
                "cross_interface_edges": edges,
                "qc_contact_pairs_expected": expected,
                "qc_contact_pairs_actual": actual,
                "diagnostic_validated": validated,
                "biological_partner_approved": False,
                "training_eligible": False,
            }

            graph_file.write(
                json.dumps(graph, ensure_ascii=False) + "\n"
            )

            validation.append({
                "instance": inst,
                "pdb_id": row["pdb_id"],
                "nb_nodes": len(nb_nodes),
                "ag_nodes": len(ag_nodes),
                "cross_edges_5A": actual,
                "qc_expected_edges_5A": expected,
                "edge_count_match": str(edges_match).upper(),
                "mapped_coordinate_coverage_ok":
                    str(coverage_ok).upper(),
                "diagnostic_validated":
                    str(validated).upper(),
                "error": "",
            })

            print(
                "GRAPH",
                len(validation), "/ 50",
                inst,
                "NB", len(nb_nodes),
                "AG", len(ag_nodes),
                "EDGES", actual,
                "QC", expected,
                "MATCH", edges_match,
                flush=True
            )

        except Exception as exc:
            failed += 1
            validation.append({
                "instance": inst,
                "pdb_id": row["pdb_id"],
                "nb_nodes": "",
                "ag_nodes": "",
                "cross_edges_5A": "",
                "qc_expected_edges_5A": "",
                "edge_count_match": "FALSE",
                "mapped_coordinate_coverage_ok": "FALSE",
                "diagnostic_validated": "FALSE",
                "error": "{}: {}".format(
                    type(exc).__name__, exc
                )[:500],
            })

fields = [
    "instance", "pdb_id", "nb_nodes", "ag_nodes",
    "cross_edges_5A", "qc_expected_edges_5A",
    "edge_count_match", "mapped_coordinate_coverage_ok",
    "diagnostic_validated", "error"
]

with output_csv.open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(validation)

matched = sum(
    r["edge_count_match"] == "TRUE"
    for r in validation
)
validated = sum(
    r["diagnostic_validated"] == "TRUE"
    for r in validation
)

print("\n===== NAI-01 DIAGNOSTIC EXTRACTION =====")
print("Target instances:", len(pilot))
print("Graph records:", len(pilot) - failed)
print("Errors:", failed)
print("5A edge count matches:", matched)
print("Diagnostic validated:", validated)
print("SAVED:", output_jsonl)
print("SAVED:", output_csv)
print("BIOLOGICAL PARTNER APPROVAL CHANGES: NONE")
print("TRAINING APPROVAL CHANGES: NONE")
