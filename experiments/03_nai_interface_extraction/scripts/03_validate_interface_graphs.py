#!/usr/bin/env python3
"""NAI-03: Full graph integrity and independent contact audit.

Python 3.8 compatible.
Read-only validation of NAI-02 outputs.
No biological partner or training approvals.
"""
import argparse
import csv
import gzip
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
NAI = ROOT / "experiments/03_nai_interface_extraction"
QC = (
    ROOT / "experiments/02_nai_qc_revalidation"
    / "outputs/mapping_qc"
)
INPUT = NAI / "outputs/full_02"
OUT = NAI / "outputs/validation_03"

CONTACT_CUTOFF = 5.0
INTRA_CUTOFF = 10.0
TOL = 0.002


def clean(x):
    s = str(x if x is not None else "").strip()
    return "" if s in ("", ".", "?") else s


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def split_chains(raw):
    return set(filter(None, clean(raw).split("|")))


def expected_tier(status):
    if status == "PRIMARY_V1":
        return "PRIMARY_V1"
    if status == "HOLD":
        return "HOLD"
    return "PROVISIONAL"


def validate_graph(g, manifest, qc_row):
    """Validate JSON graph without using source CIF."""
    errors = []
    warnings = []

    def require(condition, message):
        if not condition:
            errors.append(message)

    instance = manifest["instance"]

    require(g.get("instance") == instance, "INSTANCE_MISMATCH")
    require(
        g.get("schema_version") == "NAI-02-v1",
        "SCHEMA_MISMATCH"
    )
    require(
        g.get("pdb_id") == manifest["pdb_id"],
        "PDB_ID_MISMATCH"
    )

    inp = g["input_graph"]
    sup = g["supervision"]
    context = g["partner_context"]
    meta = g["qc"]
    counts = g["counts"]

    nodes = inp["nodes"]
    edges = inp["intra_edges"]
    contacts = sup["cross_interface_contacts"]
    plabels = sup["paratope_labels"]
    elabels = sup["epitope_labels"]

    require(
        abs(float(sup["contact_cutoff_angstrom"])
            - CONTACT_CUTOFF) < 1e-8,
        "CONTACT_CUTOFF_MISMATCH"
    )

    node_ids = [n["node_id"] for n in nodes]

    require(
        node_ids == list(range(len(nodes))),
        "NODE_IDS_NOT_CONTIGUOUS"
    )

    node_by_id = {n["node_id"]: n for n in nodes}
    require(
        len(node_by_id) == len(nodes),
        "DUPLICATE_NODE_IDS"
    )

    residue_keys = [
        (
            n["role"],
            n["label_chain"],
            str(n["label_seq_id"])
        ) for n in nodes
    ]
    require(
        len(set(residue_keys)) == len(residue_keys),
        "DUPLICATE_RESIDUE_KEY"
    )

    nb_chains = set(context["nanobody_label_chains"])
    ag_chains = set(context["antigen_label_chains"])

    require(bool(nb_chains), "EMPTY_NB_SELECTION")
    require(bool(ag_chains), "EMPTY_AG_SELECTION")
    require(
        not (nb_chains & ag_chains),
        "NB_AG_CHAIN_OVERLAP"
    )

    require(
        nb_chains == split_chains(qc_row["nanobody_label_chain"]),
        "NB_CHAIN_QC_MISMATCH"
    )
    require(
        ag_chains == split_chains(
            qc_row["selected_ag_label_chains"]
        ),
        "AG_CHAIN_QC_MISMATCH"
    )

    for n in nodes:
        nid = n["node_id"]
        role = n["role"]
        chain = n["label_chain"]
        xyz = n["xyz"]

        require(
            role in ("NB", "AG"),
            "INVALID_ROLE:{}".format(nid)
        )
        require(
            (role == "NB" and chain in nb_chains)
            or (role == "AG" and chain in ag_chains),
            "NODE_CHAIN_ROLE_MISMATCH:{}".format(nid)
        )
        require(
            isinstance(xyz, list) and len(xyz) == 3
            and all(
                isinstance(v, (int, float))
                and math.isfinite(v)
                for v in xyz
            ),
            "INVALID_COORDINATE:{}".format(nid)
        )
        require(
            int(n["observed_heavy_atoms"]) > 0,
            "NODE_WITHOUT_HEAVY_ATOMS:{}".format(nid)
        )

    n_nb = sum(n["role"] == "NB" for n in nodes)
    n_ag = sum(n["role"] == "AG" for n in nodes)

    require(n_nb > 0, "NO_NB_NODES")
    require(n_ag > 0, "NO_AG_NODES")
    require(
        n_nb == int(counts["nb_nodes"]),
        "NB_NODE_COUNT_MISMATCH"
    )
    require(
        n_ag == int(counts["ag_nodes"]),
        "AG_NODE_COUNT_MISMATCH"
    )

    seen_edges = set()
    for e in edges:
        a, b = e["source"], e["target"]
        key = tuple(sorted((a, b)))

        require(a in node_by_id and b in node_by_id,
                "INVALID_INTRA_EDGE_NODE")
        if a not in node_by_id or b not in node_by_id:
            continue

        require(a != b, "SELF_INTRA_EDGE")
        require(
            key not in seen_edges,
            "DUPLICATE_INTRA_EDGE"
        )
        seen_edges.add(key)

        require(
            e["edge_type"] == "INTRA_CHAIN_SPATIAL",
            "CROSS_INTERFACE_EDGE_IN_INPUT"
        )
        require(
            node_by_id[a]["label_chain"]
            == node_by_id[b]["label_chain"],
            "INTER_CHAIN_EDGE_IN_INPUT"
        )

        p = np.asarray(node_by_id[a]["xyz"], dtype=float)
        q = np.asarray(node_by_id[b]["xyz"], dtype=float)
        dist = float(np.linalg.norm(p - q))

        require(
            math.isfinite(dist)
            and abs(dist - float(e["distance"])) <= TOL,
            "INTRA_EDGE_DISTANCE_MISMATCH"
        )
        require(
            dist <= INTRA_CUTOFF + TOL,
            "INTRA_EDGE_BEYOND_CUTOFF"
        )

    require(
        len(edges) == int(counts["intra_edges"]),
        "INTRA_EDGE_COUNT_MISMATCH"
    )

    # Ensure input contains the complete 10A intra-chain
    # neighborhood, not only a valid subset.
    grouped = defaultdict(list)
    for n in nodes:
        grouped[n["label_chain"]].append(n)

    expected_edges = set()
    for chain_nodes in grouped.values():
        xyz = np.asarray(
            [n["xyz"] for n in chain_nodes], dtype=float
        )
        if len(xyz) > 1:
            for i, j in cKDTree(xyz).query_pairs(
                INTRA_CUTOFF
            ):
                expected_edges.add(tuple(sorted((
                    chain_nodes[i]["node_id"],
                    chain_nodes[j]["node_id"]
                ))))

    require(
        expected_edges == seen_edges,
        "INTRA_EDGE_SET_MISMATCH"
    )

    contact_pairs = set()
    nb_pos = set()
    ag_pos = set()

    for c in contacts:
        a, b = c["nb_node"], c["ag_node"]
        pair = (a, b)

        require(
            pair not in contact_pairs,
            "DUPLICATE_CROSS_CONTACT"
        )
        contact_pairs.add(pair)

        require(
            a in node_by_id and b in node_by_id,
            "CONTACT_UNKNOWN_NODE"
        )
        if a not in node_by_id or b not in node_by_id:
            continue

        require(
            node_by_id[a]["role"] == "NB"
            and node_by_id[b]["role"] == "AG",
            "CONTACT_ROLE_MISMATCH"
        )

        d = float(c["min_heavy_atom_distance"])
        require(
            math.isfinite(d) and 0 <= d <= 5.0 + TOL,
            "CONTACT_DISTANCE_INVALID"
        )
        nb_pos.add(a)
        ag_pos.add(b)

    require(
        len(contacts) == int(counts["interface_contact_pairs"]),
        "CONTACT_COUNT_MISMATCH"
    )

    def validate_labels(records, role, positives, key):
        seen = set()
        for x in records:
            nid = x["node_id"]
            require(nid not in seen, key + "_DUPLICATE")
            seen.add(nid)
            require(
                nid in node_by_id,
                key + "_UNKNOWN_NODE"
            )
            if nid in node_by_id:
                require(
                    node_by_id[nid]["role"] == role,
                    key + "_ROLE_MISMATCH"
                )
            require(
                x["label"] in (0, 1),
                key + "_INVALID_BINARY"
            )
            require(
                x["label"] == int(nid in positives),
                key + "_CONTACT_INCONSISTENCY"
            )

        expected = {
            n["node_id"] for n in nodes
            if n["role"] == role
        }
        require(seen == expected, key + "_COVERAGE_MISMATCH")
        return sum(x["label"] == 1 for x in records)

    np_pos = validate_labels(
        plabels, "NB", nb_pos, "PARATOPE"
    )
    ne_pos = validate_labels(
        elabels, "AG", ag_pos, "EPITOPE"
    )

    require(
        np_pos == int(counts["paratope_positive"]),
        "PARATOPE_POSITIVE_COUNT_MISMATCH"
    )
    require(
        ne_pos == int(counts["epitope_positive"]),
        "EPITOPE_POSITIVE_COUNT_MISMATCH"
    )

    tier = expected_tier(qc_row["primary_v1_status"])
    require(
        manifest["dataset_tier"] == tier
        and meta["dataset_tier"] == tier,
        "DATASET_TIER_MISMATCH"
    )
    require(
        str(meta["biological_partner_approved"]).upper()
        == str(qc_row["biological_partner_approved"]).upper(),
        "PARTNER_APPROVAL_QC_MISMATCH"
    )
    require(
        str(meta["training_eligible"]).upper() == "FALSE",
        "UNEXPECTED_TRAINING_APPROVAL"
    )
    require(
        str(manifest["training_eligible"]).upper() == "FALSE",
        "MANIFEST_TRAINING_APPROVAL"
    )

    if len(contacts) == 0:
        warnings.append("NO_OBSERVED_INTERFACE_CONTACT")
    if np_pos == n_nb or ne_pos == n_ag:
        warnings.append("ALL_POSITIVE_ON_ONE_SIDE")
    if any(n["aa"] == "X" for n in nodes):
        warnings.append("UNKNOWN_OR_MODIFIED_AA")
    if any(
        n["coordinate_type"] != "CA"
        for n in nodes
    ):
        warnings.append("CENTROID_FALLBACK_NODE")

    return sorted(set(errors)), sorted(set(warnings)), {
        "nb_nodes": n_nb,
        "ag_nodes": n_ag,
        "intra_edges": len(edges),
        "contact_pairs": len(contacts),
        "paratope_positive": np_pos,
        "epitope_positive": ne_pos,
    }


def cif_col(data, name, n=None, default=""):
    v = data.get(name, [])
    if not isinstance(v, list):
        v = [v]
    if not v and n is not None:
        return [default] * n
    if n is not None and len(v) != n:
        raise ValueError("CIF field length: " + name)
    return v


def independent_contact_pairs(graph):
    """Recompute contacts from original heavy atom coordinates.

    Independent from stored contact edges and labels.
    Uses first model, positive occupancy, selected altloc.
    """
    path = Path(graph["qc"]["source_structure_path"])
    if not path.is_absolute():
        path = ROOT / path

    if str(path).lower().endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = MMCIF2Dict(f)
    else:
        d = MMCIF2Dict(str(path))

    labels = cif_col(d, "_atom_site.label_asym_id")
    n = len(labels)

    seqs = cif_col(d, "_atom_site.label_seq_id", n)
    atomnames = cif_col(d, "_atom_site.label_atom_id", n)
    elements = cif_col(d, "_atom_site.type_symbol", n)
    models = cif_col(
        d, "_atom_site.pdbx_PDB_model_num", n, "1"
    )
    alts = cif_col(
        d, "_atom_site.label_alt_id", n, "."
    )
    occupancies = cif_col(
        d, "_atom_site.occupancy", n, "1"
    )
    xs = cif_col(d, "_atom_site.Cartn_x", n)
    ys = cif_col(d, "_atom_site.Cartn_y", n)
    zs = cif_col(d, "_atom_site.Cartn_z", n)

    nodes = graph["input_graph"]["nodes"]
    id_by_key = {
        (str(x["label_chain"]), str(x["label_seq_id"])):
        x["node_id"]
        for x in nodes
    }

    first = clean(models[0])
    selected_atoms = {}

    for i in range(n):
        key = (clean(labels[i]), clean(seqs[i]))
        if key not in id_by_key:
            continue
        if clean(models[i]) != first:
            continue
        if clean(elements[i]).upper() in ("H", "D", "T"):
            continue

        try:
            occ = float(occupancies[i])
            xyz = np.array([
                float(xs[i]), float(ys[i]), float(zs[i])
            ])
        except (TypeError, ValueError):
            continue

        if occ <= 0 or not np.isfinite(xyz).all():
            continue

        atom_key = (
            key[0], key[1], clean(atomnames[i])
        )
        alt = clean(alts[i])
        rank = (
            occ,
            int(alt in ("", "A")),
            -i
        )
        previous = selected_atoms.get(atom_key)
        if previous is None or rank > previous[0]:
            selected_atoms[atom_key] = (rank, xyz)

    nb_xyz, nb_ids = [], []
    ag_xyz, ag_ids = [], []

    for atom_key, (_, xyz) in selected_atoms.items():
        nid = id_by_key[atom_key[:2]]
        role = nodes[nid]["role"]
        if role == "NB":
            nb_xyz.append(xyz)
            nb_ids.append(nid)
        else:
            ag_xyz.append(xyz)
            ag_ids.append(nid)

    if not nb_xyz or not ag_xyz:
        raise ValueError("No observed NB/AG heavy atoms")

    nb_xyz = np.asarray(nb_xyz)
    ag_xyz = np.asarray(ag_xyz)
    tree_nb = cKDTree(nb_xyz)
    tree_ag = cKDTree(ag_xyz)

    neighbors = tree_nb.query_ball_tree(
        tree_ag, CONTACT_CUTOFF
    )

    distances = {}
    for i, js in enumerate(neighbors):
        for j in js:
            key = (nb_ids[i], ag_ids[j])
            distance = float(
                np.linalg.norm(nb_xyz[i] - ag_xyz[j])
            )
            old = distances.get(key, float("inf"))
            if distance < old:
                distances[key] = distance

    return distances


def sample_instances(valid_rows, sample_size, seed):
    """Deterministic stratified samples by dataset tier."""
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for row in valid_rows:
        grouped[row["dataset_tier"]].append(row)

    quotas = {
        "PRIMARY_V1": 20,
        "PROVISIONAL": 25,
        "HOLD": 5,
    }
    if sample_size != 50:
        total = sum(quotas.values())
        quotas = {
            k: round(sample_size * v / total)
            for k, v in quotas.items()
        }

    chosen = []
    for tier in ("PRIMARY_V1", "PROVISIONAL", "HOLD"):
        candidates = sorted(
            grouped.get(tier, []),
            key=lambda r: r["instance"]
        )
        take = min(quotas[tier], len(candidates))
        chosen.extend(rng.sample(candidates, take))

    remaining = sample_size - len(chosen)
    if remaining > 0:
        used = {x["instance"] for x in chosen}
        pool = [
            x for x in valid_rows
            if x["instance"] not in used
        ]
        chosen.extend(
            rng.sample(
                sorted(pool, key=lambda r: r["instance"]),
                min(remaining, len(pool))
            )
        )
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    extracted = read_csv(
        INPUT / "02_extraction_manifest.csv"
    )
    qc_rows = read_csv(
        QC / "74_partner_final_adjudication.csv"
    )
    qc = {r["instance"]: r for r in qc_rows}

    if len(extracted) != 3314 or len(qc) != 3314:
        raise RuntimeError("Unexpected source manifest size")

    if (
        len({r["instance"] for r in extracted}) != 3314
        or len(qc) != 3314
        or set(qc) != {r["instance"] for r in extracted}
    ):
        raise RuntimeError("Manifest IDs inconsistent")

    report = []
    good_rows = []
    tier_counts = Counter()

    for i, row in enumerate(extracted, 1):
        inst = row["instance"]
        tier = row["dataset_tier"]
        tier_counts[tier] += 1

        errors = []
        warnings = []
        metrics = {}

        if row["extraction_status"] == "ERROR":
            if tier == "HOLD":
                status = "EXPECTED_HOLD_EXTRACTION_FAILURE"
            else:
                status = "EXTRACTION_FAILURE"
                errors.append("NON_HOLD_EXTRACTION_FAILURE")
        else:
            try:
                path = Path(row["graph_path"])
                if not path.is_absolute():
                    path = ROOT / path

                with path.open(encoding="utf-8") as f:
                    graph = json.load(f)

                errors, warnings, metrics = validate_graph(
                    graph, row, qc[inst]
                )
                status = "FAIL" if errors else "PASS"
            except Exception as exc:
                status = "FAIL"
                errors.append(
                    "VALIDATION_EXCEPTION:{}:{}".format(
                        type(exc).__name__, str(exc)[:200]
                    )
                )

        if status == "PASS":
            good_rows.append(row)

        report.append({
            "instance": inst,
            "pdb_id": row["pdb_id"],
            "dataset_tier": tier,
            "extraction_status": row["extraction_status"],
            "validation_status": status,
            "errors": "|".join(errors),
            "warnings": "|".join(warnings),
            "nb_nodes": metrics.get("nb_nodes", ""),
            "ag_nodes": metrics.get("ag_nodes", ""),
            "intra_edges": metrics.get("intra_edges", ""),
            "contact_pairs": metrics.get("contact_pairs", ""),
            "paratope_positive": metrics.get(
                "paratope_positive", ""
            ),
            "epitope_positive": metrics.get(
                "epitope_positive", ""
            ),
        })

        if i % 200 == 0:
            print(
                "VALIDATED", i, "/", len(extracted),
                "PASS", len(good_rows),
                flush=True
            )

    statuses = Counter(
        r["validation_status"] for r in report
    )
    warnings_count = Counter()
    for row in report:
        warnings_count.update(
            filter(None, row["warnings"].split("|"))
        )

    independent = []
    selected = sample_instances(
        good_rows, args.sample_size, args.seed
    )

    for i, row in enumerate(selected, 1):
        inst = row["instance"]
        result = "ERROR"
        details = ""
        expected_n = ""
        recomputed_n = ""

        try:
            with Path(row["graph_path"]).open(
                encoding="utf-8"
            ) as f:
                graph = json.load(f)

            stored = {
                (c["nb_node"], c["ag_node"]):
                float(c["min_heavy_atom_distance"])
                for c in graph["supervision"][
                    "cross_interface_contacts"
                ]
            }

            recomputed = independent_contact_pairs(graph)
            expected_n = len(stored)
            recomputed_n = len(recomputed)

            if set(stored) != set(recomputed):
                missing = set(recomputed) - set(stored)
                extra = set(stored) - set(recomputed)
                result = "FAIL"
                details = (
                    "missing={} extra={}".format(
                        len(missing), len(extra)
                    )
                )
            elif any(
                abs(stored[key] - recomputed[key]) > TOL
                for key in stored
            ):
                result = "FAIL"
                details = "MIN_DISTANCE_MISMATCH"
            else:
                result = "PASS"

        except Exception as exc:
            details = "{}: {}".format(
                type(exc).__name__, str(exc)[:200]
            )

        independent.append({
            "instance": inst,
            "dataset_tier": row["dataset_tier"],
            "status": result,
            "stored_contact_pairs": expected_n,
            "recomputed_contact_pairs": recomputed_n,
            "details": details,
        })

        if i % 10 == 0:
            print(
                "INDEPENDENT", i, "/", len(selected),
                flush=True
            )

    fields = list(report[0])
    out_all = OUT / "03_graph_integrity_report.csv"
    write_csv(out_all, report, fields)

    out_ind = OUT / "03_independent_contact_audit.csv"
    write_csv(
        out_ind, independent, list(independent[0])
        if independent else [
            "instance", "dataset_tier", "status",
            "stored_contact_pairs",
            "recomputed_contact_pairs", "details"
        ]
    )

    independent_counts = Counter(
        x["status"] for x in independent
    )

    summary = {
        "audit": "NAI-03-v1",
        "requested_instances": len(extracted),
        "validation_status_counts": dict(statuses),
        "dataset_tiers": dict(tier_counts),
        "warning_counts": dict(warnings_count),
        "independent_sample_size": len(independent),
        "independent_contact_audit": dict(independent_counts),
        "new_training_approvals": 0,
        "caveat": (
            "CIF audit independently recomputes contacts "
            "but uses the same residue and altloc conventions. "
            "Bound-complex coordinates may reveal labels."
        ),
    }

    out_json = OUT / "03_validation_summary.json"
    out_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n===== NAI-03 GRAPH VALIDATION =====")
    print("Total:", len(extracted))
    print("\nINTEGRITY:")
    for name, n in statuses.most_common():
        print(name, n)

    print("\nWARNINGS:")
    for name, n in warnings_count.most_common():
        print(name, n)

    print("\nINDEPENDENT CONTACT AUDIT:")
    for name, n in independent_counts.most_common():
        print(name, n)

    print("\nSAVED:", out_all)
    print("SAVED:", out_ind)
    print("SAVED:", out_json)
    print("TRAINING APPROVALS: 0")


if __name__ == "__main__":
    main()
