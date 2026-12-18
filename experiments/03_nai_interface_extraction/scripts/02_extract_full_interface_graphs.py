#!/usr/bin/env python3
"""NAI-02: Full interface graph extraction.

Python 3.8 compatible.
Inputs: QC 74 final adjudication manifest and source mmCIF.
Outputs: JSON graph files, extraction manifest, summary.

Input edges exclude cross-interface contacts.
Labels and cross-interface contacts are supervision only.
No new biological partner or training approvals.
"""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
QC = (
    ROOT / "experiments/02_nai_qc_revalidation"
    / "outputs/mapping_qc"
)
OUT = (
    ROOT / "experiments/03_nai_interface_extraction"
    / "outputs/full_02"
)

CONTACT_CUTOFF = 5.0
INTRA_CUTOFF = 10.0


def clean(v):
    s = str(v if v is not None else "").strip()
    return "" if s in ("", ".", "?") else s


def values(d, key):
    value = d.get(key, [])
    return value if isinstance(value, list) else [value]


def chains(raw):
    return set(filter(None, clean(raw).split("|")))


def read_cif(path):
    if str(path).lower().endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def field(data, name, n, default=""):
    v = values(data, name)
    if not v:
        return [default] * n
    if len(v) != n:
        raise ValueError(
            "{}: expected {}, got {}".format(name, n, len(v))
        )
    return v


def protein_chains(data):
    ls = values(data, "_struct_asym.id")
    es = values(data, "_struct_asym.entity_id")

    if len(ls) != len(es):
        raise ValueError("struct_asym length mismatch")

    entity_of = {
        clean(l): clean(e) for l, e in zip(ls, es)
    }

    ids = values(data, "_entity_poly.entity_id")
    types = values(data, "_entity_poly.type")

    if len(ids) != len(types):
        raise ValueError("entity_poly length mismatch")

    proteins = {
        clean(e)
        for e, t in zip(ids, types)
        if clean(t).lower().startswith("polypeptide")
    }

    return {
        chain for chain, entity in entity_of.items()
        if entity in proteins
    }, entity_of


def extract_observed_residues(data, wanted):
    labels = values(data, "_atom_site.label_asym_id")
    n = len(labels)
    if not n:
        raise ValueError("No atom_site records")

    seqs = field(data, "_atom_site.label_seq_id", n)
    comps = field(data, "_atom_site.label_comp_id", n)
    atomnames = field(data, "_atom_site.label_atom_id", n)
    elements = field(data, "_atom_site.type_symbol", n)
    models = field(data, "_atom_site.pdbx_PDB_model_num", n, "1")
    altlocs = field(data, "_atom_site.label_alt_id", n, ".")
    occs = field(data, "_atom_site.occupancy", n, "1")

    xs = field(data, "_atom_site.Cartn_x", n)
    ys = field(data, "_atom_site.Cartn_y", n)
    zs = field(data, "_atom_site.Cartn_z", n)

    first_model = clean(models[0])
    selected_atoms = {}

    for i in range(n):
        chain = clean(labels[i])

        if chain not in wanted:
            continue
        if clean(models[i]) != first_model:
            continue
        if clean(elements[i]).upper() in ("H", "D", "T"):
            continue

        seq = clean(seqs[i])
        if not seq:
            continue

        try:
            occupancy = float(occs[i])
            xyz = (
                float(xs[i]),
                float(ys[i]),
                float(zs[i]),
            )
        except (ValueError, TypeError):
            continue

        if occupancy <= 0 or not np.isfinite(xyz).all():
            continue

        residue_key = (chain, seq)
        atom_key = (
            residue_key, clean(atomnames[i])
        )

        alt = clean(altlocs[i])
        rank = (
            occupancy,
            int(alt in ("", "A")),
            -i,
        )

        previous = selected_atoms.get(atom_key)
        if previous is None or rank > previous[0]:
            selected_atoms[atom_key] = (
                rank, xyz, clean(comps[i])
            )

    residues = defaultdict(lambda: {
        "atoms": {},
        "comp": ""
    })

    for (residue_key, atomname), record in selected_atoms.items():
        _, xyz, comp = record
        residues[residue_key]["atoms"][atomname] = xyz
        residues[residue_key]["comp"] = comp

    return residues


def seq_sort(item):
    chain, seq = item
    try:
        return chain, 0, int(seq)
    except ValueError:
        return chain, 1, seq


def build_nodes(residues, nb, ag):
    keys = sorted(
        (
            key for key in residues
            if key[0] in nb or key[0] in ag
        ),
        key=seq_sort
    )

    nodes = []
    atom_coords = []
    atom_node_ids = []

    for key in keys:
        chain, seq = key
        obj = residues[key]
        atoms = obj["atoms"]

        if not atoms:
            continue

        atom_xyz = np.array(
            list(atoms.values()), dtype=float
        )
        center = atoms.get("CA")

        if center is None:
            center = atom_xyz.mean(axis=0)
            coord_type = "HEAVY_ATOM_CENTROID"
        else:
            coord_type = "CA"

        role = "NB" if chain in nb else "AG"
        comp = obj["comp"]
        node_id = len(nodes)

        nodes.append({
            "node_id": node_id,
            "role": role,
            "label_chain": chain,
            "label_seq_id": seq,
            "residue_name": comp,
            "aa": seq1(comp, undef_code="X"),
            "xyz": [
                round(float(v), 4) for v in center
            ],
            "coordinate_type": coord_type,
            "observed_heavy_atoms": len(atoms),
        })

        for xyz in atom_xyz:
            atom_coords.append(xyz)
            atom_node_ids.append(node_id)

    if not nodes:
        raise ValueError("No observed protein residue nodes")

    return (
        nodes,
        np.asarray(atom_coords, dtype=float),
        atom_node_ids
    )


def intra_edges(nodes):
    by_chain = defaultdict(list)
    for n in nodes:
        by_chain[n["label_chain"]].append(n)

    edges = []

    for chain, chain_nodes in by_chain.items():
        xyz = np.array(
            [n["xyz"] for n in chain_nodes],
            dtype=float
        )

        if len(xyz) < 2:
            continue

        tree = cKDTree(xyz)

        for i, j in sorted(
            tree.query_pairs(INTRA_CUTOFF)
        ):
            distance = float(
                np.linalg.norm(xyz[i] - xyz[j])
            )

            edges.append({
                "source": chain_nodes[i]["node_id"],
                "target": chain_nodes[j]["node_id"],
                "distance": round(distance, 4),
                "edge_type": "INTRA_CHAIN_SPATIAL",
            })

    return edges


def interface_supervision(nodes, atom_xyz, atom_ids):
    nb_indices = [
        i for i, nid in enumerate(atom_ids)
        if nodes[nid]["role"] == "NB"
    ]
    ag_indices = [
        i for i, nid in enumerate(atom_ids)
        if nodes[nid]["role"] == "AG"
    ]

    if not nb_indices or not ag_indices:
        return [], [], []

    nb_xyz = atom_xyz[nb_indices]
    ag_xyz = atom_xyz[ag_indices]

    nb_tree = cKDTree(nb_xyz)
    ag_tree = cKDTree(ag_xyz)

    neighbors = nb_tree.query_ball_tree(
        ag_tree, r=CONTACT_CUTOFF
    )

    minimum_distances = {}

    for i, js in enumerate(neighbors):
        nb_node = atom_ids[nb_indices[i]]

        for j in js:
            ag_node = atom_ids[ag_indices[j]]

            key = (nb_node, ag_node)

            dist = float(
                np.linalg.norm(
                    nb_xyz[i] - ag_xyz[j]
                )
            )

            if (
                key not in minimum_distances
                or dist < minimum_distances[key]
            ):
                minimum_distances[key] = dist

    contacts = [
        {
            "nb_node": nb_id,
            "ag_node": ag_id,
            "min_heavy_atom_distance":
                round(distance, 4),
        }
        for (nb_id, ag_id), distance
        in sorted(minimum_distances.items())
    ]

    nb_positive = {
        c["nb_node"] for c in contacts
    }
    ag_positive = {
        c["ag_node"] for c in contacts
    }

    paratope = [
        {
            "node_id": n["node_id"],
            "label": int(
                n["node_id"] in nb_positive
            ),
        }
        for n in nodes if n["role"] == "NB"
    ]

    epitope = [
        {
            "node_id": n["node_id"],
            "label": int(
                n["node_id"] in ag_positive
            ),
        }
        for n in nodes if n["role"] == "AG"
    ]

    return contacts, paratope, epitope


def make_graph(row, residues, protein_set, entity_of):
    instance = row["instance"]
    nb = chains(row["nanobody_label_chain"])
    ag = chains(row["selected_ag_label_chains"])

    if not nb or not ag:
        raise ValueError("Missing NB/AG chain selection")
    if nb & ag:
        raise ValueError("NB/AG chain overlap")
    if not (nb | ag).issubset(protein_set):
        raise ValueError("Selected chain is not polypeptide")

    (
        nodes, atom_xyz, atom_ids
    ) = build_nodes(residues, nb, ag)

    observed_nb = {
        n["label_chain"]
        for n in nodes if n["role"] == "NB"
    }
    observed_ag = {
        n["label_chain"]
        for n in nodes if n["role"] == "AG"
    }

    if not nb.issubset(observed_nb):
        raise ValueError("Missing observed NB chain")
    if not ag.issubset(observed_ag):
        raise ValueError("Missing observed AG chain")

    edges = intra_edges(nodes)

    (
        contacts, paratope, epitope
    ) = interface_supervision(
        nodes, atom_xyz, atom_ids
    )

    n_nb = len(paratope)
    n_ag = len(epitope)

    assert n_nb + n_ag == len(nodes)
    assert len({
        (c["nb_node"], c["ag_node"])
        for c in contacts
    }) == len(contacts)

    assert all(
        nodes[c["nb_node"]]["role"] == "NB"
        and nodes[c["ag_node"]]["role"] == "AG"
        for c in contacts
    )

    # Do not feed cross-interface edges as features:
    # they are used to define ground-truth labels.
    assert all(
        e["edge_type"] == "INTRA_CHAIN_SPATIAL"
        for e in edges
    )

    primary = row["primary_v1_status"]

    if primary == "PRIMARY_V1":
        tier = "PRIMARY_V1"
    elif primary == "HOLD":
        tier = "HOLD"
    else:
        tier = "PROVISIONAL"

    graph = {
        "schema_version": "NAI-02-v1",
        "instance": instance,
        "pdb_id": row["pdb_id"],
        "input_graph": {
            "nodes": nodes,
            "intra_edges": edges,
        },
        "supervision": {
            "contact_cutoff_angstrom": CONTACT_CUTOFF,
            "cross_interface_contacts": contacts,
            "paratope_labels": paratope,
            "epitope_labels": epitope,
        },
        "partner_context": {
            "nanobody_label_chains": sorted(nb),
            "antigen_label_chains": sorted(ag),
            "antigen_entity_ids": sorted({
                entity_of[x] for x in ag
            }),
        },
        "qc": {
            "dataset_tier": tier,
            "primary_v1_status": primary,
            "partner_provenance":
                row["partner_provenance_25E"],
            "biological_partner_approved":
                row["biological_partner_approved"],
            "training_eligible": "FALSE",
            "source_structure_path":
                row["source_structure_path"],
            "previous_qc_contact_pairs_5A":
                row["geometry_contact_pairs_5A"],
            "contact_recalculation_scope":
                "ALL_OBSERVED_SELECTED_PROTEIN_RESIDUES",
        },
        "counts": {
            "nb_nodes": n_nb,
            "ag_nodes": n_ag,
            "intra_edges": len(edges),
            "interface_contact_pairs": len(contacts),
            "paratope_positive": sum(
                x["label"] for x in paratope
            ),
            "epitope_positive": sum(
                x["label"] for x in epitope
            ),
        },
    }

    return graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=0,
        help="0 means all 3314 instances"
    )
    parser.add_argument(
        "--overwrite", action="store_true"
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    graph_dir = OUT / "graphs"
    graph_dir.mkdir(exist_ok=True)

    manifest = QC / "74_partner_final_adjudication.csv"
    with manifest.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 3314

    if args.limit:
        rows = rows[:args.limit]

    grouped = defaultdict(list)

    for row in rows:
        path = Path(row["source_structure_path"])
        if not path.is_absolute():
            path = ROOT / path
        grouped[str(path)].append(row)

    results = []
    status_counts = Counter()
    tier_counts = Counter()

    for _, (filename, instances) in enumerate(
        sorted(grouped.items()), 1
    ):
        error = ""

        try:
            cif = read_cif(filename)
            protein_set, entity_of = protein_chains(cif)

            wanted = set()
            for row in instances:
                wanted |= chains(
                    row["nanobody_label_chain"]
                )
                wanted |= chains(
                    row["selected_ag_label_chains"]
                )

            residues = extract_observed_residues(
                cif, wanted
            )
            del cif
        except Exception as exc:
            protein_set = set()
            entity_of = {}
            residues = {}
            error = "{}: {}".format(
                type(exc).__name__, exc
            )[:500]

        for row in instances:
            instance = row["instance"]

            if row["primary_v1_status"] == "PRIMARY_V1":
                tier = "PRIMARY_V1"
            elif row["primary_v1_status"] == "HOLD":
                tier = "HOLD"
            else:
                tier = "PROVISIONAL"

            output_path = graph_dir / (
                instance + ".json"
            )

            status = "ERROR"
            reason = error
            counts = {}

            try:
                if error:
                    raise ValueError(error)

                if output_path.exists() and not args.overwrite:
                    with output_path.open(
                        encoding="utf-8"
                    ) as f:
                        graph = json.load(f)
                    if (
                        graph.get("schema_version") != "NAI-02-v1"
                        or graph.get("instance") != instance
                    ):
                        raise ValueError(
                            "Existing graph schema/instance mismatch"
                        )
                    status = "EXISTS"
                else:
                    graph = make_graph(
                        row, residues, protein_set, entity_of
                    )
                    temporary = output_path.with_suffix(
                        ".json.tmp"
                    )
                    with temporary.open(
                        "w", encoding="utf-8"
                    ) as f:
                        json.dump(
                            graph, f, ensure_ascii=False,
                            separators=(",", ":")
                        )
                    temporary.replace(output_path)
                    status = "SUCCESS"

                counts = graph["counts"]
                reason = ""

            except Exception as exc:
                reason = "{}: {}".format(
                    type(exc).__name__, exc
                )[:500]

            status_counts[status] += 1
            tier_counts[tier] += 1

            results.append({
                "instance": instance,
                "pdb_id": row["pdb_id"],
                "dataset_tier": tier,
                "extraction_status": status,
                "graph_path": (
                    str(output_path)
                    if status in ("SUCCESS", "EXISTS")
                    else ""
                ),
                "nb_nodes": counts.get("nb_nodes", ""),
                "ag_nodes": counts.get("ag_nodes", ""),
                "intra_edges": counts.get("intra_edges", ""),
                "interface_contact_pairs": counts.get(
                    "interface_contact_pairs", ""
                ),
                "paratope_positive": counts.get(
                    "paratope_positive", ""
                ),
                "epitope_positive": counts.get(
                    "epitope_positive", ""
                ),
                "error": reason,
                "training_eligible": "FALSE",
            })

        if len(results) % 200 < len(instances):
            print(
                "EXTRACTED", len(results), "/", len(rows),
                "SUCCESS", status_counts["SUCCESS"],
                "EXISTS", status_counts["EXISTS"],
                "ERROR", status_counts["ERROR"],
                flush=True
            )

    fields = list(results[0])
    output_manifest = OUT / "02_extraction_manifest.csv"

    with output_manifest.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)

    summary = {
        "schema": "NAI-02-v1",
        "requested_instances": len(rows),
        "statuses": dict(status_counts),
        "dataset_tiers": dict(tier_counts),
        "training_approvals": 0,
        "note": (
            "Cross-interface contact edges are supervision, "
            "not input edges; complex coordinates can still "
            "leak geometric contact labels."
        ),
    }

    summary_path = OUT / "02_extraction_summary.json"
    summary_path.write_text(
        json.dumps(
            summary, ensure_ascii=False, indent=2
        ),
        encoding="utf-8"
    )

    print("\n===== NAI-02 FULL EXTRACTION =====")
    print("Requested:", len(rows))

    for name, n in status_counts.most_common():
        print(name, n)

    print("\nDATASET TIERS:")
    for name, n in tier_counts.most_common():
        print(name, n)

    print("\nSAVED:", output_manifest)
    print("SAVED:", summary_path)
    print("TRAINING APPROVALS: 0")


if __name__ == "__main__":
    main()
