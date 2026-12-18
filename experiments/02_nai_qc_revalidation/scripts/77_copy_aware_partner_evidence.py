#!/usr/bin/env python3
"""QC-R3M-25F-3: Copy-aware contact evidence.

Audits all instances with SAME_ENTITY_COPY_PRESENT
in final 74 manifest. Does not approve partners.

Python 3.8.
"""
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
BASE = (
    ROOT / "experiments/02_nai_qc_revalidation"
    / "outputs/mapping_qc"
)
CUTOFF = 5.0


def clean(v):
    s = str(v if v is not None else "").strip()
    return "" if s in ("", ".", "?") else s


def col(d, key):
    v = d.get(key, [])
    return v if isinstance(v, list) else [v]


def split_chains(raw):
    return set(filter(None, clean(raw).split("|")))


def read_cif(path):
    if str(path).lower().endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def get_atom_data(data):
    labels = col(data, "_atom_site.label_asym_id")
    n = len(labels)

    def field(name, default=""):
        vals = col(data, name)
        if not vals or vals == [""]:
            return [default] * n
        if len(vals) != n:
            raise ValueError(
                "{} has {} values, expected {}".format(
                    name, len(vals), n
                )
            )
        return vals

    chains = field("_atom_site.label_asym_id")
    seqs = field("_atom_site.label_seq_id")
    auth_seqs = field("_atom_site.auth_seq_id")
    inscodes = field("_atom_site.pdbx_PDB_ins_code")
    atom_names = field("_atom_site.label_atom_id")
    elements = field("_atom_site.type_symbol")
    models = field("_atom_site.pdbx_PDB_model_num", "1")
    altloc = field("_atom_site.label_alt_id", ".")
    occupancy = field("_atom_site.occupancy", "1")

    xs = field("_atom_site.Cartn_x")
    ys = field("_atom_site.Cartn_y")
    zs = field("_atom_site.Cartn_z")

    first_model = clean(models[0]) if n else "1"

    # Resolve alternate conformers by highest occupancy,
    # preferring blank/A when occupancy ties.
    atom_map = {}

    for i in range(n):
        if clean(models[i]) != first_model:
            continue

        element = clean(elements[i]).upper()
        if element in ("H", "D", "T"):
            continue

        try:
            occ = float(occupancy[i])
            xyz = (
                float(xs[i]), float(ys[i]), float(zs[i])
            )
        except (TypeError, ValueError):
            continue

        if occ <= 0 or not np.isfinite(xyz).all():
            continue

        chain = clean(chains[i])
        seq = clean(seqs[i])
        if not seq:
            seq = "AUTH:" + clean(auth_seqs[i])

        residue = (
            chain, seq, clean(inscodes[i])
        )
        atomkey = (
            residue, clean(atom_names[i])
        )
        alt = clean(altloc[i])

        priority = (
            occ,
            1 if alt in ("", "A") else 0,
            -i,
        )
        old = atom_map.get(atomkey)

        if old is None or priority > old[0]:
            atom_map[atomkey] = (
                priority, xyz, residue
            )

    coords = defaultdict(list)
    residues = defaultdict(list)

    for priority, xyz, residue in atom_map.values():
        chain = residue[0]
        coords[chain].append(xyz)
        residues[chain].append(residue)

    result = {}

    for chain in coords:
        result[chain] = (
            np.asarray(coords[chain], dtype=float),
            residues[chain]
        )

    return result


def protein_inventory(data):
    labels = col(data, "_struct_asym.id")
    entity_ids = col(data, "_struct_asym.entity_id")

    if len(labels) != len(entity_ids):
        raise ValueError("struct_asym mismatch")

    ent_of = dict(
        (clean(l), clean(e))
        for l, e in zip(labels, entity_ids)
    )

    pids = col(data, "_entity_poly.entity_id")
    ptypes = col(data, "_entity_poly.type")

    if len(pids) != len(ptypes):
        raise ValueError("entity_poly mismatch")

    proteins = {
        clean(e) for e, t in zip(pids, ptypes)
        if clean(t).lower().startswith("polypeptide")
    }

    return ent_of, proteins


def contact_pairs(nb_chains, ag_chains, atoms):
    nb_xyz, nb_res = [], []
    ag_xyz, ag_res = [], []

    for chain in nb_chains:
        xyz, res = atoms.get(chain, (None, None))
        if xyz is not None and len(xyz):
            nb_xyz.extend(xyz)
            nb_res.extend(res)

    for chain in ag_chains:
        xyz, res = atoms.get(chain, (None, None))
        if xyz is not None and len(xyz):
            ag_xyz.extend(xyz)
            ag_res.extend(res)

    if not nb_xyz or not ag_xyz:
        return 0

    nb_xyz = np.asarray(nb_xyz, dtype=float)
    ag_xyz = np.asarray(ag_xyz, dtype=float)

    nb_tree = cKDTree(nb_xyz)
    ag_tree = cKDTree(ag_xyz)

    neighbors = nb_tree.query_ball_tree(
        ag_tree, r=CUTOFF
    )

    pair_ids = set()

    for i, js in enumerate(neighbors):
        nb_key = nb_res[i]
        for j in js:
            pair_ids.add((nb_key, ag_res[j]))

    return len(pair_ids)


with (
    BASE / "74_partner_final_adjudication.csv"
).open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

targets = [
    r for r in rows
    if "SAME_ENTITY_COPY_PRESENT" in
    r["partner_decision_reasons"].split("|")
]

assert len(targets) == 2001, len(targets)

by_file = defaultdict(list)

for r in targets:
    path = Path(r["source_structure_path"])
    if not path.is_absolute():
        path = ROOT / path
    by_file[str(path)].append(r)

out = []

for index, (filename, items) in enumerate(
    sorted(by_file.items()), 1
):
    error = ""

    try:
        data = read_cif(filename)
        ent_of, proteins = protein_inventory(data)
        atoms = get_atom_data(data)
        del data
    except Exception as exc:
        ent_of, proteins, atoms = {}, set(), {}
        error = "{}: {}".format(
            type(exc).__name__, exc
        )[:300]

    for r in items:
        nb = split_chains(r["nanobody_label_chain"])
        selected = split_chains(
            r["selected_ag_label_chains"]
        )
        entities = {
            ent_of[x] for x in selected
            if x in ent_of and ent_of[x] in proteins
        }

        alternatives = sorted(
            chain for chain, ent in ent_of.items()
            if chain not in selected
            and chain not in nb
            and ent in entities
            and ent in proteins
        )

        selected_n = contact_pairs(
            nb, selected, atoms
        ) if not error else 0

        alt_contacts = {
            chain: contact_pairs(nb, [chain], atoms)
            for chain in alternatives
        } if not error else {}

        contacting = {
            chain: count for chain, count
            in alt_contacts.items()
            if count > 0
        }

        if error:
            category = "STRUCTURE_READ_ERROR"
        elif not nb or not selected or not entities:
            category = "INVALID_CHAIN_OR_ENTITY_SELECTION"
        elif not alternatives:
            category = "NO_ALTERNATIVE_IN_RELOADED_CIF"
        elif selected_n > 0 and not contacting:
            category = "SELECTED_ONLY_CONTACT"
        elif selected_n > 0 and contacting:
            category = "SELECTED_AND_ALTERNATIVE_CONTACT"
        elif selected_n == 0 and contacting:
            category = "ALTERNATIVE_ONLY_CONTACT"
        else:
            category = "NO_COPY_CONTACT"

        out.append({
            "instance": r["instance"],
            "pdb_id": r["pdb_id"],
            "source_group": r["source_group"],
            "nanobody_label_chains":
                "|".join(sorted(nb)),
            "selected_ag_label_chains":
                "|".join(sorted(selected)),
            "same_entity_alternative_chains":
                "|".join(alternatives),
            "selected_contact_pairs_5A":
                selected_n,
            "alternative_contact_pairs_json":
                json.dumps(
                    alt_contacts, sort_keys=True
                ),
            "contacting_alternatives_json":
                json.dumps(
                    contacting, sort_keys=True
                ),
            "copy_evidence_class": category,
            "read_error": error,
            "biological_partner_approved_v2":
                "PENDING",
        })

    if index % 100 == 0:
        print(
            "PROCESSED STRUCTURES",
            index, "/", len(by_file),
            "INSTANCES", len(out), "/", len(targets),
            flush=True
        )

assert len(out) == 2001
assert len(set(r["instance"] for r in out)) == 2001

fields = list(out[0])
csv_path = BASE / "77_copy_aware_partner_evidence.csv"

with csv_path.open(
    "w", encoding="utf-8", newline=""
) as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(out)

counts = Counter(
    r["copy_evidence_class"] for r in out
)
summary = {
    "audit": "QC-R3M-25F-3",
    "instances": len(out),
    "classes": dict(counts),
    "contact_definition":
        "Unique NB-AG residue pairs within 5A using "
        "observed heavy atoms in first model",
    "selected_and_alternative":
        "Both use all observed heavy atoms for "
        "comparable copy-level contact screening",
    "new_partner_approvals": 0,
}

json_path = BASE / "77_copy_aware_partner_summary.json"
json_path.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n===== QC-R3M-25F-3 COPY-AWARE EVIDENCE =====")
print("Instances:", len(out))

for name, n in counts.most_common():
    print(name, n)

print("SAVED:", csv_path)
print("SAVED:", json_path)
print("NEW PARTNER APPROVALS: 0")
