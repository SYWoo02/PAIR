import argparse
import csv
import json
import math
from collections import Counter, defaultdict, OrderedDict
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[2]
METADATA = (
    ROOT / "processed/deepnano/"
    "deepnano_curated_metadata.csv"
)
PREVIOUS_QC = (
    ROOT / "processed/deepnano/"
    "deepnano_structure_qc.csv"
)
OUTPUT = (
    ROOT / "processed/deepnano/"
    "deepnano_interface_contact_qc.csv"
)
SUMMARY = (
    ROOT / "reports/deepnano/"
    "deepnano_interface_contact_qc_summary.json"
)

CUTOFF = 6.0


def clean(value):
    return str(value or "").strip().strip("'\"")


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def resolve_path(value):
    p = Path(value)

    candidates = (
        [p] if p.is_absolute()
        else [ROOT / p, ROOT.parent / p]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(value)


def read_structure(path):
    # Supports .cif, .cif.gz through Gemmi.
    doc = gemmi.cif.read_file(str(path))
    block = doc.sole_block()

    poly_ids = list(
        block.find_values("_entity_poly.entity_id")
    )
    poly_types = list(
        block.find_values("_entity_poly.type")
    )

    protein_entities = {
        clean(eid)
        for eid, kind in zip(poly_ids, poly_types)
        if clean(kind).lower() == "polypeptide(l)"
    }

    columns = [
        "_atom_site.label_asym_id",
        "_atom_site.auth_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.type_symbol",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.pdbx_PDB_model_num",
    ]

    table = block.find(columns)

    if not table:
        raise RuntimeError(
            "Missing required _atom_site columns"
        )

    # label_asym_id is the internal chain key.
    # Each atom is chosen by occupancy and altloc.
    chains = defaultdict(lambda: {
        "auth_ids": set(),
        "entity_ids": set(),
        "atoms": {},
    })

    first_model = None

    for row in table:
        (
            label, auth, entity, seq, atom, alt,
            element, x, y, z, occ, model
        ) = [clean(v) for v in row]

        if first_model is None:
            first_model = model

        if model != first_model:
            continue

        if entity not in protein_entities:
            continue

        if seq in {"", ".", "?"}:
            continue

        if element.upper() in {"H", "D"}:
            continue

        try:
            seq_id = int(seq)
            xyz = (float(x), float(y), float(z))
            occupancy = float(occ)
        except (ValueError, TypeError):
            continue

        if not all(math.isfinite(v) for v in xyz):
            continue

        rec = chains[label]
        rec["auth_ids"].add(auth)
        rec["entity_ids"].add(entity)

        key = (seq_id, atom)

        alt_preference = (
            1 if alt in {".", "?", "A", ""}
            else 0
        )
        rank = (occupancy, alt_preference)

        previous = rec["atoms"].get(key)
        if previous is None or rank > previous[0]:
            rec["atoms"][key] = (rank, xyz)

    result = {}
    auth_to_labels = defaultdict(set)

    for label, rec in chains.items():
        atom_records = sorted(rec["atoms"].items())

        coords = np.array(
            [record[1][1] for record in atom_records],
            dtype=float
        ).reshape(-1, 3)

        residue_ids = np.array(
            [key[0] for key, _ in atom_records],
            dtype=int
        )

        result[label] = {
            "coords": coords,
            "residue_ids": residue_ids,
            "auth_ids": sorted(rec["auth_ids"]),
            "entity_ids": sorted(rec["entity_ids"]),
        }

        for auth in rec["auth_ids"]:
            auth_to_labels[auth].add(label)

    return result, auth_to_labels


def resolve_chain(auth_id, chains, auth_to_labels):
    labels = sorted(auth_to_labels.get(auth_id, set()))

    if not labels:
        return None, "CHAIN_NOT_FOUND"

    if len(labels) != 1:
        return None, "AMBIGUOUS_AUTH_CHAIN"

    label = labels[0]

    if len(chains[label]["auth_ids"]) != 1:
        return None, "AMBIGUOUS_CHAIN_ID"

    return label, "CHAIN_RESOLVED"


def compute_contacts(nb, ag):
    x = nb["coords"]
    y = ag["coords"]

    if len(x) == 0 or len(y) == 0:
        return None

    tree = cKDTree(y)

    # Explicit distance check after spatial lookup
    # to ensure the cutoff uses <= 6.0 Å.
    nearby = tree.query_ball_point(
        x, r=CUTOFF + 1e-8
    )

    contact_count = 0
    residue_pairs = set()

    for i, js in enumerate(nearby):
        for j in js:
            if np.linalg.norm(x[i] - y[j]) <= CUTOFF:
                contact_count += 1
                residue_pairs.add((
                    int(nb["residue_ids"][i]),
                    int(ag["residue_ids"][j])
                ))

    min_distance = float(
        tree.query(x, k=1)[0].min()
    )

    return {
        "minimum_distance_A": round(min_distance, 4),
        "heavy_atom_contact_pairs_6A": contact_count,
        "residue_contact_pairs_6A": len(residue_pairs),
        "nanobody_contact_residues": len({
            a for a, _ in residue_pairs
        }),
        "antigen_contact_residues": len({
            b for _, b in residue_pairs
        }),
        "nanobody_heavy_atoms": len(x),
        "antigen_heavy_atoms": len(y),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=0,
        help="0 = all samples"
    )
    args = parser.parse_args()

    rows = read_csv(METADATA)
    old_qc_rows = read_csv(PREVIOUS_QC)

    if args.limit > 0:
        rows = rows[:args.limit]

    old_qc = {
        r["sample_id"]: r
        for r in old_qc_rows
    }

    cache = OrderedDict()
    results = []
    counts = Counter()

    for i, row in enumerate(rows, 1):
        sample = row["sample_id"]
        pdb = clean(row["pdb_id"]).lower()

        nb_auth = clean(row["nanobody_chain_auth"])
        ag_auth = clean(row["antigen_chain_auth"])

        old = old_qc.get(sample, {})
        result = {
            "sample_id": sample,
            "pdb_id": pdb,
            "nanobody_chain_auth": nb_auth,
            "antigen_chain_auth": ag_auth,
            "nanobody_chain_label": "",
            "antigen_chain_label": "",
            "curation_status": row.get(
                "curation_status", ""
            ),
            "previous_qc_status": old.get(
                "qc_status", ""
            ),
            "contact_status": "",
            "contact_scope": "FULL_OBSERVED_CHAIN",
            "minimum_distance_A": "",
            "heavy_atom_contact_pairs_6A": "",
            "residue_contact_pairs_6A": "",
            "nanobody_contact_residues": "",
            "antigen_contact_residues": "",
            "nanobody_heavy_atoms": "",
            "antigen_heavy_atoms": "",
            "error": "",
        }

        try:
            path = resolve_path(
                row["structure_path"]
            )
            cache_key = str(path.resolve())

            if cache_key not in cache:
                cache[cache_key] = read_structure(path)

            cache.move_to_end(cache_key)
            while len(cache) > 8:
                cache.popitem(last=False)

            chains, auth_to_labels = cache[cache_key]

            nb_label, nb_status = resolve_chain(
                nb_auth, chains, auth_to_labels
            )
            ag_label, ag_status = resolve_chain(
                ag_auth, chains, auth_to_labels
            )

            if nb_label is None or ag_label is None:
                result["contact_status"] = (
                    "CHAIN_MAPPING_REVIEW"
                )
                result["error"] = (
                    f"NB={nb_status};AG={ag_status}"
                )

            elif nb_label == ag_label:
                result["contact_status"] = (
                    "SAME_CHAIN_REVIEW"
                )

            else:
                result["nanobody_chain_label"] = nb_label
                result["antigen_chain_label"] = ag_label

                metrics = compute_contacts(
                    chains[nb_label],
                    chains[ag_label]
                )

                if metrics is None:
                    result["contact_status"] = (
                        "EMPTY_ATOM_SELECTION"
                    )
                else:
                    result.update(metrics)
                    result["contact_status"] = (
                        "CONTACT_PASS_6A"
                        if metrics[
                            "heavy_atom_contact_pairs_6A"
                        ] > 0
                        else "NO_CONTACT_6A"
                    )

        except Exception as exc:
            result["contact_status"] = (
                "STRUCTURE_READ_ERROR"
            )
            result["error"] = str(exc)[:500]

        results.append(result)
        counts[result["contact_status"]] += 1

        if i % 100 == 0 or i == len(rows):
            print(
                f"PROCESSED {i}/{len(rows)} "
                f"PASS={counts['CONTACT_PASS_6A']} "
                f"REVIEW_OR_ERROR="
                f"{i-counts['CONTACT_PASS_6A']}",
                flush=True
            )

    OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )
    SUMMARY.parent.mkdir(
        parents=True, exist_ok=True
    )

    fields = list(results[0]) if results else []

    if fields:
        with OUTPUT.open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=fields
            )
            writer.writeheader()
            writer.writerows(results)

    summary = {
        "total_samples": len(rows),
        "unique_pdb": len({
            r["pdb_id"] for r in rows
        }),
        "contact_cutoff_A": CUTOFF,
        "contact_scope": "FULL_OBSERVED_CHAIN",
        "contact_status_counts": dict(counts),
        "previous_qc_integrated": False,
        "final_training_eligibility_verified": False,
        "notes": [
            "Original DeepNano files were not modified.",
            "Contact pass does not override previous QC.",
            "Variable-domain-specific contacts not yet verified.",
            "Only first coordinate model used.",
            "Asymmetric-unit contacts only."
        ],
    }

    SUMMARY.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n=== DEEPNANO 6A CONTACT QC ===")
    print("Total samples:", len(rows))
    print("Unique PDB:", summary["unique_pdb"])

    for status, count in sorted(counts.items()):
        print(f"{status}: {count}")

    print("\nSaved:", OUTPUT)
    print("Saved:", SUMMARY)


if __name__ == "__main__":
    main()
