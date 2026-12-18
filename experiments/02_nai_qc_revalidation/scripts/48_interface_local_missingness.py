#!/usr/bin/env python3
"""QC-R3M-23E-1/2: Missing segments and anchor proximity.

All coordinates: first mmCIF model, heavy atoms,
finite XYZ, occupancy > 0, representative altloc.

Distances are measured FROM OBSERVED ANCHORS only.
No missing residue coordinates are inferred.
No training/partner approval is performed.
"""

import csv
import gzip
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "data_curation/processed/sabdab2"
BASE = (
    ROOT / "experiments/02_nai_qc_revalidation/"
    "outputs/mapping_qc"
)

TARGETS = {"6ey6", "8g0w"}


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        yield from csv.DictReader(handle)


def write_csv(path, rows, fields):
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)


def clean(value):
    value = str(value or "").strip()
    return "" if value in (".", "?") else value


def normalize_pdb(value):
    value = clean(value).lower()
    return value[4:] if value.startswith("pdb_") else value


def column(d, name, n=None, default=""):
    values = d.get(name, [])
    if not isinstance(values, list):
        values = [values]
    if n is not None and not values:
        return [default] * n
    if n is not None and len(values) != n:
        raise ValueError(
            "Column length mismatch: " + name
        )
    return values


def load_cif(path):
    if path.name.endswith(".gz"):
        with gzip.open(
            path, "rt", encoding="utf-8"
        ) as handle:
            return MMCIF2Dict(handle)
    return MMCIF2Dict(str(path))


def select_coordinates(d, needed):
    labels = column(
        d, "_atom_site.label_asym_id"
    )
    n = len(labels)

    seqs = column(
        d, "_atom_site.label_seq_id", n
    )
    elements = column(
        d, "_atom_site.type_symbol", n
    )
    names = column(
        d, "_atom_site.label_atom_id", n
    )
    alts = column(
        d, "_atom_site.label_alt_id", n, "."
    )
    occs = column(
        d, "_atom_site.occupancy", n, "1"
    )
    models = column(
        d, "_atom_site.pdbx_PDB_model_num", n, "1"
    )
    xs = column(d, "_atom_site.Cartn_x", n)
    ys = column(d, "_atom_site.Cartn_y", n)
    zs = column(d, "_atom_site.Cartn_z", n)

    first_model = next(
        (clean(m) for m in models if clean(m)),
        "1"
    )

    records = defaultdict(list)

    for i in range(n):
        if clean(models[i]) != first_model:
            continue
        if clean(elements[i]).upper() in ("H", "D"):
            continue

        key = (
            clean(labels[i]),
            clean(seqs[i])
        )
        if key not in needed:
            continue

        try:
            occ = float(occs[i])
            xyz = (
                float(xs[i]),
                float(ys[i]),
                float(zs[i])
            )
        except (ValueError, TypeError):
            continue

        if (
            not math.isfinite(occ)
            or occ <= 0
            or not all(math.isfinite(x) for x in xyz)
        ):
            continue

        records[key].append((
            clean(names[i]),
            clean(alts[i]),
            occ,
            xyz
        ))

    coords = {}

    for key, atoms in records.items():
        alt_scores = defaultdict(float)

        for name, alt, occ, xyz in atoms:
            if alt:
                alt_scores[alt] += occ

        preferred = ""
        if alt_scores:
            preferred = sorted(
                alt_scores,
                key=lambda a: (-alt_scores[a], a)
            )[0]

        best = {}

        for atom in atoms:
            name, alt, occ, xyz = atom

            if alt not in ("", preferred):
                continue

            rank = (
                int(bool(alt) and alt == preferred),
                occ
            )

            if (
                name not in best
                or rank > best[name][0]
            ):
                best[name] = (rank, xyz)

        if best:
            coords[key] = np.asarray(
                [entry[1] for entry in best.values()],
                dtype=float
            )

    return coords


def make_segments(missing_keys):
    """Consecutive label_seq_id runs, within one chain."""
    by_chain = defaultdict(list)

    for chain, seq in missing_keys:
        by_chain[chain].append(int(seq))

    segments = []

    for chain, seqs in sorted(by_chain.items()):
        seqs = sorted(set(seqs))
        start = previous = seqs[0]

        for seq in seqs[1:]:
            if seq == previous + 1:
                previous = seq
            else:
                segments.append(
                    (chain, start, previous)
                )
                start = previous = seq

        segments.append(
            (chain, start, previous)
        )

    return segments


def nearest_anchors(
    coords, mapped_keys, chain, start, end
):
    observed = sorted(
        int(seq)
        for c, seq in mapped_keys
        if c == chain
        and (c, seq) in coords
    )

    pos = bisect_left(observed, start)

    left = (
        observed[pos - 1]
        if pos > 0 else None
    )

    right_pos = bisect_left(observed, end + 1)
    right = (
        observed[right_pos]
        if right_pos < len(observed)
        else None
    )

    return (
        (chain, str(left))
        if left is not None else None,
        (chain, str(right))
        if right is not None else None
    )


def partner_tree(coords, partner_keys):
    arrays = [
        coords[k] for k in partner_keys
        if k in coords
    ]

    if not arrays:
        return None

    return cKDTree(np.vstack(arrays))


def anchor_distance(coords, key, tree):
    if key is None or tree is None:
        return None
    points = coords.get(key)
    if points is None or len(points) == 0:
        return None

    distances = tree.query(points, k=1)[0]
    return float(np.min(distances))


def fmt_distance(value):
    return (
        ""
        if value is None
        else round(value, 4)
    )


def proximity_flag(distances):
    available = [
        d for d in distances if d is not None
    ]

    if not available:
        return "NO_OBSERVED_ANCHOR"

    near = min(available)

    if near <= 5.0:
        return "ANCHOR_CONTACT_5A"
    if near <= 8.0:
        return "ANCHOR_NEAR_8A"
    if near <= 10.0:
        return "ANCHOR_NEAR_10A"

    return "ANCHOR_FAR_UNRESOLVED"


full = {
    r["instance"]: r
    for r in read_csv(
        BASE / "43_concordant_contact_geometry_full.csv"
    )
    if normalize_pdb(r["pdb_id"]) in TARGETS
}

assert len(full) == 12, (
    "Expected 12 instances, found " + str(len(full))
)

expected_missing = defaultdict(set)

for r in read_csv(
    BASE / "45_coordinate_gap_cause_audit.csv"
):
    inst = r["instance"]

    if inst not in full:
        continue

    assert r["cause"] == "ZERO_OCCUPANCY_ONLY"

    side = r["side"].upper()
    assert side in ("NB", "AG")

    expected_missing[(inst, side)].add((
        clean(r["label_chain"]),
        clean(r["label_seq_id"])
    ))

mapped = {
    (inst, side): set()
    for inst in full
    for side in ("NB", "AG")
}

for side, filename in (
    ("NB", "sabdab2_full_nanobody_residue_mapping.csv"),
    ("AG", "sabdab2_full_antigen_residue_mapping.csv"),
):
    for r in read_csv(SRC / filename):
        inst = r["instance"]

        if inst not in full:
            continue

        if r["mapping_status"] != "MAPPED":
            continue

        mapped[(inst, side)].add((
            clean(r["original_label_chain"]),
            clean(r["original_label_seq_id"])
        ))

by_path = defaultdict(list)

for inst, r in full.items():
    path = Path(r["source_path"])
    if not path.is_absolute():
        path = ROOT / path
    by_path[path].append(inst)

segment_rows = []
instance_rows = []

for path, instances in sorted(by_path.items()):
    needed = set()

    for inst in instances:
        needed.update(mapped[(inst, "NB")])
        needed.update(mapped[(inst, "AG")])

    coords = select_coordinates(
        load_cif(path), needed
    )

    for inst in sorted(instances):
        segments_this = []
        missing_totals = {"NB": 0, "AG": 0}

        for side in ("NB", "AG"):
            this_mapped = mapped[(inst, side)]

            actual_missing = {
                key for key in this_mapped
                if key not in coords
            }
            expected = expected_missing[(inst, side)]

            if actual_missing != expected:
                raise RuntimeError(
                    "Coverage mismatch for {} {}: "
                    "actual={} expected={}".format(
                        inst, side,
                        len(actual_missing),
                        len(expected)
                    )
                )

            missing_totals[side] = len(actual_missing)

            if not actual_missing:
                continue

            opposite = "AG" if side == "NB" else "NB"
            tree = partner_tree(
                coords, mapped[(inst, opposite)]
            )

            for chain, start, end in make_segments(
                actual_missing
            ):
                left, right = nearest_anchors(
                    coords, this_mapped,
                    chain, start, end
                )

                left_d = anchor_distance(
                    coords, left, tree
                )
                right_d = anchor_distance(
                    coords, right, tree
                )

                gap_left = (
                    start - int(left[1])
                    if left else None
                )
                gap_right = (
                    int(right[1]) - end
                    if right else None
                )

                flag = proximity_flag(
                    (left_d, right_d)
                )

                segments_this.append({
                    "instance": inst,
                    "pdb_id": full[inst]["pdb_id"],
                    "side": side,
                    "label_chain": chain,
                    "start_label_seq_id": start,
                    "end_label_seq_id": end,
                    "missing_count": end - start + 1,
                    "left_anchor_seq_id":
                        left[1] if left else "",
                    "right_anchor_seq_id":
                        right[1] if right else "",
                    "left_anchor_seq_gap":
                        gap_left if gap_left is not None else "",
                    "right_anchor_seq_gap":
                        gap_right if gap_right is not None else "",
                    "left_anchor_to_partner_A":
                        fmt_distance(left_d),
                    "right_anchor_to_partner_A":
                        fmt_distance(right_d),
                    "anchor_proxy_flag": flag,
                    "missing_residue_distance_known": "FALSE",
                    "structural_approval": "FALSE",
                    "training_approval": "FALSE",
                })

        assert (
            missing_totals["NB"]
            + missing_totals["AG"]
            == sum(
                r["missing_count"]
                for r in segments_this
            )
        )

        flags = Counter(
            r["anchor_proxy_flag"]
            for r in segments_this
        )

        if any(
            r["anchor_proxy_flag"] in (
                "ANCHOR_CONTACT_5A",
                "ANCHOR_NEAR_8A",
                "ANCHOR_NEAR_10A"
            )
            for r in segments_this
        ):
            review = "INTERFACE_PROXIMITY_REVIEW"
        elif any(
            r["anchor_proxy_flag"]
            == "NO_OBSERVED_ANCHOR"
            for r in segments_this
        ):
            review = "INSUFFICIENT_ANCHOR_REVIEW"
        else:
            review = "DISTANT_ANCHOR_UNRESOLVED"

        instance_rows.append({
            "instance": inst,
            "pdb_id": full[inst]["pdb_id"],
            "missing_nb": missing_totals["NB"],
            "missing_ag": missing_totals["AG"],
            "missing_segments": len(segments_this),
            "near_anchor_segments": sum(
                r["anchor_proxy_flag"] in (
                    "ANCHOR_CONTACT_5A",
                    "ANCHOR_NEAR_8A",
                    "ANCHOR_NEAR_10A"
                )
                for r in segments_this
            ),
            "review_status": review,
            "structural_approval": "FALSE",
            "training_approval": "FALSE",
        })

        segment_rows.extend(segments_this)

        print("\nINSTANCE:", inst)
        print(
            "Missing NB/AG:",
            missing_totals["NB"],
            missing_totals["AG"],
            "| Segments:", len(segments_this)
        )

        for r in segments_this:
            print(
                r["side"],
                r["label_chain"],
                "{}-{}".format(
                    r["start_label_seq_id"],
                    r["end_label_seq_id"]
                ),
                "length:", r["missing_count"],
                "anchors:",
                r["left_anchor_seq_id"],
                r["right_anchor_seq_id"],
                "distances:",
                r["left_anchor_to_partner_A"],
                r["right_anchor_to_partner_A"],
                "proxy:", r["anchor_proxy_flag"]
            )

        print("REVIEW:", review)

segment_out = BASE / "48_missing_segment_anchor_proximity.csv"
instance_out = BASE / "48_missingness_instance_summary.csv"

write_csv(
    segment_out, segment_rows,
    [
        "instance", "pdb_id", "side", "label_chain",
        "start_label_seq_id", "end_label_seq_id",
        "missing_count", "left_anchor_seq_id",
        "right_anchor_seq_id",
        "left_anchor_seq_gap",
        "right_anchor_seq_gap",
        "left_anchor_to_partner_A",
        "right_anchor_to_partner_A",
        "anchor_proxy_flag",
        "missing_residue_distance_known",
        "structural_approval",
        "training_approval"
    ]
)

write_csv(
    instance_out, instance_rows,
    [
        "instance", "pdb_id", "missing_nb",
        "missing_ag", "missing_segments",
        "near_anchor_segments", "review_status",
        "structural_approval", "training_approval"
    ]
)

print("\n===== QC-R3M-23E SUMMARY =====")
print("Instances:", len(instance_rows))
print("Missing segments:", len(segment_rows))
print("Missing NB:", sum(
    r["missing_nb"] for r in instance_rows
))
print("Missing AG:", sum(
    r["missing_ag"] for r in instance_rows
))

print("Anchor proxy flags:")
for key, count in Counter(
    r["anchor_proxy_flag"]
    for r in segment_rows
).most_common():
    print(" ", key, count)

print("Instance review:")
for key, count in Counter(
    r["review_status"]
    for r in instance_rows
).most_common():
    print(" ", key, count)

print("\nSAVED:", segment_out)
print("SAVED:", instance_out)
print("TRAINING APPROVAL CHANGES: NONE")
