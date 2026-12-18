#!/usr/bin/env python3

import os
import csv
import gzip
import json
import math
import hashlib
import time

from pathlib import Path
from collections import defaultdict, Counter

import gemmi


START = time.time()

V3 = Path(os.environ["V3"])
REG = Path(os.environ["REG"])
DOMAIN_MAP = Path(os.environ["DOMAIN_MAP"])
PHYSICAL = Path(os.environ["PHYSICAL"])
OUT = Path(os.environ["STRUCT_QC"])

OUT.mkdir(parents=True, exist_ok=True)

BACKBONE = ("N", "CA", "C", "O")
REGIONS = ("FR1", "CDR1", "FR2", "CDR2",
           "FR3", "CDR3", "FR4")

POLICY = {
    "version": "STRUCTURAL_QC_PROVISIONAL_V1",
    "model_selection": "FIRST_DEPOSITED_MODEL",
    "occupancy_policy": "FINITE_POSITIVE_LE_1",
    "conformer_policy": (
        "SAME_COMPONENT_COMPATIBLE_ALTLOC"
        "_MAX_BACKBONE_COMPLETENESS_THEN_OCCUPANCY"
    ),
    "equal_rank_conformer": "DETERMINISTIC_WITH_REVIEW",
    "geometry_ranges": {
        "N_CA": [1.20, 1.75],
        "CA_C": [1.25, 1.80],
        "C_O": [1.05, 1.50],
        "PEPTIDE_C_N": [1.10, 1.65],
        "SEQUENTIAL_CA_CA": [2.60, 4.50],
        "N_CA_C_ANGLE": [80.0, 140.0],
    },
    "review_ca_coverage_below": 0.95,
    "review_valid_frame_coverage_below": 0.90,
    "review_any_missing_cdr_ca": True,
    "hold_no_valid_ca": True,
    "geometry_thresholds_externally_calibrated": False,
    "coordinate_imputation": False,
    "missing_residue_deletion": False,
    "identity_reclassification": False,
    "training_approval": False,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def open_text(path, mode="rt"):
    if str(path).endswith(".gz"):
        return gzip.open(
            path, mode, encoding="utf-8", newline=""
        )
    return open(
        path, mode.replace("t", ""),
        encoding="utf-8", newline=""
    )


def read_csv(path):
    with open_text(path) as f:
        yield from csv.DictReader(f)


def js(value):
    return json.dumps(
        value, ensure_ascii=False,
        sort_keys=True, separators=(",", ":")
    )


def truth(value):
    return str(value).upper() in ("TRUE", "1")


def boolean(value):
    return "TRUE" if value else "FALSE"


def clean(value):
    if value is None:
        return ""
    value = gemmi.cif.as_string(str(value))
    return "" if value in (".", "?") else value


def finite_float(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def unique_index(rows, key, name):
    result = {}
    for r in rows:
        k = r[key]
        require(k and k not in result,
                f"DUPLICATE_OR_EMPTY_KEY: {name} {k}")
        result[k] = r
    return result


def locate_exact(filename, expected_hash):
    candidates = list(DOMAIN_MAP.rglob(filename))
    matches = [
        p for p in candidates
        if sha256_file(p) == expected_hash
    ]
    require(
        len(matches) == 1,
        f"EXACT_INPUT_NOT_UNIQUE: {filename} "
        f"candidates={len(candidates)} matches={len(matches)}"
    )
    return matches[0]


def write_csv(filename, rows, fields=None):
    path = OUT / filename
    rows = list(rows)

    if fields is None:
        require(rows, f"EMPTY_OUTPUT_WITHOUT_SCHEMA: {filename}")
        fields = list(rows[0])

    with open_text(path, "wt") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields,
            extrasaction="raise"
        )
        writer.writeheader()
        writer.writerows(rows)

    info = {
        "rows": len(rows),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }
    print("SAVED:", filename, "ROWS:", len(rows))
    return info


print("===== V3-03 DOMAIN STRUCTURAL QC =====", flush=True)

# --------------------------------------------------
# 1. Frozen input validation
# --------------------------------------------------

EXPECTED = {
    "all_linked_heavy_qc_candidates.csv":
        "e7a505aff40fbcf42e1db12b13649f3f3ba5dba837b3a13d55299df25ad6b33f",
    "physical_domain_identity_registry.csv":
        "c859c2b8f2b18ecc5332fa2e62dd739ddf88969344e34f277076e4dc72dad04c",
    "physical_domain_residue_registry.csv.gz":
        "57dc8a741ef3e0197c9f45be18ab0e88a3794302043e153708f88c61ae508b14",
    "00f_structure_registry.csv":
        "413c2932e8bb05fc51ef797acf78aafdaf942cc62aac76ae59067e48324a12c2",
}

PATHS = {
    "all_linked_heavy_qc_candidates.csv":
        locate_exact(
            "all_linked_heavy_qc_candidates.csv",
            EXPECTED["all_linked_heavy_qc_candidates.csv"]
        ),
    "physical_domain_identity_registry.csv":
        locate_exact(
            "physical_domain_identity_registry.csv",
            EXPECTED["physical_domain_identity_registry.csv"]
        ),
    "physical_domain_residue_registry.csv.gz":
        PHYSICAL / "physical_domain_residue_registry.csv.gz",
    "00f_structure_registry.csv":
        REG / "00f_structure_registry.csv",
}

input_hashes = {}

for name, path in PATHS.items():
    actual = sha256_file(path)
    require(actual == EXPECTED[name],
            f"INPUT_HASH_MISMATCH: {path}")
    input_hashes[str(path.resolve())] = actual
    print("HASH_PASS:", name, flush=True)

domains = unique_index(
    read_csv(PATHS["all_linked_heavy_qc_candidates.csv"]),
    "physical_domain_id", "QC_CANDIDATES"
)

identity = unique_index(
    read_csv(PATHS["physical_domain_identity_registry.csv"]),
    "physical_domain_id", "IDENTITY_REGISTRY"
)

structures = unique_index(
    read_csv(PATHS["00f_structure_registry.csv"]),
    "pdb_id", "STRUCTURE_REGISTRY"
)

require(len(domains) == 3457, "UNEXPECTED_QC_TARGET_COUNT")
require(len(identity) == 3469, "UNEXPECTED_IDENTITY_COUNT")
require(len(structures) == 1930, "UNEXPECTED_STRUCTURE_COUNT")

domain_residues = defaultdict(list)
domains_by_pdb = defaultdict(list)

for did, d in domains.items():
    require(did in identity, f"IDENTITY_LINK_MISSING: {did}")
    require(d["chain_type"] == "H", f"NON_HEAVY_TARGET: {did}")
    require(not truth(d["training_eligible"]),
            f"PREAPPROVED_TARGET: {did}")

    for key in (
        "pdb_id", "label_asym_id", "domain_start_1based",
        "domain_end_1based", "vhh_identity_status",
        "next_stage_route"
    ):
        require(d[key] == identity[did][key],
                f"IDENTITY_LINK_CONFLICT: {did} {key}")

    require(d["pdb_id"] in structures,
            f"STRUCTURE_LINK_MISSING: {did}")

    require(
        d["structure_content_sha256"] ==
        structures[d["pdb_id"]]["content_sha256"],
        f"STRUCTURE_PROVENANCE_CONFLICT: {did}"
    )

    domains_by_pdb[d["pdb_id"]].append(did)

residue_rows_scanned = 0

for r in read_csv(PATHS["physical_domain_residue_registry.csv.gz"]):
    residue_rows_scanned += 1
    did = r["physical_domain_id"]

    if did not in domains:
        continue

    d = domains[did]

    for key in ("pdb_id", "label_asym_id", "entity_id"):
        require(r[key] == d[key],
                f"RESIDUE_LINK_CONFLICT: {did} {key}")

    domain_residues[did].append(r)

for did, d in domains.items():
    rr = domain_residues[did]
    rr.sort(key=lambda r: int(r["domain_sequence_index"]))

    length = int(d["domain_length"])
    start = int(d["domain_start_1based"])
    end = int(d["domain_end_1based"])

    require(len(rr) == length,
            f"DOMAIN_RESIDUE_COUNT_MISMATCH: {did}")

    require(
        [int(r["domain_sequence_index"]) for r in rr]
        == list(range(1, length + 1)),
        f"DOMAIN_INDEX_MISMATCH: {did}"
    )

    require(
        [int(r["full_sequence_index"]) for r in rr]
        == list(range(start, end + 1)),
        f"FULL_SEQUENCE_INDEX_MISMATCH: {did}"
    )

    require(
        "".join(r["amino_acid"] for r in rr)
        == d["domain_sequence"],
        f"DOMAIN_SEQUENCE_MISMATCH: {did}"
    )

    require(
        len({r["label_seq_id"] for r in rr}) == length,
        f"DUPLICATE_LABEL_SEQ_ID: {did}"
    )

print("REGISTRY_LINKAGE_VALIDATION: PASS")
print("TARGET_DOMAINS:", len(domains))
print("TARGET_STRUCTURES:", len(domains_by_pdb))
print("PHYSICAL_RESIDUE_ROWS_SCANNED:", residue_rows_scanned)
print("TARGET_RESIDUES:", sum(map(len, domain_residues.values())))

# --------------------------------------------------
# 2. Geometry utilities
# --------------------------------------------------


def distance(a, b):
    return math.sqrt(sum(
        (x - y) ** 2 for x, y in zip(a, b)
    ))


def angle(a, b, c):
    u = [x - y for x, y in zip(a, b)]
    v = [x - y for x, y in zip(c, b)]

    nu = math.sqrt(sum(x * x for x in u))
    nv = math.sqrt(sum(x * x for x in v))

    if nu == 0 or nv == 0:
        return None

    cosine = sum(x * y for x, y in zip(u, v)) / (nu * nv)
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def in_range(name, value):
    if value is None:
        return False
    lo, hi = POLICY["geometry_ranges"][name]
    return lo <= value <= hi


def rounded(value):
    return "" if value is None else round(value, 6)


# --------------------------------------------------
# 3. Structure loading and atomic evidence
# --------------------------------------------------


def load_structure(pdb, target_keys):
    reg = structures[pdb]
    path = Path(reg["selected_structure_path"])

    if not path.is_absolute():
        path = Path(os.environ["ROOT"]) / path

    require(path.is_file(), f"STRUCTURE_FILE_MISSING: {path}")

    with open(path, "rb") as f:
        compressed = f.read()

    raw = (
        gzip.decompress(compressed)
        if compressed[:2] == b"\x1f\x8b"
        else compressed
    )

    actual_hash = hashlib.sha256(raw).hexdigest()

    require(
        actual_hash == reg["content_sha256"],
        f"STRUCTURE_CONTENT_HASH_MISMATCH: {pdb}"
    )

    doc = gemmi.cif.read_string(raw.decode("utf-8"))
    block = doc.sole_block()

    entry_id = clean(block.find_value("_entry.id"))
    require(entry_id.lower() == pdb.lower(),
            f"ENTRY_ID_MISMATCH: {pdb} {entry_id}")

    required = [
        "label_asym_id", "label_seq_id",
        "label_entity_id", "label_comp_id",
        "label_atom_id", "label_alt_id",
        "Cartn_x", "Cartn_y", "Cartn_z",
        "occupancy", "type_symbol",
    ]

    table = block.find("_atom_site.", required)

    require(len(table) > 0,
            f"ATOM_SITE_REQUIRED_COLUMNS_MISSING: {pdb}")

    model_col = block.find_values(
        "_atom_site.pdbx_PDB_model_num"
    )

    atom_count = len(table)

    require(
        len(model_col) in (0, atom_count),
        f"MODEL_COLUMN_LENGTH_MISMATCH: {pdb}"
    )

    models = list(dict.fromkeys(
        clean(v) or "1" for v in model_col
    )) if len(model_col) else ["1"]

    selected_model = models[0]

    groups = defaultdict(list)
    all_model_counts = Counter()
    selected_model_counts = Counter()

    for i, row in enumerate(table):
        chain = clean(row[0])
        seq_id = clean(row[1])
        key = (chain, seq_id)

        if key not in target_keys:
            continue

        all_model_counts[key] += 1

        model = (
            clean(model_col[i]) or "1"
            if len(model_col) else "1"
        )

        if model != selected_model:
            continue

        selected_model_counts[key] += 1

        xyz = tuple(
            finite_float(row[j]) for j in (6, 7, 8)
        )

        occupancy = finite_float(row[9])

        valid = (
            all(v is not None for v in xyz)
            and occupancy is not None
            and 0.0 < occupancy <= 1.0
        )

        groups[key].append({
            "entity": clean(row[2]),
            "component": clean(row[3]),
            "atom": clean(row[4]),
            "alt": clean(row[5]),
            "xyz": xyz,
            "occupancy": occupancy,
            "element": clean(row[10]).upper(),
            "valid": valid,
            "row_index": i,
        })

    meta = {
        "pdb_id": pdb,
        "structure_content_sha256": actual_hash,
        "selected_model": selected_model,
        "model_count": len(models),
        "model_ids_json": js(models),
        "atom_site_rows": atom_count,
        "target_position_count": len(target_keys),
        "structure_status": "PASS",
        "error": "",
    }

    return groups, all_model_counts, selected_model_counts, meta


# --------------------------------------------------
# 4. Residue conformer selection
# --------------------------------------------------


def select_conformer(atoms):
    valid = [a for a in atoms if a["valid"]]

    components = sorted({
        a["component"] for a in valid
    })

    candidates = []
    duplicate_atom_count = 0

    for component in components:
        ca = [
            a for a in valid
            if a["component"] == component
        ]

        alt_ids = sorted({
            a["alt"] for a in ca if a["alt"]
        }) or [""]

        for alt in alt_ids:
            compatible = [
                a for a in ca
                if a["alt"] in ("", alt)
            ]

            by_name = defaultdict(list)

            for a in compatible:
                by_name[a["atom"]].append(a)

            selected = {}

            for name, choices in by_name.items():
                # Prefer explicit conformer atom over shared atom.
                choices.sort(key=lambda a: (
                    -(bool(alt) and a["alt"] == alt),
                    -a["occupancy"],
                    a["row_index"],
                ))

                if len(choices) > 1:
                    duplicate_atom_count += len(choices) - 1

                selected[name] = choices[0]

            bb_count = sum(
                name in selected for name in BACKBONE
            )

            bb_occupancy = sum(
                selected[name]["occupancy"]
                for name in BACKBONE
                if name in selected
            )

            mean_occ = (
                bb_occupancy / bb_count
                if bb_count else
                sum(a["occupancy"] for a in selected.values())
                / max(len(selected), 1)
            )

            rank = (
                int("CA" in selected),
                int(all(n in selected for n in ("N", "CA", "C"))),
                bb_count,
                round(mean_occ, 8),
            )

            candidates.append({
                "component": component,
                "alt": alt,
                "atoms": selected,
                "rank": rank,
            })

    if not candidates:
        return {}, "", "", 0, 0, duplicate_atom_count

    candidates.sort(key=lambda c: (
        tuple(-x for x in c["rank"]),
        c["component"],
        c["alt"],
    ))

    best = candidates[0]

    ties = sum(
        c["rank"] == best["rank"]
        for c in candidates
    )

    return (
        best["atoms"], best["component"], best["alt"],
        len(candidates), ties, duplicate_atom_count
    )


# --------------------------------------------------
# 5. Residue-level structural QC
# --------------------------------------------------

residue_results = []
domain_results = []
region_results = []
anomalies = []
structure_results = []


def add_anomaly(r, kind, value=None, partner=None):
    limits = POLICY["geometry_ranges"].get(kind, ["", ""])

    anomalies.append({
        "physical_domain_id": r["physical_domain_id"],
        "pdb_id": r["pdb_id"],
        "label_asym_id": r["label_asym_id"],
        "label_seq_id": r["label_seq_id"],
        "domain_sequence_index": r["domain_sequence_index"],
        "partner_label_seq_id": (
            partner["label_seq_id"] if partner else ""
        ),
        "region": r["region"],
        "anomaly_type": kind,
        "value": rounded(value),
        "lower_bound": limits[0],
        "upper_bound": limits[1],
        "training_eligible": "FALSE",
    })


def residue_qc(r, atoms, all_count, model_count, meta):
    flags = []

    require(
        all(a["entity"] == r["entity_id"] for a in atoms),
        f"ATOM_ENTITY_CONFLICT: {r['physical_domain_id']} "
        f"{r['label_seq_id']}"
    )

    selected, comp, alt, nc, ties, dup = select_conformer(atoms)

    xyz = {
        name: a["xyz"]
        for name, a in selected.items()
        if name in BACKBONE
    }

    valid_heavy_count = sum(
        a["element"] not in ("H", "D")
        for a in selected.values()
    )

    observed = valid_heavy_count > 0
    ca_available = "CA" in xyz
    frame_available = all(n in xyz for n in ("N", "CA", "C"))
    backbone_complete = all(n in xyz for n in BACKBONE)

    invalid_count = sum(not a["valid"] for a in atoms)

    if not all_count:
        flags.append("NO_ATOM_SITE")
    elif not model_count:
        flags.append("ABSENT_IN_SELECTED_MODEL")
    elif not observed:
        flags.append("NO_VALID_HEAVY_ATOM")

    if invalid_count:
        flags.append("INVALID_OR_ZERO_OCCUPANCY_ATOM_ROWS")

    if ties > 1:
        flags.append("CONFORMER_SELECTION_TIE")

    if dup:
        flags.append("DUPLICATE_COMPATIBLE_ATOM_NAME")

    raw_components = sorted({
        a["component"] for a in atoms
    })

    if len(raw_components) > 1:
        flags.append("MULTIPLE_CHEMICAL_COMPONENTS")

    if any(a["alt"] for a in atoms):
        flags.append("ALTLOC_PRESENT")

    if r["amino_acid"] == "X":
        flags.append("UNKNOWN_SEQUENCE_RESIDUE")

    # Atom-site presence is compared across all deposited models.
    registry_present = truth(r["numbered_atom_site_present"])

    if registry_present != bool(all_count):
        flags.append("ATOM_SITE_PRESENCE_REGISTRY_DISAGREEMENT")

    if not ca_available:
        flags.append("CA_UNAVAILABLE")

    if not frame_available:
        flags.append("FRAME_ATOMS_UNAVAILABLE")

    if not backbone_complete:
        flags.append("BACKBONE_INCOMPLETE")

    metrics = {
        "N_CA": distance(xyz["N"], xyz["CA"])
        if "N" in xyz and "CA" in xyz else None,

        "CA_C": distance(xyz["CA"], xyz["C"])
        if "CA" in xyz and "C" in xyz else None,

        "C_O": distance(xyz["C"], xyz["O"])
        if "C" in xyz and "O" in xyz else None,

        "N_CA_C_ANGLE": angle(
            xyz["N"], xyz["CA"], xyz["C"]
        ) if frame_available else None,
    }

    geometry_bad = []

    for name, value in metrics.items():
        evaluable = (
            value is not None
            or (name == "N_CA_C_ANGLE" and frame_available)
        )

        if evaluable and not in_range(name, value):
            geometry_bad.append(name)
            add_anomaly(r, name, value)

    if geometry_bad:
        flags.append("INTRARESIDUE_GEOMETRY_ANOMALY")

    frame_valid = (
        frame_available
        and all(in_range(name, metrics[name]) for name in (
            "N_CA", "CA_C", "N_CA_C_ANGLE"
        ))
    )

    complete_backbone_valid = (
        backbone_complete
        and frame_valid
        and in_range("C_O", metrics["C_O"])
    )

    result = {
        "physical_domain_id": r["physical_domain_id"],
        "pdb_id": r["pdb_id"],
        "label_asym_id": r["label_asym_id"],
        "entity_id": r["entity_id"],
        "domain_sequence_index": r["domain_sequence_index"],
        "full_sequence_index": r["full_sequence_index"],
        "label_seq_id": r["label_seq_id"],
        "amino_acid": r["amino_acid"],
        "imgt_label": r["imgt_label"],
        "region": r["region"],
        "selected_model": meta["selected_model"],
        "model_count": meta["model_count"],
        "registry_atom_site_present": boolean(registry_present),
        "all_model_atom_row_count": all_count,
        "selected_model_atom_row_count": model_count,
        "invalid_atom_row_count": invalid_count,
        "selected_component": comp,
        "selected_altloc": alt,
        "raw_components_json": js(raw_components),
        "raw_component_alternatives": r["raw_component_alternatives"],
        "conformer_candidate_count": nc,
        "best_rank_tie_count": ties,
        "duplicate_compatible_atom_count": dup,
        "selected_valid_heavy_atom_count": valid_heavy_count,
        "observed": boolean(observed),
        "ca_available": boolean(ca_available),
        "backbone_frame_available": boolean(frame_available),
        "backbone_frame_valid": boolean(frame_valid),
        "backbone_complete": boolean(backbone_complete),
        "complete_backbone_valid": boolean(complete_backbone_valid),
        "n_ca_distance": rounded(metrics["N_CA"]),
        "ca_c_distance": rounded(metrics["CA_C"]),
        "c_o_distance": rounded(metrics["C_O"]),
        "n_ca_c_angle": rounded(metrics["N_CA_C_ANGLE"]),
        "intrarez_geometry_anomaly_count": len(geometry_bad),
        "next_label_seq_id": "",
        "next_peptide_c_n_distance": "",
        "next_ca_ca_distance": "",
        "next_connectivity_status": "DOMAIN_TERMINUS",
        "next_altloc_compatibility": "",
        "structure_error": meta["error"],
        "training_eligible": "FALSE",
        "_xyz": xyz,
        "_flags": flags,
    }

    for name in BACKBONE:
        prefix = name.lower()
        a = selected.get(name)

        result[f"{prefix}_available"] = boolean(a is not None)
        result[f"{prefix}_occupancy"] = (
            rounded(a["occupancy"]) if a else ""
        )
        result[f"{prefix}_atom_site_row_index"] = (
            a["row_index"] if a else ""
        )

        for i, axis in enumerate(("x", "y", "z")):
            result[f"{prefix}_{axis}"] = (
                rounded(a["xyz"][i]) if a else ""
            )

    return result


# --------------------------------------------------
# 6. Sequential backbone connectivity
# --------------------------------------------------


def evaluate_connectivity(rows):
    for a, b in zip(rows, rows[1:]):
        a["next_label_seq_id"] = b["label_seq_id"]

        if int(b["full_sequence_index"]) != \
                int(a["full_sequence_index"]) + 1:

            a["next_connectivity_status"] = "NONADJACENT_SEQUENCE"
            a["_flags"].append("NONADJACENT_SEQUENCE")
            continue

        ax, bx = a["_xyz"], b["_xyz"]

        aa = a["selected_altloc"]
        ba = b["selected_altloc"]

        compatible = not (aa and ba and aa != ba)

        a["next_altloc_compatibility"] = (
            "COMPATIBLE_OR_SHARED"
            if compatible else "DIFFERENT_EXPLICIT_ALTLOC"
        )

        if not compatible:
            a["_flags"].append("CROSS_RESIDUE_ALTLOC_UNCERTAIN")
            a["next_connectivity_status"] = "ALTLOC_UNCERTAIN"
            continue

        cn = (
            distance(ax["C"], bx["N"])
            if "C" in ax and "N" in bx else None
        )

        ca = (
            distance(ax["CA"], bx["CA"])
            if "CA" in ax and "CA" in bx else None
        )

        a["next_peptide_c_n_distance"] = rounded(cn)
        a["next_ca_ca_distance"] = rounded(ca)

        bad = []

        for name, value in (
            ("PEPTIDE_C_N", cn),
            ("SEQUENTIAL_CA_CA", ca),
        ):
            if value is not None and not in_range(name, value):
                bad.append(name)
                add_anomaly(a, name, value, b)

        if bad:
            a["next_connectivity_status"] = "GEOMETRY_ANOMALY"
            a["_flags"].append("INTERRESIDUE_GEOMETRY_ANOMALY")

        elif cn is None or ca is None:
            a["next_connectivity_status"] = "INCOMPLETE_EVIDENCE"

        else:
            a["next_connectivity_status"] = "PASS"


def missing_segments(rows, field):
    segments = []
    current = []

    for r in rows:
        if not truth(r[field]):
            current.append(r)
        elif current:
            segments.append(current)
            current = []

    if current:
        segments.append(current)

    result = []

    for segment in segments:
        start = int(segment[0]["domain_sequence_index"])
        end = int(segment[-1]["domain_sequence_index"])

        location = (
            "ENTIRE_DOMAIN"
            if start == 1 and end == len(rows)
            else "N_TERMINAL"
            if start == 1
            else "C_TERMINAL"
            if end == len(rows)
            else "INTERNAL"
        )

        result.append({
            "start": start,
            "end": end,
            "length": len(segment),
            "location": location,
            "regions": sorted({r["region"] for r in segment}),
            "label_seq_ids": [r["label_seq_id"] for r in segment],
        })

    return result


# --------------------------------------------------
# 7. Domain and region aggregation
# --------------------------------------------------

COVERAGE_FIELDS = (
    "observed",
    "ca_available",
    "backbone_frame_available",
    "backbone_frame_valid",
    "backbone_complete",
    "complete_backbone_valid",
)


def coverage(rows):
    n = len(rows)
    result = {"residue_count": n}

    for field in COVERAGE_FIELDS:
        count = sum(truth(r[field]) for r in rows)
        result[f"{field}_count"] = count
        result[f"{field}_fraction"] = (
            round(count / n, 8) if n else ""
        )

    return result


def aggregate_domain(d, rows, meta):
    cov = coverage(rows)
    flags = set()

    residue_flag_counts = Counter(
        f for r in rows for f in r["_flags"]
    )

    connectivity_counts = Counter(
        r["next_connectivity_status"]
        for r in rows[:-1]
    )

    region_groups = defaultdict(list)

    for r in rows:
        region_groups[r["region"]].append(r)

    missing_cdr_ca = 0
    missing_cdr_frame = 0
    absent_regions = []

    for region in list(REGIONS) + sorted(
        set(region_groups) - set(REGIONS)
    ):
        rr = region_groups[region]
        rcov = coverage(rr)

        if not rr:
            absent_regions.append(region)

        if region.startswith("CDR"):
            missing_cdr_ca += (
                len(rr) - rcov["ca_available_count"]
            )
            missing_cdr_frame += (
                len(rr) - rcov["backbone_frame_valid_count"]
            )

        region_results.append({
            "physical_domain_id": d["physical_domain_id"],
            "pdb_id": d["pdb_id"],
            "label_asym_id": d["label_asym_id"],
            "region": region,
            "region_present_in_numbered_domain": boolean(bool(rr)),
            **rcov,
            "training_eligible": "FALSE",
        })

    ca_segments = missing_segments(rows, "ca_available")
    frame_segments = missing_segments(rows, "backbone_frame_valid")

    if meta["structure_status"] != "PASS":
        flags.add("STRUCTURE_LOAD_ERROR")

    if meta["model_count"] > 1:
        flags.add("MULTIPLE_DEPOSITED_MODELS")

    if cov["ca_available_fraction"] < \
            POLICY["review_ca_coverage_below"]:
        flags.add("LOW_CA_COVERAGE")

    if cov["backbone_frame_valid_fraction"] < \
            POLICY["review_valid_frame_coverage_below"]:
        flags.add("LOW_VALID_FRAME_COVERAGE")

    if missing_cdr_ca:
        flags.add("MISSING_CDR_CA")

    if missing_cdr_frame:
        flags.add("MISSING_OR_INVALID_CDR_FRAME")

    if absent_regions:
        flags.add("ABSENT_NUMBERED_REGION")

    if any(s["location"] == "INTERNAL" for s in ca_segments):
        flags.add("INTERNAL_CA_GAP")

    for f in (
        "CONFORMER_SELECTION_TIE",
        "MULTIPLE_CHEMICAL_COMPONENTS",
        "DUPLICATE_COMPATIBLE_ATOM_NAME",
        "ATOM_SITE_PRESENCE_REGISTRY_DISAGREEMENT",
        "INTRARESIDUE_GEOMETRY_ANOMALY",
        "INTERRESIDUE_GEOMETRY_ANOMALY",
        "CROSS_RESIDUE_ALTLOC_UNCERTAIN",
        "INVALID_OR_ZERO_OCCUPANCY_ATOM_ROWS",
    ):
        if residue_flag_counts[f]:
            flags.add(f)

    if connectivity_counts["INCOMPLETE_EVIDENCE"]:
        flags.add("INCOMPLETE_CONNECTIVITY_EVIDENCE")

    if meta["structure_status"] != "PASS":
        status = "HOLD_STRUCTURE_LOAD_ERROR"

    elif cov["ca_available_count"] == 0:
        status = "HOLD_NO_VALID_CA"

    elif flags:
        status = "STRUCTURAL_REVIEW"

    else:
        status = "STRUCTURAL_PASS_PROVISIONAL"

    return {
        "physical_domain_id": d["physical_domain_id"],
        "pdb_id": d["pdb_id"],
        "label_asym_id": d["label_asym_id"],
        "entity_id": d["entity_id"],
        "domain_start_1based": d["domain_start_1based"],
        "domain_end_1based": d["domain_end_1based"],
        "domain_length": d["domain_length"],
        "domain_sequence": d["domain_sequence"],
        "vhh_identity_status": d["vhh_identity_status"],
        "identity_next_stage_route": d["next_stage_route"],
        "selected_model": meta["selected_model"],
        "model_count": meta["model_count"],
        **cov,
        "missing_cdr_ca_count": missing_cdr_ca,
        "missing_cdr_valid_frame_count": missing_cdr_frame,
        "absent_numbered_regions_json": js(absent_regions),
        "ca_missing_segments_json": js(ca_segments),
        "valid_frame_missing_segments_json": js(frame_segments),
        "internal_ca_gap_count": sum(
            s["location"] == "INTERNAL" for s in ca_segments
        ),
        "intrarez_geometry_anomaly_count": sum(
            r["intrarez_geometry_anomaly_count"] for r in rows
        ),
        "interrez_geometry_anomaly_pair_count":
            connectivity_counts["GEOMETRY_ANOMALY"],
        "connectivity_status_counts_json": js(connectivity_counts),
        "residue_flag_counts_json": js(residue_flag_counts),
        "structural_review_flags_json": js(sorted(flags)),
        "structural_qc_status": status,
        "structure_error": meta["error"],
        "biological_partner_status": "PENDING",
        "training_eligible": "FALSE",
    }


# --------------------------------------------------
# 8. Process all structures
# --------------------------------------------------

total_pdb = len(domains_by_pdb)

for pdb_index, (pdb, dids) in enumerate(
    sorted(domains_by_pdb.items()), 1
):
    target_keys = {
        (r["label_asym_id"], r["label_seq_id"])
        for did in dids
        for r in domain_residues[did]
    }

    try:
        groups, all_counts, model_counts, meta = load_structure(
            pdb, target_keys
        )

    except Exception as exc:
        groups = {}
        all_counts = Counter()
        model_counts = Counter()

        meta = {
            "pdb_id": pdb,
            "structure_content_sha256":
                structures[pdb]["content_sha256"],
            "selected_model": "",
            "model_count": 0,
            "model_ids_json": "[]",
            "atom_site_rows": 0,
            "target_position_count": len(target_keys),
            "structure_status": "HOLD",
            "error": f"{type(exc).__name__}: {exc}",
        }

        print("STRUCTURE_HOLD:", pdb, meta["error"], flush=True)

    structure_results.append(meta)

    for did in dids:
        d = domains[did]
        rows = []

        for r in domain_residues[did]:
            key = (r["label_asym_id"], r["label_seq_id"])

            result = residue_qc(
                r,
                groups.get(key, []),
                all_counts[key],
                model_counts[key],
                meta,
            )

            if meta["structure_status"] != "PASS":
                result["_flags"] = ["STRUCTURE_EVIDENCE_UNAVAILABLE"]

            rows.append(result)

        evaluate_connectivity(rows)

        domain_results.append(
            aggregate_domain(d, rows, meta)
        )

        for r in rows:
            r["residue_review_flags_json"] = js(
                sorted(set(r.pop("_flags")))
            )
            r.pop("_xyz")
            residue_results.append(r)

    if pdb_index % 100 == 0 or pdb_index == total_pdb:
        print(
            f"PROCESSED_STRUCTURES: {pdb_index}/{total_pdb}",
            f"DOMAINS: {len(domain_results)}/{len(domains)}",
            f"RESIDUES: {len(residue_results)}",
            flush=True,
        )

# --------------------------------------------------
# 9. Final consistency validation
# --------------------------------------------------

result_index = unique_index(
    domain_results, "physical_domain_id", "DOMAIN_QC_RESULTS"
)

require(set(result_index) == set(domains),
        "DOMAIN_RESULT_KEY_MISMATCH")

require(
    len(residue_results) ==
    sum(map(len, domain_residues.values())),
    "RESIDUE_RESULT_CARDINALITY_MISMATCH"
)

residue_keys = {
    (r["physical_domain_id"], r["domain_sequence_index"])
    for r in residue_results
}

require(
    len(residue_keys) == len(residue_results),
    "DUPLICATE_RESIDUE_RESULT"
)

residue_by_domain = defaultdict(list)
regions_by_domain = defaultdict(list)

for r in residue_results:
    residue_by_domain[r["physical_domain_id"]].append(r)

    require(
        not truth(r["backbone_frame_valid"])
        or truth(r["backbone_frame_available"]),
        "INVALID_FRAME_MASK_RELATION"
    )

    require(
        not truth(r["backbone_frame_available"])
        or truth(r["ca_available"]),
        "INVALID_CA_MASK_RELATION"
    )

    require(
        not truth(r["complete_backbone_valid"])
        or truth(r["backbone_frame_valid"]),
        "INVALID_BACKBONE_MASK_RELATION"
    )

    require(
        not truth(r["complete_backbone_valid"])
        or truth(r["backbone_complete"]),
        "INVALID_COMPLETE_BACKBONE_RELATION"
    )

    require(not truth(r["training_eligible"]),
            "UNEXPECTED_RESIDUE_APPROVAL")

for r in region_results:
    regions_by_domain[r["physical_domain_id"]].append(r)

for did, d in result_index.items():
    rr = residue_by_domain[did]
    expected = coverage(rr)

    for key, value in expected.items():
        require(d[key] == value,
                f"DOMAIN_AGGREGATION_MISMATCH: {did} {key}")

    for field in COVERAGE_FIELDS:
        require(
            sum(
                r[f"{field}_count"]
                for r in regions_by_domain[did]
            ) == d[f"{field}_count"],
            f"REGION_AGGREGATION_MISMATCH: {did} {field}"
        )

    require(
        d["vhh_identity_status"] ==
        domains[did]["vhh_identity_status"],
        f"IDENTITY_STATUS_MODIFIED: {did}"
    )

    require(not truth(d["training_eligible"]),
            "UNEXPECTED_DOMAIN_APPROVAL")

for path, expected in input_hashes.items():
    require(
        sha256_file(path) == expected,
        f"INPUT_MODIFIED_DURING_EXECUTION: {path}"
    )

print("FINAL_CONSISTENCY_VALIDATION: PASS", flush=True)

# --------------------------------------------------
# 10. Save outputs
# --------------------------------------------------

review = [
    r for r in domain_results
    if r["structural_qc_status"] == "STRUCTURAL_REVIEW"
]

hold = [
    r for r in domain_results
    if r["structural_qc_status"].startswith("HOLD")
]

passed = [
    r for r in domain_results
    if r["structural_qc_status"] == "STRUCTURAL_PASS_PROVISIONAL"
]

require(
    len(review) + len(hold) + len(passed) == len(domains),
    "STRUCTURAL_ROUTING_COUNT_MISMATCH"
)

anomaly_fields = [
    "physical_domain_id", "pdb_id", "label_asym_id",
    "label_seq_id", "domain_sequence_index",
    "partner_label_seq_id", "region", "anomaly_type",
    "value", "lower_bound", "upper_bound",
    "training_eligible",
]

output_files = {}

outputs = [
    ("domain_structural_qc_registry.csv", domain_results, None),
    ("domain_residue_structural_qc.csv.gz", residue_results, None),
    ("domain_region_structural_qc.csv", region_results, None),
    ("domain_geometry_anomalies.csv.gz", anomalies, anomaly_fields),
    ("structure_processing_registry.csv", structure_results, None),
    ("structural_pass_registry.csv", passed, list(domain_results[0])),
    ("structural_review_registry.csv", review, list(domain_results[0])),
    ("structural_hold_registry.csv", hold, list(domain_results[0])),
]

for name, rows, fields in outputs:
    output_files[name] = write_csv(name, rows, fields)

status_counts = Counter(
    d["structural_qc_status"] for d in domain_results
)

flag_counts = Counter(
    flag
    for d in domain_results
    for flag in json.loads(d["structural_review_flags_json"])
)

cross_status = defaultdict(Counter)

for d in domain_results:
    cross_status[d["vhh_identity_status"]][
        d["structural_qc_status"]
    ] += 1

region_summary = {}

for region in REGIONS:
    rr = [r for r in region_results if r["region"] == region]
    total = sum(r["residue_count"] for r in rr)

    region_summary[region] = {
        "residue_count": total,
        "domains_with_region": sum(
            r["residue_count"] > 0 for r in rr
        ),
        **{
            f"{field}_fraction": round(
                sum(r[f"{field}_count"] for r in rr) / total, 8
            ) if total else None
            for field in COVERAGE_FIELDS
        },
    }

coverage_summary = {}

for field in COVERAGE_FIELDS:
    values = sorted(
        d[f"{field}_fraction"] for d in domain_results
    )

    coverage_summary[field] = {
        "min": min(values),
        "median": values[len(values) // 2],
        "max": max(values),
        "mean": sum(values) / len(values),
        "residue_weighted_fraction": (
            sum(d[f"{field}_count"] for d in domain_results)
            / len(residue_results)
        ),
        "complete_domains": sum(v == 1.0 for v in values),
    }

summary = {
    "target_domains": len(domains),
    "target_structures": total_pdb,
    "target_residues": len(residue_results),
    "structure_status_counts": dict(Counter(
        r["structure_status"] for r in structure_results
    )),
    "structural_qc_status_counts": dict(status_counts),
    "structural_review_flag_counts": dict(flag_counts),
    "identity_by_structural_status": {
        k: dict(v) for k, v in cross_status.items()
    },
    "coordinate_coverage_statistics": coverage_summary,
    "region_coverage_statistics": region_summary,
    "geometry_anomaly_counts": dict(Counter(
        r["anomaly_type"] for r in anomalies
    )),
    "connectivity_status_counts": dict(Counter(
        r["next_connectivity_status"]
        for r in residue_results
    )),
    "domains_with_missing_cdr_ca": sum(
        d["missing_cdr_ca_count"] > 0 for d in domain_results
    ),
    "domains_with_missing_or_invalid_cdr_frame": sum(
        d["missing_cdr_valid_frame_count"] > 0
        for d in domain_results
    ),
    "domains_with_internal_ca_gap": sum(
        d["internal_ca_gap_count"] > 0 for d in domain_results
    ),
    "multiple_model_structures": sum(
        r["model_count"] > 1 for r in structure_results
    ),
    "structural_pass_domains": len(passed),
    "structural_review_domains": len(review),
    "structural_hold_domains": len(hold),
    "previous_identity_hold_domains_preserved": 12,
    "policy": POLICY,
    "gemmi_version": gemmi.__version__,
    "final_consistency_validation": "PASS",
    "input_unchanged": True,
    "physical_domains_dropped": 0,
    "target_residues_dropped": 0,
    "domain_boundaries_modified": False,
    "residue_mapping_modified": False,
    "vhh_identity_modified": False,
    "anarcii_numbering_repeated": False,
    "biological_partner_adjudicated": False,
    "antigen_structural_qc_completed": False,
    "training_approved_count": 0,
    "input_hashes": input_hashes,
    "output_files": output_files,
    "elapsed_seconds": round(time.time() - START, 3),
}

with open(
    OUT / "domain_structural_qc_summary.json",
    "w", encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print("\n===== STRUCTURAL HOLD EXAMPLES =====")

for r in hold[:20]:
    print(js({
        "pdb_id": r["pdb_id"],
        "label_asym_id": r["label_asym_id"],
        "physical_domain_id": r["physical_domain_id"],
        "structural_qc_status": r["structural_qc_status"],
        "structure_error": r["structure_error"],
    }))

print("\n===== TARGETED STRUCTURAL QC RESULTS =====")

for r in domain_results:
    if r["pdb_id"] in {
        "10ne", "8xld", "8fis", "8h3m",
        "6ysq", "4gft", "3g9a", "2xv6"
    }:
        keys = [
            "pdb_id", "label_asym_id",
            "physical_domain_id", "domain_length",
            "vhh_identity_status",
            "ca_available_fraction",
            "backbone_frame_valid_fraction",
            "backbone_complete_fraction",
            "missing_cdr_ca_count",
            "intrarez_geometry_anomaly_count",
            "interrez_geometry_anomaly_pair_count",
            "structural_qc_status",
            "structural_review_flags_json",
        ]
        print(js({k: r[k] for k in keys}))

print("\n===== DOMAIN STRUCTURAL QC SUMMARY =====")
print(json.dumps(summary, indent=2, ensure_ascii=False))
print("\nDOMAIN_STRUCTURAL_QC_COMPLETE", flush=True)
