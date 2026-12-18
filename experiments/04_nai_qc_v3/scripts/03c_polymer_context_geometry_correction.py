#!/usr/bin/env python3

import os
import csv
import gzip
import json
import math
import hashlib
import subprocess
import time

from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache

import gemmi


# ============================================================
# 0. Configuration
# ============================================================

START = time.time()

QC = Path(os.environ["QC"])
MON_LIB = Path(os.environ["MON_LIB"])
OUT = Path(os.environ["CORR"])

OUT.mkdir(parents=True, exist_ok=True)

RESIDUE_FILE = QC / "domain_residue_structural_qc.csv.gz"
DOMAIN_FILE = QC / "domain_structural_qc_registry.csv"
LINK_FILE = MON_LIB / "links_and_mods.cif"

STANDARD = set("""
ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE
LEU LYS MET PHE PRO SER THR TRP TYR VAL
""".split())

GEOMETRIES = {
    "N_CA": ("n_ca_distance", ("N", "CA"), "BOND"),
    "CA_C": ("ca_c_distance", ("CA", "C"), "BOND"),
    "C_O": ("c_o_distance", ("C", "O"), "BOND"),
    "N_CA_C": ("n_ca_c_angle", ("N", "CA", "C"), "ANGLE"),
}

MOD_IDS = (
    "DEL-OXT",
    "DEL-OXT1",
    "DEL-HN1",
    "DEL-HNP",
    "DEL-NMH",
)

REFERENCE_FILES = {}
COUNTS = Counter()
REVIEW_COUNTS = Counter()
TRANSITIONS = Counter()


# ============================================================
# 1. Utilities and input integrity
# ============================================================

def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def register_file(path):
    path = path.resolve(strict=True)
    REFERENCE_FILES[str(path)] = sha256(path)


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def canonical_atoms(atoms):
    atoms = tuple(atoms)
    return min(atoms, atoms[::-1])


def clean(value):
    if value in (None, ".", "?"):
        return ""
    return str(value).strip()


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open

    with opener(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def writer_for(path, fields):
    opener = gzip.open if path.suffix == ".gz" else open

    f = opener(path, "wt", newline="")
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()

    return f, w


# Locate residue registry by schema if its filename differs.
required = {
    "physical_domain_id",
    "label_seq_id",
    "domain_sequence_index",
    "selected_component",
    "next_label_seq_id",
    "next_connectivity_status",
    "next_altloc_compatibility",
    "n_ca_distance",
    "ca_c_distance",
    "c_o_distance",
    "n_ca_c_angle",
}

if not RESIDUE_FILE.exists():
    candidates = []

    for path in QC.glob("*.csv.gz"):
        with gzip.open(path, "rt", newline="") as f:
            header = next(csv.reader(f), [])

        if required.issubset(header):
            candidates.append(path)

    assert len(candidates) == 1, (
        "Residue registry not uniquely identified",
        candidates,
    )

    RESIDUE_FILE = candidates[0]

for path in (RESIDUE_FILE, DOMAIN_FILE, LINK_FILE):
    assert path.is_file(), path
    register_file(path)

commit = subprocess.check_output(
    ["git", "-C", str(MON_LIB), "rev-parse", "HEAD"],
    text=True,
).strip()

print("RESIDUE_REGISTRY:", RESIDUE_FILE)
print("REFERENCE_COMMIT:", commit)
print("GEMMI_VERSION:", gemmi.__version__)


# ============================================================
# 2. Parse CCP4 modification definitions
# ============================================================

link_doc = gemmi.cif.read_file(str(LINK_FILE))

modifications = {}
reference_registry = []

for mod_id in MOD_IDS:

    block = link_doc.find_block("mod_" + mod_id)

    assert block is not None, mod_id

    refs = {}

    definitions = [
        (
            "BOND",
            "_chem_mod_bond.",
            ["atom_id_1", "atom_id_2"],
            "new_value_dist",
            "new_value_dist_esd",
        ),
        (
            "ANGLE",
            "_chem_mod_angle.",
            ["atom_id_1", "atom_id_2", "atom_id_3"],
            "new_value_angle",
            "new_value_angle_esd",
        ),
    ]

    for kind, prefix, atom_tags, mean_tag, esd_tag in definitions:

        tags = [
            "function",
            *atom_tags,
            mean_tag,
            esd_tag,
        ]

        for row in block.find(prefix, tags):

            values = list(row)

            action = values[0]
            atoms = canonical_atoms(values[1:-2])

            mu = number(values[-2])
            sd = number(values[-1])

            key = (kind, atoms)

            if action == "change":

                assert mu is not None, (mod_id, key)
                assert sd is not None and sd > 0, (mod_id, key)
                assert key not in refs, (mod_id, key)

                refs[key] = (mu, sd)

            elif action == "delete":
                refs[key] = None

    modifications[mod_id] = refs


# Confirm the exact target definitions supplied in the log.
expected = [
    ("DEL-OXT", "BOND", ("CA", "C"), 1.526, 0.010),
    ("DEL-OXT", "BOND", ("C", "O"), 1.229, 0.012),
    ("DEL-OXT1", "BOND", ("CA", "C"), 1.526, 0.010),
    ("DEL-OXT1", "BOND", ("C", "O"), 1.232, 0.010),
    ("DEL-HN1", "BOND", ("N", "CA"), 1.453, 0.010),
    ("DEL-HNP", "BOND", ("N", "CA"), 1.459, 0.010),
    ("DEL-HNP", "ANGLE", ("N", "CA", "C"), 113.251, 1.50),
    ("DEL-NMH", "ANGLE", ("N", "CA", "C"), 111.097, 3.00),
]

for mod, kind, atoms, mu, sd in expected:

    actual = modifications[mod][
        (kind, canonical_atoms(atoms))
    ]

    assert actual == (mu, sd), (mod, atoms, actual)

    reference_registry.append({
        "reference_type": "POLYMER_MODIFICATION",
        "reference_id": mod,
        "geometry_type": kind,
        "atoms": "-".join(atoms),
        "mean": mu,
        "esd": sd,
        "reference_file": str(LINK_FILE),
    })


# Verify link-list mapping rather than infer it from names.
link_list = link_doc.find_block("link_list")
assert link_list is not None

link_rules = {}

for row in link_list.find(
    "_chem_link.",
    ["id", "mod_id_1", "mod_id_2"],
):
    link_rules[row[0]] = (clean(row[1]), clean(row[2]))

expected_links = {
    "TRANS": ("DEL-OXT", "DEL-HN1"),
    "CIS": ("DEL-OXT", "DEL-HN1"),
    "PTRANS": ("DEL-OXT", "DEL-HNP"),
    "PCIS": ("DEL-OXT", "DEL-HNP"),
    "NMTRANS": ("DEL-OXT1", "DEL-NMH"),
    "NMCIS": ("DEL-OXT1", "DEL-NMH"),
}

for link_id, expected_rule in expected_links.items():
    assert link_rules.get(link_id) == expected_rule, (
        link_id,
        link_rules.get(link_id),
    )

print("MODIFICATION_REFERENCE_VALIDATION: PASS")
print("LINK_MODIFICATION_MAPPING: PASS")


# ============================================================
# 3. Base monomer references
# ============================================================

@lru_cache(maxsize=None)
def monomer_references(component):

    if not component or not component.isalnum():
        return {}

    path = MON_LIB / component[0].lower() / (
        component + ".cif"
    )

    if not path.is_file():
        return {}

    register_file(path)

    doc = gemmi.cif.read_file(str(path))

    block = doc.find_block("comp_" + component)

    if block is None:
        return {}

    refs = {}

    definitions = [
        (
            "BOND",
            "_chem_comp_bond.",
            ["atom_id_1", "atom_id_2"],
            "value_dist",
            "value_dist_esd",
        ),
        (
            "ANGLE",
            "_chem_comp_angle.",
            ["atom_id_1", "atom_id_2", "atom_id_3"],
            "value_angle",
            "value_angle_esd",
        ),
    ]

    for kind, prefix, atom_tags, mean_tag, esd_tag in definitions:

        for row in block.find(
            prefix,
            [*atom_tags, mean_tag, esd_tag],
        ):

            values = list(row)
            atoms = canonical_atoms(values[:-2])

            mu = number(values[-2])
            sd = number(values[-1])

            if mu is None or sd is None or sd <= 0:
                continue

            key = (kind, atoms)

            if key in refs:
                assert refs[key] == (mu, sd), (
                    component,
                    key,
                )

            refs[key] = (mu, sd)

    for geometry, (_, atoms, kind) in GEOMETRIES.items():

        ref = refs.get((kind, canonical_atoms(atoms)))

        if ref is not None:

            reference_registry.append({
                "reference_type": "BASE_MONOMER",
                "reference_id": component,
                "geometry_type": kind,
                "atoms": "-".join(atoms),
                "mean": ref[0],
                "esd": ref[1],
                "reference_file": str(path),
            })

    return refs


# ============================================================
# 4. Polymer linkage context
# ============================================================

def linkage_context(left, right):

    if left is None or right is None:
        return None, "DOMAIN_BOUNDARY_CONTEXT_UNRESOLVED"

    if (
        left["physical_domain_id"]
        != right["physical_domain_id"]
    ):
        return None, "DOMAIN_BOUNDARY_CONTEXT_UNRESOLVED"

    if (
        left["pdb_id"] != right["pdb_id"]
        or left["label_asym_id"] != right["label_asym_id"]
        or left["selected_model"] != right["selected_model"]
    ):
        return None, "CHAIN_OR_MODEL_MISMATCH"

    left_pos = int(left["label_seq_id"])
    right_pos = int(right["label_seq_id"])

    if right_pos != left_pos + 1:
        return None, "NONCONSECUTIVE_POLYMER_POSITION"

    if clean(left["next_label_seq_id"]) != str(right_pos):
        return None, "NEXT_POSITION_MISMATCH"

    a = clean(left["selected_component"]).upper()
    b = clean(right["selected_component"]).upper()

    if a not in STANDARD or b not in STANDARD:
        return None, "NONSTANDARD_LINKAGE_CONTEXT"

    if (
        left["next_altloc_compatibility"]
        != "COMPATIBLE_OR_SHARED"
    ):
        return None, "ALTLOC_CONTEXT_UNRESOLVED"

    status = left["next_connectivity_status"]

    if status not in {"PASS", "GEOMETRY_ANOMALY"}:
        return None, "LINKAGE_EVIDENCE_INCOMPLETE"

    distance = number(left["next_peptide_c_n_distance"])

    if distance is None:
        return None, "PEPTIDE_DISTANCE_UNAVAILABLE"

    # Conservative context assignment.
    # Do not infer a chemical linkage from an anomalous
    # C-N distance alone.
    if not 1.1 <= distance <= 1.65:
        return None, "PEPTIDE_LINKAGE_GEOMETRY_REVIEW"

    # CIS and TRANS share the same modifications here.
    # This does not assign the actual omega conformation.
    if b == "PRO":
        return link_rules["PTRANS"], "PROLINE_LINK_CONTEXT"

    return link_rules["TRANS"], "STANDARD_LINK_CONTEXT"


# ============================================================
# 5. Geometry correction and paired statistics
# ============================================================

def zscore(value, ref):
    if value is None or ref is None:
        return None

    mu, sd = ref
    return (value - mu) / sd


def outlier(z, threshold):
    return None if z is None else abs(z) > threshold


def format_number(x):
    return "" if x is None else f"{x:.9f}"


def correction_for(base, key, incoming, outgoing):

    if base is None:
        return None, "", "BASE_REFERENCE_UNAVAILABLE"

    # Only standard peptide contexts are applied in this
    # correction layer. Other contexts remain unresolved.
    kind, atoms = key

    if kind == "BOND" and atoms in {
        canonical_atoms(("CA", "C")),
        canonical_atoms(("C", "O")),
    }:
        relevant = outgoing

    else:
        relevant = incoming

    if relevant is None:
        return None, "", "RELEVANT_LINK_CONTEXT_UNRESOLVED"

    if key not in modifications[relevant]:
        return base, relevant, "BASE_REFERENCE_RETAINED"

    corrected = modifications[relevant][key]

    if corrected is None:
        return None, relevant, "REFERENCE_DELETED_BY_MODIFICATION"

    status = (
        "REFERENCE_CHANGED"
        if corrected != base
        else "REFERENCE_NUMERICALLY_UNCHANGED"
    )

    return corrected, relevant, status


def new_stats():
    return {
        "total": 0,
        "base_available": 0,
        "corrected_available": 0,
        "paired_count": 0,
        "changed_reference_count": 0,
        "base_sq_sum": 0.0,
        "corrected_sq_sum": 0.0,
        "base_gt4": 0,
        "corrected_gt4": 0,
        "base_gt5": 0,
        "corrected_gt5": 0,
    }


def update_stats(s, base_z, corr_z, status):

    s["total"] += 1
    s["base_available"] += int(base_z is not None)
    s["corrected_available"] += int(corr_z is not None)

    if status == "REFERENCE_CHANGED":
        s["changed_reference_count"] += 1

    if base_z is None or corr_z is None:
        return

    s["paired_count"] += 1

    s["base_sq_sum"] += base_z ** 2
    s["corrected_sq_sum"] += corr_z ** 2

    for t in (4, 5):
        s[f"base_gt{t}"] += int(abs(base_z) > t)
        s[f"corrected_gt{t}"] += int(abs(corr_z) > t)


domain_stats = defaultdict(new_stats)
region_stats = defaultdict(new_stats)
geometry_stats = defaultdict(new_stats)

fields = [
    "physical_domain_id",
    "pdb_id",
    "label_asym_id",
    "label_seq_id",
    "domain_sequence_index",
    "region",
    "component",
    "geometry",
    "geometry_type",
    "measured_value",
    "incoming_context",
    "outgoing_context",
    "incoming_modification",
    "outgoing_modification",
    "applied_modification",
    "base_mean",
    "base_esd",
    "corrected_mean",
    "corrected_esd",
    "base_z",
    "corrected_z",
    "base_gt4",
    "corrected_gt4",
    "base_gt5",
    "corrected_gt5",
    "correction_status",
    "training_eligible",
]

mf, mw = writer_for(
    OUT / "residue_geometry_correction.csv.gz",
    fields,
)

of, ow = writer_for(
    OUT / "geometry_outlier_comparison.csv.gz",
    fields,
)

rf, rw = writer_for(
    OUT / "geometry_context_review.csv.gz",
    fields,
)

seen_domains = set()


def process_domain(rows):

    if not rows:
        return

    rows.sort(key=lambda r: int(r["domain_sequence_index"]))

    did = rows[0]["physical_domain_id"]

    assert did not in seen_domains, did
    seen_domains.add(did)

    positions = [int(r["label_seq_id"]) for r in rows]

    assert len(positions) == len(set(positions)), did

    assert positions == sorted(positions), did

    COUNTS["domains"] += 1

    links = [
        linkage_context(a, b)
        for a, b in zip(rows, rows[1:])
    ]

    for i, row in enumerate(rows):

        COUNTS["residues"] += 1

        incoming_rule, incoming_status = (
            links[i - 1]
            if i > 0
            else (
                None,
                "DOMAIN_BOUNDARY_CONTEXT_UNRESOLVED",
            )
        )

        outgoing_rule, outgoing_status = (
            links[i]
            if i < len(rows) - 1
            else (
                None,
                "DOMAIN_BOUNDARY_CONTEXT_UNRESOLVED",
            )
        )

        incoming = (
            incoming_rule[1]
            if incoming_rule is not None
            else None
        )

        outgoing = (
            outgoing_rule[0]
            if outgoing_rule is not None
            else None
        )

        component = clean(
            row["selected_component"]
        ).upper()

        refs = monomer_references(component)

        for geometry, (field, atoms, kind) in GEOMETRIES.items():

            COUNTS["measurements"] += 1

            key = (kind, canonical_atoms(atoms))
            value = number(row[field])
            base = refs.get(key)

            corrected, applied, status = correction_for(
                base,
                key,
                incoming,
                outgoing,
            )

            if component not in STANDARD:
                corrected = None
                applied = ""
                status = "NONSTANDARD_COMPONENT_REVIEW"

            if value is None:
                corrected = None
                status = "MEASUREMENT_UNAVAILABLE"

            bz = zscore(value, base)
            cz = zscore(value, corrected)

            COUNTS[status] += 1

            record = {
                "physical_domain_id": did,
                "pdb_id": row["pdb_id"],
                "label_asym_id": row["label_asym_id"],
                "label_seq_id": row["label_seq_id"],
                "domain_sequence_index": row[
                    "domain_sequence_index"
                ],
                "region": row["region"],
                "component": component,
                "geometry": geometry,
                "geometry_type": kind,
                "measured_value": row[field],
                "incoming_context": incoming_status,
                "outgoing_context": outgoing_status,
                "incoming_modification": incoming or "",
                "outgoing_modification": outgoing or "",
                "applied_modification": applied,
                "base_mean": base[0] if base else "",
                "base_esd": base[1] if base else "",
                "corrected_mean": corrected[0] if corrected else "",
                "corrected_esd": corrected[1] if corrected else "",
                "base_z": format_number(bz),
                "corrected_z": format_number(cz),
                "base_gt4": outlier(bz, 4),
                "corrected_gt4": outlier(cz, 4),
                "base_gt5": outlier(bz, 5),
                "corrected_gt5": outlier(cz, 5),
                "correction_status": status,
                "training_eligible": "FALSE",
            }

            mw.writerow(record)

            if cz is None:
                rw.writerow(record)
                REVIEW_COUNTS[status] += 1

            if bz is not None and cz is not None:

                COUNTS["paired_measurements"] += 1

                if abs(bz) > 4 or abs(cz) > 4:
                    ow.writerow(record)

                for threshold in (4, 5):

                    old = abs(bz) > threshold
                    new = abs(cz) > threshold

                    transition = (
                        "RETAINED_OUTLIER" if old and new
                        else "RESOLVED_OUTLIER" if old
                        else "NEW_OUTLIER" if new
                        else "RETAINED_NONOUTLIER"
                    )

                    TRANSITIONS[
                        f"{geometry}|GT{threshold}|{transition}"
                    ] += 1

            update_stats(
                domain_stats[(did, kind)],
                bz, cz, status,
            )

            update_stats(
                region_stats[(row["region"], kind)],
                bz, cz, status,
            )

            update_stats(
                geometry_stats[(geometry, kind)],
                bz, cz, status,
            )

    if COUNTS["domains"] % 250 == 0:
        print(
            "PROCESSED_DOMAINS", COUNTS["domains"],
            "RESIDUES", COUNTS["residues"],
            "PAIRED", COUNTS["paired_measurements"],
            flush=True,
        )


# ============================================================
# 6. Process existing residue geometry registry
# ============================================================

current_id = None
buffer = []

try:

    for row in read_rows(RESIDUE_FILE):

        did = row["physical_domain_id"]

        if current_id is not None and did != current_id:
            process_domain(buffer)
            buffer = []

        current_id = did
        buffer.append(row)

    process_domain(buffer)

finally:
    mf.close()
    of.close()
    rf.close()


# ============================================================
# 7. Domain / region / geometry paired RMSZ
# ============================================================

def export_stats(filename, first_field, stats):

    fields = [
        first_field,
        "geometry_type",
        "total",
        "base_available",
        "corrected_available",
        "paired_count",
        "changed_reference_count",
        "paired_base_rmsz",
        "paired_corrected_rmsz",
        "paired_rmsz_delta",
        "base_gt4",
        "corrected_gt4",
        "base_gt5",
        "corrected_gt5",
        "training_eligible",
    ]

    f, w = writer_for(OUT / filename, fields)

    with f:

        for (identifier, kind), s in sorted(stats.items()):

            n = s["paired_count"]

            old = (
                math.sqrt(s["base_sq_sum"] / n)
                if n else None
            )

            new = (
                math.sqrt(s["corrected_sq_sum"] / n)
                if n else None
            )

            w.writerow({
                first_field: identifier,
                "geometry_type": kind,
                "total": s["total"],
                "base_available": s["base_available"],
                "corrected_available": s["corrected_available"],
                "paired_count": n,
                "changed_reference_count": s[
                    "changed_reference_count"
                ],
                "paired_base_rmsz": format_number(old),
                "paired_corrected_rmsz": format_number(new),
                "paired_rmsz_delta": format_number(
                    new - old if n else None
                ),
                "base_gt4": s["base_gt4"],
                "corrected_gt4": s["corrected_gt4"],
                "base_gt5": s["base_gt5"],
                "corrected_gt5": s["corrected_gt5"],
                "training_eligible": "FALSE",
            })


export_stats(
    "domain_geometry_correction.csv",
    "physical_domain_id",
    domain_stats,
)

export_stats(
    "region_geometry_correction.csv",
    "region",
    region_stats,
)

export_stats(
    "geometry_type_comparison.csv",
    "geometry",
    geometry_stats,
)

f, w = writer_for(
    OUT / "geometry_reference_registry.csv",
    [
        "reference_type",
        "reference_id",
        "geometry_type",
        "atoms",
        "mean",
        "esd",
        "reference_file",
    ],
)

with f:
    w.writerows(reference_registry)


# ============================================================
# 8. Final consistency and integrity validation
# ============================================================

expected_domains = set()
expected_residues = 0

for row in read_rows(DOMAIN_FILE):

    did = row["physical_domain_id"]

    assert did not in expected_domains, did

    expected_domains.add(did)
    expected_residues += int(row["residue_count"])

assert seen_domains == expected_domains, (
    "DOMAIN_SET_MISMATCH",
    len(seen_domains),
    len(expected_domains),
)

assert COUNTS["residues"] == expected_residues

assert COUNTS["measurements"] == (
    COUNTS["residues"] * len(GEOMETRIES)
)

for stats in (domain_stats, region_stats, geometry_stats):

    assert sum(
        s["total"] for s in stats.values()
    ) == COUNTS["measurements"]

    assert sum(
        s["paired_count"] for s in stats.values()
    ) == COUNTS["paired_measurements"]

for path, original_hash in REFERENCE_FILES.items():

    assert sha256(Path(path)) == original_hash, (
        "INPUT_CHANGED",
        path,
    )

print("FINAL_CONSISTENCY: PASS")
print("INPUT_INTEGRITY: PASS")

output_hashes = {
    p.name: sha256(p)
    for p in sorted(OUT.glob("*.csv*"))
}

summary = {
    "stage": "V3-03C",
    "policy": "CONSERVATIVE_POLYMER_CONTEXT_CORRECTION_V1",
    "dataset_role": "NAI_FINE_TUNING_AND_EVALUATION",
    "pretraining_dataset": "PPIRef50K",
    "reference_commit": commit,
    "gemmi_version": gemmi.__version__,
    "counts": dict(COUNTS),
    "review_counts": dict(REVIEW_COUNTS),
    "outlier_transitions": dict(TRANSITIONS),
    "input_and_reference_hashes": REFERENCE_FILES,
    "output_hashes": output_hashes,
    "paired_comparison_only": True,
    "base_reference_recomputed": True,
    "v3_03b_output_directly_compared": False,
    "peptide_c_n_recomputed": False,
    "sequential_ca_ca_recomputed": False,
    "nonstandard_linkage_correction_applied": False,
    "domain_boundary_context_inferred": False,
    "coordinates_modified": False,
    "geometry_measurements_modified": False,
    "residues_removed": 0,
    "domains_removed": 0,
    "training_eligible_count": 0,
    "biological_partner_validated": False,
    "full_molprobity_validation": False,
    "final_consistency_pass": True,
    "input_integrity_pass": True,
    "elapsed_seconds": round(time.time() - START, 3),
}

with open(
    OUT / "geometry_correction_summary.json",
    "w",
) as f:
    json.dump(summary, f, indent=2)

print(json.dumps({
    "counts": dict(COUNTS),
    "review_counts": dict(REVIEW_COUNTS),
    "outlier_transitions": dict(TRANSITIONS),
    "elapsed_seconds": summary["elapsed_seconds"],
}, indent=2))

print("=== V3-03C COMPLETE ===")
