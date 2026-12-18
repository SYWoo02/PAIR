#!/usr/bin/env python3

import os
import csv
import gzip
import json
import math
import time
import hashlib
import subprocess

from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby

import gemmi
import numpy as np


# ============================================================
# 0. Configuration
# ============================================================

START = time.time()

QC = Path(os.environ["QC"])
MON = Path(os.environ["MON_LIB"])
OUT = Path(os.environ["REF_QC"])

OUT.mkdir(parents=True, exist_ok=True)

COMMIT = "0af022bf6f7c401d59c7bf106e6709fc5f57c3d4"

EXPECTED_DOMAINS = 3457
EXPECTED_RESIDUES = 423471

STANDARD = set("""
ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE
LEU LYS MET PHE PRO SER THR TRP TYR VAL
""".split())

REGIONS = (
    "FR1", "CDR1", "FR2", "CDR2",
    "FR3", "CDR3", "FR4"
)

INPUTS = {
    QC / "domain_residue_structural_qc.csv.gz":
        "7dde53f26cff186a0a910177a734419f91f73b5359398ce75b95d33a09983ea7",

    QC / "domain_structural_qc_registry.csv":
        "8c99ba8e517b08b5e5139991c41d55c16b461374aeac33190f84b4d4ae1a6318",

    QC / "domain_geometry_anomalies.csv.gz":
        "28c993ab6a67687cf43d1e3233fe29104adc2c69c8a2c54b6524a0874998b910",

    QC / "domain_region_structural_qc.csv":
        "ff998762ad53879fa13495704e966503a3d1b133f77e60048ba1294f3344aac5",

    QC / "domain_structural_qc_summary.json":
        "667fb442521ba050e2bc7f0afd04d19ca41b200363df6df78e8daee3b5a3fccb",

    MON / "a/ALA.cif":
        "5ebdeb4b6dc8c3b24af5a2cecc106066c2306913623c3b2ff275aca5c77a9500",

    MON / "g/GLY.cif":
        "f58787369bcdfef451870724f8a60734d8a6f7fa115d07f6905a82f8de8e56b9",

    MON / "p/PRO.cif":
        "1f25a8aad297357274cbd1dda5a756499d647773f54923abb06d7faa78ead689",

    MON / "m/MSE.cif":
        "64866c96912c0947c53d4e481f724df628c4885ca441d4a4a89e26fb515e643f",

    MON / "links_and_mods.cif":
        "2faa6e319a63444ba63b2f0d50222d0b978069ed13ca5efab217c28001324bb1",
}

REFERENCE_HASHES = {}
REFERENCES = {}
REFERENCE_ISSUES = Counter()
OUTPUT_FILES = {}


# ============================================================
# 1. Utilities and integrity validation
# ============================================================

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def git(*args):
    return subprocess.check_output(
        ["git", "-C", str(MON), *args],
        text=True
    ).strip()


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def truth(value):
    return str(value).upper() == "TRUE"


def cif_text(value):
    return gemmi.cif.as_string(str(value))


def json_text(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True
    )


def read_csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open

    with opener(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def verify_inputs():
    for path, expected in INPUTS.items():
        require(path.is_file(), f"MISSING INPUT: {path}")

        actual = sha256(path)

        require(
            actual == expected,
            f"INPUT HASH MISMATCH: {path}"
        )

        print("HASH PASS", path.name)


def verify_repository():
    require(
        git("rev-parse", "HEAD") == COMMIT,
        "REFERENCE COMMIT MISMATCH"
    )

    require(
        git("status", "--porcelain") == "",
        "REFERENCE WORKTREE IS NOT CLEAN"
    )


print("=== V3-03B REFERENCE GEOMETRY VALIDATION ===")
print("DATASET_PURPOSE: NAI_FINE_TUNING_AND_EVALUATION")
print("PRETRAINING_DATASET: PPIRef50K")

verify_inputs()
verify_repository()

require(
    gemmi.__version__ == "0.7.5",
    "UNEXPECTED GEMMI VERSION"
)

print("INPUT_INTEGRITY: PASS")


# ============================================================
# 2. Reference extraction
# ============================================================

def register_reference(
    ref_id, geometry, component, atoms,
    mean, sd, path, block, category
):
    mean = number(mean)
    sd = number(sd)

    if mean is None or sd is None or sd <= 0:
        return None

    if geometry == "N_CA_C_ANGLE":
        if not 0 < mean < 180:
            return None
    else:
        if not 0 < mean < 3:
            return None

    path = Path(path)

    if path not in REFERENCE_HASHES:
        REFERENCE_HASHES[path] = sha256(path)

    record = {
        "reference_id": ref_id,
        "geometry_type": geometry,
        "chemical_component_or_link": component,
        "atom_names": "|".join(atoms),
        "reference_mean": mean,
        "reference_sd": sd,
        "unit": (
            "degree"
            if geometry == "N_CA_C_ANGLE"
            else "angstrom"
        ),
        "reference_file": str(path.relative_to(MON)),
        "reference_file_sha256": REFERENCE_HASHES[path],
        "cif_block": block,
        "cif_category": category,
        "reference_commit": COMMIT,
        "reference_scope": "BASE_DICTIONARY_RESTRAINT",
    }

    if ref_id in REFERENCES:
        require(
            REFERENCES[ref_id] == record,
            f"CONFLICTING REFERENCE: {ref_id}"
        )
    else:
        REFERENCES[ref_id] = record

    return record


INTRA = {
    "N_CA": ("n_ca_distance", ("N", "CA")),
    "CA_C": ("ca_c_distance", ("CA", "C")),
    "C_O": ("c_o_distance", ("C", "O")),
    "N_CA_C_ANGLE": (
        "n_ca_c_angle", ("N", "CA", "C")
    ),
}


@lru_cache(maxsize=None)
def monomer_references(component):
    result = {}

    if not component or not component.isalnum():
        return result

    path = MON / component[0].lower() / f"{component}.cif"

    if not path.is_file():
        REFERENCE_ISSUES["COMPONENT_DICTIONARY_MISSING"] += 1
        return result

    doc = gemmi.cif.read_file(str(path))

    for geometry, (_, atoms) in INTRA.items():

        matches = []

        if len(atoms) == 2:
            category = "_chem_comp_bond."

            tags = [
                "comp_id",
                "atom_id_1",
                "atom_id_2",
                "value_dist",
                "value_dist_esd",
            ]

        else:
            category = "_chem_comp_angle."

            tags = [
                "comp_id",
                "atom_id_1",
                "atom_id_2",
                "atom_id_3",
                "value_angle",
                "value_angle_esd",
            ]

        for block in doc:
            table = block.find(category, tags)

            for row in table:
                values = [cif_text(v) for v in row]

                if values[0].upper() != component:
                    continue

                observed_atoms = tuple(values[1:-2])

                if observed_atoms not in (
                    atoms, atoms[::-1]
                ):
                    continue

                matches.append((
                    values[-2],
                    values[-1],
                    block.name,
                ))

        if len(matches) != 1:
            REFERENCE_ISSUES[
                f"{component}:{geometry}:MATCH_COUNT_{len(matches)}"
            ] += 1
            continue

        mean, sd, block_name = matches[0]

        ref = register_reference(
            f"MONOMER:{component}:{geometry}",
            geometry,
            component,
            atoms,
            mean,
            sd,
            path,
            block_name,
            category,
        )

        if ref is not None:
            result[geometry] = ref

    return result


def peptide_references():
    path = MON / "links_and_mods.cif"
    doc = gemmi.cif.read_file(str(path))

    result = {}

    category = "_chem_link_bond."

    tags = [
        "link_id",
        "atom_1_comp_id",
        "atom_id_1",
        "atom_2_comp_id",
        "atom_id_2",
        "value_dist",
        "value_dist_esd",
    ]

    wanted = {"TRANS", "CIS", "PTRANS", "PCIS"}

    candidates = defaultdict(list)

    for block in doc:
        for row in block.find(category, tags):
            v = [cif_text(x) for x in row]

            link = v[0].upper()

            if link not in wanted:
                continue

            forward = v[1:5] == ["1", "C", "2", "N"]
            reverse = v[1:5] == ["2", "N", "1", "C"]

            if forward or reverse:
                candidates[link].append((
                    v[-2], v[-1], block.name
                ))

    for link in sorted(wanted):
        matches = candidates[link]

        if len(matches) != 1:
            REFERENCE_ISSUES[
                f"LINK:{link}:MATCH_COUNT_{len(matches)}"
            ] += 1
            continue

        mean, sd, block_name = matches[0]

        ref = register_reference(
            f"LINK:{link}:PEPTIDE_C_N",
            "PEPTIDE_C_N",
            link,
            ("C_i", "N_i+1"),
            mean,
            sd,
            path,
            block_name,
            category,
        )

        if ref is not None:
            result[link] = ref

    return result


print("\n=== REFERENCE PARAMETER EXTRACTION ===")

for component in sorted(STANDARD):
    refs = monomer_references(component)

    require(
        set(refs) == set(INTRA),
        f"STANDARD COMPONENT REFERENCE INCOMPLETE: {component}"
    )

PEPTIDE_REFS = peptide_references()

require(
    set(PEPTIDE_REFS) ==
    {"TRANS", "CIS", "PTRANS", "PCIS"},
    "STANDARD PEPTIDE REFERENCE INCOMPLETE"
)

for component in ["ALA", "GLY", "PRO", "MSE"]:
    for geometry, ref in monomer_references(component).items():
        print(
            component,
            geometry,
            ref["reference_mean"],
            ref["reference_sd"]
        )

for link, ref in PEPTIDE_REFS.items():
    print(
        link,
        "PEPTIDE_C_N",
        ref["reference_mean"],
        ref["reference_sd"]
    )

print("STANDARD_REFERENCE_VALIDATION: PASS")


# ============================================================
# 3. Geometry context and peptide classification
# ============================================================

def coordinate(row, atom):
    xyz = [
        number(row.get(f"{atom}_{axis}"))
        for axis in ("x", "y", "z")
    ]

    if any(x is None for x in xyz):
        return None

    return np.asarray(xyz, dtype=float)


def omega_angle(left, right):
    points = [
        coordinate(left, "ca"),
        coordinate(left, "c"),
        coordinate(right, "n"),
        coordinate(right, "ca"),
    ]

    if any(p is None for p in points):
        return None

    p0, p1, p2, p3 = points

    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2

    norm = np.linalg.norm(b1)

    if norm < 1e-8:
        return None

    b1 = b1 / norm

    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1

    if min(np.linalg.norm(v), np.linalg.norm(w)) < 1e-8:
        return None

    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)

    return float(np.degrees(np.arctan2(y, x)))


def peptide_context(left, right):

    if right is None:
        return None, None, "DOMAIN_BOUNDARY"

    if (
        left["physical_domain_id"] !=
        right["physical_domain_id"]
    ):
        return None, None, "DOMAIN_BOUNDARY"

    if (
        int(right["label_seq_id"]) !=
        int(left["label_seq_id"]) + 1
    ):
        return None, None, "NONCONSECUTIVE_POLYMER_POSITIONS"

    if left["next_label_seq_id"] != right["label_seq_id"]:
        return None, None, "NEXT_POSITION_MISMATCH"

    if left["selected_model"] != right["selected_model"]:
        return None, None, "MODEL_MISMATCH"

    if (
        left["next_altloc_compatibility"] !=
        "COMPATIBLE_OR_SHARED"
    ):
        return None, None, "ALTLOC_INCOMPATIBLE_OR_UNKNOWN"

    if left["structure_error"] or right["structure_error"]:
        return None, None, "STRUCTURE_ERROR"

    if (
        left["selected_component"] not in STANDARD
        or right["selected_component"] not in STANDARD
    ):
        return None, None, "NONSTANDARD_PEPTIDE_CONTEXT"

    omega = omega_angle(left, right)

    if omega is None:
        return None, None, "OMEGA_NOT_EVALUABLE"

    a = abs(omega)

    # Conservative operational classification.
    # These are not literature-derived outlier thresholds.
    if a <= 30:
        conformation = "CIS"
    elif a >= 150:
        conformation = "TRANS"
    else:
        return None, omega, "TWISTED_PEPTIDE_REVIEW"

    if right["selected_component"] == "PRO":
        conformation = "P" + conformation

    return conformation, omega, ""


# ============================================================
# 4. Output schemas
# ============================================================

MEASUREMENT_FIELDS = [
    "physical_domain_id",
    "pdb_id",
    "label_asym_id",
    "entity_id",
    "domain_sequence_index",
    "label_seq_id",
    "amino_acid",
    "imgt_label",
    "region",
    "selected_model",
    "selected_component",
    "selected_altloc",
    "geometry_type",
    "geometry_family",
    "partner_label_seq_id",
    "partner_region",
    "partner_component",
    "omega_angle",
    "peptide_reference_type",
    "observed_value",
    "reference_id",
    "reference_mean",
    "reference_sd",
    "z_score",
    "abs_z_score",
    "outlier_4sigma",
    "outlier_5sigma",
    "validation_status",
    "not_evaluable_reason",
    "level1_geometry_outlier",
    "level1_connectivity_status",
    "reference_context_status",
    "training_eligible",
]

AGG_FIELDS = [
    "measurement_count",
    "evaluated_count",
    "not_evaluable_count",
    "evaluation_fraction",
    "outlier_4sigma_count",
    "outlier_5sigma_count",
    "outlier_4sigma_fraction",
    "outlier_5sigma_fraction",
    "bond_evaluated_count",
    "angle_evaluated_count",
    "bond_rmsz",
    "angle_rmsz",
    "max_abs_z",
    "level1_outlier_count",
    "level1_outlier_reference_evaluated_count",
    "level1_outlier_and_4sigma_count",
    "level1_outlier_and_5sigma_count",
    "additional_4sigma_count",
    "additional_5sigma_count",
    "not_evaluable_reasons_json",
]


class Aggregate:

    def __init__(self):
        self.total = 0
        self.n = 0
        self.n4 = 0
        self.n5 = 0
        self.bond_n = 0
        self.angle_n = 0
        self.bond_z2 = 0.0
        self.angle_z2 = 0.0
        self.max_abs = None
        self.l1 = 0
        self.l1_eval = 0
        self.l1_n4 = 0
        self.l1_n5 = 0
        self.extra4 = 0
        self.extra5 = 0
        self.reasons = Counter()

    def add(self, row):
        self.total += 1

        l1 = truth(row["level1_geometry_outlier"])
        self.l1 += int(l1)

        z = number(row["z_score"])

        if z is None:
            self.reasons[row["not_evaluable_reason"]] += 1
            return

        self.n += 1
        a = abs(z)

        o4 = a > 4
        o5 = a > 5

        self.n4 += int(o4)
        self.n5 += int(o5)

        if l1:
            self.l1_eval += 1
            self.l1_n4 += int(o4)
            self.l1_n5 += int(o5)
        else:
            self.extra4 += int(o4)
            self.extra5 += int(o5)

        if row["geometry_family"] == "ANGLE":
            self.angle_n += 1
            self.angle_z2 += z * z
        else:
            self.bond_n += 1
            self.bond_z2 += z * z

        if self.max_abs is None or a > self.max_abs:
            self.max_abs = a

    def result(self):
        def ratio(a, b):
            return a / b if b else None

        return {
            "measurement_count": self.total,
            "evaluated_count": self.n,
            "not_evaluable_count": self.total - self.n,
            "evaluation_fraction": ratio(self.n, self.total),
            "outlier_4sigma_count": self.n4,
            "outlier_5sigma_count": self.n5,
            "outlier_4sigma_fraction": ratio(self.n4, self.n),
            "outlier_5sigma_fraction": ratio(self.n5, self.n),
            "bond_evaluated_count": self.bond_n,
            "angle_evaluated_count": self.angle_n,
            "bond_rmsz": (
                math.sqrt(self.bond_z2 / self.bond_n)
                if self.bond_n else None
            ),
            "angle_rmsz": (
                math.sqrt(self.angle_z2 / self.angle_n)
                if self.angle_n else None
            ),
            "max_abs_z": self.max_abs,
            "level1_outlier_count": self.l1,
            "level1_outlier_reference_evaluated_count":
                self.l1_eval,
            "level1_outlier_and_4sigma_count": self.l1_n4,
            "level1_outlier_and_5sigma_count": self.l1_n5,
            "additional_4sigma_count": self.extra4,
            "additional_5sigma_count": self.extra5,
            "not_evaluable_reasons_json":
                json_text(dict(self.reasons)),
        }


# ============================================================
# 5. Load Level 1 evidence
# ============================================================

domains = {}

for row in read_csv(
    QC / "domain_structural_qc_registry.csv"
):
    did = row["physical_domain_id"]

    require(did not in domains, f"DUPLICATE DOMAIN: {did}")
    domains[did] = row

require(
    len(domains) == EXPECTED_DOMAINS,
    "DOMAIN COUNT MISMATCH"
)

L1_ALIASES = {
    "N_CA": "N_CA",
    "N_CA_DISTANCE": "N_CA",
    "CA_C": "CA_C",
    "CA_C_DISTANCE": "CA_C",
    "C_O": "C_O",
    "C_O_DISTANCE": "C_O",
    "N_CA_C": "N_CA_C_ANGLE",
    "N_CA_C_ANGLE": "N_CA_C_ANGLE",
    "PEPTIDE_C_N": "PEPTIDE_C_N",
}

l1_keys = set()
l1_types = Counter()
l1_unmapped = Counter()

for row in read_csv(
    QC / "domain_geometry_anomalies.csv.gz"
):
    kind = row["anomaly_type"]

    l1_types[kind] += 1

    geometry = L1_ALIASES.get(kind)

    if geometry is None:
        l1_unmapped[kind] += 1
        continue

    l1_keys.add((
        row["physical_domain_id"],
        row["label_seq_id"],
        geometry,
    ))

print("LEVEL1_ANOMALY_TYPES:", dict(l1_types))
print("LEVEL1_UNMAPPED_TYPES:", dict(l1_unmapped))


# ============================================================
# 6. Individual measurement validation
# ============================================================

def measurement(
    row, geometry, value, ref,
    reason="", partner=None,
    omega=None, link=None
):
    value = number(value)

    result = {
        k: row[k]
        for k in [
            "physical_domain_id",
            "pdb_id",
            "label_asym_id",
            "entity_id",
            "domain_sequence_index",
            "label_seq_id",
            "amino_acid",
            "imgt_label",
            "region",
            "selected_model",
            "selected_component",
            "selected_altloc",
        ]
    }

    key = (
        row["physical_domain_id"],
        row["label_seq_id"],
        geometry,
    )

    result.update({
        "geometry_type": geometry,
        "geometry_family": (
            "ANGLE"
            if geometry == "N_CA_C_ANGLE"
            else "BOND"
        ),
        "partner_label_seq_id": (
            partner["label_seq_id"] if partner else ""
        ),
        "partner_region": (
            partner["region"] if partner else ""
        ),
        "partner_component": (
            partner["selected_component"] if partner else ""
        ),
        "omega_angle": omega,
        "peptide_reference_type": link,
        "observed_value": value,
        "reference_id": ref["reference_id"] if ref else "",
        "reference_mean": ref["reference_mean"] if ref else None,
        "reference_sd": ref["reference_sd"] if ref else None,
        "z_score": None,
        "abs_z_score": None,
        "outlier_4sigma": "",
        "outlier_5sigma": "",
        "validation_status": "NOT_EVALUABLE",
        "not_evaluable_reason": "",
        "level1_geometry_outlier": str(key in l1_keys).upper(),
        "level1_connectivity_status":
            row["next_connectivity_status"]
            if geometry == "PEPTIDE_C_N" else "",
        "reference_context_status":
            "BASE_DICTIONARY_CONTEXT_PROVISIONAL",
        "training_eligible": "FALSE",
    })

    if row["structure_error"]:
        reason = "STRUCTURE_ERROR"
    elif value is None and not reason:
        reason = "MISSING_OR_INVALID_MEASUREMENT"
    elif ref is None and not reason:
        reason = "REFERENCE_NOT_AVAILABLE"

    if reason:
        result["not_evaluable_reason"] = reason
        return result

    z = (
        value - ref["reference_mean"]
    ) / ref["reference_sd"]

    require(math.isfinite(z), "NONFINITE Z-SCORE")

    a = abs(z)

    result.update({
        "z_score": z,
        "abs_z_score": a,
        "outlier_4sigma": str(a > 4).upper(),
        "outlier_5sigma": str(a > 5).upper(),
        "validation_status": (
            "OUTLIER_5SIGMA"
            if a > 5 else
            "OUTLIER_4SIGMA"
            if a > 4 else
            "WITHIN_4SIGMA"
        ),
    })

    return result


# ============================================================
# 7. Streaming validation and aggregation
# ============================================================

global_agg = Aggregate()
geometry_agg = defaultdict(Aggregate)
region_agg = defaultdict(Aggregate)
component_agg = defaultdict(Aggregate)

domain_results = []
region_results = []

seen_domains = set()
seen_l1_keys = set()

status_counts = Counter()
component_counts = Counter()
peptide_context_counts = Counter()
region_crossing_counts = Counter()

residue_count = 0
outlier_count = 0
review_count = 0
measurement_count = 0

print("\n=== RESIDUE GEOMETRY VALIDATION ===")

with (
    gzip.open(
        OUT / "residue_geometry_validation.csv.gz",
        "wt", newline=""
    ) as f_all,

    gzip.open(
        OUT / "geometry_outlier_registry.csv.gz",
        "wt", newline=""
    ) as f_out,

    gzip.open(
        OUT / "geometry_reference_review.csv.gz",
        "wt", newline=""
    ) as f_review,

    gzip.open(
        OUT / "residue_geometry_summary.csv.gz",
        "wt", newline=""
    ) as f_res
):

    all_writer = csv.DictWriter(
        f_all, fieldnames=MEASUREMENT_FIELDS
    )

    out_writer = csv.DictWriter(
        f_out, fieldnames=MEASUREMENT_FIELDS
    )

    review_writer = csv.DictWriter(
        f_review, fieldnames=MEASUREMENT_FIELDS
    )

    res_fields = [
        "physical_domain_id",
        "pdb_id",
        "label_asym_id",
        "label_seq_id",
        "domain_sequence_index",
        "imgt_label",
        "region",
        "selected_component",
    ] + AGG_FIELDS + ["training_eligible"]

    res_writer = csv.DictWriter(
        f_res, fieldnames=res_fields
    )

    for writer in (
        all_writer, out_writer, review_writer, res_writer
    ):
        writer.writeheader()

    source = read_csv(
        QC / "domain_residue_structural_qc.csv.gz"
    )

    for did, group in groupby(
        source,
        key=lambda r: r["physical_domain_id"]
    ):

        require(
            did not in seen_domains,
            f"NONCONTIGUOUS DOMAIN GROUP: {did}"
        )

        require(did in domains, f"UNKNOWN DOMAIN: {did}")

        seen_domains.add(did)

        rows = list(group)
        domain = domains[did]

        require(
            len(rows) == int(domain["residue_count"]),
            f"DOMAIN RESIDUE COUNT MISMATCH: {did}"
        )

        require(
            "".join(r["amino_acid"] for r in rows) ==
            domain["domain_sequence"],
            f"DOMAIN SEQUENCE MISMATCH: {did}"
        )

        require(
            [int(r["domain_sequence_index"]) for r in rows]
            == list(range(1, len(rows) + 1)),
            f"DOMAIN INDEX MISMATCH: {did}"
        )

        require(
            len({r["label_seq_id"] for r in rows}) == len(rows),
            f"DUPLICATE POLYMER POSITION: {did}"
        )

        d_agg = Aggregate()
        local_regions = defaultdict(Aggregate)

        local_region_counts = Counter()
        residues_with_4sigma = 0
        residues_with_5sigma = 0

        for i, row in enumerate(rows):

            require(
                not truth(row["training_eligible"]),
                "UNEXPECTED TRAINING APPROVAL"
            )

            for field in (
                "pdb_id", "label_asym_id", "entity_id",
                "selected_model"
            ):
                require(
                    row[field] == domain[field],
                    f"DOMAIN LINKAGE MISMATCH: {did}:{field}"
                )

            residue_count += 1

            region = row["region"]
            component = row["selected_component"]

            local_region_counts[region] += 1
            component_counts[component] += 1

            refs = monomer_references(component)

            records = []

            for geometry, (field, _) in INTRA.items():

                records.append(
                    measurement(
                        row,
                        geometry,
                        row[field],
                        refs.get(geometry)
                    )
                )

            # Only within-domain peptide measurements.
            # No artificial linkage across domain boundaries.

            if i + 1 < len(rows):

                partner = rows[i + 1]

                link, omega, reason = peptide_context(
                    row, partner
                )

                peptide_context_counts[
                    link if link else reason
                ] += 1

                if region != partner["region"]:
                    region_crossing_counts[
                        f"{region}->{partner['region']}"
                    ] += 1

                records.append(
                    measurement(
                        row,
                        "PEPTIDE_C_N",
                        row["next_peptide_c_n_distance"],
                        PEPTIDE_REFS.get(link),
                        reason=reason,
                        partner=partner,
                        omega=omega,
                        link=link,
                    )
                )

            r_agg = Aggregate()

            for record in records:

                measurement_count += 1

                status = record["validation_status"]
                status_counts[status] += 1

                all_writer.writerow(record)

                if truth(record["level1_geometry_outlier"]):
                    seen_l1_keys.add((
                        did,
                        row["label_seq_id"],
                        record["geometry_type"]
                    ))

                if truth(record["outlier_4sigma"]):
                    out_writer.writerow(record)
                    outlier_count += 1

                if status == "NOT_EVALUABLE":
                    review_writer.writerow(record)
                    review_count += 1

                for agg in (
                    global_agg,
                    d_agg,
                    r_agg,
                    local_regions[region],
                    region_agg[region],
                    geometry_agg[record["geometry_type"]],
                    component_agg[component],
                ):
                    agg.add(record)

            residues_with_4sigma += int(r_agg.n4 > 0)
            residues_with_5sigma += int(r_agg.n5 > 0)

            res_writer.writerow({
                **{
                    k: row[k]
                    for k in res_fields
                    if k in row
                },
                **r_agg.result(),
                "training_eligible": "FALSE",
            })

        domain_results.append({
            "physical_domain_id": did,
            "pdb_id": domain["pdb_id"],
            "label_asym_id": domain["label_asym_id"],
            "vhh_identity_status": domain["vhh_identity_status"],
            "identity_next_stage_route":
                domain["identity_next_stage_route"],
            "level1_structural_qc_status":
                domain["structural_qc_status"],
            "residue_count": len(rows),
            "residues_with_4sigma": residues_with_4sigma,
            "residues_with_5sigma": residues_with_5sigma,
            **d_agg.result(),
            "training_eligible": "FALSE",
        })

        for region in sorted(
            set(REGIONS) | set(local_regions)
        ):
            region_results.append({
                "physical_domain_id": did,
                "pdb_id": domain["pdb_id"],
                "label_asym_id": domain["label_asym_id"],
                "region": region,
                "residue_count": local_region_counts[region],
                **local_regions[region].result(),
                "training_eligible": "FALSE",
            })

        if len(seen_domains) % 250 == 0:
            print(
                "VALIDATED",
                len(seen_domains), "/", EXPECTED_DOMAINS,
                "RESIDUES", residue_count,
                "MEASUREMENTS", measurement_count,
                "OUTLIER_4SIGMA", global_agg.n4,
                "OUTLIER_5SIGMA", global_agg.n5,
                flush=True
            )


# ============================================================
# 8. Final consistency checks
# ============================================================

print("\n=== FINAL CONSISTENCY VALIDATION ===")

require(
    seen_domains == set(domains),
    "DOMAIN COVERAGE MISMATCH"
)

require(
    residue_count == EXPECTED_RESIDUES,
    "TOTAL RESIDUE COUNT MISMATCH"
)

expected_measurements = (
    4 * EXPECTED_RESIDUES
    + EXPECTED_RESIDUES
    - EXPECTED_DOMAINS
)

require(
    measurement_count == expected_measurements,
    "MEASUREMENT COUNT MISMATCH"
)

require(
    global_agg.total == measurement_count,
    "GLOBAL AGGREGATION MISMATCH"
)

require(
    global_agg.n + review_count == measurement_count,
    "EVALUATION STATUS COUNT MISMATCH"
)

require(
    global_agg.n5 <= global_agg.n4 <= global_agg.n,
    "OUTLIER COUNT INCONSISTENCY"
)

require(
    outlier_count == global_agg.n4,
    "OUTLIER REGISTRY COUNT MISMATCH"
)

require(
    sum(d["measurement_count"] for d in domain_results)
    == measurement_count,
    "DOMAIN AGGREGATION MISMATCH"
)

require(
    sum(d["measurement_count"] for d in region_results)
    == measurement_count,
    "REGION AGGREGATION MISMATCH"
)

require(
    sum(d["evaluated_count"] for d in domain_results)
    == global_agg.n,
    "DOMAIN EVALUATED COUNT MISMATCH"
)

require(
    sum(status_counts.values()) == measurement_count,
    "STATUS AGGREGATION MISMATCH"
)

verify_inputs()
verify_repository()

for path, expected in REFERENCE_HASHES.items():
    require(
        sha256(path) == expected,
        f"REFERENCE CHANGED DURING PROCESSING: {path}"
    )

print("FINAL_CONSISTENCY_VALIDATION: PASS")


# ============================================================
# 9. Save aggregate registries
# ============================================================

def save_csv(filename, records):
    require(bool(records), f"EMPTY OUTPUT: {filename}")

    path = OUT / filename

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)

    OUTPUT_FILES[filename] = {
        "rows": len(records),
        "sha256": sha256(path),
    }


save_csv(
    "geometry_reference_registry.csv",
    [REFERENCES[k] for k in sorted(REFERENCES)]
)

save_csv(
    "domain_geometry_validation.csv",
    domain_results
)

save_csv(
    "region_geometry_summary.csv",
    region_results
)

save_csv(
    "global_geometry_type_summary.csv",
    [
        {"geometry_type": k, **v.result()}
        for k, v in sorted(geometry_agg.items())
    ]
)

save_csv(
    "global_region_geometry_summary.csv",
    [
        {"region": k, **v.result()}
        for k, v in sorted(region_agg.items())
    ]
)

save_csv(
    "global_component_geometry_summary.csv",
    [
        {
            "chemical_component": k,
            "residue_count": component_counts[k],
            **v.result()
        }
        for k, v in sorted(component_agg.items())
    ]
)

for filename, count in {
    "residue_geometry_validation.csv.gz": measurement_count,
    "geometry_outlier_registry.csv.gz": outlier_count,
    "geometry_reference_review.csv.gz": review_count,
    "residue_geometry_summary.csv.gz": residue_count,
}.items():

    OUTPUT_FILES[filename] = {
        "rows": count,
        "sha256": sha256(OUT / filename),
    }


# ============================================================
# 10. Final summary
# ============================================================

summary = {
    "stage": "V3-03B",
    "dataset_purpose": "NAI_FINE_TUNING_AND_EVALUATION",
    "pretraining_dataset": "PPIRef50K",
    "reference_library": "CCP4_MONOMER_LIBRARY",
    "reference_commit": COMMIT,
    "gemmi_version": gemmi.__version__,
    "target_domains": EXPECTED_DOMAINS,
    "processed_domains": len(seen_domains),
    "target_residues": EXPECTED_RESIDUES,
    "processed_residues": residue_count,
    "reference_parameter_count": len(REFERENCES),
    "measurement_summary": global_agg.result(),
    "validation_status_counts": dict(status_counts),
    "geometry_type_summary": {
        k: v.result()
        for k, v in geometry_agg.items()
    },
    "region_summary": {
        k: v.result()
        for k, v in region_agg.items()
    },
    "selected_component_counts": dict(component_counts),
    "peptide_context_counts": dict(peptide_context_counts),
    "cross_region_peptide_counts": dict(region_crossing_counts),
    "level1_anomaly_types": dict(l1_types),
    "level1_unmapped_anomaly_types": dict(l1_unmapped),
    "level1_unmatched_measurement_keys": [
        list(k) for k in sorted(l1_keys - seen_l1_keys)
    ],
    "reference_extraction_issues": dict(REFERENCE_ISSUES),
    "domains_with_4sigma_outliers": sum(
        d["outlier_4sigma_count"] > 0
        for d in domain_results
    ),
    "domains_with_5sigma_outliers": sum(
        d["outlier_5sigma_count"] > 0
        for d in domain_results
    ),
    "residues_with_4sigma_outliers": sum(
        d["residues_with_4sigma"]
        for d in domain_results
    ),
    "residues_with_5sigma_outliers": sum(
        d["residues_with_5sigma"]
        for d in domain_results
    ),
    "policy": {
        "reference_scope": "BASE_DICTIONARY_RESTRAINT",
        "outlier_4sigma": "ABS_Z_GT_4",
        "outlier_5sigma": "ABS_Z_GT_5",
        "cis_operational_window": "ABS_OMEGA_LE_30",
        "trans_operational_window": "ABS_OMEGA_GE_150",
        "twisted_peptide_policy": "NOT_EVALUABLE_REVIEW",
        "nonstandard_peptide_policy": "NOT_EVALUABLE_REVIEW",
        "monomer_matching": "EXACT_SELECTED_COMPONENT",
        "reference_sd_interpretation": "DICTIONARY_RESTRAINT_ESD",
        "terminal_and_link_modifications_applied": False,
        "conformation_dependent_library_applied": False,
        "all_conformers_validated": False,
        "peptide_region_attribution": "LEFT_RESIDUE_REGION",
        "peptide_residue_attribution": "LEFT_RESIDUE",
        "rmsz_missing_values": "EXCLUDED_FROM_DENOMINATOR",
        "architecture_specific_filtering": False,
        "full_molprobity_validation": False,
        "reference_context_fully_adjudicated": False,
        "level1_unmapped_types_require_review": True,
    },
    "input_hashes": {
        str(k): v for k, v in INPUTS.items()
    },
    "reference_file_hashes": {
        str(k.relative_to(MON)): v
        for k, v in REFERENCE_HASHES.items()
    },
    "output_files": OUTPUT_FILES,
    "final_consistency_validation": "PASS",
    "input_unchanged": True,
    "physical_domains_dropped": 0,
    "target_residues_dropped": 0,
    "coordinates_modified": False,
    "level1_status_modified": False,
    "binding_labels_modified": False,
    "biological_partner_adjudicated": False,
    "antigen_structural_qc_completed": False,
    "training_approved_count": 0,
    "fine_tuning_eligibility_adjudicated": False,
    "elapsed_seconds": round(time.time() - START, 3),
}

summary_path = OUT / "geometry_validation_summary.json"

with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print("\n=== V3-03B FINAL SUMMARY ===")

for key in [
    "processed_domains",
    "processed_residues",
    "reference_parameter_count",
    "measurement_summary",
    "validation_status_counts",
    "domains_with_4sigma_outliers",
    "domains_with_5sigma_outliers",
    "residues_with_4sigma_outliers",
    "residues_with_5sigma_outliers",
    "peptide_context_counts",
    "reference_extraction_issues",
    "level1_unmapped_anomaly_types",
    "level1_unmatched_measurement_keys",
    "final_consistency_validation",
    "input_unchanged",
    "physical_domains_dropped",
    "target_residues_dropped",
    "training_approved_count",
    "elapsed_seconds",
]:
    print(key.upper(), json_text(summary[key]))

print("\n=== GEOMETRY TYPE SUMMARY ===")

for key, agg in sorted(geometry_agg.items()):
    print(key, json_text(agg.result()))

print("\n=== REGION SUMMARY ===")

for key, agg in sorted(region_agg.items()):
    print(key, json_text(agg.result()))

print("\n=== OUTPUT FILES ===")

for filename, info in OUTPUT_FILES.items():
    print(filename, json_text(info))

print("SUMMARY_SHA256", sha256(summary_path))
print("V3-03B COMPLETE")
