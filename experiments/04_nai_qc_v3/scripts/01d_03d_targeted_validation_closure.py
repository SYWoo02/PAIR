"""Targeted observation summary audit; no freeze or training approval."""

import csv
import gzip
import hashlib
import json
import math
import os
import argparse

from collections import Counter, defaultdict
from pathlib import Path
from io import StringIO
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


# ============================================================
# 1. Validation schema and pinned validator hash
# ============================================================

FIELDS = """
pdb_id
structure_content_sha256
numbered_atom_rows
observation_groups
observed_components
observed_positions
explicit_altloc_groups
finite_coordinate_rows
nonfinite_coordinate_rows
zero_occupancy_rows
partial_occupancy_rows
unit_occupancy_rows
invalid_occupancy_rows
out_of_range_occupancy_rows
groups_with_N_CA_C_O_names
groups_with_duplicate_atom_names
construction_status
training_eligible
""".split()

PIN = (
    "2e0230c11cbc4c1034f49fa03084b96efe4"
    "a61f54d6d952243776bf3559e3ae6"
)


# ============================================================
# 2. Independent validation utilities
# ============================================================

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def rows(cif, prefix, fields):
    cols = [
        cif[prefix + "." + f]
        for f in fields.split()
    ]

    require(
        len({len(c) for c in cols}) == 1,
        "CATEGORY_LENGTH " + prefix,
    )

    return zip(*cols)


def number(s):
    try:
        x = float(s)
        return x if math.isfinite(x) else None

    except (ValueError, TypeError):
        return None


# ============================================================
# 3. Independent observation summary reconstruction
# ============================================================

def reconstruct(cif):

    entities = {
        e
        for e, t in rows(
            cif,
            "_entity_poly",
            "entity_id type",
        )
        if t.lower() == "polypeptide(l)"
    }

    chains = {
        a
        for a, e in rows(
            cif,
            "_struct_asym",
            "id entity_id",
        )
        if e in entities
    }

    groups = defaultdict(Counter)
    counts = Counter()

    atom_fields = """
    label_asym_id
    label_seq_id
    label_comp_id
    pdbx_PDB_model_num
    label_alt_id
    label_atom_id
    Cartn_x
    Cartn_y
    Cartn_z
    occupancy
    """

    for a, p, c, m, l, n, x, y, z, o in rows(
        cif,
        "_atom_site",
        atom_fields,
    ):

        if a not in chains:
            continue

        if not (
            p.isascii()
            and p.isdigit()
            and int(p) > 0
        ):
            continue

        groups[a, p, c, m, l][n] += 1

        counts["numbered_atom_rows"] += 1

        # Coordinate finiteness

        if all(
            number(v) is not None
            for v in (x, y, z)
        ):
            counts["finite_coordinate_rows"] += 1

        else:
            counts["nonfinite_coordinate_rows"] += 1

        # Occupancy classification

        v = number(o)

        if v is None:
            kind = "invalid"

        elif not 0 <= v <= 1:
            kind = "out_of_range"

        elif v == 0:
            kind = "zero"

        elif v == 1:
            kind = "unit"

        else:
            kind = "partial"

        counts[kind + "_occupancy_rows"] += 1

    # Observation group statistics

    counts.update(
        dict(
            observation_groups=len(groups),

            observed_components=len({
                k[:3]
                for k in groups
            }),

            observed_positions=len({
                k[:2]
                for k in groups
            }),

            explicit_altloc_groups=sum(
                k[-1] not in ("", ".", "?")
                for k in groups
            ),

            groups_with_N_CA_C_O_names=sum(
                {"N", "CA", "C", "O"} <= set(v)
                for v in groups.values()
            ),

            groups_with_duplicate_atom_names=sum(
                any(n > 1 for n in v.values())
                for v in groups.values()
            ),
        )
    )

    return {
        k: counts[k]
        for k in FIELDS[2:16]
    }


# ============================================================
# 4. Main validation workflow
# ============================================================


def verified_input_hash(candidate, target):
    """Resolve path aliases without bypassing hash validation."""

    target = Path(target).resolve(strict=True)

    matches = [
        (recorded_path, digest)
        for recorded_path, digest
        in candidate["verified_input_files"].items()
        if Path(recorded_path).resolve(strict=True) == target
    ]

    require(
        len(matches) == 1,
        f"INPUT_PATH_MATCH_COUNT {target}: {len(matches)}",
    )

    recorded_path, expected_hash = matches[0]

    actual_hash = sha(target)

    require(
        actual_hash == expected_hash,
        f"RESOLVED_INPUT_HASH_MISMATCH {target}",
    )

    print(
        "RESOLVED_INPUT_PASS",
        recorded_path,
        "->",
        target,
        flush=True,
    )

    return expected_hash


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--full",
        action="store_true",
    )

    args = ap.parse_args()

    root, v3, reg, chem, aux = [
        Path(os.environ[k])
        for k in (
            "ROOT",
            "V3",
            "REG",
            "CHEM",
            "FULL_AUX",
        )
    ]

    directory = (
        chem / "01d_03c_independent_validation"
    )

    candidate = directory / "full_candidate_v2.json"

    c = load(candidate)

    # --------------------------------------------------------
    # 4A. Previous full validation gate
    # --------------------------------------------------------

    require(
        c["script_sha256"] == PIN
        and c["mode"] == "full"
        and c["validated_count"] == 1930
        and c["new_training_approvals"] == 0
        and c["unresolved_endpoint_semantics"] == [],
        "CANDIDATE_GATE",
    )

    require(
        sha(
            v3 / "scripts"
            / "01d_03c_full_independent_validation.py"
        ) == PIN,
        "VALIDATOR_HASH",
    )

    # Verify previous input file hashes

    for p, h in c["verified_input_files"].items():

        require(
            sha(Path(p)) == h,
            "INPUT_HASH " + p,
        )

    structure_path = (
        reg / "00f_structure_registry.csv"
    )

    summary_path = (
        aux / "structure_observation_summary.csv"
    )

    require(
        verified_input_hash(c, structure_path)
        == (
            "413c2932e8bb05fc51ef797acf78aaf"
            "daf942cc62aac76ae59067e48324a12c2"
        ),
        "STRUCTURE_PIN",
    )

    require(
        verified_input_hash(c, summary_path)
        == (
            "8abfaecb29889eaf33db1765b4ba6a"
            "047cf49ae7660c57e0a892249d8895740f"
        ),
        "SUMMARY_PIN",
    )

    # --------------------------------------------------------
    # 4B. Load and validate registry tables
    # --------------------------------------------------------

    def table(path, schema=None):

        with path.open(newline="") as f:

            r = csv.DictReader(f)

            require(
                schema is None
                or r.fieldnames == schema,
                "SCHEMA " + str(path),
            )

            result = {}

            for row in r:

                p = row["pdb_id"]

                require(
                    p not in result
                    and None not in row
                    and None not in row.values(),
                    "ROW " + p,
                )

                result[p] = row

            return result

    structures = table(structure_path)

    saved = table(
        summary_path,
        FIELDS,
    )

    require(
        len(structures)
        == len(saved)
        == len(c["validated_structures"])
        == 1930
        and set(structures)
        == set(saved)
        == set(c["validated_structures"]),
        "COVERAGE",
    )

    # --------------------------------------------------------
    # 4C. Pilot structure selection and execution gate
    # --------------------------------------------------------

    pilot = load(
        directory / "pilot_candidate_v2.json"
    )

    selected = set(
        pilot["validated_structures"]
    )

    require(
        len(selected) == 15
        and selected <= set(structures)
        and pilot["script_sha256"] == PIN,
        "PILOT_SCOPE",
    )

    script_hash = sha(Path(__file__))

    candidate_hash = sha(candidate)

    gate = (
        directory / "01d_03d_pilot_summary.json"
    )

    if args.full:

        g = load(gate)

        require(
            g["script_sha256"] == script_hash
            and g["candidate_sha256"] == candidate_hash
            and set(g["validated_structures"]) == selected
            and g["observation_summary_validation_pass"]
                is True,
            "PILOT_GATE",
        )

    # --------------------------------------------------------
    # 4D. Independent structure-level reconstruction
    # --------------------------------------------------------

    totals = Counter()
    done = []

    for pdb in sorted(
        structures if args.full else selected
    ):

        s = structures[pdb]

        path = (
            root / s["selected_structure_path"]
        )

        # Detect compression using gzip magic bytes

        with path.open("rb") as f:

            compressed = (
                f.read(2) == b"\x1f\x8b"
            )

        with (
            gzip.open if compressed else open
        )(path, "rb") as f:

            raw = f.read()

        # Validate decompressed structure content

        digest = hashlib.sha256(raw).hexdigest()

        require(
            digest == s["content_sha256"],
            "STRUCTURE_HASH " + pdb,
        )

        # Independent mmCIF reconstruction

        expected = reconstruct(
            MMCIF2Dict(
                StringIO(
                    raw.decode("utf-8")
                )
            )
        )

        del raw

        # Compare all 14 quantitative fields

        for k, v in expected.items():

            require(
                saved[pdb][k] == str(v),
                (
                    f"MISMATCH {pdb} {k} "
                    f"saved={saved[pdb][k]} "
                    f"expected={v}"
                ),
            )

        # Compare the remaining four metadata fields

        metadata = dict(
            pdb_id=pdb,
            structure_content_sha256=digest,
            construction_status="PASS",
            training_eligible="FALSE",
        )

        for k, v in metadata.items():

            require(
                saved[pdb][k] == v,
                "METADATA " + pdb + " " + k,
            )

        totals.update(expected)

        done.append(pdb)

        if len(done) % 100 == 0 or not args.full:

            print(
                "SUMMARY_VALIDATED",
                len(done),
                pdb,
                flush=True,
            )

    # --------------------------------------------------------
    # 4E. Publish validation result
    # --------------------------------------------------------

    result = dict(

        validation_version="V3-01D-3D",

        mode="full" if args.full else "pilot",

        script_sha256=script_hash,

        candidate_sha256=candidate_hash,

        validated_structures=done,

        validated_count=len(done),

        validated_fields=FIELDS,

        totals=dict(totals),

        observation_summary_validation_pass=True,

        unresolved_endpoint_fallback_count=0,

        independent_full_registry_validation_complete=False,

        closure_candidate_ready=args.full,

        new_training_approvals=0,

        limitations=[
            (
                "Same Biopython parser; "
                "pilot-derived field coverage "
                "in prior validator"
            ),
            (
                "Endpoint fallback absent in prior validator; "
                "not a biological identity adjudication"
            ),
        ],
    )

    out = (
        directory / "01d_03d_full_summary.json"
        if args.full
        else gate
    )

    # Exclusive creation: do not overwrite previous results

    with out.open("x") as f:

        json.dump(
            result,
            f,
            indent=2,
        )

    print(
        "TARGETED_VALIDATION_PASS",
        len(done),
        "SUMMARY",
        out,
        "SHA256",
        sha(out),
        flush=True,
    )


if __name__ == "__main__":
    main()
