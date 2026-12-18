#!/usr/bin/env python3
"""QC-R2A: independent coordinate and occupancy audit.

Read-only data_curation.
No contact labels, partner confirmation, or eligibility approval.
"""

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data_curation"
QC = ROOT / "experiments/02_nai_qc_revalidation"
INPUT = QC / "outputs/coordinate_qc/01_priority_structure_manifest.csv"
OUT = QC / "outputs/coordinate_qc"
OUT.mkdir(parents=True, exist_ok=True)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def save(name, records, fields):
    path = OUT / name
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)
    print("SAVED", path)


def clean(value):
    return str(value or "").strip()


def existing_path(value):
    value = clean(value)
    if not value:
        return None

    p = Path(value)
    candidates = [p] if p.is_absolute() else [
        ROOT / p,
        SOURCE / p,
    ]

    return next((p for p in candidates if p.is_file()), None)


def read_cif(path):
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def column(cif, key, n=None, default=None):
    value = cif.get(key)

    if value is None:
        if n is None:
            raise KeyError(key)
        return [default] * n

    if not isinstance(value, list):
        value = [value]

    if n is not None and len(value) != n:
        raise ValueError(
            f"{key} has {len(value)} rows, expected {n}"
        )

    return value


targets = list(read_rows(INPUT))
target_ids = {r["pdb_id"].lower() for r in targets}

# Build path candidates from original SAbDab2 provenance.
structure_paths = defaultdict(list)

instance_manifest = (
    SOURCE / "processed/sabdab2/"
    "sabdab2_full_instance_mapping.csv"
)

if instance_manifest.exists():
    for r in read_rows(instance_manifest):
        pdb = clean(r.get("pdb_id")).lower()
        if pdb not in target_ids:
            continue
        path = existing_path(r.get("source_structure_path"))
        if path and path not in structure_paths[pdb]:
            structure_paths[pdb].append(path)


def resolve(pdb):
    candidates = list(structure_paths[pdb])

    for suffix in (".cif", ".cif.gz"):
        candidates.append(
            SOURCE / "raw/deepnano/pdb" / (pdb + suffix)
        )

    for p in candidates:
        if p.is_file():
            return p
    return None


chain_records = []
structure_records = []

for idx, target in enumerate(targets, 1):
    dataset = target["dataset"]
    pdb = target["pdb_id"].lower()
    priority = target["priority"]

    record = {
        "dataset": dataset,
        "pdb_id": pdb,
        "priority": priority,
        "reasons": target["reasons"],
        "structure_path": "",
        "status": "NOT_ASSESSED",
        "first_model": "",
        "chain_count": 0,
        "error": "",
        "training_labels_approved": "FALSE",
    }

    try:
        path = resolve(pdb)
        if path is None:
            raise FileNotFoundError(
                f"No local mmCIF found for {pdb}"
            )

        record["structure_path"] = str(path)

        cif = read_cif(path)

        chains = column(cif, "_atom_site.label_asym_id")
        n = len(chains)

        seqids = column(cif, "_atom_site.label_seq_id", n)
        elements = column(cif, "_atom_site.type_symbol", n)
        xs = column(cif, "_atom_site.Cartn_x", n)
        ys = column(cif, "_atom_site.Cartn_y", n)
        zs = column(cif, "_atom_site.Cartn_z", n)

        models = column(
            cif, "_atom_site.pdbx_PDB_model_num", n, "1"
        )
        altlocs = column(
            cif, "_atom_site.label_alt_id", n, "."
        )
        occupancies = column(
            cif, "_atom_site.occupancy", n, "?"
        )
        auths = column(
            cif, "_atom_site.auth_asym_id", n, "?"
        )

        first_model = next(
            (
                clean(v) for v in models
                if clean(v) not in ("", ".", "?")
            ),
            "1",
        )

        counts = defaultdict(Counter)
        residues = defaultdict(lambda: defaultdict(set))
        auth_mapping = defaultdict(Counter)

        for i in range(n):
            if clean(models[i]) != first_model:
                continue

            chain = clean(chains[i])
            seq = clean(seqids[i])

            # Only polymer-like atom_site records.
            # This is not a biological protein-role assertion.
            try:
                seq = str(int(seq))
            except (ValueError, TypeError):
                continue

            if clean(elements[i]).upper() in ("H", "D"):
                continue

            c = counts[chain]
            c["heavy_atom_rows"] += 1
            residues[chain]["all"].add(seq)
            auth_mapping[chain][clean(auths[i])] += 1

            if clean(altlocs[i]) not in ("", ".", "?", "A"):
                c["excluded_altloc"] += 1
                continue

            c["primary_altloc_atoms"] += 1

            try:
                xyz = (
                    float(xs[i]),
                    float(ys[i]),
                    float(zs[i]),
                )
            except (ValueError, TypeError):
                c["invalid_xyz"] += 1
                continue

            if not all(math.isfinite(v) for v in xyz):
                c["invalid_xyz"] += 1
                continue

            c["finite_xyz_atoms"] += 1
            residues[chain]["finite_xyz"].add(seq)

            try:
                occ = float(occupancies[i])
            except (ValueError, TypeError):
                c["unknown_occupancy"] += 1
                continue

            if not math.isfinite(occ):
                c["unknown_occupancy"] += 1
            elif occ > 0:
                c["positive_occupancy"] += 1
                c["legacy_strict_atoms"] += 1
                residues[chain]["legacy_strict"].add(seq)
            elif occ == 0:
                c["zero_occupancy"] += 1
            else:
                c["negative_occupancy"] += 1

        for chain in sorted(counts):
            c = counts[chain]

            positive = c["positive_occupancy"]
            zero = c["zero_occupancy"]
            negative = c["negative_occupancy"]
            unknown = c["unknown_occupancy"]
            finite = c["finite_xyz_atoms"]

            if finite == 0:
                occupancy_status = "NO_FINITE_XYZ"
            elif unknown:
                occupancy_status = "OCCUPANCY_UNKNOWN"
            elif negative:
                occupancy_status = "NEGATIVE_OCCUPANCY_REVIEW"
            elif zero == finite:
                occupancy_status = "OCCUPANCY_ALL_ZERO"
            elif zero:
                occupancy_status = "OCCUPANCY_MIXED"
            else:
                occupancy_status = "OCCUPANCY_POSITIVE"

            chain_records.append({
                "dataset": dataset,
                "pdb_id": pdb,
                "priority": priority,
                "label_chain": chain,
                "auth_chains_json": json.dumps(
                    dict(auth_mapping[chain]), sort_keys=True
                ),
                "first_model": first_model,
                "heavy_atom_rows": c["heavy_atom_rows"],
                "primary_altloc_atoms":
                    c["primary_altloc_atoms"],
                "excluded_altloc_atoms":
                    c["excluded_altloc"],
                "finite_xyz_atoms": finite,
                "invalid_xyz_atoms": c["invalid_xyz"],
                "positive_occupancy_atoms": positive,
                "zero_occupancy_atoms": zero,
                "negative_occupancy_atoms": negative,
                "unknown_occupancy_atoms": unknown,
                "legacy_strict_atoms":
                    c["legacy_strict_atoms"],
                "all_residues": len(residues[chain]["all"]),
                "finite_xyz_residues":
                    len(residues[chain]["finite_xyz"]),
                "legacy_strict_residues":
                    len(residues[chain]["legacy_strict"]),
                "occupancy_status": occupancy_status,
                "coordinate_qc_status":
                    "COORDINATE_DIAGNOSTIC_COMPLETE",
                "labels_approved": "FALSE",
            })

        record["first_model"] = first_model
        record["chain_count"] = len(counts)
        record["status"] = "COORDINATE_DIAGNOSTIC_COMPLETE"

    except Exception as exc:
        record["status"] = "ERROR"
        record["error"] = (
            type(exc).__name__ + ": " + str(exc)
        )

    structure_records.append(record)

    print(
        f"[{idx}/{len(targets)}]",
        dataset, pdb,
        record["status"],
        "chains:", record["chain_count"],
        "error:", record["error"],
        flush=True,
    )


save(
    "02_priority_structure_coordinate_qc.csv",
    structure_records,
    [
        "dataset", "pdb_id", "priority",
        "reasons", "structure_path",
        "status", "first_model", "chain_count",
        "error", "training_labels_approved",
    ],
)

save(
    "03_priority_chain_coordinate_qc.csv",
    chain_records,
    [
        "dataset", "pdb_id", "priority",
        "label_chain", "auth_chains_json",
        "first_model", "heavy_atom_rows",
        "primary_altloc_atoms",
        "excluded_altloc_atoms",
        "finite_xyz_atoms", "invalid_xyz_atoms",
        "positive_occupancy_atoms",
        "zero_occupancy_atoms",
        "negative_occupancy_atoms",
        "unknown_occupancy_atoms",
        "legacy_strict_atoms",
        "all_residues", "finite_xyz_residues",
        "legacy_strict_residues",
        "occupancy_status",
        "coordinate_qc_status", "labels_approved",
    ],
)

summary = {
    "dataset_pdb_targets": len(structure_records),
    "structure_status_counts": dict(Counter(
        r["status"] for r in structure_records
    )),
    "audited_chain_records": len(chain_records),
    "occupancy_status_counts": dict(Counter(
        r["occupancy_status"] for r in chain_records
    )),
    "no_label_approval": True,
}

(OUT / "04_priority_coordinate_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\n===== QC-R2A COORDINATE SUMMARY =====")
print(json.dumps(summary, indent=2, ensure_ascii=False))
