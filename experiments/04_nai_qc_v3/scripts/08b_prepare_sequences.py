#!/usr/bin/env python3

import os
import csv
import gzip
import json
import hashlib
import time

from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(os.environ["ROOT"])
V3 = Path(os.environ["V3"])

SOURCE = (
    V3 / "outputs"
    / "05_interface_extraction_characterization"
    / "run_20261204T160535_2313998"
)

FINAL = (
    V3 / "outputs"
    / "07f_final_eligibility"
    / "run_20261207T152930_362151"
)

OUT = (
    V3 / "outputs"
    / "08b_sequence_inputs"
    / ("run_" + time.strftime("%Y%m%dT%H%M%S")
       + "_" + str(os.getpid()))
)

OUT.mkdir(parents=True, exist_ok=False)

print("OUTPUT_DIR", OUT, flush=True)

AA = set("ACDEFGHIKLMNPQRSTVWYX")

def rows(path):
    opener = (
        gzip.open
        if str(path).endswith(".gz")
        else open
    )

    with opener(path, "rt", newline="") as f:
        yield from csv.DictReader(f)

def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def write_csv(path, records, fields):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(records)

def sequence_id(kind, sequence):
    digest = hashlib.sha256(
        sequence.encode()
    ).hexdigest()

    return f"{kind}_{digest[:24]}"

def write_fasta(path, records):
    with open(path, "w") as f:
        for sid, seq in sorted(records.items()):
            f.write(f">{sid}\n")

            for i in range(0, len(seq), 80):
                f.write(seq[i:i+80] + "\n")

# ==========================================
# 1. Load frozen registries
# ==========================================

label_file = (
    SOURCE / "residue_label_candidates.csv.gz"
)

group_file = (
    SOURCE / "interface_extraction_candidates.csv"
)

pair_file = FINAL / "final_pair_registry.csv"

summary_file = (
    SOURCE / "interface_extraction_summary.json"
)

final_summary = FINAL / "summary.json"

inputs = [
    label_file,
    group_file,
    pair_file,
    summary_file,
    final_summary,
]

input_hashes = {
    str(p): sha(p) for p in inputs
}

require(
    input_hashes[str(summary_file)] ==
    "e7cd797a8d2c8f8e9ca069892c8ff576bda27fd9f52619080d021cc6801fa79d",
    "V3-05 summary hash mismatch"
)

require(
    input_hashes[str(final_summary)] ==
    "9ad08b445ab4ddea37d1b7563903928b8bbcb4e47539008f7903daa3ad805be0",
    "V3-07F summary hash mismatch"
)

prior = json.loads(summary_file.read_text())

for name in [
    label_file.name,
    group_file.name,
]:
    require(
        input_hashes[str(SOURCE / name)]
        == prior["output_hashes"][name],
        f"Frozen input mismatch: {name}"
    )

groups = {
    r["interface_group_id"]: r
    for r in rows(group_file)
}

pairs = {
    r["physical_pair_candidate_id"]: r
    for r in rows(pair_file)
}

require(len(groups) == 5072, "Group count")
require(len(pairs) == 4701, "Pair count")

pool = {
    r["physical_pair_candidate_id"]
    for r in groups.values()
}

require(len(pool) == 4682, "Pool count")
require(pool <= pairs.keys(), "Pair mapping")

print("INPUT_GROUPS", len(groups))
print("INPUT_PAIRS", len(pool))

# ==========================================
# 2. Collect full sequences
# ==========================================

pair_residues = defaultdict(dict)
group_counts = Counter()

for i, r in enumerate(rows(label_file), 1):

    gid = r["interface_group_id"]
    pid = r["physical_pair_candidate_id"]

    require(gid in groups, "Unknown group")

    require(
        groups[gid]["physical_pair_candidate_id"]
        == pid,
        "Group-pair mismatch"
    )

    side = r["side"]
    require(side in {"NB", "AG"}, "Invalid side")

    index = int(r["sequence_index"])
    aa = r["aa"].upper()

    key = (pid, side)

    record = (
        r["label_seq_id"],
        aa,
        r["imgt_label"],
        r["region"],
    )

    previous = pair_residues[key].get(index)

    require(
        previous is None or previous == record,
        f"Sequence disagreement: {pid} {side}"
    )

    pair_residues[key][index] = record
    group_counts[gid] += 1

    if i % 500000 == 0:
        print("READ_RESIDUES", i, flush=True)

require(
    sum(group_counts.values()) == 2778813,
    "Residue row count mismatch"
)

require(
    set(group_counts) == set(groups),
    "Missing group"
)

# ==========================================
# 3. Deduplicate sequence records
# ==========================================

kinds = [
    "NB", "AG",
    "CDR1", "CDR2", "CDR3",
    "CDR_CONCAT"
]

fasta = {k: {} for k in kinds}

mapping = []
holds = []
cdr_positions = {}

def register(kind, sequence):
    if not sequence:
        return ""

    if not set(sequence) <= AA:
        return ""

    sid = sequence_id(kind, sequence)

    require(
        sid not in fasta[kind]
        or fasta[kind][sid] == sequence,
        "Sequence ID collision"
    )

    fasta[kind][sid] = sequence
    return sid

for i, pid in enumerate(sorted(pool), 1):

    pair = pairs[pid]

    row = {
        "physical_pair_candidate_id": pid,
        "pdb_id": pair["pdb_id"],
        "physical_domain_id":
            pair["physical_domain_id"],
        "final_status": pair["final_status"],
        "high_confidence":
            pair["high_confidence"],
        "training_eligible":
            pair["training_eligible"],
    }

    flags = []

    for side in ["NB", "AG"]:

        residues = pair_residues.get(
            (pid, side), {}
        )

        order = sorted(residues)

        seq = "".join(
            residues[q][1] for q in order
        )

        sid = register(side, seq)

        row[f"{side}_sequence_id"] = sid
        row[f"{side}_length"] = len(seq)
        row[f"{side}_unknown_count"] = (
            seq.count("X")
        )

        if not sid:
            flags.append(
                f"{side}_INVALID_SEQUENCE"
            )

        if order != list(
            range(1, len(order) + 1)
        ):
            flags.append(
                f"{side}_NONCONTIGUOUS_INDEX"
            )

        if "X" in seq:
            flags.append(
                f"{side}_UNKNOWN_RESIDUE"
            )

    # CDR sequences from existing IMGT mapping

    nb = pair_residues.get((pid, "NB"), {})
    cdr_sequences = []

    for region in ["CDR1", "CDR2", "CDR3"]:

        selected = [
            (q, nb[q])
            for q in sorted(nb)
            if nb[q][3].upper() == region
        ]

        seq = "".join(
            rec[1] for _, rec in selected
        )

        sid = register(region, seq)

        row[f"{region}_sequence_id"] = sid
        row[f"{region}_length"] = len(seq)

        cdr_sequences.append(seq)

        if not sid:
            flags.append(f"{region}_UNAVAILABLE")

        if "X" in seq:
            flags.append(
                f"{region}_UNKNOWN_RESIDUE"
            )

        for q, rec in selected:
            key = (
                pair["physical_domain_id"],
                q
            )

            value = {
                "physical_domain_id":
                    pair["physical_domain_id"],
                "NB_sequence_id":
                    row["NB_sequence_id"],
                "domain_sequence_index": q,
                "label_seq_id": rec[0],
                "aa": rec[1],
                "imgt_label": rec[2],
                "region": region,
            }

            require(
                key not in cdr_positions
                or cdr_positions[key] == value,
                "CDR mapping disagreement"
            )

            cdr_positions[key] = value

    concat = (
        "".join(cdr_sequences)
        if all(cdr_sequences)
        else ""
    )

    row["CDR_CONCAT_sequence_id"] = register(
        "CDR_CONCAT", concat
    )

    row["CDR_CONCAT_length"] = len(concat)

    row["sequence_flags"] = ";".join(flags)

    mapping.append(row)

    if flags:
        holds.append({
            "physical_pair_candidate_id": pid,
            "flags": ";".join(flags),
        })

    if i % 500 == 0:
        print(
            "PREPARED_PAIRS", i,
            "/", len(pool),
            flush=True
        )

# ==========================================
# 4. Save FASTA and mapping files
# ==========================================

filenames = {
    "NB": "nanobody.fasta",
    "AG": "antigen.fasta",
    "CDR1": "cdr1.fasta",
    "CDR2": "cdr2.fasta",
    "CDR3": "cdr3.fasta",
    "CDR_CONCAT": "cdr_concat.fasta",
}

for kind, name in filenames.items():
    write_fasta(OUT / name, fasta[kind])

write_csv(
    OUT / "sequence_pair_mapping.csv",
    mapping,
    list(mapping[0])
)

write_csv(
    OUT / "sequence_hold_registry.csv",
    holds,
    ["physical_pair_candidate_id", "flags"]
)

write_csv(
    OUT / "cdr_position_registry.csv",
    cdr_positions.values(),
    [
        "physical_domain_id",
        "NB_sequence_id",
        "domain_sequence_index",
        "label_seq_id",
        "aa",
        "imgt_label",
        "region",
    ]
)

require(
    len(mapping) == len(pool),
    "Output pair coverage"
)

require(
    all(sha(Path(p)) == h
        for p, h in input_hashes.items()),
    "Input changed during processing"
)

# ==========================================
# 5. Integrated summary
# ==========================================

summary = {
    "stage": "V3-08B_SEQUENCE_INPUTS",
    "physical_pairs": len(pool),
    "interface_groups": len(groups),
    "residue_rows": sum(group_counts.values()),
    "unique_sequences": {
        k: len(v) for k, v in fasta.items()
    },
    "sequence_flagged_pairs": len(holds),
    "flag_counts": dict(Counter(
        flag
        for r in holds
        for flag in r["flags"].split(";")
    )),
    "pair_status_counts": dict(Counter(
        r["final_status"] for r in mapping
    )),
    "cdr_position_rows": len(cdr_positions),
    "pair_coverage_complete": True,
    "input_integrity_pass": True,
    "training_eligibility_modified": False,
    "split_completed": False,
    "input_hashes": input_hashes,
    "output_hashes": {
        p.name: sha(p)
        for p in OUT.iterdir()
        if p.is_file()
    },
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print(json.dumps(
    {
        k: v for k, v in summary.items()
        if k not in {
            "input_hashes", "output_hashes"
        }
    },
    indent=2
))

print("V3-08B_SEQUENCE_INPUTS_COMPLETE")
