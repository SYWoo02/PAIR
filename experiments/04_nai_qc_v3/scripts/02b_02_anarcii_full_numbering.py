import csv
import json
import hashlib
import os
import time
import traceback

from collections import Counter, defaultdict
from pathlib import Path
from importlib.metadata import version

from anarcii import Anarcii


# ============================================================
# 1. Configuration
# ============================================================

V3 = Path(os.environ["V3"]).resolve()

INPUT = (
    V3 / "outputs/02_chain_vhh_domain"
    / "02a_chain_resolution"
)

OUT = Path(os.environ["NUMBERING"]).resolve()

FASTA = INPUT / "02a_nb_unique_sequences.fasta"
INVENTORY = INPUT / "02a_nb_candidate_chains.csv"
SUMMARY = INPUT / "02a_chain_resolution_summary.json"

EXPECTED_SUMMARY_SHA = (
    "119d7d97316207e3b232d3a1b9c293d8a1"
    "dcde346d4cc38c60230636ff70b039"
)

EXPECTED_SEQUENCES = 1200
EXPECTED_CHAINS = 3456

NCPU = 4

# Pilot-only additional domain search settings.
MIN_REMAINING_LENGTH = 70
MAX_SEARCH_ATTEMPTS = 20

OUT.mkdir(parents=True, exist_ok=True)

print("===== V3-02B-2 ANARCII FULL NUMBERING =====")
print("ANARCII_VERSION:", version("anarcii"))
print("NCPU:", NCPU)
print("OUTPUT:", OUT)


# ============================================================
# 2. Utility functions
# ============================================================

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def sha256_sequence(seq):
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()


def read_fasta(path):
    records = {}
    sid = None
    chunks = []

    def commit():
        if sid is not None:
            require(sid not in records, f"Duplicate FASTA ID: {sid}")
            records[sid] = "".join(chunks).upper()

    with path.open() as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):
                commit()
                sid = line[1:].split()[0]
                chunks = []
            else:
                require(sid is not None, "Invalid FASTA format")
                chunks.append(line)

    commit()
    return records


def write_json(path, obj):
    with path.open("w") as f:
        json.dump(
            obj,
            f,
            indent=2,
            ensure_ascii=False,
            default=str
        )


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(rows)


def imgt_region(pos):
    if 1 <= pos <= 26:
        return "FR1"
    if 27 <= pos <= 38:
        return "CDR1"
    if 39 <= pos <= 55:
        return "FR2"
    if 56 <= pos <= 65:
        return "CDR2"
    if 66 <= pos <= 104:
        return "FR3"
    if 105 <= pos <= 117:
        return "CDR3"
    if 118 <= pos <= 128:
        return "FR4"

    return "UNCLASSIFIED"


# ============================================================
# 3. Input validation
# ============================================================

require(
    version("anarcii") == "2.0.8",
    "Unexpected ANARCII version"
)

require(
    sha256_file(SUMMARY) == EXPECTED_SUMMARY_SHA,
    "Chain resolution summary hash mismatch"
)

input_hashes = {
    str(p): sha256_file(p)
    for p in (FASTA, INVENTORY, SUMMARY)
}

expected_hashes = {
    FASTA: "f9f01d4cc4c90564e293b3bf7a84ba0a395273c69b0e26b4d961714a9de78f20",
    INVENTORY: "bdf08dc555b046108636e9aa459875cc69bc6990383e375631f053b3fd65a1d5",
    SUMMARY: EXPECTED_SUMMARY_SHA,
}

for path, expected in expected_hashes.items():
    require(
        sha256_file(path) == expected,
        f"Input hash mismatch: {path.name}"
    )
    print("HASH_PASS:", path.name)

sequences = read_fasta(FASTA)

with INVENTORY.open(newline="") as f:
    chains = list(csv.DictReader(f))

require(
    len(sequences) == EXPECTED_SEQUENCES,
    "Unexpected unique sequence count"
)

require(
    len(chains) == EXPECTED_CHAINS,
    "Unexpected physical chain count"
)

chain_links = defaultdict(list)
physical_keys = set()

for sid, seq in sequences.items():
    require(
        set(seq) <= set("ACDEFGHIKLMNPQRSTVWYX"),
        f"Unexpected residue alphabet: {sid}"
    )

    require(
        sid == "NB_FULL_" + sha256_sequence(seq),
        f"FASTA sequence hash mismatch: {sid}"
    )

for row in chains:
    sid = row["full_sequence_id"]

    require(sid in sequences, f"Missing FASTA ID: {sid}")

    require(
        row["position_aligned_sequence"] == sequences[sid],
        f"Chain sequence mismatch: {sid}"
    )

    require(
        row["full_sequence_sha256"]
        == sha256_sequence(sequences[sid]),
        f"Inventory sequence hash mismatch: {sid}"
    )

    key = (row["pdb_id"], row["label_asym_id"])

    require(
        key not in physical_keys,
        f"Duplicate physical chain: {key}"
    )

    physical_keys.add(key)
    chain_links[sid].append(row)

require(
    set(chain_links) == set(sequences),
    "FASTA and inventory sequence IDs differ"
)

print("INPUT_VALIDATION: PASS")
print("UNIQUE_SEQUENCES:", len(sequences))
print("PHYSICAL_CHAINS:", len(chains))


# ============================================================
# 4. Targeted pilot selection
# ============================================================

selected = defaultdict(set)

ordered = sorted(
    sequences,
    key=lambda sid: (len(sequences[sid]), sid)
)

normal = [
    sid for sid in ordered
    if 115 <= len(sequences[sid]) <= 135
    and "X" not in sequences[sid]
]

for sid in normal[:5]:
    selected[sid].add("NORMAL_LENGTH")

for sid in ordered[:3]:
    selected[sid].add("SHORTEST")

for sid in ordered[-5:]:
    selected[sid].add("LONGEST")

for sid, seq in sequences.items():
    if "X" in seq:
        selected[sid].add("CONTAINS_X")

special_pdbs = {
    "10ne": "TANDEM_VHH",
    "6ysq": "COMPLEX_CONSTRUCT",
    "4gft": "TERMINAL_DISCREPANCY",
    "5wb2": "TERMINAL_DISCREPANCY",
}

for row in chains:
    pdb = row["pdb_id"].lower()

    if pdb in special_pdbs:
        selected[row["full_sequence_id"]].add(
            special_pdbs[pdb] + ":" + pdb
        )

for sid in sequences:
    selected[sid].add("FULL_NUMBERING")

pilot_ids = sorted(
    selected,
    key=lambda sid: (len(sequences[sid]), sid)
)

selection_rows = []

for sid in pilot_ids:
    seq = sequences[sid]

    selection_rows.append({
        "sequence_id": sid,
        "sequence_length": len(seq),
        "x_count": seq.count("X"),
        "selection_reasons": ";".join(sorted(selected[sid])),
        "physical_chain_count": len(chain_links[sid]),
        "physical_chains_json": json.dumps([
            [r["pdb_id"], r["label_asym_id"]]
            for r in chain_links[sid]
        ]),
        "sequence": seq,
    })

write_csv(
    OUT / "full_selection.csv",
    selection_rows,
    list(selection_rows[0])
)

with (OUT / "full_sequences.fasta").open("w") as f:
    for sid in pilot_ids:
        f.write(f">{sid}\n{sequences[sid]}\n")

print("FULL_UNIQUE_SEQUENCES:", len(pilot_ids))

for row in selection_rows:
    print(
        "SELECTED",
        row["sequence_id"][:24],
        "LENGTH", row["sequence_length"],
        "X", row["x_count"],
        row["selection_reasons"]
    )


# ============================================================
# 5. ANARCII initialization
# ============================================================

print("\n===== MODEL INITIALIZATION =====")

t0 = time.perf_counter()

model = Anarcii(
    seq_type="antibody",
    mode="accuracy",
    cpu=True,
    ncpu=NCPU,
)

init_seconds = time.perf_counter() - t0

print("MODEL_INIT_SECONDS:", round(init_seconds, 3))


# ============================================================
# 6. Numbering and additional domain discovery
# ============================================================

domain_rows = []
residue_rows = []
attempt_rows = []
sequence_rows = []
raw_outputs = []

pilot_start = time.perf_counter()

for idx, sid in enumerate(pilot_ids, start=1):

    seq = sequences[sid]
    started = time.perf_counter()

    # Coordinates are zero-based, half-open internally.
    pending = [(0, len(seq))]
    visited = set()

    candidates = []
    unresolved = []
    attempts = 0

    print(
        f"\n[{idx}/{len(pilot_ids)}]",
        sid[:24],
        "LENGTH:", len(seq),
        "REASONS:", ";".join(sorted(selected[sid])),
        flush=True
    )

    while pending and attempts < MAX_SEARCH_ATTEMPTS:

        left, right = pending.pop(0)

        if (left, right) in visited:
            continue

        visited.add((left, right))

        fragment = seq[left:right]

        if len(fragment) < MIN_REMAINING_LENGTH:
            continue

        attempts += 1

        qid = f"{sid}__{left}_{right}"
        attempt_start = time.perf_counter()

        attempt = {
            "sequence_id": sid,
            "attempt": attempts,
            "query_id": qid,
            "fragment_start_1based": left + 1,
            "fragment_end_1based": right,
            "fragment_length": len(fragment),
            "status": "",
            "chain_type": "",
            "score": "",
            "error": "",
        }

        try:
            result = model.number([(qid, fragment)])

            raw_outputs.append({
                "sequence_id": sid,
                "query_id": qid,
                "fragment_start_0based": left,
                "fragment_end_exclusive": right,
                "result": result,
            })

            obj = result.get(qid)

            require(
                isinstance(obj, dict),
                "Missing or unexpected ANARCII result"
            )

            attempt["chain_type"] = obj.get("chain_type")
            attempt["score"] = obj.get("score")

            numbering = obj.get("numbering")

            if not numbering:
                attempt["status"] = "NO_NUMBERING"
                attempt["error"] = str(obj.get("error", ""))

                unresolved.append({
                    "start": left + 1,
                    "end": right,
                    "reason": "NO_NUMBERING",
                })

                continue

            qstart = int(obj["query_start"])
            qend = int(obj["query_end"])

            numbered = [
                (int(position[0]), str(position[1]).strip(), aa)
                for position, aa in numbering
                if aa != "-"
            ]

            reconstructed = "".join(
                aa for _, _, aa in numbered
            )

            # Test the expected inclusive-end convention.
            require(
                0 <= qstart <= qend < len(fragment),
                "Invalid ANARCII query coordinates"
            )

            require(
                reconstructed == fragment[qstart:qend + 1],
                "Numbering reconstruction mismatch"
            )

            positions = [
                (pos, ins) for pos, ins, _ in numbered
            ]

            require(
                len(positions) == len(set(positions)),
                "Duplicate IMGT positions"
            )

            require(
                all(1 <= pos <= 128 for pos, _, _ in numbered),
                "Unexpected IMGT position"
            )

            start = left + qstart
            end = left + qend + 1

            require(
                not any(
                    start < d["end"] and end > d["start"]
                    for d in candidates
                ),
                "Overlapping domain candidates"
            )

            candidates.append({
                "start": start,
                "end": end,
                "chain_type": obj.get("chain_type"),
                "score": obj.get("score"),
                "numbered": numbered,
                "sequence": reconstructed,
                "query_id": qid,
            })

            attempt["status"] = "RECONSTRUCTION_PASS"

            # Search non-overlapping remaining fragments.
            if start - left >= MIN_REMAINING_LENGTH:
                pending.append((left, start))

            if right - end >= MIN_REMAINING_LENGTH:
                pending.append((end, right))

        except Exception as exc:
            attempt["status"] = "ERROR"
            attempt["error"] = repr(exc)

            unresolved.append({
                "start": left + 1,
                "end": right,
                "reason": repr(exc),
            })

            traceback.print_exc()

        finally:
            attempt["elapsed_seconds"] = round(
                time.perf_counter() - attempt_start, 4
            )

            attempt_rows.append(attempt)

            print(
                "  ATTEMPT", attempts,
                "REGION", left + 1, right,
                "STATUS", attempt["status"],
                "CHAIN", attempt["chain_type"],
                "SECONDS", attempt["elapsed_seconds"],
                flush=True
            )

    candidates.sort(key=lambda d: d["start"])

    heavy_count = 0

    for domain_idx, domain in enumerate(candidates, start=1):

        did = f"{sid}__D{domain_idx:02d}"

        is_heavy = domain["chain_type"] == "H"

        if is_heavy:
            heavy_count += 1

        domain_rows.append({
            "sequence_id": sid,
            "domain_id": did,
            "domain_start_1based": domain["start"] + 1,
            "domain_end_1based": domain["end"],
            "domain_length": len(domain["sequence"]),
            "chain_type": domain["chain_type"],
            "score": domain["score"],
            "domain_sequence": domain["sequence"],
            "domain_x_count": domain["sequence"].count("X"),
            "domain_x_fraction": round(
                domain["sequence"].count("X")
                / len(domain["sequence"]), 6
            ),
            **{
                region.lower() + "_length": sum(
                    imgt_region(pos) == region
                    for pos, ins, aa in domain["numbered"]
                )
                for region in ("CDR1", "CDR2", "CDR3")
            },
            **{
                region.lower() + "_x_count": sum(
                    imgt_region(pos) == region and aa == "X"
                    for pos, ins, aa in domain["numbered"]
                )
                for region in ("CDR1", "CDR2", "CDR3")
            },
            "numbering_status": "RECONSTRUCTION_PASS",
            "domain_status": (
                "HEAVY_VARIABLE_DOMAIN_CANDIDATE"
                if is_heavy else
                "OTHER_VARIABLE_DOMAIN_CANDIDATE"
            ),
            "vhh_identity_status": "PENDING",
            "training_eligible": "FALSE",
        })

        for offset, (pos, ins, aa) in enumerate(
            domain["numbered"]
        ):
            polymer_index = domain["start"] + offset + 1

            require(
                seq[polymer_index - 1] == aa,
                "Residue correspondence mismatch"
            )

            residue_rows.append({
                "sequence_id": sid,
                "domain_id": did,
                "domain_sequence_index": offset + 1,
                "full_sequence_index": polymer_index,
                "amino_acid": aa,
                "imgt_position": pos,
                "imgt_insertion": ins,
                "imgt_label": f"{pos}{ins}",
                "region": imgt_region(pos),
                "training_eligible": "FALSE",
            })

    elapsed = time.perf_counter() - started

    sequence_rows.append({
        "sequence_id": sid,
        "sequence_length": len(seq),
        "selection_reasons": ";".join(sorted(selected[sid])),
        "domain_count": len(candidates),
        "heavy_domain_count": heavy_count,
        "attempt_count": attempts,
        "unresolved_regions_json": json.dumps(unresolved),
        "search_limit_reached": bool(pending),
        "elapsed_seconds": round(elapsed, 4),
        "status": (
            "HEAVY_DOMAIN_CANDIDATE_FOUND"
            if heavy_count else
            "HOLD_NO_HEAVY_DOMAIN"
        ),
        "training_eligible": "FALSE",
    })

    print(
        "  RESULT:",
        "DOMAINS", len(candidates),
        "HEAVY", heavy_count,
        "SECONDS", round(elapsed, 3),
        flush=True
    )

    # Periodic raw output checkpoint.
    if idx % 50 == 0 or idx == len(pilot_ids):
        write_json(
            OUT / "full_raw_numbering.json",
            raw_outputs
        )
        print(
            "CHECKPOINT:",
            idx, "/", len(pilot_ids),
            flush=True
        )


# ============================================================
# 7. Save results
# ============================================================

write_csv(
    OUT / "full_sequence_results.csv",
    sequence_rows,
    list(sequence_rows[0])
)

write_csv(
    OUT / "full_attempt_results.csv",
    attempt_rows,
    list(attempt_rows[0])
)

write_csv(
    OUT / "full_domain_candidates.csv",
    domain_rows,
    [
        "sequence_id", "domain_id",
        "domain_start_1based", "domain_end_1based",
        "domain_length", "chain_type", "score",
        "domain_sequence",
        "domain_x_count", "domain_x_fraction",
        "cdr1_length", "cdr1_x_count",
        "cdr2_length", "cdr2_x_count",
        "cdr3_length", "cdr3_x_count",
        "numbering_status",
        "domain_status", "vhh_identity_status",
        "training_eligible"
    ]
)

write_csv(
    OUT / "full_residue_numbering.csv",
    residue_rows,
    [
        "sequence_id", "domain_id",
        "domain_sequence_index", "full_sequence_index",
        "amino_acid", "imgt_position", "imgt_insertion",
        "imgt_label", "region", "training_eligible"
    ]
)

exception_rows = [
    r for r in attempt_rows
    if r["status"] != "RECONSTRUCTION_PASS"
]

write_csv(
    OUT / "full_exceptions.csv",
    exception_rows,
    list(attempt_rows[0])
)

total_seconds = time.perf_counter() - pilot_start

input_unchanged = all(
    sha256_file(Path(path)) == digest
    for path, digest in input_hashes.items()
)

require(input_unchanged, "Input files changed during pilot")

require(
    len(sequence_rows) == EXPECTED_SEQUENCES,
    "Incomplete full numbering execution"
)

require(
    len({r["sequence_id"] for r in sequence_rows})
    == EXPECTED_SEQUENCES,
    "Duplicate or missing sequence results"
)

require(
    sum(r["domain_length"] for r in domain_rows)
    == len(residue_rows),
    "Domain/residue count mismatch"
)

summary = {
    "anarcii_version": version("anarcii"),
    "numbering_scheme": "IMGT",
    "mode": "accuracy",
    "ncpu": NCPU,
    "input_hashes": input_hashes,
    "input_unique_sequences": len(sequences),
    "input_physical_chains": len(chains),
    "execution_scope": "ALL_UNIQUE_NB_FULL_SEQUENCES",
    "full_sequences": len(pilot_ids),
    "domains_with_x": sum(
        r["domain_x_count"] > 0 for r in domain_rows
    ),
    "domains_with_cdr_x": sum(
        any(r[f"cdr{i}_x_count"] > 0 for i in (1, 2, 3))
        for r in domain_rows
    ),
    "domains_with_x_fraction_over_0_5": sum(
        r["domain_x_fraction"] > 0.5
        for r in domain_rows
    ),
    "processed_sequences": len(sequence_rows),
    "domain_candidates": len(domain_rows),
    "numbered_residues": len(residue_rows),
    "sequence_status_counts": dict(Counter(
        r["status"] for r in sequence_rows
    )),
    "attempt_status_counts": dict(Counter(
        r["status"] for r in attempt_rows
    )),
    "domain_chain_type_counts": dict(Counter(
        r["chain_type"] for r in domain_rows
    )),
    "multi_heavy_domain_sequences": sum(
        r["heavy_domain_count"] > 1
        for r in sequence_rows
    ),
    "model_init_seconds": round(init_seconds, 3),
    "full_seconds": round(total_seconds, 3),
    "mean_seconds_per_sequence": round(
        total_seconds / len(pilot_ids), 3
    ),
    "input_unchanged": input_unchanged,
    "existing_registry_modified": False,
    "vhh_identity_adjudicated": False,
    "biological_partner_adjudicated": False,
    "training_approved_count": 0,
}

write_json(
    OUT / "full_summary.json",
    summary
)

print("\n===== SPECIAL CONSTRUCT RESULTS =====")

for row in sequence_rows:
    if any(
        pdb in row["selection_reasons"]
        for pdb in special_pdbs
    ):
        print(json.dumps(row, ensure_ascii=False))

print("\n===== FULL NUMBERING SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\nANARCII_FULL_NUMBERING_EXECUTION_COMPLETE")
