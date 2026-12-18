#!/usr/bin/env python3

import os
import csv
import json
import time
import hashlib
import subprocess

from pathlib import Path
from collections import Counter

V3 = Path(os.environ["V3"])
SEQ = Path(os.environ["SEQ"])
MMSEQS = Path(os.environ["MMSEQS"])

OUT = (
    V3 / "outputs"
    / "08c_mmseqs_similarity"
    / ("run_" + time.strftime("%Y%m%dT%H%M%S")
       + "_" + str(os.getpid()))
)

OUT.mkdir(parents=True, exist_ok=False)

print("OUTPUT_DIR", OUT, flush=True)

THREADS = 16

FIELDS = [
    "query", "target", "fident",
    "alnlen", "qstart", "qend",
    "tstart", "tend", "qlen", "tlen",
    "qcov", "tcov", "evalue", "bits"
]

def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def fasta_read(path):
    records = {}
    sid = None

    for line in path.read_text().splitlines():
        if line.startswith(">"):
            sid = line[1:].split()[0]

            require(
                sid not in records,
                "Duplicate FASTA ID"
            )

            records[sid] = ""

        elif line.strip():
            require(sid is not None, "Invalid FASTA")
            records[sid] += line.strip()

    return records

def run(cmd):
    print("COMMAND", " ".join(map(str, cmd)), flush=True)

    subprocess.run(
        list(map(str, cmd)),
        check=True
    )

# ==========================================
# 1. Frozen input validation
# ==========================================

summary_path = SEQ / "summary.json"
prior = json.loads(summary_path.read_text())

require(
    prior["pair_coverage_complete"],
    "Incomplete sequence coverage"
)

require(
    prior["physical_pairs"] == 4682,
    "Physical pair count mismatch"
)

require(
    prior["interface_groups"] == 5072,
    "Interface group count mismatch"
)

for name, expected in prior["output_hashes"].items():
    require(
        sha(SEQ / name) == expected,
        f"Input hash mismatch: {name}"
    )

require(
    MMSEQS.is_file(),
    "MMseqs2 binary missing"
)

version = subprocess.check_output(
    [str(MMSEQS), "version"],
    text=True
).strip()

print("MMSEQS_VERSION", version)

settings = {
    "NB": {
        "fasta": "nanobody.fasta",
        "min_identity": 0.80,
        "thresholds": [0.80, 0.90, 0.95],
        "expected": 1069,
    },
    "AG": {
        "fasta": "antigen.fasta",
        "min_identity": 0.30,
        "thresholds": [0.30, 0.50, 0.70, 0.90],
        "expected": 1143,
    },
}

results = {}

# ==========================================
# 2. All-versus-all sequence search
# ==========================================

for kind, cfg in settings.items():

    fasta = SEQ / cfg["fasta"]
    sequences = fasta_read(fasta)

    require(
        len(sequences) == cfg["expected"],
        f"{kind}: sequence count mismatch"
    )

    raw = OUT / f"{kind}_raw_hits.tsv"
    tmp = OUT / f"tmp_{kind}"

    print(
        "SEARCH_START", kind,
        "SEQUENCES", len(sequences),
        flush=True
    )

    run([
        MMSEQS,
        "easy-search",
        fasta,
        fasta,
        raw,
        tmp,
        "--min-seq-id", cfg["min_identity"],
        "--seq-id-mode", "0",
        "--alignment-mode", "3",
        "-c", "0.0",
        "--cov-mode", "0",
        "--max-seqs", len(sequences),
        "--max-accept", len(sequences),
        "--max-rejected", 2147483647,
        "-s", "7.5",
        "-e", "1000",
        "--threads", THREADS,
        "--format-output", ",".join(FIELDS),
    ])

    # ======================================
    # 3. Convert hits to undirected edges
    # ======================================

    edges = {}
    raw_count = 0
    self_hits = set()
    coverage_rejected = 0

    with raw.open(newline="") as f:

        reader = csv.DictReader(
            f,
            fieldnames=FIELDS,
            delimiter="\t"
        )

        for r in reader:

            raw_count += 1

            q = r["query"]
            t = r["target"]

            require(
                q in sequences and t in sequences,
                "Unknown sequence ID"
            )

            identity = float(r["fident"])
            qcov = float(r["qcov"])
            tcov = float(r["tcov"])

            require(
                all(
                    0 <= x <= 1
                    for x in [identity, qcov, tcov]
                ),
                "Invalid identity or coverage"
            )

            qlen = int(r["qlen"])
            tlen = int(r["tlen"])

            require(
                qlen == len(sequences[q])
                and tlen == len(sequences[t]),
                "Sequence length mismatch"
            )

            if q == t:
                self_hits.add(q)
                continue

            both_cov = min(qcov, tcov)

            if qlen < tlen:
                shorter_cov = qcov
            elif tlen < qlen:
                shorter_cov = tcov
            else:
                shorter_cov = both_cov

            both_pass = both_cov >= 0.80
            shorter_pass = shorter_cov >= 0.80

            if kind == "NB":
                accepted = both_pass
            else:
                accepted = shorter_pass

            if not accepted:
                coverage_rejected += 1
                continue

            a, b = sorted([q, t])

            # Preserve separate coverage policies.
            policies = []

            if both_pass:
                policies.append("BOTH_80")

            if kind == "AG" and shorter_pass:
                policies.append("SHORTER_80")

            for policy in policies:

                key = (a, b, policy)

                record = {
                    "sequence_a": a,
                    "sequence_b": b,
                    "coverage_policy": policy,
                    "identity": identity,
                    "coverage_a":
                        qcov if q == a else tcov,
                    "coverage_b":
                        tcov if q == a else qcov,
                    "both_coverage": both_cov,
                    "shorter_coverage": shorter_cov,
                    "alignment_length":
                        int(r["alnlen"]),
                    "evalue": float(r["evalue"]),
                    "bits": float(r["bits"]),
                    "contains_unknown":
                        int(
                            "X" in sequences[a]
                            or "X" in sequences[b]
                        ),
                }

                score = (
                    identity,
                    both_cov,
                    record["bits"]
                )

                old = edges.get(key)

                if old is None or score > (
                    old["identity"],
                    old["both_coverage"],
                    old["bits"]
                ):
                    edges[key] = record

    # ======================================
    # 4. Save similarity edges
    # ======================================

    fields = [
        "sequence_a", "sequence_b",
        "coverage_policy", "identity",
        "coverage_a", "coverage_b",
        "both_coverage", "shorter_coverage",
        "alignment_length", "evalue",
        "bits", "contains_unknown"
    ]

    edge_path = OUT / f"{kind}_similarity_edges.csv"

    with edge_path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()

        for key in sorted(edges):
            writer.writerow(edges[key])

    # ======================================
    # 5. Threshold sensitivity statistics
    # ======================================

    sensitivity = {}

    for policy in sorted({
        r["coverage_policy"]
        for r in edges.values()
    }):

        sensitivity[policy] = {}

        for threshold in cfg["thresholds"]:

            selected = [
                r for r in edges.values()
                if r["coverage_policy"] == policy
                and r["identity"] >= threshold
            ]

            connected = {
                sid
                for r in selected
                for sid in [
                    r["sequence_a"],
                    r["sequence_b"]
                ]
            }

            sensitivity[policy][str(threshold)] = {
                "similarity_edges": len(selected),
                "connected_sequences": len(connected),
                "isolated_sequences":
                    len(sequences) - len(connected),
            }

    missing_self = sorted(
        set(sequences) - self_hits
    )

    (OUT / f"{kind}_missing_self_hits.txt").write_text(
        "".join(x + "\n" for x in missing_self)
    )

    results[kind] = {
        "unique_sequences": len(sequences),
        "raw_hits": raw_count,
        "self_hit_sequences": len(self_hits),
        "missing_self_hits": len(missing_self),
        "coverage_rejected_hits": coverage_rejected,
        "edge_records": len(edges),
        "threshold_sensitivity": sensitivity,
    }

    print(
        "SEARCH_COMPLETE",
        kind,
        json.dumps(results[kind]),
        flush=True
    )

# ==========================================
# 6. Final summary
# ==========================================

for name, expected in prior["output_hashes"].items():
    require(
        sha(SEQ / name) == expected,
        f"Input modified: {name}"
    )

summary = {
    "stage": "V3-08C_MMSEQS_SIMILARITY",
    "mmseqs_version": version,
    "threads": THREADS,
    "physical_pairs": 4682,
    "interface_groups": 5072,
    "input_summary_sha256": sha(summary_path),
    "settings": settings,
    "results": results,
    "input_integrity_pass": True,
    "sequence_search_completed": True,
    "all_self_hits_present": all(
        r["missing_self_hits"] == 0
        for r in results.values()
    ),
    "exhaustive_alignment_guaranteed": False,
    "cdr_similarity_completed": False,
    "idist_similarity_completed": False,
    "split_completed": False,
    "training_eligibility_modified": False,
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
        if k != "output_hashes"
    },
    indent=2
))

print("V3-08C_MMSEQS_SIMILARITY_COMPLETE")
