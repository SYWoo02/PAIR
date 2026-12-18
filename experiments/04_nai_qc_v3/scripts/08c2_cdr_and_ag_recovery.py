#!/usr/bin/env python3

import os
import csv
import json
import time
import hashlib
import itertools

from pathlib import Path
from collections import defaultdict, Counter

from Bio.Align import PairwiseAligner
from Bio.Align import substitution_matrices

V3 = Path(os.environ["V3"])
SEQ = Path(os.environ["SEQ"])
SIM = Path(os.environ["SIM"])

OUT = (
    V3 / "outputs"
    / "08c2_cdr_and_ag_recovery"
    / ("run_" + time.strftime("%Y%m%dT%H%M%S")
       + "_" + str(os.getpid()))
)

OUT.mkdir(parents=True, exist_ok=False)

print("OUTPUT_DIR", OUT, flush=True)

AA = set("ACDEFGHIKLMNPQRSTVWY")

def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def read_csv(path):
    with open(path, newline="") as f:
        yield from csv.DictReader(f)

def write_csv(path, records, fields):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(records)

def read_fasta(path):
    records = {}
    sid = None

    for line in path.read_text().splitlines():
        if line.startswith(">"):
            sid = line[1:].split()[0]
            require(sid not in records, "Duplicate ID")
            records[sid] = ""
        elif line.strip():
            require(sid is not None, "Invalid FASTA")
            records[sid] += line.strip()

    return records

# ==========================================
# 1. Frozen input verification
# ==========================================

for directory in [SEQ, SIM]:
    summary = json.loads(
        (directory / "summary.json").read_text()
    )

    for name, expected in summary["output_hashes"].items():
        require(
            sha(directory / name) == expected,
            f"Input hash mismatch: {name}"
        )

require(
    json.loads(
        (SIM / "summary.json").read_text()
    )["input_summary_sha256"]
    == sha(SEQ / "summary.json"),
    "Sequence input mismatch"
)

mapping = list(read_csv(
    SEQ / "sequence_pair_mapping.csv"
))

require(len(mapping) == 4682, "Pair count")

# ==========================================
# 2. Missing antigen self-hit recovery
# ==========================================

antigens = read_fasta(SEQ / "antigen.fasta")

missing = [
    x.strip()
    for x in (
        SIM / "AG_missing_self_hits.txt"
    ).read_text().splitlines()
    if x.strip()
]

require(len(antigens) == 1143, "AG count")
require(len(missing) == 2, "Missing AG count")
require(set(missing) <= antigens.keys(), "Unknown AG")

aligner = PairwiseAligner()
aligner.mode = "local"
aligner.substitution_matrix = (
    substitution_matrices.load("BLOSUM62")
)
aligner.open_gap_score = -11
aligner.extend_gap_score = -1

recovery_edges = {}
recovery_status = []

for sid in missing:

    query = antigens[sid]

    print(
        "RECOVER_AG",
        sid,
        "LENGTH", len(query),
        "SEQUENCE", query,
        flush=True
    )

    errors = 0
    hits = 0
    no_alignment = 0

    for tid, target in antigens.items():

        if sid == tid:
            continue

        try:
            alignments = aligner.align(query, target)

            if alignments.score <= 0:
                no_alignment += 1
                continue

            aln = alignments[0]

            indices = aln.indices

            q_positions = {
                int(x) for x in indices[0]
                if x >= 0
            }

            t_positions = {
                int(x) for x in indices[1]
                if x >= 0
            }

            matches = sum(
                query[q] == target[t]
                and query[q] in AA
                for q, t in zip(
                    indices[0], indices[1]
                )
                if q >= 0 and t >= 0
            )

            alnlen = indices.shape[1]

            if not alnlen:
                continue

            identity = matches / alnlen

            qcov = len(q_positions) / len(query)
            tcov = len(t_positions) / len(target)

            both_cov = min(qcov, tcov)

            if len(query) < len(target):
                shorter_cov = qcov
            elif len(target) < len(query):
                shorter_cov = tcov
            else:
                shorter_cov = both_cov

            if identity < 0.30:
                continue

            policies = []

            if both_cov >= 0.80:
                policies.append("BOTH_80")

            if shorter_cov >= 0.80:
                policies.append("SHORTER_80")

            a, b = sorted([sid, tid])

            for policy in policies:

                key = (a, b, policy)

                record = {
                    "sequence_a": a,
                    "sequence_b": b,
                    "coverage_policy": policy,
                    "identity": identity,
                    "coverage_a":
                        qcov if a == sid else tcov,
                    "coverage_b":
                        tcov if b == tid else qcov,
                    "both_coverage": both_cov,
                    "shorter_coverage": shorter_cov,
                    "alignment_length": alnlen,
                    "alignment_score": aln.score,
                    "contains_unknown": int(
                        "X" in query or "X" in target
                    ),
                    "method": "BIOPYTHON_LOCAL_RECOVERY",
                }

                old = recovery_edges.get(key)

                if (
                    old is None
                    or identity > old["identity"]
                ):
                    recovery_edges[key] = record

                hits += 1

        except Exception as e:
            errors += 1

            print(
                "AG_RECOVERY_ERROR",
                sid, tid, repr(e),
                flush=True
            )

    recovery_status.append({
        "sequence_id": sid,
        "sequence": query,
        "length": len(query),
        "unknown_count": query.count("X"),
        "comparisons_attempted": len(antigens) - 1,
        "no_positive_alignment": no_alignment,
        "edge_records_found": hits,
        "errors": errors,
        "status": (
            "RECOVERY_COMPUTED"
            if errors == 0
            else "HOLD_RECOVERY_ERROR"
        ),
    })

recovery_fields = [
    "sequence_a", "sequence_b",
    "coverage_policy", "identity",
    "coverage_a", "coverage_b",
    "both_coverage", "shorter_coverage",
    "alignment_length", "alignment_score",
    "contains_unknown", "method"
]

write_csv(
    OUT / "AG_recovery_edges.csv",
    recovery_edges.values(),
    recovery_fields
)

write_csv(
    OUT / "AG_recovery_status.csv",
    recovery_status,
    list(recovery_status[0])
)

# ==========================================
# 3. IMGT position profiles
# ==========================================

regions = ["CDR1", "CDR2", "CDR3"]

profiles = defaultdict(
    lambda: defaultdict(dict)
)

invalid_domains = defaultdict(set)

domain_ids = {
    r["physical_domain_id"]
    for r in mapping
}

for r in read_csv(
    SEQ / "cdr_position_registry.csv"
):

    domain = r["physical_domain_id"]
    region = r["region"].upper()
    position = r["imgt_label"].strip()
    aa = r["aa"].upper()

    require(domain in domain_ids, "Unknown domain")
    require(region in regions, "Unknown region")

    if not position:
        invalid_domains[domain].add(
            "MISSING_IMGT_POSITION"
        )
        continue

    if position in profiles[domain][region]:
        invalid_domains[domain].add(
            "DUPLICATE_IMGT_POSITION"
        )
        continue

    profiles[domain][region][position] = aa

    if aa not in AA:
        invalid_domains[domain].add(
            "UNKNOWN_CDR_RESIDUE"
        )

# ==========================================
# 4. Deduplicate position-aware profiles
# ==========================================

unique_profiles = {
    k: {} for k in regions + ["CDR_CONCAT"]
}

profile_mapping = []

for domain in sorted(domain_ids):

    record = {"physical_domain_id": domain}
    concat = {}

    for region in regions:

        profile = profiles[domain].get(region, {})

        if not profile:
            invalid_domains[domain].add(
                f"{region}_MISSING"
            )

            record[f"{region}_profile_id"] = ""
            continue

        # Region prefix prevents position collisions.
        profile = {
            f"{region}:{p}": aa
            for p, aa in profile.items()
        }

        encoded = json.dumps(
            profile, sort_keys=True
        )

        pid = (
            region + "_" +
            hashlib.sha256(
                encoded.encode()
            ).hexdigest()[:24]
        )

        unique_profiles[region][pid] = profile
        record[f"{region}_profile_id"] = pid

        concat.update(profile)

    if all(
        record[f"{r}_profile_id"]
        for r in regions
    ):
        encoded = json.dumps(
            concat, sort_keys=True
        )

        pid = (
            "CDR_CONCAT_" +
            hashlib.sha256(
                encoded.encode()
            ).hexdigest()[:24]
        )

        unique_profiles["CDR_CONCAT"][pid] = concat
        record["CDR_CONCAT_profile_id"] = pid

    else:
        record["CDR_CONCAT_profile_id"] = ""

    record["flags"] = ";".join(
        sorted(invalid_domains[domain])
    )

    profile_mapping.append(record)

write_csv(
    OUT / "cdr_profile_mapping.csv",
    profile_mapping,
    list(profile_mapping[0])
)

(OUT / "cdr_profiles.json").write_text(
    json.dumps(unique_profiles, indent=2)
)

# ==========================================
# 5. CDR all-versus-all similarity
# ==========================================

thresholds = [0.80, 0.90, 1.00]
cdr_results = {}

for region, records in unique_profiles.items():

    edges = []
    compared = 0

    print(
        "CDR_SEARCH_START",
        region, len(records),
        flush=True
    )

    for (a, pa), (b, pb) in itertools.combinations(
        sorted(records.items()), 2
    ):

        compared += 1

        union = pa.keys() | pb.keys()
        common = pa.keys() & pb.keys()

        matches = sum(
            pa[p] == pb[p] and pa[p] in AA
            for p in common
        )

        identity = matches / len(union)

        if identity < 0.80:
            continue

        edges.append({
            "profile_a": a,
            "profile_b": b,
            "identity": identity,
            "matched_positions": matches,
            "union_positions": len(union),
            "shared_positions": len(common),
            "length_a": len(pa),
            "length_b": len(pb),
            "contains_unknown": int(
                any(x not in AA for x in pa.values())
                or any(x not in AA for x in pb.values())
            ),
        })

    fields = [
        "profile_a", "profile_b", "identity",
        "matched_positions", "union_positions",
        "shared_positions", "length_a",
        "length_b", "contains_unknown"
    ]

    write_csv(
        OUT / f"{region}_similarity_edges.csv",
        edges, fields
    )

    cdr_results[region] = {
        "unique_profiles": len(records),
        "comparisons": compared,
        "threshold_sensitivity": {
            str(t): sum(
                e["identity"] >= t
                for e in edges
            )
            for t in thresholds
        },
    }

    print(
        "CDR_SEARCH_COMPLETE",
        region,
        json.dumps(cdr_results[region]),
        flush=True
    )

# ==========================================
# 6. Integrated HOLD registry
# ==========================================

domain_flags = {
    r["physical_domain_id"]: r["flags"]
    for r in profile_mapping
}

hold_rows = []

for r in mapping:

    flags = set()

    domain = r["physical_domain_id"]

    if domain_flags[domain]:
        flags.update(
            domain_flags[domain].split(";")
        )

    if r["AG_sequence_id"] in missing:
        flags.add("AG_MMSEQS_SELF_HIT_MISSING")

    if flags:
        hold_rows.append({
            "physical_pair_candidate_id":
                r["physical_pair_candidate_id"],
            "physical_domain_id": domain,
            "flags": ";".join(sorted(flags)),
        })

write_csv(
    OUT / "similarity_review_registry.csv",
    hold_rows,
    [
        "physical_pair_candidate_id",
        "physical_domain_id",
        "flags"
    ]
)

# ==========================================
# 7. Summary
# ==========================================

summary = {
    "stage": "V3-08C2_CDR_AND_AG_RECOVERY",
    "physical_pairs": len(mapping),
    "physical_domains": len(domain_ids),
    "missing_ag_sequences": len(missing),
    "ag_recovery_status": recovery_status,
    "ag_recovery_edge_records": len(recovery_edges),
    "cdr_results": cdr_results,
    "similarity_review_pairs": len(hold_rows),
    "review_flag_counts": dict(Counter(
        flag
        for r in hold_rows
        for flag in r["flags"].split(";")
    )),
    "cdr_similarity_completed": True,
    "ag_recovery_computation_completed": True,
    "ag_recovery_all_error_free": all(
        r["errors"] == 0
        for r in recovery_status
    ),
    "training_eligibility_modified": False,
    "split_completed": False,
    "input_summary_hashes": {
        "sequence": sha(SEQ / "summary.json"),
        "mmseqs": sha(SIM / "summary.json"),
    },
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

print("V3-08C2_COMPUTATION_COMPLETE")
