import csv
import json
import hashlib
import statistics

from pathlib import Path
from collections import Counter, defaultdict


ROOT = Path(__file__).resolve().parents[1]

COVERAGE = ROOT / "outputs/coverage_07"
OUT = ROOT / "outputs/imgt_07b_full"

OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_POOLS = {
    "PRIMARY_V2_PRESERVED": 790,
    "SILVER_REVIEW_CANDIDATE": 504,
    "PARTNER_OR_LABEL_REVIEW_POOL": 1958,
    "HOLD_QUARANTINE": 59,
}

SELECTED_POOLS = {
    "PRIMARY_V2_PRESERVED",
    "SILVER_REVIEW_CANDIDATE",
}

EXPECTED_TOTAL = 3311


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(obj, indent=2),
        encoding="utf-8",
    )

    tmp.replace(path)


def read_fasta(path):
    records = {}
    uid = None

    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():

        line = line.strip()

        if not line:
            continue

        if line.startswith(">"):

            uid = line[1:].split()[0]

            if uid in records:
                raise ValueError(
                    f"DUPLICATE_FASTA_ID:{uid}"
                )

            records[uid] = ""

        else:

            if uid is None:
                raise ValueError("INVALID_FASTA")

            records[uid] += line

    return records


def write_fasta(path, records):
    with path.open(
        "w", encoding="utf-8"
    ) as f:

        for uid, seq in records.items():
            f.write(f">{uid}\n{seq}\n")


def sequence_id(seq):
    return "SEQ_" + hashlib.sha256(
        seq.encode("ascii")
    ).hexdigest()


def uid_of(row):
    return (
        row["instance"]
        + "__"
        + row["label_chain"]
    )


def main():

    print("===== NAI-07B-0 FULL PREFLIGHT =====")

    # -----------------------------------------
    # 1. Load coverage and graph manifests
    # -----------------------------------------

    coverage_rows = read_csv(
        COVERAGE / "07_full_coverage_manifest.csv"
    )

    coverage = {}

    for row in coverage_rows:

        inst = row["instance"]

        if inst in coverage:
            raise ValueError(
                f"DUPLICATE_COVERAGE_INSTANCE:{inst}"
            )

        coverage[inst] = row

    details = {}

    for row in read_csv(
        COVERAGE / "07_chain_coverage_details.csv"
    ):

        if row["role"] != "NB":
            continue

        uid = uid_of(row)

        if uid in details:
            raise ValueError(
                f"DUPLICATE_NB_UID:{uid}"
            )

        details[uid] = row

    graphs = {}

    for row in read_csv(
        ROOT / "outputs/full_02/"
        "02_extraction_manifest.csv"
    ):

        if not row["graph_path"]:
            continue

        inst = row["instance"]

        if inst in graphs:
            raise ValueError(
                f"DUPLICATE_GRAPH_INSTANCE:{inst}"
            )

        graphs[inst] = row["graph_path"]

    old_fasta = read_fasta(
        COVERAGE / "07_nb_full_sequences.fasta"
    )

    print("COVERAGE_INSTANCES:", len(coverage))
    print("NB_CHAIN_RECORDS:", len(details))
    print("GRAPH_MANIFEST_RECORDS:", len(graphs))
    print("PREVIOUS_FASTA_RECORDS:", len(old_fasta))

    # -----------------------------------------
    # 2. Dataset inventory consistency
    # -----------------------------------------

    pool_counts = Counter(
        r["utilization_pool"]
        for r in coverage.values()
    )

    nb_instance_counts = Counter(
        r["instance"]
        for r in details.values()
    )

    print("\n===== POOL INVENTORY =====")

    for pool, count in sorted(pool_counts.items()):
        print(pool, count)

    if len(coverage) != EXPECTED_TOTAL:
        raise ValueError(
            "UNEXPECTED_COVERAGE_COUNT"
        )

    if len(details) != EXPECTED_TOTAL:
        raise ValueError(
            "UNEXPECTED_NB_CHAIN_COUNT"
        )

    if len(graphs) != EXPECTED_TOTAL:
        raise ValueError(
            "UNEXPECTED_GRAPH_COUNT"
        )

    if dict(pool_counts) != EXPECTED_POOLS:
        raise ValueError(
            "UTILIZATION_POOL_COUNT_MISMATCH"
        )

    if set(coverage) != set(graphs):
        raise ValueError(
            "COVERAGE_GRAPH_INSTANCE_MISMATCH"
        )

    if set(nb_instance_counts) != set(coverage):
        raise ValueError(
            "NB_COVERAGE_INSTANCE_MISMATCH"
        )

    if any(
        count != 1
        for count in nb_instance_counts.values()
    ):
        raise ValueError(
            "MULTIPLE_NB_CHAINS_PER_INSTANCE"
        )

    # -----------------------------------------
    # 3. Verify previous 1,294 FASTA records
    # -----------------------------------------

    expected_old = {
        uid: row["full_sequence"]
        for uid, row in details.items()
        if coverage[row["instance"]][
            "utilization_pool"
        ] in SELECTED_POOLS
    }

    if len(old_fasta) != 1294:
        raise ValueError(
            "PREVIOUS_FASTA_COUNT_MISMATCH"
        )

    if old_fasta != expected_old:
        raise ValueError(
            "PREVIOUS_FASTA_CONTENT_MISMATCH"
        )

    print("\nPREVIOUS_FASTA_VALIDATION: PASS")

    # -----------------------------------------
    # 4. Full polymer mapping audit
    # -----------------------------------------

    counts = Counter()
    pool_stats = defaultdict(Counter)

    manifest = []
    errors = []

    all_sequences = {}
    unique_sequences = {}
    sequence_map = []
    polymer_mapping = {}

    total = len(details)

    print("\n===== POLYMER MAPPING AUDIT =====")

    for index, (uid, row) in enumerate(
        details.items(), 1
    ):

        inst = row["instance"]
        chain = row["label_chain"]
        seq = row["full_sequence"]

        pool = coverage[inst]["utilization_pool"]

        pool_stats[pool]["TOTAL"] += 1

        record = {
            "uid": uid,
            "instance": inst,
            "label_chain": chain,
            "utilization_pool": pool,
            "sequence_id": "",
            "full_length": len(seq),
            "observed_residues": "",
            "missing_total": "",
            "missing_internal": "",
            "missing_terminal": "",
            "position_status": "",
            "long_construct": len(seq) > 160,
            "short_sequence": len(seq) < 80,
            "unknown_aa_count": seq.count("X"),
            "preflight_status": "",
            "error": "",
            "training_eligible": "FALSE",
        }

        try:

            if coverage[inst][
                "coverage_status"
            ] != "PASS":
                raise ValueError(
                    "COVERAGE_STATUS_NOT_PASS"
                )

            if not seq:
                raise ValueError(
                    "EMPTY_FULL_SEQUENCE"
                )

            invalid = set(seq) - set(
                "ACDEFGHIKLMNPQRSTVWYX"
            )

            if invalid:
                raise ValueError(
                    "INVALID_AMINO_ACIDS:"
                    + "".join(sorted(invalid))
                )

            path = Path(graphs[inst])

            if not path.is_file():
                raise FileNotFoundError(str(path))

            with path.open(
                encoding="utf-8"
            ) as f:
                graph = json.load(f)

            nb_nodes = [
                node
                for node in graph[
                    "input_graph"
                ]["nodes"]
                if str(node["role"]) == "NB"
            ]

            nb_chains = {
                str(node["label_chain"])
                for node in nb_nodes
            }

            if nb_chains != {chain}:
                raise ValueError(
                    "GRAPH_NB_CHAIN_MISMATCH"
                )

            observed_list = [
                int(node["label_seq_id"])
                for node in nb_nodes
            ]

            observed = set(observed_list)

            if not observed:
                raise ValueError(
                    "EMPTY_OBSERVED_POSITIONS"
                )

            if len(observed_list) != len(observed):
                raise ValueError(
                    "DUPLICATE_OBSERVED_POSITION"
                )

            missing_list = [
                int(x)
                for x in row[
                    "missing_positions"
                ].split(",")
                if x.strip()
            ]

            missing = set(missing_list)

            if len(missing_list) != len(missing):
                raise ValueError(
                    "DUPLICATE_MISSING_POSITION"
                )

            if observed & missing:
                raise ValueError(
                    "OBSERVED_MISSING_OVERLAP"
                )

            positions = sorted(
                observed | missing
            )

            if len(observed) != int(
                row["observed_residues"]
            ):
                raise ValueError(
                    "OBSERVED_COUNT_MISMATCH"
                )

            if len(missing) != int(
                row["missing_total"]
            ):
                raise ValueError(
                    "MISSING_COUNT_MISMATCH"
                )

            if len(positions) != int(
                row["polymer_length"]
            ):
                raise ValueError(
                    "POLYMER_COUNT_MISMATCH"
                )

            if len(positions) != len(seq):
                raise ValueError(
                    "POLYMER_SEQUENCE_LENGTH_MISMATCH"
                )

            first = min(observed)
            last = max(observed)

            internal = {
                p for p in missing
                if first < p < last
            }

            terminal_n = {
                p for p in missing
                if p < first
            }

            terminal_c = {
                p for p in missing
                if p > last
            }

            if len(internal) != int(
                row["missing_internal"]
            ):
                raise ValueError(
                    "INTERNAL_MISSING_MISMATCH"
                )

            if len(terminal_n) != int(
                row["missing_n_terminal"]
            ):
                raise ValueError(
                    "N_TERMINAL_MISSING_MISMATCH"
                )

            if len(terminal_c) != int(
                row["missing_c_terminal"]
            ):
                raise ValueError(
                    "C_TERMINAL_MISSING_MISMATCH"
                )

            if missing != (
                internal | terminal_n | terminal_c
            ):
                raise ValueError(
                    "MISSING_PARTITION_MISMATCH"
                )

            expected = list(
                range(1, len(seq) + 1)
            )

            if positions == expected:
                position_status = (
                    "CONTIGUOUS_1_BASED"
                )
            else:
                position_status = (
                    "NONCONTIGUOUS_OR_OFFSET"
                )

            sid = sequence_id(seq)

            if (
                sid in unique_sequences
                and unique_sequences[sid] != seq
            ):
                raise ValueError(
                    "SEQUENCE_HASH_COLLISION"
                )

            all_sequences[uid] = seq
            unique_sequences[sid] = seq

            sequence_map.append({
                "uid": uid,
                "instance": inst,
                "label_chain": chain,
                "utilization_pool": pool,
                "sequence_id": sid,
                "full_length": len(seq),
            })

            polymer_mapping[uid] = {
                "sequence_id": sid,
                "polymer_positions": positions,
                "observed_positions":
                    sorted(observed),
                "missing_positions":
                    sorted(missing),
            }

            record.update({
                "sequence_id": sid,
                "observed_residues":
                    len(observed),
                "missing_total":
                    len(missing),
                "missing_internal":
                    len(internal),
                "missing_terminal":
                    len(terminal_n)
                    + len(terminal_c),
                "position_status":
                    position_status,
                "preflight_status": "PASS",
            })

            counts["PASS"] += 1
            counts[position_status] += 1

            pool_stats[pool]["PASS"] += 1
            pool_stats[pool][position_status] += 1

            if len(seq) > 160:
                counts["LENGTH_GT_160"] += 1
                pool_stats[pool][
                    "LENGTH_GT_160"
                ] += 1

            if len(seq) < 80:
                counts["LENGTH_LT_80"] += 1
                pool_stats[pool][
                    "LENGTH_LT_80"
                ] += 1

            if "X" in seq:
                counts["WITH_UNKNOWN_AA"] += 1
                pool_stats[pool][
                    "WITH_UNKNOWN_AA"
                ] += 1

        except Exception as exc:

            counts["ERROR"] += 1
            pool_stats[pool]["ERROR"] += 1

            record["preflight_status"] = "ERROR"
            record["error"] = str(exc)

            errors.append({
                "uid": uid,
                "instance": inst,
                "utilization_pool": pool,
                "error_type":
                    type(exc).__name__,
                "error": str(exc),
            })

        manifest.append(record)

        if index % 100 == 0 or index == total:

            print(
                "AUDITED", index, "/", total,
                "PASS", counts["PASS"],
                "ERROR", counts["ERROR"],
                flush=True,
            )

    # -----------------------------------------
    # 5. Deduplication and pool statistics
    # -----------------------------------------

    sequence_pools = defaultdict(set)
    pool_sequences = defaultdict(set)

    for row in sequence_map:

        sid = row["sequence_id"]
        pool = row["utilization_pool"]

        sequence_pools[sid].add(pool)
        pool_sequences[pool].add(sid)

    previous_unique = set(
        old_fasta.values()
    )

    full_unique = set(
        unique_sequences.values()
    )

    new_unique = full_unique - previous_unique

    previous_missing = (
        previous_unique - full_unique
    )

    lengths = [
        len(seq)
        for seq in all_sequences.values()
    ]

    print("\n===== POOL-LEVEL RESULTS =====")

    pool_summary = {}

    for pool in EXPECTED_POOLS:

        stats = dict(pool_stats[pool])

        stats["UNIQUE_SEQUENCES"] = len(
            pool_sequences[pool]
        )

        pool_summary[pool] = stats

        print(pool)
        print(json.dumps(stats, indent=2))

    # -----------------------------------------
    # 6. Save outputs
    # -----------------------------------------

    write_fasta(
        OUT / "07b_all_nb_sequences.fasta",
        all_sequences,
    )

    write_fasta(
        OUT / "07b_unique_sequences.fasta",
        unique_sequences,
    )

    write_csv(
        OUT / "07b_sequence_instance_map.csv",
        sequence_map,
        [
            "uid",
            "instance",
            "label_chain",
            "utilization_pool",
            "sequence_id",
            "full_length",
        ],
    )

    write_csv(
        OUT / "07b_preflight_manifest.csv",
        manifest,
        list(manifest[0]),
    )

    write_csv(
        OUT / "07b_preflight_errors.csv",
        errors,
        [
            "uid",
            "instance",
            "utilization_pool",
            "error_type",
            "error",
        ],
    )

    write_json(
        OUT / "07b_polymer_mapping.json",
        polymer_mapping,
    )

    complete = (
        counts["PASS"] == EXPECTED_TOTAL
        and counts["ERROR"] == 0
        and not previous_missing
    )

    summary = {
        "graph_bank_instances":
            len(coverage),
        "nb_chain_records":
            len(details),
        "preflight_pass":
            counts["PASS"],
        "preflight_errors":
            counts["ERROR"],
        "contiguous_1_based":
            counts["CONTIGUOUS_1_BASED"],
        "noncontiguous_or_offset":
            counts["NONCONTIGUOUS_OR_OFFSET"],
        "with_unknown_aa":
            counts["WITH_UNKNOWN_AA"],
        "length_gt_160":
            counts["LENGTH_GT_160"],
        "length_lt_80":
            counts["LENGTH_LT_80"],
        "sequence_length_min":
            min(lengths) if lengths else None,
        "sequence_length_max":
            max(lengths) if lengths else None,
        "sequence_length_median":
            statistics.median(lengths)
            if lengths else None,
        "previous_fasta_records":
            len(old_fasta),
        "previous_unique_sequences":
            len(previous_unique),
        "full_fasta_records":
            len(all_sequences),
        "full_unique_sequences":
            len(unique_sequences),
        "additional_unique_sequences":
            len(new_unique),
        "previous_unique_missing":
            len(previous_missing),
        "redundant_records":
            len(all_sequences)
            - len(unique_sequences),
        "inference_reduction_percent":
            round(
                100 * (
                    1 - len(unique_sequences)
                    / len(all_sequences)
                ),
                2,
            ) if all_sequences else None,
        "cross_pool_unique_sequences":
            sum(
                len(pools) > 1
                for pools in sequence_pools.values()
            ),
        "pool_summary": pool_summary,
        "preflight_complete": complete,
        "cdr_numbering_complete": False,
        "new_training_approvals": 0,
    }

    write_json(
        OUT / "07b_preflight_summary.json",
        summary,
    )

    print("\n===== FINAL SUMMARY =====")
    print(json.dumps(summary, indent=2))

    print("\n===== ERROR EXAMPLES =====")

    for row in errors[:20]:
        print(row)

    print("\nSAVED:", OUT)

    if complete:
        print("FULL_PREFLIGHT_AUDIT_OK")
    else:
        print(
            "FULL_PREFLIGHT_AUDIT_REVIEW_REQUIRED"
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
