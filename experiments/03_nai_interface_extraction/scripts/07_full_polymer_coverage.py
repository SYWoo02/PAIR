#!/usr/bin/env python3
"""NAI-07A: Full polymer coverage and terminal missingness.

Reads all NAI-04 PASS graphs and their original mmCIF.
Uses label_asym_id / label_seq_id namespace.
Produces coverage audit and NB full-sequence FASTA.

Does not infer CDR boundaries or approve training.
Python >= 3.8.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/03_nai_interface_extraction"
SOURCE = BASE / "outputs/reliability_04"
OUT = BASE / "outputs/coverage_07"
OUT.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)


def values(cif, key):
    value = cif.get(key, [])
    if isinstance(value, str):
        return [value]
    return list(value)


def polymer_sequences(cif):
    """Return label_asym_id -> {label_seq_id: one-letter AA}.

    Prefer pdbx_poly_seq_scheme, fall back to
    struct_asym/entity_poly_seq when necessary.
    """
    out = defaultdict(dict)

    asym = values(cif, "_pdbx_poly_seq_scheme.asym_id")
    nums = values(cif, "_pdbx_poly_seq_scheme.seq_id")
    mons = values(cif, "_pdbx_poly_seq_scheme.mon_id")

    if asym and len(asym) == len(nums) == len(mons):
        for chain, number, mon in zip(asym, nums, mons):
            try:
                pos = int(number)
            except (TypeError, ValueError):
                continue
            aa = seq1(mon.upper(), custom_map={"UNK": "X"})
            out[chain][pos] = aa if len(aa) == 1 else "X"

    if out:
        return dict(out)

    entity_sequences = defaultdict(dict)
    entities = values(cif, "_entity_poly_seq.entity_id")
    seqnums = values(cif, "_entity_poly_seq.num")
    monomers = values(cif, "_entity_poly_seq.mon_id")

    if not (
        len(entities) == len(seqnums) == len(monomers)
    ):
        raise ValueError("No usable polymer sequence table")

    for entity, number, mon in zip(
        entities, seqnums, monomers
    ):
        try:
            pos = int(number)
        except (ValueError, TypeError):
            continue
        aa = seq1(mon.upper(), custom_map={"UNK": "X"})
        entity_sequences[entity][pos] = (
            aa if len(aa) == 1 else "X"
        )

    chain_names = values(cif, "_struct_asym.id")
    chain_entities = values(cif, "_struct_asym.entity_id")

    if len(chain_names) != len(chain_entities):
        raise ValueError("Invalid struct_asym table")

    for chain, entity in zip(chain_names, chain_entities):
        if entity in entity_sequences:
            out[chain] = dict(entity_sequences[entity])

    if not out:
        raise ValueError("No polymer chain sequences")

    return dict(out)


def resolve_path(raw):
    p = Path(str(raw))
    if p.is_file():
        return p
    if not p.is_absolute():
        q = ROOT / p
        if q.is_file():
            return q
    raise FileNotFoundError(str(raw))


def observed_by_chain(graph):
    result = defaultdict(set)
    roles = {}
    for node in graph["input_graph"]["nodes"]:
        chain = str(node["label_chain"])
        role = str(node["role"])
        if role not in ("NB", "AG"):
            raise ValueError("Unknown node role")
        if chain in roles and roles[chain] != role:
            raise ValueError("Chain has conflicting roles")
        roles[chain] = role

        number = int(node["label_seq_id"])
        result[chain].add(number)
    return result, roles


def analyze_chain(full, observed, role, chain, inst):
    positions = set(full)
    if not positions:
        raise ValueError("Empty polymer")

    unexpected = observed - positions
    if unexpected:
        raise ValueError(
            "Graph label_seq_id absent from polymer: "
            + str(sorted(unexpected)[:8])
        )

    missing = positions - observed
    first, last = min(observed), max(observed)
    internal = {p for p in missing if first < p < last}
    terminal_n = {p for p in missing if p < first}
    terminal_c = {p for p in missing if p > last}

    # For discontinuous polymer numbering, classify
    # actual polymer positions only.
    assert (
        missing == internal | terminal_n | terminal_c
    )

    return {
        "instance": inst,
        "role": role,
        "label_chain": chain,
        "polymer_length": len(positions),
        "observed_residues": len(observed),
        "coverage_fraction": round(
            len(observed) / len(positions), 6
        ),
        "missing_total": len(missing),
        "missing_internal": len(internal),
        "missing_n_terminal": len(terminal_n),
        "missing_c_terminal": len(terminal_c),
        "missing_positions": ",".join(
            str(x) for x in sorted(missing)
        ),
        "full_sequence": "".join(
            full[p] for p in sorted(positions)
        ),
        "cdr_numbering_status": "PENDING_IMGT",
    }


def main():
    rows = read_csv(
        SOURCE / "04_utilization_screening_manifest.csv"
    )
    assert len(rows) == 3311

    details = []
    instances = []
    errors = []
    counts = Counter()
    fasta_entries = []
    selected_pools = {
        "PRIMARY_V2_PRESERVED",
        "SILVER_REVIEW_CANDIDATE",
    }

    for index, r in enumerate(rows, 1):
        inst = r["instance"]
        pool = r["utilization_screening_pool"]
        try:
            graph_path = resolve_path(r["graph_path"])
            with graph_path.open(encoding="utf-8") as f:
                graph = json.load(f)
            if graph["instance"] != inst:
                raise ValueError("Graph instance mismatch")

            mmcif_path = resolve_path(
                graph["qc"]["source_structure_path"]
            )
            import gzip

            with mmcif_path.open("rb") as check:
                magic = check.read(2)

            if magic == bytes.fromhex("1f8b"):
                with gzip.open(
                    str(mmcif_path), "rt", encoding="utf-8"
                ) as handle:
                    cif = MMCIF2Dict(handle)
            else:
                cif = MMCIF2Dict(str(mmcif_path))
            full_chains = polymer_sequences(cif)

            observed, roles = observed_by_chain(graph)
            temp = []

            for chain in sorted(observed):
                if chain not in full_chains:
                    raise ValueError(
                        "Polymer chain missing: " + chain
                    )
                temp.append(analyze_chain(
                    full_chains[chain],
                    observed[chain],
                    roles[chain],
                    chain,
                    inst,
                ))

            if not any(x["role"] == "NB" for x in temp):
                raise ValueError("No NB chain")
            if not any(x["role"] == "AG" for x in temp):
                raise ValueError("No AG chain")

            nb = [x for x in temp if x["role"] == "NB"]
            ag = [x for x in temp if x["role"] == "AG"]

            summary = {
                "instance": inst,
                "pdb_id": r["pdb_id"],
                "utilization_pool": pool,
                "coverage_status": "PASS",
                "nb_polymer_residues": sum(
                    x["polymer_length"] for x in nb
                ),
                "nb_observed_residues": sum(
                    x["observed_residues"] for x in nb
                ),
                "nb_missing_internal": sum(
                    x["missing_internal"] for x in nb
                ),
                "nb_missing_terminal": sum(
                    x["missing_n_terminal"]
                    + x["missing_c_terminal"]
                    for x in nb
                ),
                "ag_polymer_residues": sum(
                    x["polymer_length"] for x in ag
                ),
                "ag_observed_residues": sum(
                    x["observed_residues"] for x in ag
                ),
                "ag_missing_internal": sum(
                    x["missing_internal"] for x in ag
                ),
                "ag_missing_terminal": sum(
                    x["missing_n_terminal"]
                    + x["missing_c_terminal"]
                    for x in ag
                ),
                "cdr_validation": "PENDING_IMGT",
                "training_eligible": "FALSE",
            }

            instances.append(summary)
            details.extend(temp)
            counts[pool] += 1

            if pool in selected_pools:
                for x in nb:
                    fasta_entries.append((
                        "{}__{}".format(
                            inst, x["label_chain"]
                        ),
                        x["full_sequence"],
                    ))

        except Exception as exc:
            errors.append({
                "instance": inst,
                "pdb_id": r["pdb_id"],
                "pool": pool,
                "error_type": type(exc).__name__,
                "error": str(exc)[:400],
            })
            counts["AUDIT_ERROR"] += 1

        if index % 250 == 0:
            print(
                "AUDITED", index, "/", len(rows),
                "PASS", len(instances),
                "ERROR", len(errors),
                flush=True
            )

    if instances:
        save_csv(
            OUT / "07_full_coverage_manifest.csv",
            instances, list(instances[0])
        )
    if details:
        save_csv(
            OUT / "07_chain_coverage_details.csv",
            details, list(details[0])
        )

    save_csv(
        OUT / "07_coverage_errors.csv",
        errors,
        ["instance", "pdb_id", "pool",
         "error_type", "error"]
    )

    fasta = OUT / "07_nb_full_sequences.fasta"
    with fasta.open("w", encoding="utf-8") as f:
        for uid, sequence in fasta_entries:
            f.write(">{}\n{}\n".format(uid, sequence))

    summary = {
        "graph_bank": len(rows),
        "coverage_pass": len(instances),
        "audit_errors": len(errors),
        "pool_pass_counts": dict(counts),
        "primary_silver_nb_fasta_records":
            len(fasta_entries),
        "cdr_numbering_complete": False,
        "new_training_approvals": 0,
    }

    (OUT / "07_coverage_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n===== NAI-07A FULL POLYMER COVERAGE =====")
    print("Graph Bank:", len(rows))
    print("Coverage PASS:", len(instances))
    print("Audit ERROR:", len(errors))
    print("Pool Counts:", dict(counts))
    print("NB FASTA records:", len(fasta_entries))

    for pool in sorted(selected_pools):
        subset = [
            x for x in instances
            if x["utilization_pool"] == pool
        ]
        print("\nPOOL:", pool)
        print("Instances:", len(subset))
        print("With NB internal gaps:", sum(
            x["nb_missing_internal"] > 0 for x in subset
        ))
        print("With NB terminal gaps:", sum(
            x["nb_missing_terminal"] > 0 for x in subset
        ))
        print("With AG internal gaps:", sum(
            x["ag_missing_internal"] > 0 for x in subset
        ))
        print("With AG terminal gaps:", sum(
            x["ag_missing_terminal"] > 0 for x in subset
        ))

    print("\nSAVED:", OUT)
    print("CDR NUMBERING: PENDING IMGT")
    print("NEW TRAINING APPROVALS: 0")


if __name__ == "__main__":
    main()
