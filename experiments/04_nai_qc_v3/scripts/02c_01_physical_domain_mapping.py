import csv
import gzip
import json
import os
import hashlib
import time

from pathlib import Path
from collections import Counter, defaultdict

START = time.perf_counter()

V3 = Path(os.environ["V3"])
BASE = Path(os.environ["DOMAIN"])
NUM = Path(os.environ["NUMBERING"])
CORE = Path(os.environ["FULL_CORE"])
OUT = Path(os.environ["MAP_OUT"])

CHAIN = BASE / "02a_chain_resolution/02a_nb_candidate_chains.csv"
SEL = NUM / "full_selection.csv"
SEQ = NUM / "full_sequence_results.csv"
DOM = NUM / "full_domain_candidates.csv"
RES = NUM / "full_residue_numbering.csv"
ATT = NUM / "full_attempt_results.csv"
EXC = NUM / "full_exceptions.csv"
POS = CORE / "position_aligned_sequence_registry.csv.gz"

REGIONS = (
    "FR1", "CDR1", "FR2", "CDR2",
    "FR3", "CDR3", "FR4"
)

EXPECTED = {
    CHAIN: "bdf08dc555b046108636e9aa459875cc69bc6990383e375631f053b3fd65a1d5",
    SEL: "a166343f7aa70516bbba303717ba7d61daa0b15a8e4f5ac9b0e50957ad979076",
    SEQ: "4521fbe73cef8dce9ba84a0df5066ae851d1d777165e31c756fb45577cf1efc1",
    DOM: "67b535e0a6f03b27e3bc09f2823fc54002b88d237fabd5ea97ebb290fd5cb66e",
    RES: "b68c04ac0b1ba96e21fc15233992c606414e160830290eb4aa593ffe3f3f58a2",
    ATT: "831fb13bdbabe316a5aca513553f1ab89edf01157f90a480dbc6af22a114c77f",
    EXC: "19d65b6ebe59eb42a89c99c616a595306428b61bf6417added082e0075844e23",
    POS: "0badf5e8ec46ff171a0f19c3be39a627bd3cdfb83e597b833266eaf2dee6775b",
}


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def unique_index(rows, key):
    result = {}
    for row in rows:
        k = row[key]
        require(k not in result, f"Duplicate {key}: {k}")
        result[k] = row
    return result


def region_of(p):
    for end, region in zip(
        (26, 38, 55, 65, 104, 117, 128),
        REGIONS
    ):
        if 1 <= p <= end:
            return region
    raise RuntimeError(f"Invalid IMGT position: {p}")


print("===== V3-02C-1 PHYSICAL DOMAIN MAPPING =====")

# ============================================================
# 1. Input integrity
# ============================================================

for path, expected in EXPECTED.items():
    require(
        sha256(path) == expected,
        f"Input hash mismatch: {path}"
    )
    print("HASH_PASS:", path.name)

selection = unique_index(read_csv(SEL), "sequence_id")
sequence_results = unique_index(read_csv(SEQ), "sequence_id")
domains = unique_index(read_csv(DOM), "domain_id")

chains = read_csv(CHAIN)
residues = read_csv(RES)
attempts = read_csv(ATT)
exceptions = read_csv(EXC)

require(len(selection) == 1200, "Selection count mismatch")
require(len(sequence_results) == 1200, "Sequence count mismatch")
require(len(domains) == 1209, "Domain count mismatch")
require(len(chains) == 3456, "Chain count mismatch")
require(len(residues) == 147722, "Residue count mismatch")
require(len(attempts) == 1242, "Attempt count mismatch")
require(len(exceptions) == 33, "Exception count mismatch")

require(
    set(selection) == set(sequence_results),
    "Sequence ID set mismatch"
)

for sid, row in selection.items():
    seq = row["sequence"]

    require(
        sid == "NB_FULL_" + hashlib.sha256(
            seq.encode()
        ).hexdigest(),
        f"Sequence hash mismatch: {sid}"
    )

    require(
        len(seq) == int(row["sequence_length"]),
        f"Sequence length mismatch: {sid}"
    )

print("INPUT_CARDINALITY: PASS")

# ============================================================
# 2. Domain and residue reconstruction
# ============================================================

domains_by_sequence = defaultdict(list)
residues_by_domain = defaultdict(list)
attempts_by_sequence = defaultdict(list)

for row in domains.values():
    sid = row["sequence_id"]
    require(sid in selection, "Unknown domain sequence")
    domains_by_sequence[sid].append(row)

for row in residues:
    did = row["domain_id"]

    require(did in domains, "Orphan residue domain")
    require(
        row["sequence_id"] == domains[did]["sequence_id"],
        "Residue/domain sequence ID mismatch"
    )

    residues_by_domain[did].append(row)

for row in attempts:
    require(
        row["sequence_id"] in selection,
        "Unknown attempt sequence"
    )
    attempts_by_sequence[row["sequence_id"]].append(row)

require(
    len({r["query_id"] for r in attempts}) == len(attempts),
    "Duplicate query ID"
)

require(
    Counter(r["status"] for r in attempts)
    == Counter({
        "RECONSTRUCTION_PASS": 1209,
        "NO_NUMBERING": 33
    }),
    "Attempt status mismatch"
)

require(
    {r["query_id"] for r in exceptions}
    == {
        r["query_id"] for r in attempts
        if r["status"] != "RECONSTRUCTION_PASS"
    },
    "Exception query mismatch"
)

domain_qc = {}

for did, d in domains.items():
    sid = d["sequence_id"]
    full = selection[sid]["sequence"]

    start = int(d["domain_start_1based"])
    end = int(d["domain_end_1based"])
    length = int(d["domain_length"])

    require(
        1 <= start <= end <= len(full),
        f"Invalid domain boundary: {did}"
    )

    require(
        end - start + 1 == length,
        f"Domain boundary length mismatch: {did}"
    )

    rr = sorted(
        residues_by_domain[did],
        key=lambda r: int(r["domain_sequence_index"])
    )

    require(len(rr) == length, f"Residue count: {did}")

    reconstructed = "".join(r["amino_acid"] for r in rr)

    require(
        reconstructed == d["domain_sequence"]
        == full[start - 1:end],
        f"Domain reconstruction mismatch: {did}"
    )

    imgt_keys = set()
    region_counts = Counter()
    region_x_counts = Counter()

    for i, r in enumerate(rr, start=1):
        fi = int(r["full_sequence_index"])
        ip = int(r["imgt_position"])
        ins = r["imgt_insertion"]

        require(
            int(r["domain_sequence_index"]) == i,
            f"Noncontiguous domain index: {did}"
        )

        require(
            fi == start + i - 1,
            f"Full sequence index mismatch: {did}"
        )

        require(
            full[fi - 1] == r["amino_acid"],
            f"Residue identity mismatch: {did}"
        )

        require(
            (ip, ins) not in imgt_keys,
            f"Duplicate IMGT position: {did}"
        )

        require(
            r["imgt_label"] == f"{ip}{ins}",
            f"IMGT label mismatch: {did}"
        )

        require(
            r["region"] == region_of(ip),
            f"Region mismatch: {did}"
        )

        require(
            r["training_eligible"] == "FALSE",
            "Unexpected training approval"
        )

        imgt_keys.add((ip, ins))
        region_counts[r["region"]] += 1

        if r["amino_acid"] == "X":
            region_x_counts[r["region"]] += 1

    require(
        reconstructed.count("X") == int(d["domain_x_count"]),
        f"X count mismatch: {did}"
    )

    for cdr in ("CDR1", "CDR2", "CDR3"):
        require(
            region_counts[cdr] == int(d[cdr.lower() + "_length"]),
            f"CDR length mismatch: {did}"
        )

        require(
            region_x_counts[cdr]
            == int(d[cdr.lower() + "_x_count"]),
            f"CDR X count mismatch: {did}"
        )

    flags = []

    if d["chain_type"] != "H":
        flags.append("NON_HEAVY_VARIABLE_DOMAIN")

    if reconstructed.count("X"):
        flags.append("DOMAIN_CONTAINS_X")

    if reconstructed.count("X") / length > 0.5:
        flags.append("DOMAIN_X_FRACTION_OVER_0_5")

    if any(region_x_counts[c] for c in ("CDR1", "CDR2", "CDR3")):
        flags.append("CDR_CONTAINS_X")

    if int(rr[0]["imgt_position"]) > 1:
        flags.append("IMGT_N_TERMINAL_COVERAGE_GAP")

    if int(rr[-1]["imgt_position"]) < 128:
        flags.append("IMGT_C_TERMINAL_COVERAGE_GAP")

    missing_regions = [
        region for region in REGIONS
        if region_counts[region] == 0
    ]

    if missing_regions:
        flags.append("MISSING_IMGT_REGION")

    domain_qc[did] = {
        "first_imgt_label": rr[0]["imgt_label"],
        "last_imgt_label": rr[-1]["imgt_label"],
        "region_counts_json": json.dumps(dict(region_counts)),
        "region_x_counts_json": json.dumps(dict(region_x_counts)),
        "missing_regions_json": json.dumps(missing_regions),
        "review_flags_json": json.dumps(flags),
        "numbering_validation_status": "PASS",
        "domain_completeness_status": "PENDING",
    }

    residues_by_domain[did] = rr

print("DOMAIN_RECONSTRUCTION_PASS:", len(domains))
print("NUMBERED_RESIDUE_VALIDATION_PASS:", len(residues))

# ============================================================
# 3. Sequence-level cardinality and overlap
# ============================================================

heavy_distribution = Counter()
sequence_review = []

for sid, result in sequence_results.items():
    dd = sorted(
        domains_by_sequence[sid],
        key=lambda d: int(d["domain_start_1based"])
    )

    previous_end = 0

    for d in dd:
        start = int(d["domain_start_1based"])
        end = int(d["domain_end_1based"])

        require(
            start > previous_end,
            f"Overlapping domains: {sid}"
        )
        previous_end = end

    heavy_count = sum(d["chain_type"] == "H" for d in dd)

    require(
        len(dd) == int(result["domain_count"]),
        f"Domain count mismatch: {sid}"
    )

    require(
        heavy_count == int(result["heavy_domain_count"]),
        f"Heavy count mismatch: {sid}"
    )

    require(
        len(attempts_by_sequence[sid])
        == int(result["attempt_count"]),
        f"Attempt count mismatch: {sid}"
    )

    heavy_distribution[heavy_count] += 1

    flags = []

    if heavy_count == 0:
        flags.append("HOLD_NO_HEAVY_DOMAIN")

    if heavy_count > 1:
        flags.append("MULTIPLE_HEAVY_DOMAINS")

    if any(d["chain_type"] != "H" for d in dd):
        flags.append("NON_HEAVY_DOMAIN_PRESENT")

    if result["search_limit_reached"].lower() == "true":
        flags.append("SEARCH_LIMIT_REACHED")

    if json.loads(result["unresolved_regions_json"]):
        flags.append("UNRESOLVED_SEARCH_FRAGMENT")

    if flags:
        sequence_review.append({
            "sequence_id": sid,
            "sequence_length": result["sequence_length"],
            "heavy_domain_count": heavy_count,
            "physical_chains_json":
                selection[sid]["physical_chains_json"],
            "review_flags_json": json.dumps(flags),
            "unresolved_regions_json":
                result["unresolved_regions_json"],
            "training_eligible": "FALSE",
        })

print("DOMAIN_OVERLAP_VALIDATION: PASS")
print("HEAVY_DOMAIN_DISTRIBUTION:", dict(heavy_distribution))

# ============================================================
# 4. Physical chain linkage
# ============================================================

chain_index = {}
chains_by_sequence = defaultdict(set)

for c in chains:
    key = (c["pdb_id"], c["label_asym_id"])
    sid = c["full_sequence_id"]

    require(key not in chain_index, f"Duplicate chain: {key}")
    require(sid in selection, f"Unknown chain sequence: {sid}")

    require(
        c["position_aligned_sequence"] == selection[sid]["sequence"],
        f"Physical chain sequence mismatch: {key}"
    )

    chain_index[key] = c
    chains_by_sequence[sid].add(key)

for sid, row in selection.items():
    expected_keys = {
        tuple(x) for x in json.loads(row["physical_chains_json"])
    }

    require(
        chains_by_sequence[sid] == expected_keys,
        f"Physical chain link mismatch: {sid}"
    )

    require(
        len(expected_keys) == int(row["physical_chain_count"]),
        f"Physical chain count mismatch: {sid}"
    )

print("PHYSICAL_CHAIN_LINKAGE: PASS")

# ============================================================
# 5. Stream frozen position registry once
# ============================================================

positions = {}
scanned = 0

with gzip.open(POS, "rt", newline="") as f:
    for row in csv.DictReader(f):
        scanned += 1

        ck = (row["pdb_id"], row["label_asym_id"])

        if ck in chain_index:
            idx = int(row["sequence_index"])
            key = (*ck, idx)

            require(
                key not in positions,
                f"Duplicate polymer position: {key}"
            )

            c = chain_index[ck]
            seq = c["position_aligned_sequence"]

            require(
                row["entity_id"] == c["entity_id"],
                f"Entity mismatch: {key}"
            )

            require(
                1 <= idx <= len(seq),
                f"Invalid polymer index: {key}"
            )

            require(
                row["position_aligned_aa"] == seq[idx - 1],
                f"Polymer residue mismatch: {key}"
            )

            positions[key] = {
                "label_seq_id": row["label_seq_id"],
                "amino_acid": row["position_aligned_aa"],
                "raw_component_alternatives":
                    row["raw_component_alternatives"],
                "numbered_atom_site_present":
                    row["numbered_atom_site_present"],
                "projection_source": row["projection_source"],
                "projection_reason": row["projection_reason"],
            }

        if scanned % 500000 == 0:
            print(
                "POSITION_REGISTRY_SCANNED:", scanned,
                "MATCHED:", len(positions),
                flush=True
            )

require(
    scanned == 2857330,
    "Frozen position registry row count mismatch"
)

expected_positions = sum(
    len(c["position_aligned_sequence"])
    for c in chains
)

require(
    len(positions) == expected_positions,
    "Physical polymer position coverage mismatch"
)

print("POLYMER_POSITION_LINKAGE: PASS")
print("MATCHED_POLYMER_POSITIONS:", len(positions))

# ============================================================
# 6. Expand sequence domains to physical domains
# ============================================================

physical_domains = []
physical_residues = []
chain_results = []

for n, c in enumerate(chains, start=1):
    pdb = c["pdb_id"]
    chain = c["label_asym_id"]
    sid = c["full_sequence_id"]

    dd = domains_by_sequence[sid]

    heavy_count = sum(d["chain_type"] == "H" for d in dd)

    chain_results.append({
        "pdb_id": pdb,
        "label_asym_id": chain,
        "entity_id": c["entity_id"],
        "sequence_id": sid,
        "domain_count": len(dd),
        "heavy_domain_count": heavy_count,
        "status": (
            "HEAVY_DOMAIN_CANDIDATE_FOUND"
            if heavy_count else "HOLD_NO_HEAVY_DOMAIN"
        ),
        "training_eligible": "FALSE",
    })

    for d in dd:
        did = d["domain_id"]

        physical_id = "NAI3_DOM_" + hashlib.sha256(
            json.dumps(
                [pdb, chain, did],
                separators=(",", ":")
            ).encode()
        ).hexdigest()

        rr = residues_by_domain[did]

        observed = 0
        cdr_observed = Counter()
        label_ids = set()

        for r in rr:
            idx = int(r["full_sequence_index"])
            key = (pdb, chain, idx)

            require(key in positions, f"Missing position: {key}")

            p = positions[key]

            require(
                p["amino_acid"] == r["amino_acid"],
                f"Physical residue mismatch: {key}"
            )

            require(
                p["label_seq_id"] not in label_ids,
                f"Duplicate label_seq_id: {physical_id}"
            )

            label_ids.add(p["label_seq_id"])

            present = (
                p["numbered_atom_site_present"].upper() == "TRUE"
            )

            observed += int(present)

            if present:
                cdr_observed[r["region"]] += 1

            physical_residues.append({
                "physical_domain_id": physical_id,
                "pdb_id": pdb,
                "label_asym_id": chain,
                "entity_id": c["entity_id"],
                "sequence_id": sid,
                "sequence_domain_id": did,
                "domain_sequence_index":
                    r["domain_sequence_index"],
                "full_sequence_index": idx,
                "label_seq_id": p["label_seq_id"],
                "amino_acid": r["amino_acid"],
                "imgt_position": r["imgt_position"],
                "imgt_insertion": r["imgt_insertion"],
                "imgt_label": r["imgt_label"],
                "region": r["region"],
                "raw_component_alternatives":
                    p["raw_component_alternatives"],
                "projection_source": p["projection_source"],
                "projection_reason": p["projection_reason"],
                "numbered_atom_site_present":
                    p["numbered_atom_site_present"],
                "structural_qc_status": "PENDING",
                "training_eligible": "FALSE",
            })

        physical_domains.append({
            "physical_domain_id": physical_id,
            "pdb_id": pdb,
            "label_asym_id": chain,
            "entity_id": c["entity_id"],
            "structure_content_sha256":
                c["structure_content_sha256"],
            **d,
            **domain_qc[did],
            "atom_site_present_residue_count": observed,
            "atom_site_absent_residue_count": len(rr) - observed,
            "atom_site_presence_fraction":
                round(observed / len(rr), 6),
            "region_atom_site_present_counts_json":
                json.dumps(dict(cdr_observed)),
            "source_domain_mapping_status": "PENDING",
            "structural_qc_status": "PENDING",
            "biological_partner_status": "PENDING",
            "training_eligible": "FALSE",
        })

    if n % 500 == 0:
        print(
            "PHYSICAL_CHAINS_MAPPED:", n, "/", len(chains),
            "DOMAINS:", len(physical_domains),
            flush=True
        )

# ============================================================
# 7. Final consistency validation
# ============================================================

expected_domain_count = sum(
    len(domains_by_sequence[c["full_sequence_id"]])
    for c in chains
)

expected_residue_count = sum(
    int(d["domain_length"])
    for c in chains
    for d in domains_by_sequence[c["full_sequence_id"]]
)

require(
    len(physical_domains) == expected_domain_count,
    "Physical domain expansion mismatch"
)

require(
    len(physical_residues) == expected_residue_count,
    "Physical residue expansion mismatch"
)

require(
    len({
        d["physical_domain_id"] for d in physical_domains
    }) == len(physical_domains),
    "Duplicate physical domain ID"
)

require(
    len(chain_results) == 3456,
    "Physical chain result count mismatch"
)

for path, expected in EXPECTED.items():
    require(
        sha256(path) == expected,
        f"Input changed during mapping: {path}"
    )

print("FINAL_CONSISTENCY_VALIDATION: PASS")

# ============================================================
# 8. Save registries
# ============================================================

OUT.mkdir(parents=True, exist_ok=True)

sequence_domain_rows = [
    {**d, **domain_qc[did]}
    for did, d in domains.items()
]

outputs = {
    "sequence_domain_validation.csv": sequence_domain_rows,
    "physical_domain_registry.csv": physical_domains,
    "physical_domain_residue_registry.csv.gz": physical_residues,
    "physical_chain_domain_status.csv": chain_results,
    "sequence_domain_review.csv": sequence_review,
}

output_manifest = {}

for name, rows in outputs.items():
    require(bool(rows), f"Unexpected empty output: {name}")

    path = OUT / name

    write_csv(path, rows, list(rows[0]))

    output_manifest[name] = {
        "rows": len(rows),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }

    print("SAVED:", name, "ROWS:", len(rows))

summary = {
    "sequence_count": len(selection),
    "sequence_domain_count": len(domains),
    "sequence_numbered_residue_count": len(residues),
    "physical_chain_count": len(chains),
    "physical_domain_count": len(physical_domains),
    "physical_domain_residue_count": len(physical_residues),
    "heavy_domain_distribution": dict(heavy_distribution),
    "sequence_domain_chain_type_counts": dict(Counter(
        d["chain_type"] for d in domains.values()
    )),
    "physical_domain_chain_type_counts": dict(Counter(
        d["chain_type"] for d in physical_domains
    )),
    "physical_chain_status_counts": dict(Counter(
        r["status"] for r in chain_results
    )),
    "sequence_domain_review_flag_counts": dict(Counter(
        flag
        for qc in domain_qc.values()
        for flag in json.loads(qc["review_flags_json"])
    )),
    "physical_domains_with_absent_positions": sum(
        d["atom_site_absent_residue_count"] > 0
        for d in physical_domains
    ),
    "physical_domains_with_x": sum(
        int(d["domain_x_count"]) > 0
        for d in physical_domains
    ),
    "position_registry_rows_scanned": scanned,
    "matched_polymer_positions": len(positions),
    "input_hashes": {
        str(p): h for p, h in EXPECTED.items()
    },
    "output_files": output_manifest,
    "numbering_validation_pass": True,
    "physical_mapping_pass": True,
    "input_unchanged": True,
    "existing_registry_modified": False,
    "source_domain_mapping_adjudicated": False,
    "vhh_identity_adjudicated": False,
    "structural_qc_adjudicated": False,
    "biological_partner_adjudicated": False,
    "training_approved_count": 0,
    "elapsed_seconds": round(time.perf_counter() - START, 3),
}

with (OUT / "physical_domain_mapping_summary.json").open("w") as f:
    json.dump(summary, f, indent=2)

print("\n===== MULTI-DOMAIN AND NON-HEAVY CASES =====")

for r in sequence_review:
    flags = json.loads(r["review_flags_json"])

    if any(
        flag in flags for flag in (
            "HOLD_NO_HEAVY_DOMAIN",
            "MULTIPLE_HEAVY_DOMAINS",
            "NON_HEAVY_DOMAIN_PRESENT"
        )
    ):
        print(json.dumps(r, ensure_ascii=False))

print("\n===== PHYSICAL DOMAIN MAPPING SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\nPHYSICAL_DOMAIN_MAPPING_COMPLETE")
