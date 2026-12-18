import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed/ppiref"
REPORT = ROOT / "reports"

BASE = PROC / "ppiref50k_curation_manifest.csv"
MAPPING = PROC / "ppiref_residue_mapping.csv"
SEQ_QC = PROC / "ppiref50k_rebuilt_test_sequence_qc.csv"
GLOBAL_QC = REPORT / "ppiref50k_all_polymer_sequence_audit.csv"
CCD_QC = REPORT / "ppiref50k_ccd_parent_chain_qc.csv"
STRUCT_QC = PROC / "ppiref50k_structure_qc_v2.csv"

OUTPUT = PROC / "ppiref50k_final_manifest.csv"
READY_LIST = PROC / "ppiref50k_training_interfaces.csv"
REVIEW_LIST = REPORT / "ppiref50k_final_review_interfaces.csv"
SUMMARY = REPORT / "ppiref50k_final_manifest_summary.json"

EXPECTED_INTERFACES = 51755

GOOD_GLOBAL = {
    "PASS_EXACT",
    "PASS_NONCANONICAL",
    "PASS_AMBIGUOUS",
    "PASS_MONOMER_VARIANT",
}

GOOD_SEQUENCE = {
    "SEQUENCE_QC_PASS",
    "SEQUENCE_QC_PASS_NONCANONICAL",
}

GOOD_STRUCTURE = {
    "STRUCTURE_QC_PASS",
    "STRUCTURE_QC_PASS_WITH_FLAGS",
}

def read_csv(path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)

def unique_index(rows, key_func, label):
    result = {}
    for row in rows:
        key = key_func(row)
        if key in result:
            raise ValueError(f"Duplicate {label}: {key}")
        result[key] = row
    return result

def chain_key(row):
    return (
        row["pdb_id"].lower(),
        row["label_chain_id"]
    )

def ppi_key(row):
    return row["ppi_id"]

# 1. Load existing interface-level QC.
base_fields, base_rows = read_csv(BASE)
_, seq_rows = read_csv(SEQ_QC)
_, struct_rows = read_csv(STRUCT_QC)

base = unique_index(base_rows, ppi_key, "base PPI")
sequence = unique_index(seq_rows, ppi_key, "sequence PPI")
structure = unique_index(struct_rows, ppi_key, "structure PPI")

assert len(base) == EXPECTED_INTERFACES
assert set(base) == set(sequence) == set(structure), (
    "Interface ID sets differ among QC inputs"
)

# 2. Load polymer chain QC.
_, global_rows = read_csv(GLOBAL_QC)
_, ccd_rows = read_csv(CCD_QC)

global_qc = unique_index(
    global_rows, chain_key, "global chain"
)
ccd_qc = unique_index(
    ccd_rows, chain_key, "CCD chain"
)

# 3. Identify original chains used by each PPI.
# Mapping rows are streamed; do not load all residues.
ppi_chains = defaultdict(set)
ppi_mapping_rows = Counter()

with MAPPING.open(newline="") as f:
    for row in csv.DictReader(f):
        ppi = row["ppi_id"]
        if ppi not in base:
            continue

        if row["mapping_status"] not in {
            "MAPPED",
            "MAPPED_DUPLICATE_ATOM",
        }:
            continue

        label = row["original_label_chain_id"]
        if not label:
            continue

        key = (row["pdb_id"].lower(), label)
        ppi_chains[ppi].add(key)
        ppi_mapping_rows[ppi] += 1

# 4. Integrate QC at interface level.
results = []
status_counts = Counter()
review_reasons = Counter()
flag_counts = Counter()
mapping_counts = Counter()
global_status_counts = Counter()

for ppi in sorted(base):
    original = base[ppi]
    sq = sequence[ppi]
    st = structure[ppi]

    reasons = set()
    flags = set()

    # Mapping QC: unapproved recovery candidates
    # must not be automatically promoted.
    mapping_status = original.get(
        "mapping_status", ""
    )

    mapping_counts[mapping_status] += 1

    if mapping_status != "DIRECT_MAPPING_COMPLETE":
        reasons.add(
            "MAPPING_NOT_DIRECT_COMPLETE"
        )

    # Interface residue sequence agreement.
    sequence_status = sq["final_sequence_qc"]

    if sequence_status not in GOOD_SEQUENCE:
        reasons.add("INTERFACE_SEQUENCE_REVIEW")
    elif sequence_status == "SEQUENCE_QC_PASS_NONCANONICAL":
        flags.add("INTERFACE_NONCANONICAL")

    # Structure integrity.
    structure_status = st["structure_qc"]

    if structure_status not in GOOD_STRUCTURE:
        reasons.add("STRUCTURE_REVIEW")

    if structure_status == "STRUCTURE_QC_PASS_WITH_FLAGS":
        for flag in st.get("flags", "").split(";"):
            if flag:
                flags.add(flag.split(":")[0])

    if st.get("case_remap_status") == (
        "CASE_MATCH_GEOMETRY_RECHECKED"
    ):
        flags.add("CHAIN_CASE_REMAP")

    # Global full-chain sequence / CCD parent QC.
    chains = ppi_chains.get(ppi, set())

    if len(chains) != 2:
        reasons.add("MAPPING_CHAIN_COUNT_NOT_TWO")

    chain_statuses = []
    chain_descriptions = []

    for key in sorted(chains):
        global_row = global_qc.get(key)
        chain_text = f"{key[0]}:{key[1]}"

        if global_row is None:
            reasons.add("GLOBAL_CHAIN_QC_MISSING")
            chain_descriptions.append(
                f"{chain_text}:MISSING"
            )
            continue

        gs = global_row["status"]
        global_status_counts[gs] += 1

        chain_descriptions.append(
            f"{chain_text}:{gs}"
        )
        chain_statuses.append(gs)

        if gs in GOOD_GLOBAL:
            if gs != "PASS_EXACT":
                flags.add("GLOBAL_" + gs)

        elif gs == "REVIEW_AA_MISMATCH":
            parent_row = ccd_qc.get(key)

            if (
                parent_row is not None
                and parent_row["status"] ==
                    "PARENT_VERIFIED_WITH_MODIFICATION_FLAG"
            ):
                flags.add("CCD_PARENT_VERIFIED")
            else:
                reasons.add("GLOBAL_PARENT_UNRESOLVED")

        else:
            reasons.add("GLOBAL_" + gs)

    if reasons:
        final_status = "REVIEW"
    elif flags:
        final_status = "READY_WITH_FLAGS"
    else:
        final_status = "PRETRAIN_READY"

    status_counts[final_status] += 1

    for reason in reasons:
        review_reasons[reason] += 1

    for flag in flags:
        flag_counts[flag] += 1

    record = dict(original)

    # Preserve the previous manifest's columns,
    # except for QC fields replaced by current results.
    record.update({
        "final_curation_status": final_status,
        "final_review_reasons": ";".join(sorted(reasons)),
        "final_flags": ";".join(sorted(flags)),
        "final_sequence_qc": sequence_status,
        "final_structure_qc": structure_status,
        "final_mapping_status": mapping_status,
        "original_chain_count": len(chains),
        "original_chain_ids": ";".join(
            f"{pdb}:{label}" for pdb, label in sorted(chains)
        ),
        "global_chain_qc": ";".join(chain_descriptions),
        "mapped_interface_residue_rows":
            ppi_mapping_rows[ppi],
        "actual_structure_chain_1":
            st.get("actual_chain_1", ""),
        "actual_structure_chain_2":
            st.get("actual_chain_2", ""),
        "structure_qc_flags": st.get("flags", ""),
    })

    results.append(record)

# 5. Write final outputs.
new_fields = [
    "final_curation_status",
    "final_review_reasons",
    "final_flags",
    "final_sequence_qc",
    "final_structure_qc",
    "final_mapping_status",
    "original_chain_count",
    "original_chain_ids",
    "global_chain_qc",
    "mapped_interface_residue_rows",
    "actual_structure_chain_1",
    "actual_structure_chain_2",
    "structure_qc_flags",
]

fields = list(base_fields)
for field in new_fields:
    if field not in fields:
        fields.append(field)

with OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=fields, extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(results)

ready = [
    r for r in results
    if r["final_curation_status"] != "REVIEW"
]
review = [
    r for r in results
    if r["final_curation_status"] == "REVIEW"
]

with READY_LIST.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "ppi_id",
            "interface_structure_path",
            "final_curation_status",
            "final_flags",
        ],
    )
    writer.writeheader()
    for r in ready:
        writer.writerow({
            "ppi_id": r["ppi_id"],
            "interface_structure_path": r.get(
                "interface_structure_path", ""
            ),
            "final_curation_status":
                r["final_curation_status"],
            "final_flags": r["final_flags"],
        })

with REVIEW_LIST.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "ppi_id",
            "final_review_reasons",
            "final_sequence_qc",
            "final_structure_qc",
            "original_chain_ids",
            "global_chain_qc",
        ],
    )
    writer.writeheader()
    for r in review:
        writer.writerow({
            k: r.get(k, "") for k in writer.fieldnames
        })

summary = {
    "total_interfaces": len(results),
    "status_counts": dict(status_counts),
    "training_candidate_interfaces": len(ready),
    "review_interfaces": len(review),
    "mapping_status_counts": dict(mapping_counts),
    "review_reason_counts": dict(review_reasons),
    "flag_counts": dict(flag_counts),
    "global_chain_status_references": dict(global_status_counts),
    "structure_qc_source": str(STRUCT_QC),
    "sequence_qc_source": str(SEQ_QC),
    "global_qc_source": str(GLOBAL_QC),
    "ccd_qc_source": str(CCD_QC),
    "original_data_modified": False,
}

assert sum(status_counts.values()) == EXPECTED_INTERFACES

SUMMARY.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("=== PPIREF50K FINAL CURATION MANIFEST ===")
print("Total interfaces:", len(results))

print("\n=== FINAL STATUS ===")
for status, n in status_counts.most_common():
    print(f"{status}: {n}")

print("\n=== REVIEW REASONS ===")
for reason, n in review_reasons.most_common():
    print(f"{reason}: {n}")

print("\n=== FLAGS ===")
for flag, n in flag_counts.most_common():
    print(f"{flag}: {n}")

print("\nTraining candidates:", len(ready))
print("Review:", len(review))

print("\nSaved:", OUTPUT)
print("Saved:", READY_LIST)
print("Saved:", REVIEW_LIST)
print("Saved:", SUMMARY)
