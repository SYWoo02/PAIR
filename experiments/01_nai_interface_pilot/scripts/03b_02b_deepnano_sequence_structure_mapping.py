#!/usr/bin/env python3
"""PAIR-3D 03b-2B: DeepNano source sequence to mmCIF mapping.

Read-only diagnostic. Does not approve labels or select index base.
"""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from Bio.Align import PairwiseAligner
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1


ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "experiments/01_nai_interface_pilot"
VAL = PILOT / "outputs/validation"
STRUCT = PILOT / "outputs/structure_resolution"

RAW = (
    ROOT / "data_curation/raw/deepnano/"
    "DeepNano-data/all_binding_site_data_5A.csv"
)


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, records, preferred):
    fields = preferred + sorted(
        {k for r in records for k in r} - set(preferred)
    )
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)


def cif_column(cif, key):
    v = cif.get(key, [])
    return v if isinstance(v, list) else [v]


def open_cif(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return MMCIF2Dict(f)
    return MMCIF2Dict(str(path))


def parse_sites(value):
    result = []
    for token in (value or "").split(","):
        token = token.strip()
        if token:
            result.append(int(token))
    return result


def get_polymer(cif, chain):
    asym = cif_column(cif, "_struct_asym.id")
    entities = cif_column(cif, "_struct_asym.entity_id")

    if len(asym) != len(entities):
        raise ValueError("Malformed _struct_asym table")

    chain_entities = dict(zip(asym, entities))
    if chain not in chain_entities:
        raise ValueError(f"Chain {chain} not in _struct_asym")

    target_entity = chain_entities[chain]

    ent = cif_column(cif, "_entity_poly_seq.entity_id")
    nums = cif_column(cif, "_entity_poly_seq.num")
    mons = cif_column(cif, "_entity_poly_seq.mon_id")

    if not (len(ent) == len(nums) == len(mons)):
        raise ValueError("Malformed _entity_poly_seq table")

    positions = []
    sequence = []

    for e, n, mon in zip(ent, nums, mons):
        if e != target_entity:
            continue

        positions.append(str(n))
        aa = seq1(mon.upper(), undef_code="X")
        sequence.append(aa if len(aa) == 1 else "X")

    if not positions:
        raise ValueError(
            f"No polymer sequence for {chain}"
        )

    if len(positions) != len(set(positions)):
        raise ValueError("Duplicate polymer position IDs")

    return "".join(sequence), positions, target_entity


def make_aligner():
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -4.0
    aligner.open_gap_score = -8.0
    aligner.extend_gap_score = -0.5

    # Free terminal gaps: supports a VHH segment within
    # a longer polymer without forcing mismatches at ends.
    # Biopython <= 1.85 / >= 1.86 compatibility.
    # Free terminal gaps for semiglobal alignment.
    if hasattr(aligner, "end_insertion_score"):
        aligner.end_insertion_score = 0.0
        aligner.end_deletion_score = 0.0
    else:
        aligner.target_end_gap_score = 0.0
        aligner.query_end_gap_score = 0.0
    return aligner


def alignment_mapping(alignment):
    """Source query index -> polymer target index."""
    mapping = {}

    target_blocks, source_blocks = alignment.aligned

    for (t0, t1), (s0, s1) in zip(
        target_blocks, source_blocks
    ):
        if t1 - t0 != s1 - s0:
            raise ValueError("Unequal aligned block length")

        for offset in range(t1 - t0):
            mapping[int(s0 + offset)] = int(t0 + offset)

    return mapping


def align_source(polymer, source):
    alignments = make_aligner().align(polymer, source)
    first = alignments[0]
    mapping = alignment_mapping(first)

    matches = sum(
        source[s] == polymer[t]
        for s, t in mapping.items()
    )

    aligned = len(mapping)
    identity = matches / aligned if aligned else 0.0
    coverage = aligned / len(source) if source else 0.0

    # Check whether an equally optimal second alignment
    # changes the source-to-polymer assignment.
    ambiguity = "NO"
    if len(alignments) > 1:
        second = alignment_mapping(alignments[1])
        if second != mapping:
            ambiguity = "YES"
        else:
            ambiguity = "POSSIBLE_OTHER_OPTIMA"

    return mapping, {
        "source_length": len(source),
        "polymer_length": len(polymer),
        "aligned_positions": aligned,
        "aligned_identity": round(identity, 6),
        "source_coverage": round(coverage, 6),
        "alignment_ambiguity": ambiguity,
        "alignment_optimum_count": str(len(alignments)),
    }


def is_observed(value):
    return str(value).strip().lower() in (
        "true", "1", "yes"
    )


def site_record(
    pid, role, base, original_index,
    source, polymer, positions, mapping, canonical
):
    # Interpret the same original integer using both bases.
    src = original_index - base

    out = {
        "pilot_id": pid,
        "role": role,
        "hypothesis": f"{base}-BASED",
        "original_site_index": original_index,
        "source_index_0base": src,
        "label_seq_id": "",
        "source_aa": "",
        "polymer_aa": "",
        "canonical_present": "FALSE",
        "coordinate_observed": "NOT_ASSESSED",
        "site_status": "",
    }

    if src < 0 or src >= len(source):
        out["site_status"] = "OUT_OF_SOURCE_RANGE"
        return out

    out["source_aa"] = source[src]

    if src not in mapping:
        out["site_status"] = "UNALIGNED_SOURCE_POSITION"
        return out

    poly_idx = mapping[src]
    label = positions[poly_idx]

    out["label_seq_id"] = label
    out["polymer_aa"] = polymer[poly_idx]

    if source[src] != polymer[poly_idx]:
        out["site_status"] = "SEQUENCE_MISMATCH"
        return out

    if label not in canonical:
        out["site_status"] = "OUTSIDE_CANONICAL_SCOPE"
        return out

    out["canonical_present"] = "TRUE"

    observed = canonical[label]
    out["coordinate_observed"] = (
        "TRUE" if observed else "FALSE"
    )
    out["site_status"] = (
        "MAPPED_OBSERVED" if observed
        else "MAPPED_NO_COORDINATE"
    )
    return out


def main():
    VAL.mkdir(parents=True, exist_ok=True)

    manifest = load_csv(
        PILOT / "outputs/selection/pilot_20_manifest.csv"
    )
    audits = load_csv(
        VAL / "03b_02a_original_annotation_link_audit.csv"
    )
    raw = load_csv(RAW)
    residue_rows = load_csv(
        STRUCT / "02d_02_canonical_residues.csv"
    )

    by_audit = {r["pilot_id"]: r for r in audits}
    by_canonical = defaultdict(lambda: defaultdict(dict))

    for r in residue_rows:
        pid = r["pilot_id"]
        role = r["role"]
        label = str(r["label_seq_id"])

        if label in by_canonical[pid][role]:
            raise ValueError(
                f"Duplicate canonical residue: {pid}/{role}/{label}"
            )

        by_canonical[pid][role][label] = is_observed(
            r["coordinate_mask"]
        )

    sites_out = []
    qc_out = []

    for pilot in manifest:
        if pilot["source_dataset"].lower() != "deepnano":
            continue

        pid = pilot["pilot_id"]
        report = {
            "pilot_id": pid,
            "pdb_id": pilot["pdb_id"],
            "status": "REVIEW",
            "source_link_verified": "FALSE",
            "index_base_confirmed": "FALSE",
            "residue_mapping_approved": "FALSE",
            "contact_labels_approved": "FALSE",
            "error": "",
        }

        local_sites = []

        try:
            audit = by_audit[pid]

            if audit["source_link_verified"] != "TRUE":
                raise ValueError(
                    "03b-2A source link not verified"
                )

            idx = int(audit["deepnano_raw_row_0base"])
            record = raw[idx]

            # Protect against incorrect raw-row association.
            if record["pdb"].lower() != pilot["pdb_id"].lower():
                raise ValueError("Raw row PDB mismatch")

            if (
                record["nanobody_chain"]
                    != audit["nb_auth_chain"]
                or record["antigen_chain"]
                    != audit["ag_auth_chain"]
            ):
                raise ValueError("Raw row auth-chain mismatch")

            cif = open_cif(pilot["structure_path"])

            report["source_link_verified"] = "TRUE"

            for role, chain_key, seq_key, sites_key in (
                (
                    "NB", "nb_chain",
                    "seq_nanobody", "binding_site_nanobody"
                ),
                (
                    "AG", "ag_chain",
                    "seq_antigen", "binding_site_antigen"
                ),
            ):
                chain = pilot[chain_key]
                source = record[seq_key].strip().upper()
                indices = parse_sites(record[sites_key])

                polymer, positions, entity = get_polymer(
                    cif, chain
                )

                mapping, alignment_stats = align_source(
                    polymer, source
                )

                for key, value in alignment_stats.items():
                    report[f"{role}_{key}"] = value

                report[f"{role}_entity_id"] = entity
                report[f"{role}_site_count"] = len(indices)

                for base in (0, 1):
                    results = [
                        site_record(
                            pid, role, base, original,
                            source, polymer, positions,
                            mapping,
                            by_canonical[pid][role],
                        )
                        for original in indices
                    ]

                    local_sites.extend(results)

                    prefix = f"{role}_base{base}"
                    counts = Counter(
                        r["site_status"] for r in results
                    )

                    report[f"{prefix}_observed"] = counts[
                        "MAPPED_OBSERVED"
                    ]
                    report[f"{prefix}_missing_coord"] = counts[
                        "MAPPED_NO_COORDINATE"
                    ]
                    report[f"{prefix}_mismatch"] = counts[
                        "SEQUENCE_MISMATCH"
                    ]
                    report[f"{prefix}_outside_scope"] = counts[
                        "OUTSIDE_CANONICAL_SCOPE"
                    ]
                    report[f"{prefix}_unaligned"] = counts[
                        "UNALIGNED_SOURCE_POSITION"
                    ]
                    report[f"{prefix}_out_of_range"] = counts[
                        "OUT_OF_SOURCE_RANGE"
                    ]

            issues = []

            for role in ("NB", "AG"):
                if report[f"{role}_source_coverage"] < 0.98:
                    issues.append(f"{role}_LOW_COVERAGE")

                if report[f"{role}_aligned_identity"] < 0.98:
                    issues.append(f"{role}_LOW_IDENTITY")

                if report[f"{role}_alignment_ambiguity"] != "NO":
                    issues.append(f"{role}_AMBIGUOUS_ALIGNMENT")

                for suffix in (
                    "mismatch", "outside_scope",
                    "unaligned", "out_of_range"
                ):
                    if report[f"{role}_base0_{suffix}"]:
                        issues.append(f"{role}_{suffix.upper()}")

            report["status"] = (
                "SEQUENCE_MAPPING_DIAGNOSTIC_COMPLETE"
                if not issues
                else "SEQUENCE_MAPPING_REVIEW"
            )
            report["issues"] = ";".join(issues)

            sites_out.extend(local_sites)

        except Exception as exc:
            report["status"] = "ERROR"
            report["error"] = (
                type(exc).__name__ + ": " + str(exc)
            )

        qc_out.append(report)

        print(
            pid,
            report["status"],
            "NB identity:",
            report.get("NB_aligned_identity", "-"),
            "AG identity:",
            report.get("AG_aligned_identity", "-"),
            "issues:",
            report.get("issues", ""),
            "error:",
            report["error"],
        )

    save_csv(
        VAL / "03b_02b_site_index_mapping.csv",
        sites_out,
        [
            "pilot_id", "role", "hypothesis",
            "original_site_index", "source_index_0base",
            "label_seq_id", "source_aa", "polymer_aa",
            "canonical_present", "coordinate_observed",
            "site_status",
        ],
    )

    save_csv(
        VAL / "03b_02b_sequence_mapping_qc.csv",
        qc_out,
        [
            "pilot_id", "pdb_id", "status",
            "source_link_verified", "index_base_confirmed",
            "residue_mapping_approved",
            "contact_labels_approved",
            "issues", "error",
        ],
    )

    summary = {
        "deepnano_instances": len(qc_out),
        "statuses": dict(Counter(
            r["status"] for r in qc_out
        )),
        "site_mapping_records": len(sites_out),
        "index_base_confirmed": False,
        "residue_mapping_approved": False,
        "contact_labels_approved": False,
    }

    (
        VAL / "03b_02b_summary.json"
    ).write_text(
        json.dumps(
            summary, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )

    print("\n===== 03B-2B SUMMARY =====")
    print(json.dumps(
        summary, ensure_ascii=False, indent=2
    ))


if __name__ == "__main__":
    main()
