#!/usr/bin/env python3
"""PAIR-3D SAbDab2 Step 8-A: VH sequence reconstruction and quality audit.

Input: full instance and Nanobody residue mapping CSV. No third-party packages.
No CDR numbering, no contact labels, no filtering or source-file changes.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

CANONICAL = set('ACDEFGHIKLMNPQRSTVWY')
ALLOWED_AMBIGUOUS = set('XBZJUO')
EXPECTED_INSTANCE = ('instance', 'pdb_id', 'vh_length', 'nanobody_mapping_status')
EXPECTED_RESIDUE = ('instance', 'pdb_id', 'vh_sequence_index', 'vh_amino_acid', 'mapping_status')


def read_csv(path, required):
    with path.open('r', newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{path}: missing required columns: {sorted(missing)}')
        for line_no, row in enumerate(reader, start=2):
            yield line_no, row


def write_csv(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def clean(value):
    return (value or '').strip()


def int_or_none(raw):
    s = clean(raw)
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('./data_curation'))
    parser.add_argument('--outdir', type=Path, default=None)
    parser.add_argument('--strict', action='store_true', help='Exit with nonzero status if anomalies are reported')
    args = parser.parse_args()
    root = args.root
    instance_path = root / 'processed/sabdab2/sabdab2_full_instance_mapping.csv'
    residue_path = root / 'processed/sabdab2/sabdab2_full_nanobody_residue_mapping.csv'
    out = args.outdir or root / 'reports/sabdab2/cdr_qc/step8a'
    out.mkdir(parents=True, exist_ok=True)

    instances = {}
    for line, r in read_csv(instance_path, EXPECTED_INSTANCE):
        key = clean(r['instance'])
        if not key:
            raise ValueError(f'empty instance key at line {line}')
        if key in instances:
            raise ValueError(f'duplicate instance key {key!r} at line {line}')
        instances[key] = r

    # Only a few thousand instances; retain compact per-residue records in memory.
    grouped = defaultdict(list)
    residue_rows = 0
    orphan_instances = Counter()
    for line, r in read_csv(residue_path, EXPECTED_RESIDUE):
        residue_rows += 1
        key = clean(r['instance'])
        if key not in instances:
            orphan_instances[key] += 1
            continue
        grouped[key].append((clean(r['vh_sequence_index']), clean(r['vh_amino_acid']).upper(),
                             clean(r['mapping_status']), clean(r['pdb_id']), line))

    records = []
    issues = []
    unique = {}
    status_counts = Counter()
    issue_instance_counts = Counter()
    mapping_status_counts = Counter()
    print(f'INDEXED instances={len(instances)} residue_rows={residue_rows} orphan_rows={sum(orphan_instances.values())}')

    for n, (inst, info) in enumerate(instances.items(), start=1):
        rows = grouped.get(inst, [])
        flags = set()
        index_to_aa = {}
        index_to_status = defaultdict(set)
        observed_indices = []
        invalid_index_count = 0
        duplicate_indices = set()
        aa_issue_count = 0
        pdb_mismatch_count = 0
        for raw_idx, aa, mstatus, residue_pdb, line_no in rows:
            mapping_status_counts[mstatus or '<EMPTY>'] += 1
            idx = int_or_none(raw_idx)
            if idx is None or idx < 0:
                invalid_index_count += 1
                flags.add('INVALID_SEQUENCE_INDEX')
                continue
            observed_indices.append(idx)
            index_to_status[idx].add(mstatus)
            if residue_pdb != clean(info.get('pdb_id')):
                pdb_mismatch_count += 1
                flags.add('PDB_ID_MISMATCH')
            if len(aa) != 1 or (aa not in CANONICAL and aa not in ALLOWED_AMBIGUOUS):
                aa_issue_count += 1
                flags.add('INVALID_AMINO_ACID')
            elif aa not in CANONICAL:
                flags.add('AMBIGUOUS_OR_NONCANONICAL_AA')
            if idx in index_to_aa:
                duplicate_indices.add(idx)
                flags.add('DUPLICATE_SEQUENCE_INDEX')
                if index_to_aa[idx] != aa:
                    flags.add('CONFLICTING_AA_FOR_INDEX')
            else:
                index_to_aa[idx] = aa
        if not rows:
            flags.add('NO_RESIDUE_ROWS')
        if not index_to_aa:
            flags.add('NO_VALID_INDEXED_RESIDUES')

        sorted_indices = sorted(index_to_aa)
        first_idx = sorted_indices[0] if sorted_indices else None
        last_idx = sorted_indices[-1] if sorted_indices else None
        # Accept either 0-based or 1-based numbering only when contiguous from base.
        base = first_idx if first_idx in (0, 1) else None
        if sorted_indices and base is None:
            flags.add('UNEXPECTED_INDEX_START')
        gaps = []
        if sorted_indices:
            # Indices per VH are short; avoid scanning enormous corrupt ranges.
            if last_idx - first_idx <= 10000:
                gaps = sorted(set(range(first_idx, last_idx + 1)) - set(sorted_indices))
            else:
                flags.add('EXTREME_INDEX_RANGE')
            if gaps:
                flags.add('SEQUENCE_INDEX_GAPS')
        expected_length = int_or_none(info.get('vh_length'))
        if expected_length is None or expected_length < 1:
            flags.add('MISSING_OR_INVALID_VH_LENGTH')
        elif expected_length != len(index_to_aa):
            flags.add('VH_LENGTH_MISMATCH')
        if sorted_indices and base is not None and expected_length is not None:
            if last_idx != base + expected_length - 1:
                flags.add('INDEX_RANGE_LENGTH_MISMATCH')
        if clean(info.get('nanobody_mapping_status')) != 'MAPPED':
            flags.add('NB_CHAIN_MAPPING_REVIEW')

        # A full sequence is only published when its row coverage is demonstrably complete.
        exact_index_coverage = bool(sorted_indices and base is not None and
                                   not gaps and last_idx - base + 1 == len(index_to_aa) and
                                   expected_length == len(index_to_aa) and not duplicate_indices and
                                   not invalid_index_count and not pdb_mismatch_count and
                                   not aa_issue_count)
        sequence = ''.join(index_to_aa[i] for i in sorted_indices) if exact_index_coverage else ''
        if exact_index_coverage:
            digest = hashlib.sha256(sequence.encode('ascii')).hexdigest()
            if digest not in unique:
                unique[digest] = {'sequence_sha256': digest, 'vh_sequence': sequence,
                                  'length': len(sequence), 'instance_count': 0, 'instances': []}
            unique[digest]['instance_count'] += 1
            unique[digest]['instances'].append(inst)
            status = 'RECONSTRUCTED_CANONICAL' if set(sequence) <= CANONICAL else 'RECONSTRUCTED_AMBIGUOUS'
        else:
            digest = ''
            status = 'REVIEW_INCOMPLETE_OR_INCONSISTENT'
        status_counts[status] += 1
        for flag in flags:
            issue_instance_counts[flag] += 1
            issues.append({'instance': inst, 'pdb_id': clean(info.get('pdb_id')),
                           'issue': flag, 'details': ''})
        records.append({
            'instance': inst, 'pdb_id': clean(info.get('pdb_id')),
            'nanobody_mapping_status': clean(info.get('nanobody_mapping_status')),
            'vh_length_reported': clean(info.get('vh_length')),
            'residue_row_count': len(rows), 'unique_index_count': len(index_to_aa),
            'first_sequence_index': first_idx if first_idx is not None else '',
            'last_sequence_index': last_idx if last_idx is not None else '',
            'index_base': base if base is not None else '',
            'missing_index_count': len(gaps),
            'missing_indices_first_20': ';'.join(map(str, gaps[:20])),
            'duplicate_index_count': len(duplicate_indices),
            'invalid_index_rows': invalid_index_count,
            'invalid_aa_rows': aa_issue_count,
            'pdb_id_mismatch_rows': pdb_mismatch_count,
            'numbering_input_ready': 'YES' if status == 'RECONSTRUCTED_CANONICAL' else 'NO',
            'vh_sequence': sequence, 'sequence_sha256': digest,
            'reconstruction_status': status,
            'issue_flags': ';'.join(sorted(flags)),
        })
        if n % 500 == 0 or n == len(instances):
            print(f'PROCESSED {n}/{len(instances)} reconstructed={sum(v for k, v in status_counts.items() if k.startswith("RECONSTRUCTED"))}')

    unique_rows = []
    for item in unique.values():
        unique_rows.append({
            'sequence_sha256': item['sequence_sha256'], 'vh_sequence': item['vh_sequence'],
            'length': item['length'], 'instance_count': item['instance_count'],
            'representative_instance': item['instances'][0],
            'all_instances': ';'.join(item['instances']),
            'canonical_only': 'YES' if set(item['vh_sequence']) <= CANONICAL else 'NO',
        })
    unique_rows.sort(key=lambda x: (-x['instance_count'], x['sequence_sha256']))
    records_path = out / '08a_nanobody_vh_sequences.csv'
    unique_path = out / '08a_unique_vh_sequences.csv'
    review_path = out / '08a_vh_reconstruction_review.csv'
    summary_path = out / '08a_vh_reconstruction_summary.json'
    write_csv(records_path, list(records[0].keys()) if records else ['instance'], records)
    write_csv(unique_path, ['sequence_sha256', 'vh_sequence', 'length', 'instance_count',
                            'representative_instance', 'all_instances', 'canonical_only'], unique_rows)
    write_csv(review_path, ['instance', 'pdb_id', 'issue', 'details'], issues)
    summary = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'input_instance_mapping': str(instance_path),
        'input_nanobody_residue_mapping': str(residue_path),
        'total_instances': len(instances), 'input_residue_rows': residue_rows,
        'instances_with_residue_rows': sum(bool(grouped.get(k)) for k in instances),
        'reconstruction_status_counts': dict(status_counts),
        'unique_complete_vh_sequences': len(unique),
        'canonical_numbering_input_instances': status_counts['RECONSTRUCTED_CANONICAL'],
        'canonical_unique_vh_sequences': sum(x['canonical_only']=='YES' for x in unique_rows),
        'issue_instance_counts': dict(sorted(issue_instance_counts.items())),
        'residue_mapping_status_counts': dict(mapping_status_counts),
        'orphan_residue_instances': dict(orphan_instances),
        'output_files': [str(records_path), str(unique_path), str(review_path)],
        'notes': [
            'No filling of missing sequence indices or substitutions of ambiguous amino acids.',
            'Sequence may reconstruct despite missing 3D coordinates: numbering and structure validity are independent.',
            'A complete VH sequence is not automatically recognized as an antibody domain by IMGT/ANARCI.',
            'IMGT numbering, CDR labels, interface/contact labels, and instance exclusions were NOT generated.',
            'Numbering_input_ready requires only canonical residue sequence and exact index/length consistency; mapping review remains separately flagged.',
        ],
    }
    with summary_path.open('w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'SAVED {records_path}\nSAVED {unique_path}\nSAVED {review_path}\nSAVED {summary_path}')
    if args.strict and (issues or orphan_instances):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
