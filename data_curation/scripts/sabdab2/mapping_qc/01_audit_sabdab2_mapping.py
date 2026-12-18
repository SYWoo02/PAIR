#!/usr/bin/env python3
"""Schema-first audit for SAbDab2 mapping outputs.

Does not guess instance joins, coordinates, or interface eligibility.
Run from any directory:
  python 01_audit_sabdab2_mapping.py --root ./data_curation
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

FILES = {
    'instances': 'processed/sabdab2/sabdab2_full_instance_mapping.csv',
    'nanobody_residues': 'processed/sabdab2/sabdab2_full_nanobody_residue_mapping.csv',
    'antigen_residues': 'processed/sabdab2/sabdab2_full_antigen_residue_mapping.csv',
    'antigen_tokens': 'reports/sabdab2/sabdab2_full_antigen_token_audit.csv',
}
SUMMARY = 'reports/sabdab2/sabdab2_full_mapping_summary.json'
STATUS_HINTS = ('status', 'mapping', 'review')

def audit_csv(path, sample_n=3):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if not cols:
            raise ValueError(f'No header in {path}')
        if len(cols) != len(set(cols)):
            raise ValueError(f'Duplicate column names in {path}: {cols}')
        nulls = Counter()
        candidates = [c for c in cols if any(h in c.lower() for h in STATUS_HINTS)]
        freq = defaultdict(Counter)
        rows, samples = 0, []
        for row in reader:
            rows += 1
            if len(samples) < sample_n:
                samples.append(row)
            for c in cols:
                if not (row.get(c) or '').strip():
                    nulls[c] += 1
            for c in candidates:
                v = (row.get(c) or '').strip()
                if v:
                    freq[c][v] += 1
        return {
            'rows': rows, 'columns': cols,
            'null_count': dict(nulls),
            'status_like_column_counts': {c: dict(cnt.most_common(100)) for c, cnt in freq.items()},
            'status_count_truncated_at_100_categories': True,
            'sample_rows': samples,
        }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True, help='data_curation directory')
    parser.add_argument('--out-dir', type=Path, default=None)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    out_dir = args.out_dir or root / 'reports' / 'sabdab2' / 'mapping_qc'
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = {'root': str(root), 'files': {}, 'notes': [
        'Statuses and non-null values alone do not verify chain/residue mapping correctness.',
        'Interface eligibility requires inspecting coordinate structures and actual cross-chain contacts.',
        'Do not sum status counts across different mapping levels as if they were instances.',
    ]}
    for name, rel in FILES.items():
        path = root / rel
        print(f'[{name}] {path}', flush=True)
        if not path.is_file():
            audit['files'][name] = {'missing': True, 'path': str(path)}
            print('  MISSING', flush=True)
            continue
        result = audit_csv(path)
        result['path'] = str(path)
        audit['files'][name] = result
        print(f"  rows={result['rows']:,} cols={len(result['columns'])}", flush=True)
        print('  COLUMNS:', ', '.join(result['columns']), flush=True)
        for c, counts in result['status_like_column_counts'].items():
            if len(counts) <= 30:
                print('  STATUS', c, json.dumps(counts, ensure_ascii=False), flush=True)
    summary_path = root / SUMMARY
    if summary_path.is_file():
        try:
            audit['original_summary'] = json.loads(summary_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as ex:
            audit['original_summary_error'] = str(ex)
    else:
        audit['original_summary_missing'] = str(summary_path)
    target = out_dir / '01_mapping_schema_audit.json'
    target.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nSAVED {target}', flush=True)
    print('NEXT: Review actual join keys and coordinate paths before interface extraction.', flush=True)

if __name__ == '__main__':
    main()
