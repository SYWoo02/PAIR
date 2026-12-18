#!/usr/bin/env python3
"""Join schema and coordinate audits, create non-destructive review queues.

No instance is excluded. Statuses are triage labels, NOT biological eligibility.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_rows(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def issues(s):
    return {x.strip() for x in (s or '').split(';') if x.strip()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('./data_curation'))
    args = p.parse_args()
    root = args.root
    mapping_path = root / 'reports/sabdab2/mapping_qc/02_mapping_instance_audit.csv'
    structure_path = root / 'reports/sabdab2/structure_qc/03_structure_coordinate_audit.csv'
    a = {r['instance']: r for r in read_rows(mapping_path)}
    b = {r['instance']: r for r in read_rows(structure_path)}
    if len(a) != len(b) or set(a) != set(b):
        raise SystemExit(f'Instance mismatch: mapping={len(a)} coordinate={len(b)} missing_in_coordinate={len(set(a)-set(b))} missing_in_mapping={len(set(b)-set(a))}. Run both audits on full dataset.')

    rows = []
    status_counts = Counter()
    overlap = Counter()
    for inst in sorted(a):
        m, c = a[inst], b[inst]
        mi, ci = issues(m.get('issues')), issues(c.get('issues'))
        if m.get('audit_status') not in ('SCHEMA_PASS', 'REVIEW') or c.get('coordinate_audit_status') not in ('COORDINATE_PASS', 'REVIEW'):
            raise SystemExit(f'Unexpected QC status for {inst}')
        mapping_review = m['audit_status'] == 'REVIEW'
        coord_review = c['coordinate_audit_status'] == 'REVIEW'
        overlap['both_review' if mapping_review and coord_review else 'mapping_only_review' if mapping_review else 'coordinate_only_review' if coord_review else 'both_pass'] += 1

        # Prioritize actionable failures before partial/multi-chain token reviews.
        severe = bool(ci) or bool(mi & {'NB_CHAIN_REVIEW', 'NB_RESIDUE_CHAIN_REVIEW', 'AG_NO_PROTEIN_REVIEW', 'MAPPED_MISSING_RESIDUE_KEY', 'STRUCTURE_FILE_MISSING', 'NO_RESIDUE_ROWS'})
        if severe:
            category = 'P1_IDENTITY_OR_COORDINATE_REVIEW'
        elif mapping_review:
            category = 'P2_PARTIAL_OR_TOKEN_REVIEW'
        else:
            category = 'P3_QC_CANDIDATE'
        status_counts[category] += 1
        rows.append({
            'instance': inst,
            'pdb_id': m.get('pdb_id', ''),
            'source_structure_path': c.get('source_structure_path', ''),
            'mapping_audit_status': m['audit_status'],
            'coordinate_audit_status': c['coordinate_audit_status'],
            'triage_priority': category,
            'mapping_issues': ';'.join(sorted(mi)),
            'coordinate_issues': ';'.join(sorted(ci)),
            'nb_mapped': c.get('nb_mapped', ''),
            'ag_mapped': c.get('ag_mapped', ''),
            'nb_mapped_missing_coordinates': c.get('nb_mapped_missing_coordinates', ''),
            'ag_mapped_missing_coordinates': c.get('ag_mapped_missing_coordinates', ''),
            'ag_unmatched_tokens': m.get('ag_unmatched_tokens', ''),
            'decision': 'UNDECIDED',
            'decision_reason': '',
        })
    cols = list(rows[0]) if rows else []
    order = {'P1_IDENTITY_OR_COORDINATE_REVIEW':0, 'P2_PARTIAL_OR_TOKEN_REVIEW':1, 'P3_QC_CANDIDATE':2}
    rows.sort(key=lambda r: (order[r['triage_priority']], r['instance']))
    out = root / 'reports/sabdab2/curation_triage'
    write_rows(out / '04_joint_qc_triage.csv', rows, cols)
    write_rows(out / '04_priority_review_queue.csv', [r for r in rows if r['triage_priority'] != 'P3_QC_CANDIDATE'], cols)
    summary = {
        'instances': len(rows), 'mapping_coordinate_overlap': dict(overlap),
        'triage_priority_counts': dict(status_counts),
        'coordinate_missing_residues_nb': sum(int(r['nb_mapped_missing_coordinates'] or 0) for r in rows),
        'coordinate_missing_residues_ag': sum(int(r['ag_mapped_missing_coordinates'] or 0) for r in rows),
        'notes': ['No records excluded', 'P3 is not final biological eligibility', 'P1/P2 are investigation queues', 'Neither audit establishes authentic NB–AG partner contacts, biological assembly, or amino-acid identity'],
    }
    (out / '04_joint_qc_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for f in ('04_joint_qc_triage.csv', '04_priority_review_queue.csv', '04_joint_qc_summary.json'):
        print('SAVED', out / f)

if __name__ == '__main__':
    main()
