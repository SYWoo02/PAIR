#!/usr/bin/env python3
"""Step 7-B: non-destructive exception triage for SAbDab2 partner/assembly audit.

Reads step 07 output. Standard library only.
Does not apply biological assembly transforms; does not change input or assign labels.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def load(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def split_issues(value):
    return {x.strip() for x in (value or '').split(';') if x.strip()}


def classify(row):
    issues = split_issues(row.get('issues'))
    geom = (row.get('geometry_status') or '').strip()
    nb, ag = (row.get('nb_label_chain') or '').strip(), (row.get('ag_label_chain') or '').strip()
    if not nb or not ag or 'UNRESOLVED_CHAIN_PAIR' in issues or geom == 'MISSING_MAPPED_SIDE':
        return 'P1_CHAIN_MAPPING_REPAIR', 'Check source chain labels, residue mapping and antigen token resolution'
    if 'NO_COORDINATES_FOR_PAIR' in geom or any('NO_COORDINATES' in x for x in issues):
        return 'P2_COORDINATE_REPAIR', 'Inspect mapped heavy atoms, alternate location and coordinate support'
    if 'NO_SHARED_ANNOTATED_ASSEMBLY' in issues or 'ASSEMBLY_METADATA_MISSING' in issues:
        return 'P3_ASSEMBLY_RECONSTRUCTION', 'Inspect _assembly_gen and transformed physical chain copies'
    if geom in ('NEAR_5_TO_10A', 'DISTANT_GT_10A'):
        return 'P3_ASSEMBLY_RECONSTRUCTION', 'Recalculate inter-chain distances after assembly operators'
    if row.get('status') == 'REVIEW':
        return 'P4_METADATA_REVIEW', 'Inspect remaining metadata flags manually'
    return 'P5_METADATA_CANDIDATE', 'Keep for later validation and duplicate/label audit'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('./data_curation'))
    p.add_argument('--input', type=Path)
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    path = args.input or args.root / 'reports/sabdab2/partner_assembly_qc/07_partner_assembly_audit.csv'
    out = args.output_dir or args.root / 'reports/sabdab2/partner_assembly_qc/step7b'
    out.mkdir(parents=True, exist_ok=True)
    rows = load(path)
    expected = {'instance','pdb_id','nb_label_chain','ag_label_chain','geometry_status', 'issues','status','source_structure_path'}
    if not rows or not expected.issubset(rows[0]):
        raise ValueError(f'Missing columns: {sorted(expected - (rows[0].keys() if rows else set()))}')
    triaged = []
    counter = Counter()
    instances = defaultdict(set)
    for row in rows:
        priority, next_action = classify(row)
        r = dict(row)
        r['triage_priority'] = priority
        r['recommended_action'] = next_action
        r['has_geometry_distance'] = str(bool((row.get('min_heavy_distance_A') or '').strip()))
        triaged.append(r)
        counter[priority] += 1
        instances[priority].add(row['instance'])
    fields = list(rows[0].keys()) + ['triage_priority','recommended_action','has_geometry_distance']
    save(out / '07b_all_pair_triage.csv', triaged, fields)
    review = [r for r in triaged if r['triage_priority'] != 'P5_METADATA_CANDIDATE']
    save(out / '07b_review_pair_queue.csv', review, fields)
    assembly = [r for r in review if r['triage_priority'] == 'P3_ASSEMBLY_RECONSTRUCTION']
    save(out / '07b_assembly_reconstruction_queue.csv', assembly, fields)
    issue_by_instance = defaultdict(set)
    for r in review:
        issue_by_instance[r['instance']].add(r['triage_priority'])
    summary = {
        'input': str(path), 'total_pair_rows': len(rows),
        'review_pair_rows': len(review), 'review_instances': len(issue_by_instance),
        'priority_pair_rows': dict(sorted(counter.items())),
        'priority_unique_instances': {k: len(v) for k,v in sorted(instances.items())},
        'assembly_reconstruction_pair_rows': len(assembly),
        'assembly_reconstruction_unique_pdb': len({r['pdb_id'] for r in assembly}),
        'notes': [
            'P3_ASSEMBLY_RECONSTRUCTION is only a queue, not assembly-transformed geometry',
            'P5_METADATA_CANDIDATE is not evidence of biological binding',
            'No rows excluded, no interface or paratope/epitope labels assigned',
            'Mapping repair must precede assembly reconstruction for missing chains',
            'Priority counts are pair-row counts; instances are reported separately'
        ]}
    (out / '07b_triage_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for x in ['07b_all_pair_triage.csv', '07b_review_pair_queue.csv', '07b_assembly_reconstruction_queue.csv', '07b_triage_summary.json']:
        print('SAVED', out / x)

if __name__ == '__main__':
    main()
