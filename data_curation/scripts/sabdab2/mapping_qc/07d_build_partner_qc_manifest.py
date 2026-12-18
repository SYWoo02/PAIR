#!/usr/bin/env python3
"""Step 7-D: consolidate SAbDab2 partner QC (7-A/7-B/7-C), WITHOUT exclusions or labels.

No third-party packages required. Strict composite chain-pair joins, integrity checks,
source provenance, pair-level manifest, instance rollup, review and summary.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

KEY = ('instance', 'pdb_id', 'nb_label_chain', 'ag_label_chain')
P1 = 'P1_CHAIN_MAPPING_REPAIR'
P2 = 'P2_COORDINATE_REPAIR'
P3 = 'P3_ASSEMBLY_RECONSTRUCTION'
P5 = 'P5_METADATA_CANDIDATE'
CONTACT = 'ASSEMBLY_CONTACT_LE_5A'
NEAR = 'ASSEMBLY_NEAR_5_TO_10A'


def load(path, required):
    if not path.is_file():
        raise FileNotFoundError(f'Input not found: {path}')
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        missing = set(required) - cols
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        return list(reader)


def normalized(row, key=KEY):
    return tuple((row.get(k) or '').strip() for k in key)


def index_rows(rows, source):
    out = {}
    for line, row in enumerate(rows, 2):
        key = normalized(row)
        if not key[0] or not key[1]:
            raise ValueError(f'{source} line {line}: empty instance or pdb_id')
        if key in out:
            raise ValueError(f'{source} line {line}: duplicate key {key}')
        out[key] = row
    return out


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def classify(priority, assembly):
    """Candidate = consistent QC evidence, NOT proof of binding."""
    if priority == P1:
        return ('MAPPING_REVIEW', 'REPAIR_CHAIN_MAPPING', 'NO_FINAL_PARTNER_CALL')
    if priority == P2:
        return ('COORDINATE_REVIEW', 'REPAIR_RESIDUE_COORDINATES', 'NO_FINAL_PARTNER_CALL')
    if priority == P3:
        status = (assembly or {}).get('assembly_geometry_status', '').strip()
        if status == CONTACT:
            return ('ASSEMBLY_CONTACT_CANDIDATE', 'PRESERVE_TRANSFORM_AND_REVIEW_PROVENANCE', 'ASSEMBLY_GEOMETRY_CHECKED')
        if status == NEAR:
            return ('ASSEMBLY_NEAR_REVIEW', 'VERIFY_PAIR_ANNOTATION_AND_ASSEMBLY', 'ASSEMBLY_GEOMETRY_CHECKED')
        if status == 'NO_SHARED_GENERATED_ASSEMBLY':
            return ('ASSEMBLY_NOT_SHARED_REVIEW', 'VERIFY_ASSEMBLY_ANNOTATION_AND_CHAIN_COPIES', 'ASSEMBLY_GEOMETRY_CHECKED')
        return ('ASSEMBLY_UNRESOLVED_REVIEW', 'INSPECT_ASSEMBLY_RECONSTRUCTION_ERROR', 'ASSEMBLY_GEOMETRY_ATTEMPTED')
    if priority == P5:
        return ('METADATA_CANDIDATE', 'RETAIN_FOR_SUBSEQUENT_CURATION', 'ASYMMETRIC_UNIT_GEOMETRY_ONLY')
    return ('OTHER_REVIEW', 'MANUAL_REVIEW', 'NO_FINAL_PARTNER_CALL')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('./data_curation'))
    p.add_argument('--input-7a', type=Path)
    p.add_argument('--input-7b', type=Path)
    p.add_argument('--input-7c', type=Path)
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    base = args.root / 'reports/sabdab2/partner_assembly_qc'
    a_path = args.input_7a or base / '07_partner_assembly_audit.csv'
    b_path = args.input_7b or base / 'step7b/07b_all_pair_triage.csv'
    c_path = args.input_7c or base / 'step7c/07c_assembly_geometry_audit.csv'
    out = args.output_dir or base / 'step7d'

    a = load(a_path, list(KEY) + ['status', 'issues', 'geometry_status'])
    b = load(b_path, list(KEY) + ['triage_priority'])
    c = load(c_path, list(KEY) + ['assembly_geometry_status'])
    ai, bi, ci = index_rows(a, '7-A'), index_rows(b, '7-B'), index_rows(c, '7-C')
    if set(ai) != set(bi):
        only_a, only_b = set(ai)-set(bi), set(bi)-set(ai)
        raise ValueError(f'7-A/7-B join mismatch: only 7-A={len(only_a)}, only 7-B={len(only_b)}; examples {list(only_a)[:2]}, {list(only_b)[:2]}')
    p3keys = {key for key, row in bi.items() if row['triage_priority'].strip() == P3}
    if set(ci) != p3keys:
        missing, unexpected = p3keys-set(ci), set(ci)-p3keys
        raise ValueError(f'7-C must cover exactly P3 rows. missing={len(missing)}, unexpected={len(unexpected)}; examples {list(missing)[:2]}, {list(unexpected)[:2]}')
    for key, row in bi.items():
        expected = 'METADATA_CANDIDATE' if row['triage_priority'].strip() == P5 else 'REVIEW'
        if ai[key]['status'].strip() != expected:
            raise ValueError(f'7-A/7-B status contradiction for {key}: {ai[key]["status"]} vs {row["triage_priority"]}')

    extra = ['triage_priority', 'recommended_action', 'assembly_geometry_status',
             'assembly_min_distance_A', 'assembly_id', 'nb_operator_sequence',
             'ag_operator_sequence', 'copy_pairs_tested', 'assembly_errors',
             'partner_qc_status', 'next_action', 'evidence_level', 'eligible_for_labeling']
    pair_rows = []
    for key, row in ai.items():
        triage = bi[key]
        assembly = ci.get(key, {})
        qstatus, action, evidence = classify(triage['triage_priority'].strip(), assembly)
        merged = dict(row)
        merged.update({
            'triage_priority': triage['triage_priority'],
            'recommended_action': triage.get('recommended_action', ''),
            'assembly_geometry_status': assembly.get('assembly_geometry_status', ''),
            'assembly_min_distance_A': assembly.get('assembly_min_distance_A', ''),
            'assembly_id': assembly.get('assembly_id', ''),
            'nb_operator_sequence': assembly.get('nb_operator_sequence', ''),
            'ag_operator_sequence': assembly.get('ag_operator_sequence', ''),
            'copy_pairs_tested': assembly.get('copy_pairs_tested', ''),
            'assembly_errors': assembly.get('assembly_errors', ''),
            'partner_qc_status': qstatus,
            'next_action': action,
            'evidence_level': evidence,
            'eligible_for_labeling': 'NOT_ASSESSED',
        })
        pair_rows.append(merged)
    fields = list(a[0].keys()) + [name for name in extra if name not in a[0]] if a else list(KEY)+extra

    inst = defaultdict(list)
    for row in pair_rows:
        inst[row['instance']].append(row)
    instance_rows = []
    for iid, rows in sorted(inst.items()):
        counts = Counter(r['partner_qc_status'] for r in rows)
        needs_review = sum('REVIEW' in r['partner_qc_status'] for r in rows)
        instance_rows.append({
            'instance': iid,
            'pdb_id': rows[0]['pdb_id'],
            'pair_count': len(rows),
            'metadata_candidate_pairs': counts['METADATA_CANDIDATE'],
            'assembly_contact_candidate_pairs': counts['ASSEMBLY_CONTACT_CANDIDATE'],
            'review_pairs': needs_review,
            'has_review': str(bool(needs_review)),
            'instance_qc_status': 'REVIEW_REQUIRED' if needs_review else 'QC_CANDIDATE_ONLY',
            'pair_statuses': ';'.join(f'{k}:{v}' for k, v in sorted(counts.items())),
            'eligible_for_labeling': 'NOT_ASSESSED',
        })
    review = [r for r in pair_rows if 'REVIEW' in r['partner_qc_status']]
    out.mkdir(parents=True, exist_ok=True)
    outputs = {
        'pairs': out / '07d_partner_qc_pair_manifest.csv',
        'instances': out / '07d_partner_qc_instance_manifest.csv',
        'review': out / '07d_partner_review_queue.csv',
        'summary': out / '07d_partner_qc_summary.json',
    }
    write_csv(outputs['pairs'], pair_rows, fields)
    write_csv(outputs['instances'], instance_rows, list(instance_rows[0]) if instance_rows else ['instance'])
    write_csv(outputs['review'], review, fields)
    summary = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'inputs': {'step7a': str(a_path), 'step7b': str(b_path), 'step7c': str(c_path)},
        'pair_rows': len(pair_rows),
        'unique_instances': len(inst),
        'unique_pdb': len({r['pdb_id'] for r in pair_rows}),
        'triage_priority_counts': dict(sorted(Counter(r['triage_priority'] for r in pair_rows).items())),
        'partner_qc_status_counts': dict(sorted(Counter(r['partner_qc_status'] for r in pair_rows).items())),
        'review_pair_rows': len(review),
        'review_instances': sum(r['has_review'] == 'True' for r in instance_rows),
        'step7c_joined_rows': len(ci),
        'integrity': {'step7a_step7b_exact_match': True, 'step7c_covers_all_p3': True,
                      'no_duplicate_composite_keys': True},
        'notes': [
            'No records excluded and no paratope/epitope or contact labels generated.',
            'METADATA_CANDIDATE and ASSEMBLY_CONTACT_CANDIDATE are NOT verified biological binders.',
            'Assembly contacts were reconstructed only for P3, not for every candidate.',
            'P1/P2 require repair; unresolved P3 cases remain review.',
            'No duplicate removal or downstream dataset eligibility determination.',
        ],
    }
    outputs['summary'].write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for path in outputs.values():
        print('SAVED', path)

if __name__ == '__main__':
    main()
