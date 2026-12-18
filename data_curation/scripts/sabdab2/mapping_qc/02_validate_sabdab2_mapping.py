#!/usr/bin/env python3
"""SAbDab2 instance/residue mapping consistency audit (stdlib only).

Does NOT validate mmCIF atom coordinates. Does NOT determine training eligibility.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def clean(v):
    return (v or '').strip()


def is_present(v):
    return clean(v).lower() not in {'', 'nan', 'none', 'null', 'na'}


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('./data_curation'))
    p.add_argument('--check-files', action='store_true', help='Check source_structure_path on local filesystem')
    args = p.parse_args()
    root = args.root
    base = root / 'processed/sabdab2'
    reports = root / 'reports/sabdab2/mapping_qc'
    instfile = base / 'sabdab2_full_instance_mapping.csv'
    nbfile = base / 'sabdab2_full_nanobody_residue_mapping.csv'
    agfile = base / 'sabdab2_full_antigen_residue_mapping.csv'
    tokenfile = root / 'reports/sabdab2/sabdab2_full_antigen_token_audit.csv'

    instances = {}
    duplicate_instances = 0
    for r in read_csv(instfile):
        key = clean(r['instance'])
        if key in instances:
            duplicate_instances += 1
        instances[key] = r

    nb = defaultdict(lambda: {'total':0, 'status':Counter(), 'keys':set(), 'dupkeys':0, 'mapped_missing_key':0, 'mapped_missing_observed':0, 'mapped_aa_mismatch':0, 'unknown_instance':0})
    for r in read_csv(nbfile):
        i=clean(r['instance']); s=clean(r['mapping_status']); x=nb[i]
        x['total']+=1; x['status'][s]+=1
        if i not in instances: x['unknown_instance']+=1
        seqidx=clean(r['vh_sequence_index'])
        key=(seqidx,)
        if key in x['keys']: x['dupkeys']+=1
        x['keys'].add(key)
        if s == 'MAPPED':
            if not (is_present(r['original_label_chain']) and is_present(r['original_label_seq_id'])): x['mapped_missing_key']+=1
            if not is_present(r['original_observed_amino_acid']): x['mapped_missing_observed']+=1
            a=clean(r['vh_amino_acid']).upper(); b=clean(r['original_reference_amino_acid']).upper()
            if len(a)==1 and len(b)==1 and a != b: x['mapped_aa_mismatch']+=1

    ag = defaultdict(lambda: {'total':0,'status':Counter(),'keys':set(),'dupkeys':0,'mapped_missing_key':0,'mapped_missing_observed':0,'unknown_instance':0})
    for r in read_csv(agfile):
        i=clean(r['instance']); s=clean(r['mapping_status']); x=ag[i]
        x['total']+=1; x['status'][s]+=1
        if i not in instances: x['unknown_instance']+=1
        key=(clean(r['original_label_chain']), clean(r['original_label_seq_id']))
        if key in x['keys']: x['dupkeys']+=1
        x['keys'].add(key)
        if s=='MAPPED':
            if not all(is_present(r[k]) for k in ('original_label_chain','original_label_seq_id')): x['mapped_missing_key']+=1
            if not is_present(r['original_observed_amino_acid']): x['mapped_missing_observed']+=1

    toks=defaultdict(Counter)
    for r in read_csv(tokenfile):
        toks[clean(r['instance'])][clean(r['resolution_status'])]+=1

    rows=[]; issue_counts=Counter()
    for i,r in instances.items():
        n=nb[i]; a=ag[i]; t=toks[i]
        issues=[]
        nstat=clean(r['nanobody_mapping_status'])
        astat=clean(r['antigen_mapping_status'])
        if nstat!='MAPPED': issues.append('NB_CHAIN_REVIEW')
        if astat=='NO_PROTEIN_ANTIGEN_REVIEW': issues.append('AG_NO_PROTEIN_REVIEW')
        if astat=='PARTIAL_PROTEIN_ANTIGEN': issues.append('AG_PARTIAL_REVIEW')
        if n['total']==0 or a['total']==0: issues.append('NO_RESIDUE_ROWS')
        if n['dupkeys']: issues.append('NB_DUP_VH_INDEX')
        if a['dupkeys']: issues.append('AG_DUP_LABEL_KEY')
        if n['mapped_missing_key'] or a['mapped_missing_key']: issues.append('MAPPED_MISSING_RESIDUE_KEY')
        if n['mapped_missing_observed'] or a['mapped_missing_observed']: issues.append('MAPPED_NO_OBSERVED_AA')
        if n['mapped_aa_mismatch']: issues.append('NB_VH_REFERENCE_MISMATCH')
        if n['status']['CHAIN_MAPPING_REVIEW']: issues.append('NB_RESIDUE_CHAIN_REVIEW')
        if t['NO_PROTEIN_AUTH_MATCH']: issues.append('AG_UNRESOLVED_TOKENS')
        if not is_present(r['source_structure_path']): issues.append('STRUCTURE_PATH_EMPTY')
        path=Path(clean(r['source_structure_path'])) if is_present(r['source_structure_path']) else None
        exists = ''
        if args.check_files:
            exists = 'YES' if path is not None and path.is_file() else 'NO'
            if exists=='NO': issues.append('STRUCTURE_FILE_MISSING')
        for issue in issues: issue_counts[issue]+=1
        # Audit queue, not final inclusion decision
        priority='REVIEW' if issues else 'SCHEMA_PASS'
        rows.append({
            'instance':i, 'pdb_id':r['pdb_id'], 'source_structure_status':r['source_structure_status'],
            'source_structure_path':r['source_structure_path'], 'structure_file_exists':exists,
            'nanobody_mapping_status':nstat,'antigen_mapping_status':astat,
            'nb_residues':n['total'],'nb_mapped':n['status']['MAPPED'],'nb_unobserved':n['status']['UNOBSERVED'],
            'nb_chain_review_residues':n['status']['CHAIN_MAPPING_REVIEW'], 'nb_dup_vh_idx':n['dupkeys'],
            'nb_mapped_missing_key':n['mapped_missing_key'],'nb_mapped_missing_observed':n['mapped_missing_observed'],
            'nb_vh_reference_mismatch':n['mapped_aa_mismatch'],
            'ag_residues':a['total'],'ag_mapped':a['status']['MAPPED'],'ag_unobserved':a['status']['UNOBSERVED'],
            'ag_dup_label_keys':a['dupkeys'],'ag_mapped_missing_key':a['mapped_missing_key'],
            'ag_mapped_missing_observed':a['mapped_missing_observed'],
            'ag_unmatched_tokens':t['NO_PROTEIN_AUTH_MATCH'], 'audit_status':priority,
            'issues':';'.join(issues),
        })
    fields=list(rows[0].keys()) if rows else []
    write_csv(reports/'02_mapping_instance_audit.csv', rows, fields)
    write_csv(reports/'02_mapping_review_queue.csv', [x for x in rows if x['audit_status']=='REVIEW'], fields)
    summary={
        'instances':len(instances), 'duplicate_instance_keys':duplicate_instances,
        'review_instances':sum(x['audit_status']=='REVIEW' for x in rows),
        'schema_pass_instances':sum(x['audit_status']=='SCHEMA_PASS' for x in rows),
        'issue_instance_counts':dict(issue_counts),
        'orphan_nb_instances':list(sorted(set(nb)-set(instances)))[:30],
        'orphan_ag_instances':list(sorted(set(ag)-set(instances)))[:30],
        'orphan_token_instances':list(sorted(set(toks)-set(instances)))[:30],
        'file_check_enabled':args.check_files,
        'limitations': ['No mmCIF coordinate checking','No chain auth/label residue cross-reference to mmCIF','Schema pass is not a biological PASS','Unobserved counts include potentially long antigen regions and are not grounds for exclusion alone']
    }
    reports.mkdir(parents=True, exist_ok=True)
    (reports/'02_mapping_audit_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print('SAVED',reports/'02_mapping_instance_audit.csv')
    print('SAVED',reports/'02_mapping_review_queue.csv')
    print('SAVED',reports/'02_mapping_audit_summary.json')

if __name__=='__main__': main()
