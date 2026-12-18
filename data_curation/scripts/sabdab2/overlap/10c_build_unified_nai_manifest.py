#!/usr/bin/env python3
"""PAIR-3D Step 10-C: lossless, source-aware Unified NAI pair manifest.

Joins Step 10-B-2-C cluster-bearing pair links to the original DeepNano QC
and Step 9-C SAbDab2 pair/complex/antigen chain QC. Nothing is removed,
renumbered, sequence-normalized, relabelled, or marked training-eligible.
Standard library only. Original residue tables remain referenced, not copied.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

LEVELS = (95, 90, 70)

def read_csv(path, required):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        missing = set(required) - set(fields)
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}; found {fields}')
        return list(reader)

def write_csv(path, fields, records):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)

def norm(s):
    return str(s or '').strip()

def truth(s):
    return norm(s).lower() in ('true', '1', 'yes')

def group_id(nbid, agid):
    if not (nbid and agid):
        return ''
    return 'PAIR_' + hashlib.sha256((nbid + '|' + agid).encode('utf-8')).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--expected-pairs', type=int, default=5819)
    args = p.parse_args()
    root = args.root.resolve()
    step9 = root/'reports/sabdab2/multimodal_qc/step9c'
    step10 = root/'reports/combined/step10b2c'
    dnpath = root/'processed/deepnano/deepnano_integrated_qc.csv'
    out = (args.output_dir or root/'reports/combined/step10c').resolve()
    out.mkdir(parents=True, exist_ok=True)

    cluster_keys = [f'{role}_cluster_{t}' for t in LEVELS for role in ('nb','ag')]
    links = read_csv(step10/'10b2c_pair_cluster_links.csv',
                     ['source_dataset','record_id','instance','pdb_id','nb_sequence_id','ag_sequence_id','pair_status']+cluster_keys)
    sab_pairs = read_csv(step9/'09c_nai_pair_manifest.csv',
                         ['instance','pdb_id','nb_label_chain','ag_label_chain','partner_qc_status','pair_integration_status'])
    sab_complex = read_csv(step9/'09c_nai_complex_manifest.csv',
                           ['instance','pdb_id','source_structure_path','nanobody_mapping_status','antigen_mapping_status','cdr_qc_status'])
    ag_chains = read_csv(step9/'09c_nai_antigen_chain_manifest.csv',
                         ['instance','ag_label_chain','qc_status','in_partner_manifest','exception_decision'])
    dn = read_csv(dnpath, ['sample_id','pdb_id','nanobody_chain_auth','antigen_chain_auth',
                           'structure_path','seq_nanobody','seq_antigen','integrated_qc_status'])
    source_summ = read_csv(root/'reports/combined/step10b2a/pair_sequence_links.csv',
                           ['source_dataset','record_id','instance','pdb_id','nb_sequence_id','ag_sequence_id','pair_status'])

    issues = Counter()
    examples = defaultdict(list)
    def issue(code, info):
        issues[code] += 1
        if len(examples[code]) < 5:
            examples[code].append(str(info))

    def unique(rows, keyfn, name):
        d = {}
        for r in rows:
            k = keyfn(r)
            if k in d:
                issue(f'DUPLICATE_{name}', k)
            else:
                d[k] = r
        return d

    si = unique(sab_complex, lambda r:norm(r['instance']), 'SAB_COMPLEX')
    sp = unique(sab_pairs, lambda r:'|'.join((norm(r['instance']), norm(r['nb_label_chain']), norm(r['ag_label_chain']))), 'SAB_PAIR')
    ag = unique(ag_chains, lambda r:(norm(r['instance']),norm(r['ag_label_chain'])), 'SAB_AG_CHAIN')

    # Step 10-B-2-A assigns a unique record ID per DN row; if sample_id repeats,
    # the subsequent occurrences get a '|row_N' suffix. Reproduce exactly.
    dn_index = {}
    seen_ids = set()
    for line_no, r in enumerate(dn,1):
        sample = norm(r['sample_id'])
        if not sample:
            issue('DEEPNANO_EMPTY_SAMPLE_ID', line_no)
            sample = f'__row_{line_no}'
        rec = f'{sample}|row_{line_no}' if sample in seen_ids else sample
        seen_ids.add(sample)
        if rec in dn_index:
            issue('DEEPNANO_RECORD_ID_COLLISION', rec)
        dn_index[rec] = r

    original_links = unique(source_summ, lambda r:(norm(r['source_dataset']),norm(r['record_id'])), 'ORIGINAL_PAIR_LINK')
    unified = []
    counts = Counter()
    id_seen = set()
    for link in links:
        source = norm(link['source_dataset'])
        rid = norm(link['record_id'])
        key = (source, rid)
        if key in id_seen:
            issue('DUPLICATE_CLUSTER_LINK', key)
        id_seen.add(key)
        original = original_links.get(key)
        if original is None:
            issue('CLUSTER_LINK_MISSING_ORIGINAL', key)
        elif any(norm(link[k]) != norm(original[k]) for k in ('pdb_id','nb_sequence_id','ag_sequence_id','pair_status')):
            issue('CLUSTER_LINK_ORIGINAL_DISAGREEMENT', key)
        nb_id = norm(link['nb_sequence_id']); ag_id = norm(link['ag_sequence_id'])
        pair_complete = bool(nb_id and ag_id)
        if pair_complete != (norm(link['pair_status']) == 'COMPLETE'):
            issue('PAIR_COMPLETENESS_CONFLICT', key)
        if source == 'DeepNano':
            r = dn_index.get(rid)
            if r is None:
                issue('MISSING_DEEPNANO_QC', rid)
                r = {}
            original_pdb = norm(r.get('pdb_id'))
            if r and norm(link['pdb_id']).lower() != original_pdb.lower():
                issue('DEEPNANO_PDB_MISMATCH', rid)
            orig_nb = norm(r.get('nanobody_chain_auth'))
            orig_ag = norm(r.get('antigen_chain_auth'))
            structure_path = norm(r.get('structure_path'))
            nb_map = norm(r.get('nanobody_mapping_valid'))
            ag_map = norm(r.get('antigen_mapping_valid'))
            region = ''
            cdr = ''
            ag_qc = ''
            ag_exc = ''
            partner_qc = ''
            structure_qc = norm(r.get('structure_qc_status'))
            source_qc = norm(r.get('integrated_qc_status'))
            source_curation = norm(r.get('curation_status'))
            aux_qc = norm(r.get('qc_status'))
            graph_verified = norm(r.get('graph_construction_verified'))
            # These are inherited QC values, not new contact labels.
        elif source == 'SAbDab2':
            r = sp.get(rid)
            iid = norm(link['instance'])
            if r is None:
                issue('MISSING_SAB_PAIR_QC', rid)
                r = {}
            c = si.get(iid)
            if c is None:
                issue('MISSING_SAB_COMPLEX_QC', iid)
                c = {}
            if r and norm(r['pdb_id']).lower() != norm(link['pdb_id']).lower():
                issue('SAB_PAIR_PDB_MISMATCH', rid)
            orig_nb = norm(r.get('nb_label_chain'))
            orig_ag = norm(r.get('ag_label_chain'))
            ac = ag.get((iid, orig_ag), {}) if orig_ag else {}
            if orig_ag and not ac:
                issue('MISSING_SAB_ANTIGEN_CHAIN', rid)
            structure_path = norm(c.get('source_structure_path'))
            nb_map = norm(c.get('nanobody_mapping_status'))
            ag_map = norm(c.get('antigen_mapping_status'))
            cdr = norm(c.get('cdr_qc_status'))
            region = norm(r.get('pair_integration_status'))
            ag_qc = norm(ac.get('qc_status'))
            ag_exc = norm(ac.get('exception_decision'))
            partner_qc = norm(r.get('partner_qc_status'))
            structure_qc = 'SEE_STEP3_STEP5_STEP7'  # no identical DeepNano-specific QC field
            source_qc = norm(r.get('pair_integration_status'))
            source_curation = norm(c.get('pipeline_status'))
            aux_qc = ''
            graph_verified = ''
        else:
            issue('UNKNOWN_SOURCE_DATASET', source)
            continue
        counts[f'{source}_rows'] += 1
        if not pair_complete: counts['incomplete_pairs'] += 1
        pid = group_id(nb_id, ag_id)
        record = {
            'unified_record_id':f'{source}::{rid}',
            'source_dataset':source,'source_record_id':rid,
            'instance':norm(link['instance']),'pdb_id':norm(link['pdb_id']),
            'nb_chain_id_original':orig_nb,'ag_chain_id_original':orig_ag,
            'nb_chain_id_type':'auth' if source=='DeepNano' else 'label',
            'ag_chain_id_type':'auth' if source=='DeepNano' else 'label',
            'source_structure_path':structure_path,
            'nb_sequence_id':nb_id,'ag_sequence_id':ag_id,
            'nb_sequence_status':norm(link.get('nb_sequence_status')),
            'ag_sequence_status':norm(link.get('ag_sequence_status')),
            'pair_status':norm(link['pair_status']),
            'exact_pair_group_id':pid,
            'nb_structure_mapping_status_original':nb_map,
            'ag_structure_mapping_status_original':ag_map,
            'cdr_qc_status_original':cdr,
            'partner_qc_status_original':partner_qc,
            'antigen_chain_qc_original':ag_qc,
            'antigen_exception_decision_original':ag_exc,
            'structure_qc_status_original':structure_qc,
            'integrated_qc_status_original':source_qc,
            'source_curation_status_original':source_curation,
            'source_aux_qc_status_original':aux_qc,
            'graph_construction_verified_original':graph_verified,
            'source_pair_integration_status':region,
            'sequence_pair_complete':str(pair_complete),
            'qc_policy_status':'NOT_YET_HARMONIZED',
            'training_eligibility':'NOT_ASSESSED',
            'source_pair_link_path':'reports/combined/step10b2a/pair_sequence_links.csv',
        }
        for t in LEVELS:
            for role in ('nb','ag'):
                name = f'{role}_cluster_{t}'
                record[name] = norm(link.get(name))
                if (nb_id if role == 'nb' else ag_id) and not record[name]:
                    issue('MISSING_CLUSTER_ASSIGNMENT', f'{source}:{rid}:{name}')
            record[f'pair_cluster_{t}'] = norm(link.get(f'pair_cluster_{t}'))
            if pair_complete and (not record[f'pair_cluster_{t}'] or
                                  record[f'pair_cluster_{t}'] != record[f'nb_cluster_{t}']+'|'+record[f'ag_cluster_{t}']):
                issue('PAIR_CLUSTER_INCONSISTENT', f'{source}:{rid}:{t}')
        unified.append(record)

    if len(unified) != args.expected_pairs:
        issue('UNEXPECTED_TOTAL_ROW_COUNT', f'{len(unified)} != {args.expected_pairs}')
    if len(unified) != len(links):
        issue('UNIFIED_ROW_LOSS', f'{len(unified)} != {len(links)}')
    if counts['DeepNano_rows'] != len(dn):
        issue('DEEPNANO_COUNT_MISMATCH', f'{counts["DeepNano_rows"]} != {len(dn)}')
    if counts['SAbDab2_rows'] != len(sab_pairs):
        issue('SAB_COUNT_MISMATCH', f'{counts["SAbDab2_rows"]} != {len(sab_pairs)}')
    if set(original_links) != id_seen:
        issue('PAIR_LINK_KEYSET_MISMATCH', f'missing={len(set(original_links)-id_seen)} extra={len(id_seen-set(original_links))}')

    group_rows = []
    bygroup = defaultdict(list)
    for r in unified:
        if r['exact_pair_group_id']:
            bygroup[r['exact_pair_group_id']].append(r)
    for gid, records in sorted(bygroup.items()):
        sources = sorted({r['source_dataset'] for r in records})
        group_rows.append({'exact_pair_group_id':gid,
                           'nb_sequence_id':records[0]['nb_sequence_id'],
                           'ag_sequence_id':records[0]['ag_sequence_id'],
                           'pair_row_count':len(records),
                           'source_datasets':';'.join(sources),
                           'cross_dataset_exact_pair':str(len(sources)>1),
                           'distinct_pdb_ids':len({r['pdb_id'].lower() for r in records if r['pdb_id']}),
                           'distinct_source_records':len({r['unified_record_id'] for r in records})})

    review = []
    for r in unified:
        flags = []
        if not truth(r['sequence_pair_complete']): flags.append('INCOMPLETE_SEQUENCE_PAIR')
        if r['nb_sequence_status'] not in ('CANONICAL',''): flags.append('NB_SEQUENCE_'+r['nb_sequence_status'])
        if r['ag_sequence_status'] not in ('CANONICAL',''): flags.append('AG_SEQUENCE_'+r['ag_sequence_status'])
        if r['source_dataset']=='SAbDab2':
            if r['source_pair_integration_status'] != 'JOINED':flags.append('SAB_PAIR_JOIN_REVIEW')
            if r['partner_qc_status_original'] not in ('METADATA_CANDIDATE','ASSEMBLY_CONTACT_CANDIDATE'):
                flags.append('SAB_PARTNER_QC_REVIEW')
            if r['cdr_qc_status_original'] not in ('PASS_NUMBERING_QC','PARTIAL_DOCUMENTED'):
                flags.append('SAB_CDR_QC_REVIEW')
            if r['antigen_exception_decision_original'] not in ('','PASS_WITH_FLAG_FOR_CURATED_ALIGNMENT'):
                flags.append('SAB_AG_EXCEPTION_REVIEW')
        else:
            # DeepNano has a different QC vocabulary: do not infer PASS/FAIL.
            if not r['integrated_qc_status_original']:
                flags.append('DEEPNANO_INTEGRATED_QC_MISSING')
        if flags:
            review.append({'unified_record_id':r['unified_record_id'],
                           'source_dataset':r['source_dataset'],
                           'source_record_id':r['source_record_id'],
                           'review_flags':';'.join(flags),
                           'qc_status_original':r['integrated_qc_status_original'],
                           'partner_qc_status_original':r['partner_qc_status_original']})

    fields = list(unified[0].keys()) if unified else []
    write_csv(out/'10c_unified_nai_pair_manifest.csv', fields, unified)
    write_csv(out/'10c_exact_pair_groups.csv',
              ['exact_pair_group_id','nb_sequence_id','ag_sequence_id','pair_row_count','source_datasets','cross_dataset_exact_pair','distinct_pdb_ids','distinct_source_records'],group_rows)
    write_csv(out/'10c_unified_review_queue.csv',
              ['unified_record_id','source_dataset','source_record_id','review_flags','qc_status_original','partner_qc_status_original'],review)
    summary = {'generated_utc':datetime.now(timezone.utc).isoformat(),
               'source_rows':{'DeepNano':len(dn),'SAbDab2':len(sab_pairs)},
               'total_pair_rows':len(unified),
               'complete_pair_rows':sum(truth(r['sequence_pair_complete']) for r in unified),
               'incomplete_pair_rows':counts['incomplete_pairs'],
               'exact_pair_groups':len(group_rows),
               'exact_pair_groups_cross_dataset':sum(truth(r['cross_dataset_exact_pair']) for r in group_rows),
               'source_record_rows_in_cross_dataset_exact_groups':sum(len(bygroup[r['exact_pair_group_id']]) for r in group_rows if truth(r['cross_dataset_exact_pair'])),
               'review_queue_rows':len(review),
               'issues':dict(issues),'issue_examples':dict(examples),
               'notes':['One row per original pair record; not one row per unique biological interaction.',
                        'DeepNano auth chain IDs and SAbDab2 label chain IDs are NOT directly equated.',
                        'Exact-pair group IDs are derived from sequence IDs only, with no biochemical residue conversion.',
                        'Original source-specific QC is preserved; no harmonized PASS or training eligibility inferred.',
                        'No sequence clustering, contact labels, leakage split, filtering, embeddings or coordinate revalidation performed.']}
    (out/'10c_unified_nai_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('SAVED', out)
    if issues: print('WARNING: integrity issues detected; inspect before Step 11')

if __name__ == '__main__': main()
