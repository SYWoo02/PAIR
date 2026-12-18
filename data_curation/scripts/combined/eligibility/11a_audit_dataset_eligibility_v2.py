#!/usr/bin/env python3
"""PAIR-3D Step 11-A: non-destructive, evidence-based pair eligibility audit.

No model training eligibility is finalized here. Evaluates independent sequence,
source-specific structural mapping, coordinate audit, and partner-evidence axes.
All original rows retained; candidate != confirmed biological binder.
"""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone


def read_rows(path, required=()):
    if not path.is_file():
        raise FileNotFoundError(f'Missing input: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = sorted(set(required) - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f'{path}: missing columns {missing}; found {reader.fieldnames}')
        return list(reader)


def clean(x):
    return str(x or '').strip()


def truth(x):
    return clean(x).lower() in {'true', 'yes', '1', 'y'}


def false(x):
    return clean(x).lower() in {'false', 'no', '0', 'n'}


def count_qc_values(rows, fields):
    return {key: dict(sorted(Counter(clean(r.get(key)) or '<EMPTY>' for r in rows).items()))
            for key in fields}


def get_flag(v):
    if truth(v): return 'TRUE'
    if false(v): return 'FALSE'
    return 'UNKNOWN'


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--expected-pairs', type=int, default=5819)
    p.add_argument('--verify-structure-files', action='store_true',
                   help='Verify paths from original records exist on this server (no coordinate revalidation)')
    args = p.parse_args()
    root = args.root.resolve()
    out = (args.output_dir or root / 'reports/combined/step11a_v2').resolve()
    out.mkdir(parents=True, exist_ok=True)

    unified = read_rows(root/'reports/combined/step10c/10c_unified_nai_pair_manifest.csv',
       ['unified_record_id','source_dataset','source_record_id','instance','sequence_pair_complete',
        'nb_sequence_id','ag_sequence_id','partner_qc_status_original'])
    dn = read_rows(root/'processed/deepnano/deepnano_integrated_qc.csv', ['sample_id'])
    dn_structure = read_rows(root/'processed/deepnano/deepnano_structure_qc.csv',
                             ['sample_id', 'nanobody_mapping_valid', 'antigen_mapping_valid', 'qc_status'])
    sab_coords = read_rows(root/'reports/sabdab2/structure_qc/03_structure_coordinate_audit.csv',
                            ['instance','coordinate_audit_status'])
    sab_complex = read_rows(root/'reports/sabdab2/multimodal_qc/step9c/09c_nai_complex_manifest.csv',
                            ['instance'])
    sab_pairs = read_rows(root/'reports/sabdab2/multimodal_qc/step9c/09c_nai_pair_manifest.csv',
                          ['instance','nb_label_chain','ag_label_chain','partner_qc_status'])
    sab_cdr = read_rows(root/'reports/sabdab2/cdr_qc/step8d/08d_cdr_instance_qc.csv', ['instance'])
    step10_review = read_rows(root/'reports/combined/step10c/10c_unified_review_queue.csv',
                               ['unified_record_id','review_flags'])

    issues = Counter(); issue_examples = defaultdict(list)
    def error(k, detail):
        issues[k] += 1
        if len(issue_examples[k]) < 5: issue_examples[k].append(str(detail))
    def unique(rows, key, name):
        idx = {}
        for r in rows:
            k = key(r)
            if k in idx: error('DUPLICATE_'+name, k)
            idx[k] = r
        return idx

    # Follow the *same* duplicate sample ID handling as Step 10-C.
    seen = set(); dn_by_id = {}
    for i, row in enumerate(dn, 1):
        sid = clean(row.get('sample_id')) or f'__row_{i}'
        rec_id = f'{sid}|row_{i}' if sid in seen else sid
        seen.add(sid)
        if rec_id in dn_by_id: error('DUPLICATE_DN_RECORD_ID', rec_id)
        dn_by_id[rec_id] = row

    # Structure QC is maintained in a separate DeepNano table. Never treat absent
    # fields on the integrated-QC table as observed FALSE mapping results.
    dn_structure_by_id = unique(dn_structure, lambda r:clean(r['sample_id']), 'DN_STRUCTURE_SAMPLE')
    coords = unique(sab_coords, lambda r:clean(r['instance']), 'SAB_COORD_INSTANCE')
    complexes = unique(sab_complex, lambda r:clean(r['instance']), 'SAB_COMPLEX_INSTANCE')
    pair_index = unique(sab_pairs,
        lambda r:'|'.join((clean(r['instance']), clean(r['nb_label_chain']), clean(r['ag_label_chain']))),
        'SAB_PAIR')
    cdr_index = unique(sab_cdr, lambda r:clean(r['instance']), 'SAB_CDR_INSTANCE')
    review_index = unique(step10_review, lambda r:clean(r['unified_record_id']), 'STEP10_REVIEW')
    observed = set(); result=[]; reviews=[]; counters=Counter(); axis_counts=defaultdict(Counter)

    def add_reason(reasons, flag):
        if flag not in reasons: reasons.append(flag)

    for rec in unified:
        uid = clean(rec['unified_record_id']); source=clean(rec['source_dataset']); rid=clean(rec['source_record_id'])
        if uid in observed: error('DUPLICATE_UNIFIED_ID',uid)
        observed.add(uid)
        reasons=[]; missing=[]
        complete = truth(rec['sequence_pair_complete']) and bool(clean(rec['nb_sequence_id'])) and bool(clean(rec['ag_sequence_id']))
        nb_stat=clean(rec.get('nb_sequence_status')); ag_stat=clean(rec.get('ag_sequence_status'))
        if not complete:
            sequence_state='INCOMPLETE'
            add_reason(reasons,'MISSING_NB_OR_AG_SEQUENCE')
        elif nb_stat not in ('','CANONICAL') or ag_stat not in ('','CANONICAL'):
            sequence_state='NONCANONICAL_REVIEW'
            add_reason(reasons,'NONCANONICAL_OR_UNKNOWN_SEQUENCE')
        else:
            sequence_state='CANONICAL_SEQUENCE_CANDIDATE'
        # Missing status is not necessarily canonical. Sequence status may have been blank
        # in legacy outputs; retain an explicit provenance warning.
        if complete and (not nb_stat or not ag_stat):
            add_reason(reasons,'SEQUENCE_STATUS_NOT_EXPLICIT')

        partner_state='UNVERIFIED'; coordinate_state='UNVERIFIED'; mapping_state='UNVERIFIED';
        source_struct=''; source_partner=''; source_mapping=''; structure_path=clean(rec.get('source_structure_path'))
        extra={}
        if source=='DeepNano':
            d=dn_by_id.get(rid)
            if d is None:
                error('MISSING_DN_ROW',uid); d={}; missing.append('DEEPNANO_SOURCE_ROW')
            if d and clean(d.get('pdb_id')).lower()!=clean(rec.get('pdb_id')).lower():
                error('DN_PDB_MISMATCH',uid)
            structure_row = dn_structure_by_id.get(clean(d.get('sample_id')))
            if structure_row is None:
                error('MISSING_DN_STRUCTURE_QC', uid); missing.append('DN_STRUCTURE_QC')
                structure_row = {}
            elif clean(structure_row.get('pdb_id')).lower() != clean(d.get('pdb_id')).lower():
                error('DN_STRUCTURE_PDB_MISMATCH', uid)
            nb_map=get_flag(structure_row.get('nanobody_mapping_valid'))
            ag_map=get_flag(structure_row.get('antigen_mapping_valid'))
            mapping_state=('SUPPORTED' if nb_map=='TRUE' and ag_map=='TRUE' else
                           'REVIEW' if 'FALSE' in (nb_map,ag_map) else 'UNVERIFIED')
            source_mapping=f'nb={nb_map};ag={ag_map};structure_qc={clean(structure_row.get("qc_status"))}'
            graph=get_flag(d.get('graph_construction_verified'))
            source_struct=clean(d.get('structure_qc_status'))
            source_int=clean(d.get('integrated_qc_status'))
            coordinate_state=('SOURCE_GRAPH_VERIFIED' if graph=='TRUE' else
                              'SOURCE_GRAPH_NEGATIVE' if graph=='FALSE' else 'UNVERIFIED')
            if graph!='TRUE': add_reason(reasons,'DEEPNANO_GRAPH_NOT_VERIFIED')
            if mapping_state!='SUPPORTED': add_reason(reasons,'DEEPNANO_STRUCTURE_MAPPING_NOT_BOTH_TRUE')
            # Contact evidence is historical QC, NOT used to make any labels or
            # to conclude this pair is a biological binder.
            vd_contact=get_flag(d.get('variable_domain_contact_verified'))
            source_partner=f'variable_domain_contact_verified={vd_contact}'
            partner_state='SOURCE_CONTACT_RECORDED' if vd_contact=='TRUE' else 'UNVERIFIED'
            if partner_state=='UNVERIFIED': add_reason(reasons,'DEEPNANO_PARTNER_EVIDENCE_UNVERIFIED')
            extra={'dn_structure_qc_status':source_struct,'dn_mapping_qc_status':clean(structure_row.get('qc_status')),
                   'dn_integrated_qc_status':source_int,
                   'dn_graph_construction_verified':graph,'dn_variable_domain_contact_verified':vd_contact}
        elif source=='SAbDab2':
            instance=clean(rec.get('instance'))
            co=coords.get(instance); comp=complexes.get(instance); cdr=cdr_index.get(instance)
            pair=pair_index.get(rid)
            if co is None: error('MISSING_SAB_COORD_QC',uid); missing.append('SAB_COORD_QC')
            if comp is None: error('MISSING_SAB_COMPLEX',uid); missing.append('SAB_COMPLEX')
            if cdr is None: error('MISSING_SAB_CDR_QC',uid); missing.append('SAB_CDR_QC')
            if pair is None: error('MISSING_SAB_PARTNER_PAIR',uid); missing.append('SAB_PAIR')
            source_struct=clean((co or {}).get('coordinate_audit_status'))
            coordinate_state='SOURCE_COORDINATE_PASS' if source_struct=='COORDINATE_PASS' else 'REVIEW' if source_struct=='REVIEW' else 'UNVERIFIED'
            nb_map=clean((comp or {}).get('nanobody_mapping_status'))
            ag_map=clean((comp or {}).get('antigen_mapping_status'))
            source_mapping=f'nb={nb_map};ag={ag_map}'
            # Status strings carry provenance, not a common bool across datasets.
            nb_ok=nb_map=='MAPPED'
            ag_ok=ag_map=='PROTEIN_ANTIGEN_MAPPED'
            mapping_state='SUPPORTED' if nb_ok and ag_ok else 'REVIEW'
            source_partner=clean((pair or {}).get('partner_qc_status') or rec.get('partner_qc_status_original'))
            partner_state=('METADATA_CANDIDATE_ONLY' if source_partner=='METADATA_CANDIDATE' else
                           'ASSEMBLY_CONTACT_CANDIDATE_ONLY' if source_partner=='ASSEMBLY_CONTACT_CANDIDATE' else
                           'REVIEW' if source_partner else 'UNVERIFIED')
            if mapping_state!='SUPPORTED':add_reason(reasons,'SAB_STRUCTURE_MAPPING_REVIEW')
            if coordinate_state!='SOURCE_COORDINATE_PASS':add_reason(reasons,'SAB_COORDINATE_REVIEW')
            if partner_state not in ('METADATA_CANDIDATE_ONLY','ASSEMBLY_CONTACT_CANDIDATE_ONLY'):
                add_reason(reasons,'SAB_PARTNER_REVIEW')
            cdrstatus=clean((cdr or {}).get('cdr_qc_status') or (cdr or {}).get('qc_status') or (cdr or {}).get('final_qc_status'))
            if cdrstatus not in ('PASS_NUMBERING_QC','PARTIAL_DOCUMENTED'):
                add_reason(reasons,'SAB_CDR_NUMBERING_REVIEW_OR_UNVERIFIED')
            if pair and clean(pair.get('pair_integration_status')) != 'JOINED':
                add_reason(reasons,'SAB_PAIR_INTEGRATION_REVIEW')
            extra={'sab_cdr_status':cdrstatus,'sab_coordinate_qc_issues':clean((co or {}).get('issues')),
                   'sab_pair_integration_status':clean((pair or {}).get('pair_integration_status')),
                   'sab_partner_qc_status':source_partner}
        else:
            error('UNKNOWN_SOURCE',uid)
            add_reason(reasons,'UNKNOWN_SOURCE')

        if args.verify_structure_files:
            exists = bool(structure_path and Path(structure_path).is_file())
            if not exists:add_reason(reasons,'STRUCTURE_FILE_PATH_NOT_FOUND')
            file_status='PRESENT' if exists else 'MISSING'
        else:
            file_status='NOT_RECHECKED'

        # Independent axes are kept separate; no single label implies binding validation.
        if sequence_state=='INCOMPLETE':
            eligibility='SEQUENCE_INCOMPLETE_REVIEW'
        elif sequence_state=='NONCANONICAL_REVIEW':
            eligibility='SEQUENCE_INPUT_POLICY_REVIEW'
        elif mapping_state=='SUPPORTED' and coordinate_state in ('SOURCE_COORDINATE_PASS','SOURCE_GRAPH_VERIFIED') and partner_state in ('METADATA_CANDIDATE_ONLY','ASSEMBLY_CONTACT_CANDIDATE_ONLY','SOURCE_CONTACT_RECORDED') and (not args.verify_structure_files or file_status=='PRESENT'):
            eligibility='MULTIMODAL_CANDIDATE_UNCONFIRMED'
        elif mapping_state=='REVIEW' or coordinate_state in ('REVIEW','SOURCE_GRAPH_NEGATIVE') or partner_state=='REVIEW' or (args.verify_structure_files and file_status=='MISSING'):
            eligibility='STRUCTURE_OR_PARTNER_REVIEW'
        else:
            eligibility='EVIDENCE_INSUFFICIENT_REVIEW'

        if uid in review_index:
            add_reason(reasons,'STEP10C_REVIEW_QUEUE')
        res={
          'unified_record_id':uid,'source_dataset':source,'source_record_id':rid,'instance':clean(rec.get('instance')),
          'pdb_id':clean(rec.get('pdb_id')),'exact_pair_group_id':clean(rec.get('exact_pair_group_id')),
          'nb_sequence_id':clean(rec.get('nb_sequence_id')),'ag_sequence_id':clean(rec.get('ag_sequence_id')),
          'sequence_state':sequence_state,'mapping_state':mapping_state,'coordinate_state':coordinate_state,
          'partner_evidence_state':partner_state,'structure_file_state':file_status,
          'eligibility_candidate_class':eligibility,'source_mapping_evidence':source_mapping,
          'source_coordinate_qc_status':source_struct,'source_partner_evidence':source_partner,
          'step10c_review_flags':clean(review_index.get(uid,{}).get('review_flags')),
          'review_reasons':';'.join(reasons),'missing_evidence':';'.join(missing),
          'final_training_eligible':'NOT_ASSESSED','biological_partner_confirmed':'NOT_ASSESSED',
          'paratope_epitope_labels_generated':'FALSE'
        }
        for threshold in (95,90,70):
            for role in ('nb','ag'):
                res[f'{role}_cluster_{threshold}']=clean(rec.get(f'{role}_cluster_{threshold}'))
        for k,v in extra.items():res[k]=v
        result.append(res)
        counters[eligibility]+=1
        for axis,state in [('sequence',sequence_state),('mapping',mapping_state),('coordinate',coordinate_state),('partner',partner_state)]:
            axis_counts[axis][state]+=1
        if reasons or eligibility!='MULTIMODAL_CANDIDATE_UNCONFIRMED':
            reviews.append(res)

    if len(result)!=args.expected_pairs:error('ROW_COUNT_MISMATCH',len(result))
    if len(result)!=len(unified):error('JOIN_DROPPED_ROWS',f'{len(result)}/{len(unified)}')
    if len(observed)!=len(unified):error('UNIFIED_ID_NOT_UNIQUE',len(observed))
    unmatched_review_ids = set(review_index) - {r['unified_record_id'] for r in result}
    if unmatched_review_ids:
        error('STEP10_REVIEW_MISSING_UNIFIED_ROW', len(unmatched_review_ids))

    fields=['unified_record_id','source_dataset','source_record_id','instance','pdb_id','exact_pair_group_id',
      'nb_sequence_id','ag_sequence_id','sequence_state','mapping_state','coordinate_state','partner_evidence_state',
      'structure_file_state','eligibility_candidate_class','source_mapping_evidence','source_coordinate_qc_status',
      'source_partner_evidence','step10c_review_flags','review_reasons','missing_evidence',
      'final_training_eligible','biological_partner_confirmed','paratope_epitope_labels_generated'] + [
      f'{role}_cluster_{threshold}' for threshold in (95,90,70) for role in ('nb','ag')
      ] + ['dn_structure_qc_status','dn_mapping_qc_status','dn_integrated_qc_status','dn_graph_construction_verified',
          'dn_variable_domain_contact_verified','sab_cdr_status','sab_coordinate_qc_issues',
          'sab_pair_integration_status','sab_partner_qc_status']
    write_csv(out/'11a_pair_eligibility_audit.csv',result,fields)
    write_csv(out/'11a_eligibility_review_queue.csv',reviews,fields)
    reasons_count=Counter(reason for r in result for reason in r['review_reasons'].split(';') if reason)
    source_class=defaultdict(Counter)
    for r in result:source_class[r['source_dataset']][r['eligibility_candidate_class']]+=1
    summary={
      'generated_utc':datetime.now(timezone.utc).isoformat(),
      'source_rows':dict(sorted(Counter(r['source_dataset'] for r in result).items())),
      'total_pairs':len(result),'eligibility_candidate_counts':dict(sorted(counters.items())),
      'source_candidate_counts':{k:dict(sorted(v.items())) for k,v in sorted(source_class.items())},
      'axis_status_counts':{k:dict(sorted(v.items())) for k,v in sorted(axis_counts.items())},
      'review_queue_rows':len(reviews),'step10c_review_rows':len(review_index),
      'reason_instance_counts':dict(sorted(reasons_count.items())),
      'source_qc_vocabulary':{
        'DeepNano':{**count_qc_values(dn,['structure_qc_status','integrated_qc_status',
                        'graph_construction_verified','variable_domain_contact_verified']),
                        **{'mapping_qc_'+k:v for k,v in count_qc_values(dn_structure,
                        ['qc_status','nanobody_mapping_valid','antigen_mapping_valid']).items()}},
        'SAbDab2':{
           'coordinate_audit_status':dict(Counter(clean(r.get('coordinate_audit_status')) for r in sab_coords)),
           'partner_qc_status':dict(Counter(clean(r.get('partner_qc_status')) for r in sab_pairs))}},
      'integrity_errors':dict(issues),'integrity_error_examples':dict(issue_examples),
      'notes':[
          'All original pairs retained; evidence-based CANDIDATE is not finalized training eligibility.',
          'SAbDab2 COORDINATE_PASS is an instance-level inherited first-model atom-site QC, not per-pair assembly validation.',
          'SAbDab2 METADATA_CANDIDATE is not a verified binder, and DeepNano historical contact flags are not new labels.',
          'DeepNano and SAbDab2 original QC vocabularies are not assumed equivalent.',
        'DeepNano mapping_valid fields are joined from deepnano_structure_qc.csv via sample_id.',
          'Sequence statuses missing from upstream may require separate scrutiny; no residue substitution.',
          'No new coordinates, binding contacts, paratope/epitope labels, filtering, clustering or dataset splits.'
      ]}
    (out/'11a_eligibility_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ('source_rows','total_pairs','eligibility_candidate_counts',
               'review_queue_rows','reason_instance_counts','integrity_errors')},ensure_ascii=False,indent=2))
    print('SAVED',out)
    if issues: print('WARNING: referential integrity errors detected')

if __name__=='__main__':main()
