#!/usr/bin/env python3
"""PAIR-3D Step 11-A-3: non-destructive partial-AG residue mapping audit.

Targets SAbDab2 pairs whose Step 11-A v2 source mapping evidence is
'nb=MAPPED;ag=PARTIAL_PROTEIN_ANTIGEN'. No contacts, labels, graph building,
coordinate revalidation, or eligibility PASS assignment.
"""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def norm(v):
    return str(v or '').strip()


def flag(v):
    s = norm(v).lower()
    if s in ('true', '1', 'yes', 'y'): return True
    if s in ('false', '0', 'no', 'n'): return False
    return None


def num(v):
    try: return int(norm(v))
    except (ValueError, TypeError): return None


def reader(path, required):
    path = Path(path)

    if not path.is_file():
        gz_path = Path(str(path) + '.gz')
        if gz_path.is_file():
            path = gz_path
        else:
            raise FileNotFoundError(path)

    if path.suffix == '.gz':
        f = gzip.open(
            path, mode='rt',
            newline='', encoding='utf-8-sig'
        )
    else:
        f = path.open(
            newline='', encoding='utf-8-sig'
        )

    try:
        rdr = csv.DictReader(f)
        missing = set(required) - set(rdr.fieldnames or ())
        if missing:
            raise ValueError(
                f'{path}: required columns missing {sorted(missing)}'
            )
        return f, rdr
    except Exception:
        f.close()
        raise


def write_csv(path, rows, cols):
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, default=None)
    ap.add_argument('--expected-pairs', type=int, default=920, help='Set to -1 to disable count assertion')
    ap.add_argument('--progress-every', type=int, default=500000)
    args=ap.parse_args()
    root=args.root.resolve()
    out=(args.output_dir or (root/'reports/combined/step11a3')).resolve()
    inputs={
        'audit':root/'reports/combined/step11a_v2/11a_pair_eligibility_audit.csv',
        'unified':root/'reports/combined/step10c/10c_unified_nai_pair_manifest.csv',
        'chains':root/'reports/sabdab2/multimodal_qc/step9c/09c_nai_antigen_chain_manifest.csv',
        'residues':root/'reports/sabdab2/multimodal_qc/step9c/09c_nai_antigen_residues.csv'
    }
    issues=Counter(); examples=defaultdict(list)
    warnings=Counter(); warning_examples=defaultdict(list)
    def mark(category, detail, warning=False):
        counts=warnings if warning else issues
        ex=warning_examples if warning else examples
        counts[category]+=1
        if len(ex[category])<8: ex[category].append(str(detail))

    # Select exactly Step 11-A v2 partial-AG cases; preserve all pair occurrences.
    targets={}
    f, rows=reader(inputs['audit'], ['unified_record_id','source_dataset','source_mapping_evidence',
                                      'coordinate_state','partner_evidence_state','sequence_state'])
    with f:
        for r in rows:
            if (norm(r['source_dataset'])=='SAbDab2' and
                norm(r['source_mapping_evidence'])=='nb=MAPPED;ag=PARTIAL_PROTEIN_ANTIGEN'):
                uid=norm(r['unified_record_id'])
                if uid in targets: mark('DUPLICATE_AUDIT_TARGET_UID',uid)
                targets[uid]=r
    if args.expected_pairs>=0 and len(targets)!=args.expected_pairs:
        mark('UNEXPECTED_TARGET_COUNT',f'actual={len(targets)} expected={args.expected_pairs}')

    # Link UID -> SAbDab2 (instance, *label* chain ID); never use PDB-only joins.
    links={}; key_to_uids=defaultdict(list)
    f, rows=reader(inputs['unified'], ['unified_record_id','source_dataset','instance','pdb_id',
                                       'ag_chain_id_original','ag_chain_id_type','nb_chain_id_original',
                                       'ag_structure_mapping_status_original'])
    with f:
        for r in rows:
            uid=norm(r['unified_record_id'])
            if uid not in targets: continue
            if uid in links: mark('DUPLICATE_UNIFIED_TARGET_UID',uid); continue
            if norm(r['source_dataset'])!='SAbDab2': mark('TARGET_SOURCE_MISMATCH',uid)
            if norm(r['ag_chain_id_type']).lower()!='label': mark('CHAIN_ID_TYPE_NOT_LABEL',uid)
            if norm(r['ag_structure_mapping_status_original'])!='PARTIAL_PROTEIN_ANTIGEN':
                mark('UNIFIED_AG_STATUS_MISMATCH',uid)
            k=(norm(r['instance']),norm(r['ag_chain_id_original']))
            if not all(k): mark('EMPTY_INSTANCE_OR_AG_CHAIN',uid)
            links[uid]=r
            key_to_uids[k].append(uid)
    for uid in targets.keys()-links.keys(): mark('TARGET_NOT_IN_UNIFIED',uid)
    wanted=set(key_to_uids)

    chains={}
    f, rows=reader(inputs['chains'], ['instance','ag_label_chain','entity_id','pdb_id','sequence_length',
                                     'mapped_residue_count','observed_heavy_residue_count','qc_status'])
    with f:
        for r in rows:
            k=(norm(r['instance']),norm(r['ag_label_chain']))
            if k not in wanted: continue
            if k in chains: mark('DUPLICATE_CHAIN_KEY',k); continue
            chains[k]=r
    for k in wanted-chains.keys(): mark('TARGET_CHAIN_MISSING',k)

    # Stream the potentially very large 9-C residue table, storing only per-chain counters
    # and unique position sets for the target chains.
    counters=defaultdict(Counter)
    pos_seen=defaultdict(set)
    status_values=defaultdict(Counter)
    per_key_examples=defaultdict(list)
    f, rows=reader(inputs['residues'], ['instance','ag_label_chain','pdb_id','entity_id','sequence_index',
                                       'structure_reference_mapped','structure_observed_heavy_atom',
                                       'observed_heavy_atom','sequence_mapping_status','mapping_statuses',
                                       'coordinate_verified_in_step9c'])
    processed=0; retained=0
    with f:
        for r in rows:
            processed+=1
            if args.progress_every and processed%args.progress_every==0:
                print(f'SCANNED {processed:,} antigen residue rows; target rows {retained:,}',flush=True)
            k=(norm(r['instance']),norm(r['ag_label_chain']))
            if k not in wanted: continue
            retained+=1
            c=counters[k]; c['residue_rows']+=1
            ix=num(r.get('sequence_index'))
            if ix is None or ix<1:
                c['invalid_sequence_index']+=1
            elif ix in pos_seen[k]:
                c['duplicate_sequence_index']+=1
                if len(per_key_examples[k])<5: per_key_examples[k].append(f'duplicate position {ix}')
            else:
                pos_seen[k].add(ix)
            chain=chains.get(k)
            if chain:
                if norm(r['pdb_id']).lower()!=norm(chain['pdb_id']).lower(): c['pdb_mismatch_rows']+=1
                if norm(r['entity_id'])!=norm(chain['entity_id']): c['entity_mismatch_rows']+=1
            mapped=flag(r['structure_reference_mapped'])
            obs=flag(r['structure_observed_heavy_atom'])
            raw_obs=flag(r['observed_heavy_atom'])
            if mapped is True: c['reference_mapped_rows']+=1
            elif mapped is False: c['reference_unmapped_rows']+=1
            else: c['reference_mapping_unknown_rows']+=1
            if obs is True: c['observed_heavy_rows']+=1
            elif obs is False: c['unobserved_heavy_rows']+=1
            else: c['observed_heavy_unknown_rows']+=1
            if raw_obs!=obs: c['observation_flag_disagreement_rows']+=1
            if mapped is True and obs is True: c['mapped_and_observed_rows']+=1
            if mapped is False and obs is True: c['observed_without_reference_mapping_rows']+=1
            status_values[k][norm(r['sequence_mapping_status']) or '<EMPTY>']+=1
            c['mapping_status_UNOBSERVED_rows']+=int('UNOBSERVED' in norm(r['mapping_statuses']).split(';'))
            c['mapping_status_MAPPED_rows']+=int('MAPPED' in norm(r['mapping_statuses']).split(';'))
            if norm(r['coordinate_verified_in_step9c'])!='INHERITED_FROM_STEP9B':
                c['other_coordinate_provenance_rows']+=1

    chain_rows=[]
    for k in sorted(wanted):
        chain=chains.get(k,{})
        c=counters.get(k,Counter())
        length=num(chain.get('sequence_length'))
        header_mapped=num(chain.get('mapped_residue_count'))
        header_obs=num(chain.get('observed_heavy_residue_count'))
        rc=c['residue_rows']; m=c['reference_mapped_rows']; obs=c['observed_heavy_rows']; both=c['mapped_and_observed_rows']
        # Observed completeness is undefined when zero heavy residues were observed,
        # or when source observation flags are unreliable. Never convert 0/0 to 100%.
        obs_comp=round(both/obs,6) if obs>0 else None
        flags=[]
        if not chain: flags.append('CHAIN_NOT_FOUND')
        if rc==0: flags.append('NO_RESIDUE_ROWS')
        if length is None or length<1: flags.append('INVALID_SEQUENCE_LENGTH')
        if length is not None and rc!=length: flags.append('RESIDUE_ROWS_VS_SEQUENCE_LENGTH_MISMATCH')
        if length is not None and len(pos_seen[k])!=length: flags.append('UNIQUE_POSITIONS_VS_LENGTH_MISMATCH')
        if c['duplicate_sequence_index']: flags.append('DUPLICATE_SEQUENCE_INDEX')
        if c['invalid_sequence_index']: flags.append('INVALID_SEQUENCE_INDEX')
        if header_mapped is not None and header_mapped!=m: flags.append('MAPPED_COUNT_DISAGREEMENT')
        if header_obs is not None and header_obs!=obs: flags.append('OBSERVED_COUNT_DISAGREEMENT')
        if c['pdb_mismatch_rows'] or c['entity_mismatch_rows']: flags.append('PDB_OR_ENTITY_MISMATCH')
        if c['observation_flag_disagreement_rows']: flags.append('OBSERVATION_FLAG_MISMATCH')
        if obs==0: flags.append('NO_OBSERVED_HEAVY_IN_STEP9C')
        if c['observed_heavy_unknown_rows'] or c['reference_mapping_unknown_rows']:
            flags.append('UNKNOWN_RESIDUE_FLAGS')
        if c['other_coordinate_provenance_rows']: flags.append('UNEXPECTED_COORDINATE_PROVENANCE')
        if c['observed_without_reference_mapping_rows']:
            flags.append('OBSERVED_WITHOUT_REFERENCE_MAPPING')
        hard={'CHAIN_NOT_FOUND','NO_RESIDUE_ROWS','INVALID_SEQUENCE_LENGTH','RESIDUE_ROWS_VS_SEQUENCE_LENGTH_MISMATCH',
              'UNIQUE_POSITIONS_VS_LENGTH_MISMATCH','DUPLICATE_SEQUENCE_INDEX','INVALID_SEQUENCE_INDEX',
              'MAPPED_COUNT_DISAGREEMENT','OBSERVED_COUNT_DISAGREEMENT','PDB_OR_ENTITY_MISMATCH',
              'OBSERVATION_FLAG_MISMATCH','UNKNOWN_RESIDUE_FLAGS','UNEXPECTED_COORDINATE_PROVENANCE'}
        # A zero Step9C observed-heavy tally is an evidence gap rather than proof of no coordinates.
        if hard.intersection(flags): audit='INTEGRITY_REVIEW'
        elif obs==0: audit='REFERENCE_MAPPING_AUDITED_OBSERVATION_UNRESOLVED'
        elif c['observed_without_reference_mapping_rows']: audit='OBSERVED_RESIDUE_MAPPING_REVIEW'
        else: audit='REFERENCE_AND_OBSERVATION_AUDITED_NOT_COORDINATE_VERIFIED'
        for x in flags:
            if x in hard: mark('CHAIN_'+x,k)
            else: mark('CHAIN_'+x,k,warning=True)
        chain_rows.append({
          'instance':k[0], 'ag_label_chain':k[1], 'pdb_id':norm(chain.get('pdb_id')),
          'entity_id':norm(chain.get('entity_id')), 'chain_qc_status_original':norm(chain.get('qc_status')),
          'sequence_length':length,'residue_rows':rc,'unique_positions':len(pos_seen[k]),
          'header_mapped_residues':header_mapped,'reference_mapped_rows':m,
          'reference_mapping_coverage':round(m/length,6) if length and length>0 else '',
          'header_observed_heavy_residues':header_obs,'observed_heavy_rows':obs,
          'mapped_and_observed_rows':both,
          'observed_mapping_completeness':obs_comp if obs_comp is not None else '',
          'observed_without_reference_mapping_rows':c['observed_without_reference_mapping_rows'],
          'mapping_status_MAPPED_rows':c['mapping_status_MAPPED_rows'],
          'mapping_status_UNOBSERVED_rows':c['mapping_status_UNOBSERVED_rows'],
          'sequence_mapping_status_counts':json.dumps(status_values[k],sort_keys=True),
          'coordinate_source':'INHERITED_FROM_STEP9B_NOT_REVALIDATED',
          'audit_class':audit,'audit_flags':'|'.join(flags),
          'pair_occurrences':len(key_to_uids[k])
        })
    by_chain={(r['instance'],r['ag_label_chain']):r for r in chain_rows}
    pair_rows=[]
    for uid in sorted(targets):
        a=targets[uid]; u=links.get(uid,{})
        k=(norm(u.get('instance')),norm(u.get('ag_chain_id_original')))
        ch=by_chain.get(k,{})
        coord=norm(a.get('coordinate_state')); partner=norm(a.get('partner_evidence_state'))
        sequence=norm(a.get('sequence_state'))
        # Evidence-only categories. No sample becomes training-eligible here.
        if not ch or ch.get('audit_class')=='INTEGRITY_REVIEW': category='RESIDUE_MAPPING_INTEGRITY_REVIEW'
        elif coord!='SOURCE_COORDINATE_PASS': category='SOURCE_COORDINATE_REVIEW'
        elif partner not in ('METADATA_CANDIDATE_ONLY','ASSEMBLY_CONTACT_CANDIDATE_ONLY'): category='PARTNER_REVIEW'
        elif sequence!='CANONICAL_SEQUENCE_CANDIDATE': category='SEQUENCE_INPUT_REVIEW'
        elif ch.get('observed_heavy_rows',0)==0: category='PARTIAL_AG_REFERENCE_SUPPORTED_OBSERVATION_UNRESOLVED'
        elif ch.get('audit_class')=='OBSERVED_RESIDUE_MAPPING_REVIEW': category='OBSERVED_RESIDUE_MAPPING_REVIEW'
        else: category='PARTIAL_AG_STRUCTURE_INPUT_CANDIDATE_GRAPH_PENDING'
        pair_rows.append({
            'unified_record_id':uid,'source_record_id':norm(u.get('source_record_id')),
            'instance':k[0],'pdb_id':norm(u.get('pdb_id')),'nb_label_chain':norm(u.get('nb_chain_id_original')),
            'ag_label_chain':k[1], 'coordinate_state':coord,'partner_evidence_state':partner,
            'sequence_state':sequence,'mapping_state':norm(a.get('mapping_state')),
            'ag_residue_audit_class':ch.get('audit_class','CHAIN_NOT_FOUND'),
            'reference_mapping_coverage':ch.get('reference_mapping_coverage',''),
            'observed_mapping_completeness':ch.get('observed_mapping_completeness',''),
            'observed_heavy_rows':ch.get('observed_heavy_rows',''),
            'ag_residue_audit_flags':ch.get('audit_flags','CHAIN_NOT_FOUND'),
            'step11a3_evidence_category':category,
            'training_eligibility':'NOT_ASSESSED',
        })
    if sum(len(v) for v in key_to_uids.values())!=len(targets): mark('PAIR_LINK_COUNT_MISMATCH',len(key_to_uids))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'11a3_partial_ag_chain_residue_audit.csv',chain_rows,list(chain_rows[0]) if chain_rows else ['instance','ag_label_chain'])
    write_csv(out/'11a3_partial_ag_pair_evidence.csv',pair_rows,list(pair_rows[0]) if pair_rows else ['unified_record_id'])
    summary={
       'generated_utc':datetime.now(timezone.utc).isoformat(),
       'scope':'SAbDab2 pairs with nb=MAPPED;ag=PARTIAL_PROTEIN_ANTIGEN in Step11A v2',
       'target_pairs':len(targets),'linked_pairs':len(links),'unique_antigen_chain_keys':len(wanted),
       'matched_chain_keys':len(chains),'residue_rows_scanned':processed,'target_residue_rows':retained,
       'pair_coordinate_state_counts':dict(Counter(r['coordinate_state'] for r in pair_rows)),
       'pair_partner_evidence_counts':dict(Counter(r['partner_evidence_state'] for r in pair_rows)),
       'pair_sequence_state_counts':dict(Counter(r['sequence_state'] for r in pair_rows)),
       'pair_evidence_category_counts':dict(Counter(r['step11a3_evidence_category'] for r in pair_rows)),
       'chain_audit_class_counts':dict(Counter(r['audit_class'] for r in chain_rows)),
       'chains_with_zero_step9c_observed_heavy':sum(r['observed_heavy_rows']==0 for r in chain_rows),
       'issues':dict(issues),'issue_examples':dict(examples),
       'warnings':dict(warnings),'warning_examples':dict(warning_examples),
       'notes':[
         'Mapping flags are inherited from Step9B/9C; no mmCIF atomic coordinate validation is run.',
         'Zero observed-heavy values may reflect missing provenance; they are NOT evidence of absent 3D coordinates.',
         'Full-sequence reference mapping coverage is not interface coverage.',
         'Repeated pair records may refer to the same antigen chain; chain metrics are computed once per (instance,label-chain).',
         'Coordinate PASS is an independent source QC flag, not proven interface graph readiness.',
         'No paratope/epitope contact labels, graph generation, filtering, or training eligibility verdict.'
       ]}
    (out/'11a3_partial_ag_residue_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ('target_pairs','linked_pairs','unique_antigen_chain_keys','matched_chain_keys','target_residue_rows','pair_evidence_category_counts','chain_audit_class_counts','issues','warnings')},indent=2,ensure_ascii=False))
    print('SAVED',out)
    if issues: raise SystemExit('AUDIT COMPLETED WITH INTEGRITY ISSUES; review summary before using results')

if __name__=='__main__': main()
