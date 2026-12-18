#!/usr/bin/env python3
"""PAIR-3D Step 9-C: lossless, non-destructive SAbDab2 NAI schema integration.

No ESM-C tokenization, no chemistry normalization, no coordinates or contacts.
The outputs are *reference manifests*, not ready-made graph/embedding tensors.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path



# PAIR-3D: transparent CSV / CSV.GZ input support.
def _pair3d_resolve_input(path):
    from pathlib import Path
    path = Path(path)
    if path.is_file():
        return path
    gz = Path(str(path) + ".gz")
    if gz.is_file():
        return gz
    raise FileNotFoundError(path)


def _pair3d_exists(path):
    from pathlib import Path
    path = Path(path)
    return path.is_file() or Path(str(path) + ".gz").is_file()


def _pair3d_open_csv(path, *args, **kwargs):
    import gzip

    path = _pair3d_resolve_input(path)
    mode = args[0] if args else kwargs.pop("mode", "r")
    rest = args[1:] if args else ()

    if path.suffix == ".gz":
        if "b" not in mode and "t" not in mode:
            mode += "t"
        return gzip.open(path, mode, *rest, **kwargs)

    return path.open(mode, *rest, **kwargs)



def read_rows(path, required):
    if not _pair3d_exists(path):
        raise FileNotFoundError(path)
    h = _pair3d_open_csv(path, 'r', encoding='utf-8-sig', newline='')
    r = csv.DictReader(h)
    missing = set(required) - set(r.fieldnames or ())
    if missing:
        h.close()
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    return h, r


def norm(x): return str(x or '').strip()


def number(x):
    try: return int(norm(x))
    except (TypeError, ValueError): return 0


def is_true(x): return norm(x).lower() in ('true','1','yes','y')


def writer(path, fields):
    h = path.open('w', encoding='utf-8', newline='')
    w = csv.DictWriter(h, fieldnames=fields, extrasaction='ignore')
    w.writeheader()
    return h,w


def index_unique(path, key_fields, required):
    indexed={}
    h, rows = read_rows(path, set(key_fields)|set(required))
    with h:
        for r in rows:
            key=tuple(norm(r[f]) for f in key_fields)
            if key in indexed: raise ValueError(f'Duplicate key {key} in {path}')
            indexed[key]=r
    return indexed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--progress-every',type=int,default=500000)
    args=p.parse_args(); root=args.root
    out=args.output_dir or root/'reports/sabdab2/multimodal_qc/step9c'
    out.mkdir(parents=True,exist_ok=True)
    path=lambda s:root/s
    src_inst=path('processed/sabdab2/sabdab2_full_instance_mapping.csv')
    src_pair=path('reports/sabdab2/partner_assembly_qc/step7d/07d_partner_qc_pair_manifest.csv')
    src_nb=path('reports/sabdab2/cdr_qc/step8c/08c_imgt_structure_residue_mapping.csv')
    src_nbqc=path('reports/sabdab2/cdr_qc/step8d/08d_cdr_instance_qc.csv')
    src_agseq=path('reports/sabdab2/multimodal_qc/step9b/09b_antigen_chain_sequences.csv')
    src_ag=path('reports/sabdab2/multimodal_qc/step9b/09b_antigen_residue_alignment.csv')
    src_exc=path('reports/sabdab2/multimodal_qc/step9b2/09b2_exception_review.csv')
    src_ag_map=path('processed/sabdab2/sabdab2_full_antigen_residue_mapping.csv')

    instances={k[0]:v for k,v in index_unique(src_inst,['instance'],['pdb_id','source_structure_path','nanobody_mapping_status','antigen_mapping_status']).items()}
    chain=index_unique(src_agseq,['instance','ag_label_chain'],['pdb_id','entity_id','sequence','sequence_length','sequence_sha256','qc_status','mapped_residue_count','noncanonical_residue_count','observed_heavy_residue_count'])
    # Step 8-D QC is independent from residue availability.
    h,rows=read_rows(src_nbqc,['instance'])
    nbqc={}
    with h:
        for r in rows:
            iid=norm(r['instance'])
            if iid in nbqc:raise ValueError(f'Duplicate 8-D instance {iid}')
            nbqc[iid]=r
    exceptions={}
    h,rows=read_rows(src_exc,['instance','ag_label_chain'])
    with h:
        for r in rows:
            k=(norm(r['instance']),norm(r['ag_label_chain']))
            if k in exceptions:raise ValueError(f'Duplicate 9-B-2 exception {k}')
            exceptions[k]=r

    count=Counter(); issues=Counter(); examples=defaultdict(list)
    def report(msg, detail=''):
        issues[msg]+=1
        if len(examples[msg])<5:examples[msg].append(detail)

    # Complex manifest (one row per original instance).
    icols=['instance','pdb_id','source_structure_path','nanobody_mapping_status','antigen_mapping_status','cdr_qc_status','antigen_chain_count','partner_pair_count','pipeline_status']
    complex_rows={}
    chain_counts=Counter(k[0] for k in chain)
    for iid,r in instances.items():
        complex_rows[iid]={
            'instance':iid,'pdb_id':norm(r['pdb_id']),'source_structure_path':norm(r['source_structure_path']),
            'nanobody_mapping_status':norm(r['nanobody_mapping_status']),
            'antigen_mapping_status':norm(r['antigen_mapping_status']),
            'cdr_qc_status':norm(nbqc.get(iid,{}).get('cdr_qc_status') or nbqc.get(iid,{}).get('qc_status') or nbqc.get(iid,{}).get('final_qc_status') or 'SEE_STEP8D'),
            'antigen_chain_count':chain_counts[iid], 'partner_pair_count':0,
            'pipeline_status':'CURATED_WITH_QC_FLAGS'}
        if iid not in nbqc:report('MISSING_8D_INSTANCE_QC',iid)
    # Pair manifest: original pair rows retained with original fields + derived join checks.
    ph,pr=read_rows(src_pair,['instance','pdb_id','nb_label_chain','ag_label_chain','partner_qc_status'])
    pfields=list(pr.fieldnames)
    pextra=['nb_instance_present','ag_chain_present','ag_chain_qc_status','ag_exception_review','ag_sequence_sha256','pair_integration_status']
    pseen=set(); pair_ag_keys=set(); pair_count=Counter()
    pair_h,pw=writer(out/'09c_nai_pair_manifest.csv',pfields+pextra)
    with ph,pair_h:
        for r in pr:
            iid=norm(r['instance']); agkey=(iid,norm(r['ag_label_chain']))
            pk=(iid,norm(r['nb_label_chain']),norm(r['ag_label_chain']))
            if pk in pseen:report('DUPLICATE_PAIR_KEY',str(pk))
            pseen.add(pk)
            pair_count[iid]+=1
            if iid not in instances:report('PAIR_ORPHAN_INSTANCE',iid)
            elif norm(r['pdb_id'])!=norm(instances[iid]['pdb_id']):report('PAIR_PDB_MISMATCH',str(pk))
            hasag=agkey in chain if agkey[1] else False
            if agkey[1] and not hasag:report('PAIR_WITHOUT_AG_CHAIN',str(pk))
            if hasag:pair_ag_keys.add(agkey)
            state='JOINED' if iid in instances and hasag and pk[1] else 'REVIEW_MISSING_CHAIN_OR_INSTANCE'
            e=exceptions.get(agkey,{})
            pw.writerow({**r,'nb_instance_present':str(iid in instances),
                'ag_chain_present':str(hasag),
                'ag_chain_qc_status':norm(chain.get(agkey,{}).get('qc_status')),
                'ag_exception_review':norm(e.get('qc_decision') or ('REVIEW_DETAILS_IN_9B2' if e else '')),
                'ag_sequence_sha256':norm(chain.get(agkey,{}).get('sequence_sha256')),
                'pair_integration_status':state})
            count['pair_rows']+=1
    h,w=writer(out/'09c_nai_complex_manifest.csv',icols)
    with h:
        for iid in sorted(complex_rows):
            complex_rows[iid]['partner_pair_count']=pair_count[iid]
            w.writerow(complex_rows[iid]); count['instance_rows']+=1

    # Chain manifest: avoid repeating antigen sequences per partner pair.
    cfields=['instance','pdb_id','ag_label_chain','entity_id','sequence','sequence_length','sequence_sha256',
        'qc_status','noncanonical_residue_count','mapped_residue_count','observed_heavy_residue_count',
        'in_partner_manifest','exception_present','exception_decision','source_structure_path']
    h,w=writer(out/'09c_nai_antigen_chain_manifest.csv',cfields)
    with h:
        for k,r in sorted(chain.items()):
            e=exceptions.get(k,{})
            if k[0] not in instances:report('AG_CHAIN_ORPHAN_INSTANCE',str(k))
            elif norm(r['pdb_id'])!=norm(instances[k[0]]['pdb_id']):report('AG_CHAIN_PDB_MISMATCH',str(k))
            if number(r['sequence_length'])!=len(norm(r['sequence'])):report('AG_SEQUENCE_LENGTH_MISMATCH',str(k))
            w.writerow({**r,'in_partner_manifest':str(k in pair_ag_keys),
                'exception_present':str(k in exceptions),
                'exception_decision':norm(e.get('qc_decision') or ('SEE_STEP9B2' if e else ''))})
            count['ag_chain_rows']+=1
    for k in exceptions:
        if k not in chain:report('ORPHAN_9B2_EXCEPTION',str(k))

    # Nanobody residue table: exact rows preserved, separate validity dimensions.
    nfields=['instance','pdb_id','sequence_sha256','vh_sequence_index','vh_amino_acid',
        'imgt_number','imgt_insertion_code','imgt_position','region','imgt_assignment_status',
        'original_label_chain','original_auth_chain','original_entity_id','original_label_seq_id',
        'structure_mapping_status','nanobody_chain_mapping_status','sequence_available',
        'structure_reference_mapped','imgt_annotation_available','coordinate_verified_in_step9c']
    nh,nr=read_rows(src_nb,['instance','pdb_id','vh_sequence_index','vh_amino_acid','imgt_assignment_status','structure_mapping_status','nanobody_chain_mapping_status'])
    nseen=set(); nb_instances=Counter()
    oh,ow=writer(out/'09c_nai_nanobody_residues.csv',nfields)
    with nh,oh:
        for r in nr:
            iid=norm(r['instance']); k=(iid,norm(r['vh_sequence_index']))
            if k in nseen:report('DUPLICATE_NB_RESIDUE_KEY',str(k))
            nseen.add(k);nb_instances[iid]+=1
            if iid not in instances:report('NB_RESIDUE_ORPHAN_INSTANCE',str(k))
            elif norm(r['pdb_id'])!=norm(instances[iid]['pdb_id']):report('NB_RESIDUE_PDB_MISMATCH',str(k))
            is_mapped=norm(r['structure_mapping_status'])=='MAPPED' and bool(norm(r.get('original_label_seq_id')))
            ow.writerow({**r,'sequence_available':str(bool(norm(r['vh_amino_acid']))),
                'structure_reference_mapped':str(is_mapped),
                'imgt_annotation_available':str(norm(r['imgt_assignment_status'])=='ASSIGNED'),
                'coordinate_verified_in_step9c':'NOT_RECHECKED'})
            count['nb_residue_rows']+=1
    for iid in instances:
        if not nb_instances[iid]:report('INSTANCE_WITHOUT_NB_RESIDUES',iid)

    # Antigen residue table: one row per chain sequence index, no pair-level replication.
    afields=['instance','pdb_id','ag_label_chain','entity_id','sequence_index','polymer_mon_id','polymer_aa','polymer_aa_status',
        'observed_heavy_atom','mapping_row_count','mapping_statuses','antigen_tokens','mapping_reference_aa',
        'mapping_observed_aa','sequence_mapping_status','sequence_available','sequence_canonical',
        'structure_reference_mapped','structure_observed_heavy_atom','coordinate_verified_in_step9c']
    ah,ar=read_rows(src_ag,['instance','pdb_id','ag_label_chain','entity_id','sequence_index','polymer_aa','polymer_aa_status','observed_heavy_atom','mapping_statuses'])
    ao,aw=writer(out/'09c_nai_antigen_residues.csv',afields)
    current=None; seq_seen=set(); ag_counts=Counter()
    with ah,ao:
        for r in ar:
            k=(norm(r['instance']),norm(r['ag_label_chain']))
            seq=norm(r['sequence_index']); uk=(*k,seq)
            if k!=current:seq_seen=set();current=k
            if seq in seq_seen:report('DUPLICATE_AG_RESIDUE_KEY_CONSECUTIVE',str(uk))
            seq_seen.add(seq)
            ag_counts[k]+=1
            if k not in chain:report('AG_RESIDUE_ORPHAN_CHAIN',str(uk))
            elif norm(r['pdb_id'])!=norm(chain[k]['pdb_id']):report('AG_RESIDUE_PDB_MISMATCH',str(uk))
            statuses=norm(r['mapping_statuses']).split(';')
            mapped='MAPPED' in statuses
            aw.writerow({**r,'sequence_available':str(bool(norm(r['polymer_aa']))),
                'sequence_canonical':str(norm(r['polymer_aa_status'])=='CANONICAL'),
                'structure_reference_mapped':str(mapped),
                'structure_observed_heavy_atom':str(is_true(r['observed_heavy_atom'])),
                'coordinate_verified_in_step9c':'INHERITED_FROM_STEP9B'})
            count['ag_residue_rows']+=1
            if args.progress_every and count['ag_residue_rows']%args.progress_every==0:
                print(f'INTEGRATED {count["ag_residue_rows"]} AG RESIDUES',flush=True)
    for k,r in chain.items():
        if ag_counts[k]!=number(r['sequence_length']):report('AG_RESIDUE_LENGTH_MISMATCH',str((k,ag_counts[k],r['sequence_length'])))

    # Preserve Step 9-B original mapping provenance. Step 9-C doesn't mutate it.
    summary={
        'generated_utc':datetime.now(timezone.utc).isoformat(),
        'counts':dict(count),
        'unique_partner_ag_chain_keys':len(pair_ag_keys),
        'nonpartner_ag_chain_keys':len(set(chain)-pair_ag_keys),
        'exception_chain_keys':len(exceptions),
        'issues':dict(issues),'issue_examples':dict(examples),
        'source_antigen_mapping_exists':src_ag_map.is_file(),
        'expected_counts':{'instance_rows':3391,'pair_rows':4635,'nb_residue_rows':415716,'ag_residue_rows':2067748,'ag_chain_rows':4725},
        'notes':['Lossless reference dataset; no raw mmCIF coordinates revalidated in Step 9-C',
                 'Pair-level manifest references chain records; no residue replication per pair',
                 'Missing partner chain mapping, unobserved residues and noncanonical monomers are preserved',
                 'No paratope/epitope/contact labels, embeddings, clustering or filtering created']}
    summary['count_mismatches']={k:{'actual':count[k],'expected':v} for k,v in summary['expected_counts'].items() if count[k]!=v}
    (out/'09c_multimodal_integrity_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2));print('SAVED',out)
    if issues or summary['count_mismatches']:
        print('WARNING: inspect summary issues/count_mismatches before treating integration as PASS',flush=True)

if __name__=='__main__': main()
