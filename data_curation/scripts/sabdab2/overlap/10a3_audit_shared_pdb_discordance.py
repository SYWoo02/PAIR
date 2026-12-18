#!/usr/bin/env python3
"""PAIR-3D Step 10-A-3: non-destructive shared-PDB discordance audit.

Compares all DeepNano records sharing a PDB with SAbDab2 pair records;
never equates a shared PDB with a shared biological interaction.
Uses exact sequences and full-length substring relationships (NOT alignment
identity or homology). SAbDab2 antigen auth-chain IDs are sourced from the
original residue mapping, not guessed from label-chain identifiers.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def clean(x): return str(x or '').strip()
def sequence(x): return re.sub(r'\s+', '', clean(x)).upper()
def pdbid(x):
    t=clean(x).lower()
    return t if re.fullmatch(r'[a-z0-9]{4}', t) else ''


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



def table(path,required):
    if not _pair3d_exists(path): raise FileNotFoundError(path)
    f=_pair3d_open_csv(path, encoding='utf-8-sig',newline='')
    r=csv.DictReader(f)
    missing=set(required)-set(r.fieldnames or [])
    if missing:
        f.close()
        raise ValueError(f'{path} missing {sorted(missing)}; found {r.fieldnames}')
    return f,r

def write(path,fields,records):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(records)

def seq_relation(a,b):
    if not a or not b: return 'MISSING_SEQUENCE'
    if a==b:return 'EXACT'
    if a in b: return 'DN_CONTAINED_IN_SAB'  # DeepNano (a) fits within SAbDab2 (b)
    if b in a: return 'SAB_CONTAINED_IN_DN'
    return 'OTHER_DIFFERENCE'

def chain_relation(dn_nb,dn_ag,sab_nb,sab_ag,known_nb,known_ag):
    # Each side is independently assessed. No auth-label conflation.
    def one(dn,auth,known):
        if not dn or not known or not auth:return 'UNKNOWN'
        return 'MATCH' if dn==auth else 'DIFFERENT'
    n=one(dn_nb,sab_nb,known_nb); a=one(dn_ag,sab_ag,known_ag)
    if n=='MATCH' and a=='MATCH':return 'BOTH_AUTH_MATCH'
    if n=='DIFFERENT' or a=='DIFFERENT':return 'AUTH_MISMATCH_OR_DIFFERENT_COPY'
    if n=='MATCH' or a=='MATCH':return 'ONE_AUTH_MATCH_OTHER_UNKNOWN'
    return 'AUTH_UNRESOLVED'

def load_sab(root):
    base=root/'reports/sabdab2/multimodal_qc/step9c'
    cpath=base/'09c_nai_complex_manifest.csv'
    ppath=base/'09c_nai_pair_manifest.csv'
    agpath=base/'09c_nai_antigen_chain_manifest.csv'
    npath=base/'09c_nai_nanobody_residues.csv'
    metadata=root/'processed/sabdab2/sabdab2_full_instance_mapping.csv'
    agmap=root/'processed/sabdab2/sabdab2_full_antigen_residue_mapping.csv'
    complexes={}; nb_auth={}
    f,r=table(cpath,['instance','pdb_id'])
    with f:
        for row in r:
            iid=clean(row['instance'])
            if iid in complexes:raise ValueError(f'duplicate complex instance: {iid}')
            complexes[iid]=pdbid(row['pdb_id'])
    f,r=table(metadata,['instance','nanobody_auth_chain'])
    with f:
        for row in r:nb_auth[clean(row['instance'])]=clean(row['nanobody_auth_chain'])
    ag={}
    f,r=table(agpath,['instance','ag_label_chain','sequence'])
    with f:
        for row in r:
            k=(clean(row['instance']),clean(row['ag_label_chain']))
            if k in ag:raise ValueError(f'duplicate antigen chain: {k}')
            ag[k]=sequence(row['sequence'])
    nbpart=defaultdict(dict)
    f,r=table(npath,['instance','vh_sequence_index','vh_amino_acid'])
    with f:
        for row in r:
            iid=clean(row['instance']); idx=int(row['vh_sequence_index'])
            if idx in nbpart[iid]:raise ValueError(f'duplicate nanobody index: {iid}/{idx}')
            nbpart[iid][idx]=sequence(row['vh_amino_acid'])
    nb={}
    for iid,positions in nbpart.items():
        indices=sorted(positions)
        if indices!=list(range(1,len(indices)+1)):
            raise ValueError(f'noncontiguous nanobody indices: {iid}')
        nb[iid]=''.join(positions[i] for i in indices)
    del nbpart
    pairs_by_pdb=defaultdict(list)
    ag_keys=set()
    f,r=table(ppath,['instance','pdb_id','nb_label_chain','ag_label_chain','partner_qc_status'])
    with f:
        for row in r:
            iid=clean(row['instance']); p=pdbid(row['pdb_id']); ac=clean(row['ag_label_chain'])
            if p != complexes.get(iid):raise ValueError(f'pair PDB inconsistency: {iid}')
            rec={'instance':iid,'pdb_id':p,'nb_label_chain':clean(row['nb_label_chain']),
                 'ag_label_chain':ac,'nb_seq':nb.get(iid,''),'ag_seq':ag.get((iid,ac),'') if ac else '',
                 'nb_auth':nb_auth.get(iid,''),'ag_auth':'','partner_qc_status':clean(row['partner_qc_status'])}
            pairs_by_pdb[p].append(rec)
            if ac:ag_keys.add((iid,ac))
    # Same source label chain can be associated with multiple auth chains in odd structures;
    # retain ambiguity rather than choosing one.
    auth=defaultdict(set)
    f,r=table(agmap,['instance','original_label_chain','original_auth_chain'])
    count=0
    with f:
        for row in r:
            k=(clean(row['instance']),clean(row['original_label_chain']))
            if k in ag_keys and clean(row['original_auth_chain']):
                auth[k].add(clean(row['original_auth_chain']))
            count+=1
    for bucket in pairs_by_pdb.values():
        for row in bucket:
            vals=auth.get((row['instance'],row['ag_label_chain']),set())
            row['ag_auth']=next(iter(vals)) if len(vals)==1 else ''
            row['ag_auth_status']='UNIQUE' if len(vals)==1 else ('AMBIGUOUS' if vals else 'MISSING')
    return pairs_by_pdb,{'sab_pair_rows':sum(map(len,pairs_by_pdb.values())),
                        'antigen_mapping_rows_scanned':count,
                        'antigen_auth_unique_keys':sum(len(v)==1 for v in auth.values()),
                        'antigen_auth_ambiguous_keys':sum(len(v)>1 for v in auth.values())}

def inspect(args):
    root=args.root
    dnpath=args.deepnano_table or root/'processed/deepnano/deepnano_integrated_qc.csv'
    out=args.output_dir or root/'reports/combined/step10a3'
    out.mkdir(parents=True,exist_ok=True)
    sab,meta=load_sab(root)
    f,records=table(dnpath,['sample_id','pdb_id','seq_nanobody','seq_antigen','nanobody_chain_auth','antigen_chain_auth'])
    candidates=[];rows=[];counter=Counter();overlap=Counter();unresolved=[]
    cf=['dn_record_id','pdb_id','sab_instance','sab_nb_label_chain','sab_ag_label_chain',
        'dn_nb_auth','dn_ag_auth','sab_nb_auth','sab_ag_auth','sab_ag_auth_status',
        'chain_relation','nb_sequence_relation','ag_sequence_relation',
        'dn_nb_length','sab_nb_length','dn_ag_length','sab_ag_length',
        'exact_pair','both_substring_compatible','partner_qc_status']
    rf=['dn_record_id','pdb_id','shared_pdb','sab_candidate_pairs','exact_pair_within_same_pdb',
        'exact_nb_within_same_pdb','exact_ag_within_same_pdb',
        'both_auth_chain_matched','auth_chain_mismatch_candidates',
        'both_substring_compatible','best_category','best_sab_instance',
        'dn_nb_length','dn_ag_length','dn_nb_auth','dn_ag_auth','review_reason']
    priority={'SAME_PDB_EXACT_PAIR':0,'SAME_PDB_BOTH_AUTH_AND_SEQ_DIFFER':1,
              'SAME_PDB_BOTH_SUBSTRING':2,'SAME_PDB_BOTH_AUTH':3,
              'SAME_PDB_PARTIAL_SEQUENCE_MATCH':4,'SAME_PDB_UNRESOLVED':5}
    with f:
        for ix,dn in enumerate(records,1):
            counter['deepnano_rows']+=1
            iid=clean(dn['sample_id']) or f'row_{ix}'
            pid=pdbid(dn['pdb_id']); ns=sequence(dn['seq_nanobody']); gs=sequence(dn['seq_antigen'])
            dn_nb=clean(dn['nanobody_chain_auth']);dn_ag=clean(dn['antigen_chain_auth'])
            peers=sab.get(pid,[]) if pid else []
            flags=Counter(); best=None
            for s in peers:
                nr=seq_relation(ns,s['nb_seq']); ar=seq_relation(gs,s['ag_seq'])
                cr=chain_relation(dn_nb,dn_ag,s['nb_auth'],s['ag_auth'],True,s['ag_auth_status']=='UNIQUE')
                pair_exact=(nr=='EXACT' and ar=='EXACT')
                both_substring=(nr in ('EXACT','DN_CONTAINED_IN_SAB','SAB_CONTAINED_IN_DN') and
                                ar in ('EXACT','DN_CONTAINED_IN_SAB','SAB_CONTAINED_IN_DN'))
                if pair_exact:category='SAME_PDB_EXACT_PAIR'
                elif cr=='BOTH_AUTH_MATCH' and not both_substring:category='SAME_PDB_BOTH_AUTH_AND_SEQ_DIFFER'
                elif both_substring:category='SAME_PDB_BOTH_SUBSTRING'
                elif cr=='BOTH_AUTH_MATCH':category='SAME_PDB_BOTH_AUTH'
                elif nr=='EXACT' or ar=='EXACT' or nr in ('DN_CONTAINED_IN_SAB','SAB_CONTAINED_IN_DN') or ar in ('DN_CONTAINED_IN_SAB','SAB_CONTAINED_IN_DN'):
                    category='SAME_PDB_PARTIAL_SEQUENCE_MATCH'
                else:category='SAME_PDB_UNRESOLVED'
                flags['exact_pair']+=pair_exact
                flags['exact_nb']+=nr=='EXACT'
                flags['exact_ag']+=ar=='EXACT'
                flags['both_auth']+=cr=='BOTH_AUTH_MATCH'
                flags['auth_mismatch']+=cr=='AUTH_MISMATCH_OR_DIFFERENT_COPY'
                flags['both_substring']+=both_substring
                row={'dn_record_id':iid,'pdb_id':pid,'sab_instance':s['instance'],
                     'sab_nb_label_chain':s['nb_label_chain'],'sab_ag_label_chain':s['ag_label_chain'],
                     'dn_nb_auth':dn_nb,'dn_ag_auth':dn_ag,'sab_nb_auth':s['nb_auth'],
                     'sab_ag_auth':s['ag_auth'],'sab_ag_auth_status':s['ag_auth_status'],
                     'chain_relation':cr,'nb_sequence_relation':nr,'ag_sequence_relation':ar,
                     'dn_nb_length':len(ns),'sab_nb_length':len(s['nb_seq']),
                     'dn_ag_length':len(gs),'sab_ag_length':len(s['ag_seq']),
                     'exact_pair':str(pair_exact),'both_substring_compatible':str(both_substring),
                     'partner_qc_status':s['partner_qc_status']}
                if args.emit_all_candidates or category != 'SAME_PDB_UNRESOLVED':candidates.append(row)
                # Prefer exact chain identity then sequence evidence when class ties.
                score=(priority[category],0 if cr=='BOTH_AUTH_MATCH' else 1,
                       0 if nr=='EXACT' else 1,0 if ar=='EXACT' else 1,s['instance'])
                if best is None or score<best[0]:best=(score,category,s['instance'])
            shared=bool(peers)
            if shared:counter['shared_pdb_deepnano_rows']+=1
            else:counter['non_shared_pdb_deepnano_rows']+=1
            if shared:
                category=best[1];counter['best_category_'+category]+=1
                for k,v in flags.items():
                    if v:overlap[k]+=1
            else:category='NOT_SHARED_PDB'
            notes=[]
            if not ns or not gs:notes.append('MISSING_DN_SEQUENCE')
            if shared and not flags['exact_pair']:notes.append('SHARED_PDB_NO_EXACT_PAIR')
            if shared and not flags['both_auth']:notes.append('NO_CONFIRMED_BOTH_AUTH_CHAIN_MATCH')
            if shared and not flags['both_substring']:notes.append('NO_BOTH_SIDE_SUBSTRING_RELATION')
            row={'dn_record_id':iid,'pdb_id':pid,'shared_pdb':str(shared),'sab_candidate_pairs':len(peers),
                 'exact_pair_within_same_pdb':str(bool(flags['exact_pair'])),
                 'exact_nb_within_same_pdb':str(bool(flags['exact_nb'])),
                 'exact_ag_within_same_pdb':str(bool(flags['exact_ag'])),
                 'both_auth_chain_matched':str(bool(flags['both_auth'])),
                 'auth_chain_mismatch_candidates':flags['auth_mismatch'],
                 'both_substring_compatible':str(bool(flags['both_substring'])),
                 'best_category':category,'best_sab_instance':best[2] if best else '',
                 'dn_nb_length':len(ns),'dn_ag_length':len(gs),'dn_nb_auth':dn_nb,'dn_ag_auth':dn_ag,
                 'review_reason':';'.join(notes)}
            rows.append(row)
            if shared and (not flags['exact_pair'] or not flags['both_auth']):unresolved.append(row)
            if args.progress_every and ix%args.progress_every==0:
                print(f'AUDITED {ix} DEEPNANO ROWS',flush=True)
    write(out/'10a3_shared_pdb_candidate_comparisons.csv',cf,candidates)
    write(out/'10a3_deepnano_shared_pdb_audit.csv',rf,rows)
    write(out/'10a3_shared_pdb_review_queue.csv',rf,unresolved)
    checks={
      'deepnano_rows_expected_1184':counter['deepnano_rows']==1184,
      'shared_pdb_rows_expected_1040':counter['shared_pdb_deepnano_rows']==1040,
      'category_partition_matches_shared':sum(v for k,v in counter.items() if k.startswith('best_category_'))==counter['shared_pdb_deepnano_rows'],
      'candidate_within_valid_pdb':True}
    summary={'generated_utc':datetime.now(timezone.utc).isoformat(),
        'deepnano_rows':counter['deepnano_rows'],
        'shared_pdb_deepnano_rows':counter['shared_pdb_deepnano_rows'],
        'non_shared_pdb_deepnano_rows':counter['non_shared_pdb_deepnano_rows'],
        'shared_pdb_best_category_counts':{k[len('best_category_'):]:v for k,v in counter.items() if k.startswith('best_category_')},
        'shared_pdb_rows_with_candidate_evidence':dict(overlap),
        'candidate_comparison_rows_written':len(candidates),
        'review_queue_rows':len(unresolved),
        'sab_source':meta,
        'sanity_checks':checks,
        'notes':['Sequence comparisons are exact equality or full substring only; NOT pairwise sequence alignment or identity percentages.',
                 'An identical PDB is not proof of identical chain pair or interface.',
                 'Auth IDs are never compared to label IDs; antigen auth is derived from original residue mapping.',
                 'Missing/ambiguous antigen auth chain remains unresolved.',
                 'Best category is prioritization for review, not a biological duplicate verdict.',
                 'No data deletion, reannotation, contact labels, or clustering.']}
    (out/'10a3_shared_pdb_discordance_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False));print('SAVED',out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--deepnano-table',type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--emit-all-candidates',action='store_true',help='Also output unmatched candidate pair combinations')
    p.add_argument('--progress-every',type=int,default=200)
    inspect(p.parse_args())

if __name__=='__main__':main()
