#!/usr/bin/env python3
"""PAIR-3D Step 10-B-1: selected shared-PDB NB/AG sequence alignment audit.

Requires biopython (pip install biopython); no changes to input files.
Candidate rows from 10-A-3 are selected deterministically: both auth-chain match
first, followed by exact/containment support. This is a *candidate-level audit*,
not proof of complex identity, and not exhaustive alignment of all PDB pairs.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def norm(x): return str(x or '').strip()
def seq(x): return re.sub(r'\s+', '', norm(x)).upper()
def flag(x): return norm(x).lower() in ('true', 'yes', '1')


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



def read(path, required):
    if not _pair3d_exists(path): raise FileNotFoundError(path)
    f = _pair3d_open_csv(path, encoding='utf-8-sig', newline='')
    reader = csv.DictReader(f)
    missing = set(required) - set(reader.fieldnames or [])
    if missing:
        f.close()
        raise ValueError(f'{path} is missing columns: {sorted(missing)}. Available: {reader.fieldnames}')
    return f, reader

def write(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def load_nb(path):
    residues=defaultdict(dict)
    f, reader=read(path, ['instance','vh_sequence_index','vh_amino_acid'])
    with f:
        for r in reader:
            iid=norm(r['instance']); i=int(r['vh_sequence_index'])
            if i in residues[iid]: raise ValueError(f'Duplicate nanobody residue {iid}/{i}')
            residues[iid][i]=seq(r['vh_amino_acid'])
    result={}
    for iid, pos in residues.items():
        idx=sorted(pos)
        if idx != list(range(1,len(idx)+1)):
            raise ValueError(f'Nonconsecutive VH positions for {iid}')
        result[iid]=''.join(pos[x] for x in idx)
    return result


def load_ag(path):
    out={}
    f,reader=read(path,['instance','ag_label_chain','sequence'])
    with f:
        for r in reader:
            key=(norm(r['instance']),norm(r['ag_label_chain']))
            if key in out: raise ValueError(f'Duplicate antigen chain key {key}')
            out[key]=seq(r['sequence'])
    return out


def aligned_stats(a,b,aligner,max_dp_length):
    """Semiglobal alignment with free terminal gaps, penalized internal indels.

    DN=a, SAB=b. Identity counts matches / aligned residue pairs (excludes gaps).
    Coverage: aligned residue pairs / length on each side. Counts of internal indels
    are gap residues between aligned sequence blocks; terminal overhangs separate.
    """
    m={'dn_len':len(a),'sab_len':len(b),'identity_pct':'','coverage_dn_pct':'',
       'coverage_sab_pct':'','matches':'','substitutions':'','aligned_pairs':'',
       'dn_n_overhang':'','dn_c_overhang':'','sab_n_overhang':'','sab_c_overhang':'',
       'internal_gap_in_dn':'','internal_gap_in_sab':'','alignment_class':'',
       'dn_alignment_start':'','dn_alignment_end':'','sab_alignment_start':'',
       'sab_alignment_end':'','warning':''}
    if not a or not b:
        m['alignment_class']='MISSING_SEQUENCE';return m
    if not re.fullmatch('[A-Z]+',a) or not re.fullmatch('[A-Z]+',b):
        m['alignment_class']='INVALID_CHARACTERS';return m
    if a==b:
        m.update(identity_pct=100.0,coverage_dn_pct=100.0,coverage_sab_pct=100.0,
                 matches=len(a),substitutions=0,aligned_pairs=len(a),
                 dn_n_overhang=0,dn_c_overhang=0,sab_n_overhang=0,sab_c_overhang=0,
                 internal_gap_in_dn=0,internal_gap_in_sab=0,alignment_class='EXACT',
                 dn_alignment_start=1,dn_alignment_end=len(a),sab_alignment_start=1,sab_alignment_end=len(b))
        if 'X' in a or 'X' in b: m['warning']='Contains X/noncanonical placeholder: literal equality does not imply known biochemical identity.'
        return m
    if a in b or b in a:
        if a in b:
            start=b.find(a); matches=len(a)
            over=(0,0,start,len(b)-start-len(a))
        else:
            start=a.find(b); matches=len(b)
            over=(start,len(a)-start-len(b),0,0)
        m.update(identity_pct=100.0,coverage_dn_pct=round(100*matches/len(a),3),
                 coverage_sab_pct=round(100*matches/len(b),3),matches=matches,
                 substitutions=0,aligned_pairs=matches,
                 dn_n_overhang=over[0],dn_c_overhang=over[1],
                 sab_n_overhang=over[2],sab_c_overhang=over[3],
                 internal_gap_in_dn=0,internal_gap_in_sab=0,
                 alignment_class='TERMINAL_CONTAINMENT',
                 dn_alignment_start=over[0]+1,dn_alignment_end=len(a)-over[1],
                 sab_alignment_start=over[2]+1,sab_alignment_end=len(b)-over[3])
        if 'X' in a or 'X' in b: m['warning']='Contains X/noncanonical placeholder: literal equality does not imply known biochemical identity.'
        return m
    if max(len(a),len(b))>max_dp_length:
        m['alignment_class']='TOO_LONG_FOR_DP_REVIEW'
        m['warning']='Length exceeds --max-dp-length; sequence preserved and requires separate alignment.'
        return m
    aln=aligner.align(a,b)[0]
    coords=aln.coordinates
    blocks=[];matches=0;subs=0;paircount=0;internal_dn=0;internal_sab=0
    for i in range(coords.shape[1]-1):
        s0,e0=int(coords[0,i]),int(coords[0,i+1])
        s1,e1=int(coords[1,i]),int(coords[1,i+1])
        d0=e0-s0;d1=e1-s1
        if d0 and d1:
            if d0!=d1:raise RuntimeError('Unexpected noncollinear aligned block')
            blocks.append((s0,e0,s1,e1))
            for x,y in zip(a[s0:e0],b[s1:e1]):
                paircount+=1
                if x==y:matches+=1
                else:subs+=1
    if not blocks:
        m['alignment_class']='NO_ALIGNED_PAIRS';return m
    dn_start=blocks[0][0];dn_end=blocks[-1][1]
    sab_start=blocks[0][2];sab_end=blocks[-1][3]
    for left,right in zip(blocks,blocks[1:]):
        internal_dn+=right[0]-left[1]
        internal_sab+=right[2]-left[3]
    if internal_dn or internal_sab:
        kind='INTERNAL_INDEL'
    elif subs:
        kind='SUBSTITUTIONS_OR_BOUNDARY'
    else:kind='TERMINAL_DIFFERENCE'
    m.update(identity_pct=round(100*matches/paircount,3),
             coverage_dn_pct=round(100*paircount/len(a),3),
             coverage_sab_pct=round(100*paircount/len(b),3),
             matches=matches,substitutions=subs,aligned_pairs=paircount,
             dn_n_overhang=dn_start,dn_c_overhang=len(a)-dn_end,
             sab_n_overhang=sab_start,sab_c_overhang=len(b)-sab_end,
             internal_gap_in_dn=internal_dn,internal_gap_in_sab=internal_sab,
             alignment_class=kind,dn_alignment_start=dn_start+1,dn_alignment_end=dn_end,
             sab_alignment_start=sab_start+1,sab_alignment_end=sab_end)
    if 'X' in a or 'X' in b:
        m['warning']='Contains X/noncanonical placeholder: identity may be underestimated or misleading.'
    return m


def make_aligner():
    from Bio.Align import PairwiseAligner
    aligner=PairwiseAligner()
    aligner.mode='global'
    aligner.match_score=2
    aligner.mismatch_score=-1
    aligner.open_gap_score=-5
    aligner.extend_gap_score=-0.5
    # Explicit free terminal gaps (semiglobal/overlap alignment).
    aligner.end_insertion_score=0
    aligner.end_deletion_score=0
    return aligner


def select(candidates):
    def ranking(r):
        auth=norm(r['chain_relation'])=='BOTH_AUTH_MATCH'
        nb=norm(r['nb_sequence_relation'])
        ag=norm(r['ag_sequence_relation'])
        accepted={'EXACT','DN_CONTAINED_IN_SAB','SAB_CONTAINED_IN_DN'}
        support=int(nb in accepted)+int(ag in accepted)
        try:
            distance=abs(int(r['dn_nb_length'])-int(r['sab_nb_length']))+abs(int(r['dn_ag_length'])-int(r['sab_ag_length']))
        except (ValueError,TypeError):distance=10**9
        # Prefer chain match over other evidence; do not treat this as biological equivalence.
        return (0 if auth else 1,-support, distance, norm(r['sab_instance']),norm(r['sab_ag_label_chain']))
    return min(candidates,key=ranking)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--deepnano-table',type=Path)
    parser.add_argument('--max-dp-length',type=int,default=3500)
    parser.add_argument('--limit',type=int,default=0,help='Optional number of shared-PDB DeepNano rows for smoke testing; 0 = all')
    parser.add_argument('--progress-every',type=int,default=100)
    args=parser.parse_args()
    try:
        aligner=make_aligner()
    except ImportError as e:
        raise SystemExit('Biopython is required. Install in active environment: python3 -m pip install biopython') from e
    root=args.root
    out=args.output_dir or root/'reports/combined/step10b1'
    out.mkdir(parents=True,exist_ok=True)
    candidate_path=root/'reports/combined/step10a3/10a3_shared_pdb_candidate_comparisons.csv'
    dn_path=args.deepnano_table or root/'processed/deepnano/deepnano_integrated_qc.csv'
    nb_path=root/'reports/sabdab2/multimodal_qc/step9c/09c_nai_nanobody_residues.csv'
    ag_path=root/'reports/sabdab2/multimodal_qc/step9c/09c_nai_antigen_chain_manifest.csv'
    nb=load_nb(nb_path)
    ag=load_ag(ag_path)
    cand=defaultdict(list)
    f,rd=read(candidate_path,['dn_record_id','pdb_id','sab_instance','sab_ag_label_chain','chain_relation',
                               'nb_sequence_relation','ag_sequence_relation','dn_nb_length','sab_nb_length','dn_ag_length','sab_ag_length'])
    with f:
        for r in rd:
            cand[(norm(r['dn_record_id']), norm(r['pdb_id']).lower())].append(r)
    # 10-A-3 default candidate file omits unresolved-only pairs. These must be
    # explicitly reported, never silently considered unshared PDB.
    audit_path=root/'reports/combined/step10a3/10a3_deepnano_shared_pdb_audit.csv'
    audits={}
    f,rd=read(audit_path,['dn_record_id','pdb_id','shared_pdb','best_category','sab_candidate_pairs'])
    with f:
        for r in rd:
            key=(norm(r['dn_record_id']),norm(r['pdb_id']).lower())
            if key in audits:raise ValueError(f'Duplicate audit key {key}')
            audits[key]=r
    dn={}
    f,rd=read(dn_path,['sample_id','pdb_id','seq_nanobody','seq_antigen'])
    with f:
        for r in rd:
            key=(norm(r['sample_id']),norm(r['pdb_id']).lower())
            if key in dn:raise ValueError(f'Duplicate DeepNano key {key}')
            dn[key]=r
    res=[]; counts=Counter(); review=[]; ambiguities=[]
    fields=['dn_record_id','pdb_id','sab_instance','sab_ag_label_chain','prior_best_category',
            'candidate_count','both_auth_candidate_count','selection_rule','same_pdb','candidate_partner_qc_status']
    stats_fields=['dn_len','sab_len','identity_pct','coverage_dn_pct','coverage_sab_pct','matches','substitutions',
                  'aligned_pairs','dn_n_overhang','dn_c_overhang','sab_n_overhang','sab_c_overhang',
                  'internal_gap_in_dn','internal_gap_in_sab','alignment_class',
                  'dn_alignment_start','dn_alignment_end','sab_alignment_start','sab_alignment_end','warning']
    fields+=['nb_'+x for x in stats_fields]+['ag_'+x for x in stats_fields]+['interpretation','review_reason']
    records=[(k,v) for k,v in audits.items() if flag(v['shared_pdb'])]
    if args.limit:records=records[:args.limit]
    for num,(key,audit) in enumerate(records,1):
        counts['shared_pdb_rows_processed']+=1
        choices=cand.get(key,[])
        if not choices:
            counts['no_candidate_rows_in_10a3_file']+=1
            row={f:'' for f in fields}
            row.update(dn_record_id=key[0],pdb_id=key[1],same_pdb='True',
                       prior_best_category=audit['best_category'],candidate_count=0,
                       interpretation='NO_CANDIDATE_EMITTED',review_reason='10-A-3 candidate file omits unresolved candidate combinations; rerun 10-A-3 with --emit-all-candidates for detailed review.')
            res.append(row);review.append(row)
            continue
        selected=select(choices)
        nb_auth=[r for r in choices if norm(r['chain_relation'])=='BOTH_AUTH_MATCH']
        item=dn.get(key)
        if item is None:raise ValueError(f'Missing DeepNano row: {key}')
        iid=norm(selected['sab_instance']);ch=norm(selected['sab_ag_label_chain'])
        if iid not in nb:raise ValueError(f'Missing SAbDab2 nanobody instance {iid}')
        n1=seq(item['seq_nanobody']);n2=nb[iid]
        g1=seq(item['seq_antigen']);g2=ag.get((iid,ch),'')
        ns=aligned_stats(n1,n2,aligner,args.max_dp_length)
        gs=aligned_stats(g1,g2,aligner,args.max_dp_length)
        samechain=norm(selected['chain_relation'])=='BOTH_AUTH_MATCH'
        both100=ns['identity_pct']==100.0 and gs['identity_pct']==100.0
        both90=(isinstance(ns['identity_pct'],(float,int)) and isinstance(gs['identity_pct'],(float,int)) and
                ns['identity_pct']>=90 and gs['identity_pct']>=90 and
                ns['coverage_dn_pct']>=90 and ns['coverage_sab_pct']>=90 and
                gs['coverage_dn_pct']>=90 and gs['coverage_sab_pct']>=90)
        if ns['alignment_class']=='EXACT' and gs['alignment_class']=='EXACT':interp='EXACT_PAIR'
        elif both100 and ns['alignment_class'] in ('EXACT','TERMINAL_CONTAINMENT') and gs['alignment_class'] in ('EXACT','TERMINAL_CONTAINMENT'):
            interp='TERMINAL_CONSTRUCT_DIFFERENCE'
        elif samechain and both90:interp='HIGH_IDENTITY_BOTH_SIDES'
        elif samechain:interp='SAME_AUTH_CHAIN_REVIEW'
        else:interp='CHAIN_IDENTITY_UNRESOLVED'
        issues=[]
        if not samechain:issues.append('NO_BOTH_AUTH_MATCH_SELECTED')
        if len(nb_auth)>1:issues.append('MULTIPLE_BOTH_AUTH_CANDIDATES')
        if ns['alignment_class'] in ('TOO_LONG_FOR_DP_REVIEW','MISSING_SEQUENCE','INVALID_CHARACTERS') or gs['alignment_class'] in ('TOO_LONG_FOR_DP_REVIEW','MISSING_SEQUENCE','INVALID_CHARACTERS'):
            issues.append('ALIGNMENT_INCOMPLETE')
        if ns['warning'] or gs['warning']:issues.append('SEQUENCE_AMBIGUITY_OR_ALIGNMENT_WARNING')
        if interp not in ('EXACT_PAIR','TERMINAL_CONSTRUCT_DIFFERENCE'):issues.append('NOT_EXACT_CONSTRUCT_PAIR')
        row={'dn_record_id':key[0],'pdb_id':key[1],'sab_instance':iid,'sab_ag_label_chain':ch,
             'prior_best_category':audit['best_category'],'candidate_count':len(choices),
             'both_auth_candidate_count':len(nb_auth),
             'selection_rule':'BOTH_AUTH_THEN_SEQUENCE_EVIDENCE_THEN_LENGTH',
             'same_pdb':'True','candidate_partner_qc_status':norm(selected.get('partner_qc_status')),
             'interpretation':interp,'review_reason':';'.join(issues)}
        row.update({'nb_'+k:v for k,v in ns.items()});row.update({'ag_'+k:v for k,v in gs.items()})
        res.append(row);counts['interpretation_'+interp]+=1
        if issues:review.append(row)
        if len(nb_auth)>1:ambiguities.append(row)
        if args.progress_every and num%args.progress_every==0:
            print(f'ALIGNED {num}/{len(records)} SHARED-PDB DEEPNANO ROWS',flush=True)
    write(out/'10b1_selected_pair_alignments.csv',fields,res)
    write(out/'10b1_alignment_review_queue.csv',fields,review)
    write(out/'10b1_multi_auth_candidate_review.csv',fields,ambiguities)
    summary={'generated_utc':datetime.now(timezone.utc).isoformat(),
             'input_shared_pdb_rows':sum(flag(a['shared_pdb']) for a in audits.values()),
             'shared_pdb_rows_processed':len(records),'selected_alignment_rows':len(res),
             'interpretation_counts':{k.removeprefix('interpretation_'):v for k,v in counts.items() if k.startswith('interpretation_')},
             'no_candidate_rows_in_10a3_file':counts['no_candidate_rows_in_10a3_file'],
             'review_rows':len(review),'multiple_both_auth_candidate_rows':len(ambiguities),
             'selection_policy':'One candidate per DeepNano shared-PDB row; prioritize both-auth, then exact/substring support, then length difference. Not an exhaustive homology search.',
             'alignment_policy':{'method':'Biopython PairwiseAligner semiglobal free terminal gaps','scoring':{'match':2,'mismatch':-1,'gap_open':-5,'gap_extend':-0.5},
                                 'identity_denominator':'aligned residue pairs, excluding gaps',
                                 'coverage_denominator':'full DN and full SAbDab2 sequence independently',
                                 'max_dp_length':args.max_dp_length},
             'notes':['No auto-merging, deletions, labels, or sequence edits.',
                      'Same PDB/auth IDs plus sequence similarity are candidate evidence, not confirmed biological duplicate.',
                      'The 10-A-3 default candidate file can omit unresolved-only candidates; flagged separately.',
                      'Terminal free-gap alignment is intended to distinguish construct boundary differences from internal differences.',
                      'X/noncanonical symbols are kept unchanged; identity is not normalized for biochemical parent residues.']}
    (out/'10b1_shared_pdb_alignment_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2));print('SAVED',out)

if __name__=='__main__': main()
