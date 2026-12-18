#!/usr/bin/env python3
"""PAIR-3D Step 8-D: non-destructive CDR/IMGT annotation final QC.

Inputs: Step 8-C residue/instance CSVs and Step 8-B numbering CSV.
No contact labels, coordinate calculations, sequence edits or exclusions.
Python standard library only.
"""
import argparse, csv, json
from pathlib import Path
from collections import Counter, defaultdict

CANONICAL=set('ACDEFGHIKLMNPQRSTVWY')
REGIONS=('FR1','CDR1','FR2','CDR2','FR3','CDR3','FR4')
def expected_region(n):
    if n <= 26: return 'FR1'
    if n <= 38: return 'CDR1'
    if n <= 55: return 'FR2'
    if n <= 65: return 'CDR2'
    if n <= 104: return 'FR3'
    if n <= 117: return 'CDR3'
    return 'FR4'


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



def read_csv(path):
    with _pair3d_open_csv(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def numeric(value):
    try: return int(str(value).strip())
    except (ValueError,TypeError): return None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    a=p.parse_args(); root=a.root
    s8c=root/'reports/sabdab2/cdr_qc/step8c'
    residues=read_csv(s8c/'08c_imgt_structure_residue_mapping.csv')
    insts=read_csv(s8c/'08c_imgt_structure_instance_audit.csv')
    b8=read_csv(root/'reports/sabdab2/cdr_qc/step8b/08b_unique_vh_imgt_numbering.csv')
    out=root/'reports/sabdab2/cdr_qc/step8d';out.mkdir(parents=True,exist_ok=True)
    byinstance=defaultdict(list)
    for r in residues: byinstance[r['instance']].append(r)
    number_by_hash={r['sequence_sha256']:r for r in b8 if r.get('sequence_sha256')}
    audit=[]; unnumbered=[]; review=[]
    counts=Counter(); issue_counts=Counter(); unnum_class_counts=Counter()
    examples_by_issue=defaultdict(list)
    unique_numbered=set(); unique_partial=set(); unique_review=set()
    for ix, meta in enumerate(insts,1):
        iid=meta['instance']; rows=byinstance.get(iid,[])
        rows=sorted(rows,key=lambda r: numeric(r.get('vh_sequence_index')) or -1)
        issues=[]; assigned=[]; missing=[]; aa_ambiguities=[]
        indices=[numeric(r.get('vh_sequence_index')) for r in rows]
        if None in indices or len(set(indices)) != len(indices): issues.append('BAD_OR_DUPLICATE_VH_INDEX')
        for r in rows:
            aa=(r.get('vh_amino_acid') or '').upper().strip()
            if len(aa)!=1 or aa not in CANONICAL:
                aa_ambiguities.append((r.get('vh_sequence_index'),aa))
            if r.get('imgt_assignment_status')=='ASSIGNED': assigned.append(r)
            else: missing.append(r)
        unnum_class='NONE'
        if missing:
            numbered_ix=[numeric(r['vh_sequence_index']) for r in assigned]
            if numbered_ix:
                lo,hi=min(numbered_ix),max(numbered_ix)
                inside=[r for r in missing if (numeric(r.get('vh_sequence_index')) is not None and lo<numeric(r['vh_sequence_index'])<hi)]
                outside=[r for r in missing if r not in inside]
                if inside:
                    unnum_class='INTERNAL_OR_MIXED' if outside else 'INTERNAL'
                    issues.append('INTERNAL_UNNUMBERED_RESIDUES')
                else: unnum_class='TERMINAL_ONLY'
            else: unnum_class='NO_NUMBERED_RESIDUES'
            for r in missing:
                pos=numeric(r.get('vh_sequence_index'))
                where=('UNKNOWN' if pos is None else ('NO_NUMBERED_DOMAIN' if not assigned else
                      ('N_TERMINUS' if pos < min(numeric(x['vh_sequence_index']) for x in assigned) else
                       'C_TERMINUS' if pos > max(numeric(x['vh_sequence_index']) for x in assigned) else 'INTERNAL')))
                unnumbered.append({'instance':iid,'sequence_sha256':meta.get('sequence_sha256',''),
                    'vh_sequence_index':r.get('vh_sequence_index',''),'vh_amino_acid':r.get('vh_amino_acid',''),
                    'position_type':where,'structure_mapping_status':r.get('structure_mapping_status',''),
                    'original_label_chain':r.get('original_label_chain',''),
                    'original_label_seq_id':r.get('original_label_seq_id','')})
        imgtpos=set()
        for r in assigned:
            n=numeric(r.get('imgt_number'))
            ins=(r.get('imgt_insertion_code') or '').strip()
            if n is None or n<=0:
                issues.append('INVALID_IMGT_NUMBER'); continue
            if (n,ins) in imgtpos: issues.append('DUPLICATE_IMGT_POSITION')
            imgtpos.add((n,ins))
            if r.get('region','') != expected_region(n): issues.append('REGION_BOUNDARY_MISMATCH')
            pos=(r.get('imgt_position') or '').strip()
            if pos != f'{n}{ins}': issues.append('IMGT_POSITION_FIELD_MISMATCH')
        numstatus=meta.get('join_status','')
        if numstatus=='NUMBERED_FULL' and len(missing)>0: issues.append('FULL_HAS_UNNUMBERED')
        if numstatus=='NUMBERED_PARTIAL' and (not missing or not assigned): issues.append('PARTIAL_STATUS_INCONSISTENT')
        if numstatus=='REVIEW' and not (meta.get('issues') or '').strip(): issues.append('REVIEW_WITHOUT_REASON')
        if aa_ambiguities and numstatus!='REVIEW': issues.append('NONCANONICAL_NOT_REVIEW')
        hashid=meta.get('sequence_sha256','')
        bstatus=number_by_hash.get(hashid,{}).get('numbering_status','HASH_NOT_FOUND')
        if bstatus!='NUMBERED_H' and numstatus!='REVIEW': issues.append('NON_H_BUT_NOT_REVIEW')
        if bstatus=='NUMBERED_H' and numstatus=='REVIEW': issues.append('REVIEW_DESPITE_NUMBERED_H')
        chainreview=meta.get('nanobody_mapping_status','')!='MAPPED'
        if chainreview: counts['chain_mapping_review_instances']+=1
        if numstatus=='REVIEW': unique_review.add(hashid)
        elif numstatus=='NUMBERED_PARTIAL':unique_partial.add(hashid)
        else:unique_numbered.add(hashid)
        final='REVIEW' if issues or numstatus=='REVIEW' else ('PARTIAL_DOCUMENTED' if missing else 'PASS_NUMBERING_QC')
        counts[final]+=1
        if missing: counts['instances_with_unnumbered']+=1
        unnum_class_counts[unnum_class]+=1
        for issue in set(issues):
            issue_counts[issue]+=1
            if len(examples_by_issue[issue])<10:examples_by_issue[issue].append(iid)
        item={'instance':iid,'pdb_id':meta.get('pdb_id',''),'sequence_sha256':hashid,
              'vh_length':len(rows),'step8c_join_status':numstatus,'step8b_numbering_status':bstatus,
              'assigned_residues':len(assigned),'unassigned_residues':len(missing),
              'unnumbered_location':unnum_class,'ambiguous_residue_count':len(aa_ambiguities),
              'ambiguous_residues':';'.join(f'{i}:{v}' for i,v in aa_ambiguities[:30]),
              'chain_mapping_review':str(chainreview),'structure_mapping_status':meta.get('nanobody_mapping_status',''),
              'cdr_qc_status':final,'qc_issues':';'.join(sorted(set(issues))),
              'preexisting_8c_issues':meta.get('issues','')}
        audit.append(item)
        if final!='PASS_NUMBERING_QC' or chainreview:review.append(item)
        if ix%500==0: print(f'PROCESSED {ix}/{len(insts)}',flush=True)
    f=['instance','pdb_id','sequence_sha256','vh_length','step8c_join_status','step8b_numbering_status',
       'assigned_residues','unassigned_residues','unnumbered_location','ambiguous_residue_count',
       'ambiguous_residues','chain_mapping_review','structure_mapping_status','cdr_qc_status','qc_issues','preexisting_8c_issues']
    write_csv(out/'08d_cdr_instance_qc.csv',audit,f)
    write_csv(out/'08d_cdr_review_queue.csv',review,f)
    write_csv(out/'08d_unnumbered_residue_positions.csv',unnumbered,
              ['instance','sequence_sha256','vh_sequence_index','vh_amino_acid','position_type','structure_mapping_status','original_label_chain','original_label_seq_id'])
    s={'instances':len(insts),'residue_rows':len(residues),'step8c_status_counts':dict(Counter(x['join_status'] for x in insts)),
       'step8d_cdr_qc_status_counts':dict(counts),'unnumbered_location_instance_counts':dict(unnum_class_counts),
       'issue_instance_counts':dict(issue_counts),'issue_examples':dict(examples_by_issue),
       'unnumbered_residue_rows':len(unnumbered),'unique_hashes_in_full':len(unique_numbered),
       'unique_hashes_in_partial':len(unique_partial),'unique_hashes_in_review':len(unique_review),
       'notes':['Sequence numbering QC only; mmCIF coordinate validity is inherited, not independently rechecked.',
                'Chain mapping review is orthogonal to IMGT numbering status.',
                'Terminal-only unnumbered residues are documented, not automatically corrected or excluded.',
                'No contacts, paratope/epitope labels, replacements, or filtering.']}
    (out/'08d_cdr_final_qc_summary.json').write_text(json.dumps(s,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(s,indent=2,ensure_ascii=False));print('SAVED',out)

if __name__=='__main__': main()
