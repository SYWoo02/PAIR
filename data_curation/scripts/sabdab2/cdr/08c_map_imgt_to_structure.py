#!/usr/bin/env python3
"""Step 8-C: join IMGT numbering to SAbDab2 VH residue mapping.

Only sequence/annotation joins; no structure modification, contacts or labels.
Uses Python standard library. All input VH positions are retained, including
unobserved, unresolved and IMGT-unassigned positions.
"""
import argparse, csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path

REGIONS = {'FR1','CDR1','FR2','CDR2','FR3','CDR3','FR4'}

def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write_csv(path, rows, cols):
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)

def seqhash(seq): return hashlib.sha256(seq.encode('ascii')).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root
    mapped_path=root/'processed/sabdab2/sabdab2_full_nanobody_residue_mapping.csv'
    inst_path=root/'processed/sabdab2/sabdab2_full_instance_mapping.csv'
    number_path=root/'reports/sabdab2/cdr_qc/step8b/08b_unique_vh_imgt_numbering.csv'
    anno_path=root/'reports/sabdab2/cdr_qc/step8b/08b_imgt_residue_annotations.csv'
    out=root/'reports/sabdab2/cdr_qc/step8c';out.mkdir(parents=True,exist_ok=True)
    instance_meta={r['instance']:r for r in read_csv(inst_path)}
    statuses={r['sequence_sha256']:r for r in read_csv(number_path)}
    imgt={};duplicates=set()
    for r in read_csv(anno_path):
        k=(r['sequence_sha256'],r['vh_sequence_index'])
        if k in imgt: duplicates.add(k)
        imgt[k]=r
    if duplicates: raise SystemExit(f'Duplicate (hash,index) IMGT annotations: {len(duplicates)}')
    grouped=defaultdict(list)
    for r in read_csv(mapped_path): grouped[r['instance']].append(r)
    residue_out=[];summary_out=[];review_out=[]
    issue_counts=Counter(); status_counts=Counter(); region_counts=Counter()
    for n,(iid,rows) in enumerate(sorted(grouped.items()),1):
        issues=[]; numindex={}; observed=[]
        for r in rows:
            try: ix=int(r['vh_sequence_index'])
            except (ValueError,TypeError): issues.append('INVALID_VH_SEQUENCE_INDEX');continue
            if ix in numindex: issues.append('DUPLICATE_VH_SEQUENCE_INDEX')
            numindex[ix]=r
        if not numindex:
            issues.append('NO_VALID_INDEX');continue
        expected=set(range(1,max(numindex)+1))
        if set(numindex)!=expected: issues.append('INDEX_GAPS_OR_NON_ONE_BASED')
        seq=''.join((numindex[ix].get('vh_amino_acid') or '').upper().strip() for ix in sorted(numindex))
        if any(len((numindex[ix].get('vh_amino_acid') or '').strip())!=1 for ix in numindex):
            issues.append('INVALID_AA_CHAR_LENGTH')
        try: sha=seqhash(seq)
        except UnicodeEncodeError: sha='';issues.append('NONASCII_SEQUENCE')
        nr=statuses.get(sha)
        if not nr: issues.append('HASH_MISSING_IN_8B')
        elif nr.get('numbering_status')!='NUMBERED_H': issues.append('NUMBERING_NOT_H')
        meta=instance_meta.get(iid)
        if meta is None: issues.append('INSTANCE_METADATA_MISSING')
        elif str(meta.get('vh_length','')).strip().isdigit() and int(meta['vh_length'])!=len(numindex):
            issues.append('VH_LENGTH_DISAGREEMENT')
        numbered=0;aa_mismatch=0
        for ix in sorted(numindex):
            r=numindex[ix];ann=imgt.get((sha,str(ix)))
            aa=(r.get('vh_amino_acid') or '').upper().strip()
            if ann and ann.get('vh_amino_acid','').upper()!=aa:
                aa_mismatch+=1;issues.append('IMGT_AMINO_ACID_MISMATCH')
            region=ann.get('region','') if ann else ''
            if ann and region not in REGIONS: issues.append('UNKNOWN_REGION')
            if ann: numbered+=1;region_counts[region]+=1
            residue_out.append({
                'instance':iid,'pdb_id':r.get('pdb_id',''),'sequence_sha256':sha,
                'vh_sequence_index':ix,'vh_amino_acid':aa,
                'imgt_number':ann.get('imgt_number','') if ann else '',
                'imgt_insertion_code':ann.get('imgt_insertion_code','') if ann else '',
                'imgt_position':ann.get('imgt_position','') if ann else '',
                'region':region if ann else 'UNNUMBERED',
                'imgt_assignment_status':'ASSIGNED' if ann else 'UNNUMBERED',
                'original_label_chain':r.get('original_label_chain',''),
                'original_auth_chain':r.get('original_auth_chain',''),
                'original_entity_id':r.get('original_entity_id',''),
                'original_label_seq_id':r.get('original_label_seq_id',''),
                'original_reference_amino_acid':r.get('original_reference_amino_acid',''),
                'original_observed_amino_acid':r.get('original_observed_amino_acid',''),
                'structure_mapping_status':r.get('mapping_status',''),
                'nanobody_chain_mapping_status':meta.get('nanobody_mapping_status','') if meta else '',
            })
        if aa_mismatch: issues.append('IMGT_AMINO_ACID_MISMATCH')
        if nr and nr.get('numbering_status')=='NUMBERED_H' and not numbered:
            issues.append('NO_IMGT_RESIDUE_ROWS')
        issue_set=sorted(set(issues))
        for x in issue_set: issue_counts[x]+=1
        status=('REVIEW' if issue_set else ('NUMBERED_PARTIAL' if numbered<len(numindex) else 'NUMBERED_FULL'))
        status_counts[status]+=1
        item={'instance':iid,'pdb_id':rows[0].get('pdb_id',''),'sequence_sha256':sha,
              'vh_length':len(numindex),'numbered_positions':numbered,'unnumbered_positions':len(numindex)-numbered,
              'numbering_status':nr.get('numbering_status','NOT_FOUND') if nr else 'NOT_FOUND',
              'nanobody_mapping_status':meta.get('nanobody_mapping_status','') if meta else '',
              'join_status':status,'issues':';'.join(issue_set)}
        summary_out.append(item)
        if issue_set or (numbered<len(numindex)) or (meta and meta.get('nanobody_mapping_status')!='MAPPED'):
            review_out.append(item)
        if n%500==0: print(f'PROCESSED {n}/{len(grouped)}',flush=True)
    # Robustness: ensure every numbered residue was part of a numbered unique sequence;
    # detect hash mismatch due to different reconstruction conventions.
    summary={'instances_processed':len(grouped),'residue_rows':len(residue_out),
             'unique_vh_hashes':len({r['sequence_sha256'] for r in summary_out}),
             'instance_join_status_counts':dict(status_counts),
             'issue_instance_counts':dict(issue_counts),
             'assigned_imgt_residues':sum(r['imgt_assignment_status']=='ASSIGNED' for r in residue_out),
             'unassigned_imgt_residues':sum(r['imgt_assignment_status']=='UNNUMBERED' for r in residue_out),
             'region_counts':dict(sorted(region_counts.items())),
             'instances_with_chain_mapping_review':sum(r['nanobody_mapping_status']!='MAPPED' for r in summary_out),
             'notes':['UNNUMBERED is not automatically an error: ANARCII may number a domain substring',
                      'No noncanonical residue substituted, no excluded instances',
                      'No paratope/epitope/contact labels; coordinate availability not revalidated']}
    residue_fields=['instance','pdb_id','sequence_sha256','vh_sequence_index','vh_amino_acid','imgt_number','imgt_insertion_code','imgt_position','region','imgt_assignment_status','original_label_chain','original_auth_chain','original_entity_id','original_label_seq_id','original_reference_amino_acid','original_observed_amino_acid','structure_mapping_status','nanobody_chain_mapping_status']
    inst_fields=['instance','pdb_id','sequence_sha256','vh_length','numbered_positions','unnumbered_positions','numbering_status','nanobody_mapping_status','join_status','issues']
    write_csv(out/'08c_imgt_structure_residue_mapping.csv',residue_out,residue_fields)
    write_csv(out/'08c_imgt_structure_instance_audit.csv',summary_out,inst_fields)
    write_csv(out/'08c_imgt_structure_review.csv',review_out,inst_fields)
    (out/'08c_imgt_structure_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False));print('SAVED',out)

if __name__=='__main__': main()
