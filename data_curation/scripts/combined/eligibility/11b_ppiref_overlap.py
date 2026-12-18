#!/usr/bin/env python3
"""PAIR-3D Step 11-B: fast, conservative PPIRef PDB/sequence-overlap audit.

Stage 1 (default): enumerate PPIRef PDB files, audit exact PDB overlap,
extract representative ATOM CA sequences to FASTA for MMseqs2.
Stage 2 (--hits PATH): parse MMseqs2 tabular hits and annotate NAI records.
No biological equivalence claims from partial-chain hits. No data filtering.
"""
import argparse, csv, gzip, hashlib, json, re
from pathlib import Path
from collections import defaultdict, Counter

AA3 = dict(zip('ALA ARG ASN ASP CYS GLU GLN GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
               'A R N D C E Q G H I L K M F P S T W Y V'.split()))
AA3.update({'MSE':'M','SEC':'U','PYL':'O','UNK':'X','ASX':'B','GLX':'Z'})
FASTAPAT = re.compile(r'^[A-Za-z0-9_]+$')

def read_csv(p, needed):
    with p.open(newline='', encoding='utf-8-sig') as fh:
        r=csv.DictReader(fh); missing=set(needed)-set(r.fieldnames or [])
        if missing: raise ValueError(f'{p} missing {sorted(missing)}')
        return list(r)

def write_csv(p, cols, rows):
    with p.open('w',newline='',encoding='utf-8') as fh:
        w=csv.DictWriter(fh,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)

def pdb_id_from_filename(p):
    # PPIRef uses e.g. 1o1b_0_Y.pdb. Avoid guessing from arbitrary paths.
    m=re.match(r'^([0-9][A-Za-z0-9]{3})(?:[_\.]|$)',p.name)
    return m.group(1).lower() if m else None

def iter_pdb(p):
    op=gzip.open if p.name.lower().endswith('.gz') else open
    with op(p,'rt',encoding='latin-1', errors='replace') as f:
        for line in f: yield line

def parse_ca_chains(p):
    # Captures one ATOM CA per (chain, resseq, insertion code) for first MODEL.
    chains=defaultdict(dict); in_first_model=True; model_seen=False
    for line in iter_pdb(p):
        if line.startswith('MODEL '):
            if model_seen: break
            model_seen=True
            continue
        if line.startswith('ENDMDL') and model_seen: break
        if not line.startswith('ATOM  ') or len(line)<54: continue
        if line[12:16].strip()!='CA' or line[16] not in (' ','A'): continue
        chain=line[21:22] or '_'; residue=line[22:27]
        if residue in chains[chain]: continue
        mon=line[17:20].strip().upper(); aa=AA3.get(mon,'X')
        chains[chain][residue]=aa
    return {k:''.join(d.values()) for k,d in chains.items()}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',required=True,type=Path)
    ap.add_argument('--ppiref-dir',type=Path,help='Directory containing PPIRef ppi_6A PDB fragments (first stage)')
    ap.add_argument('--hits',type=Path,help='MMseqs2 TSV: query,target,fident,alnlen,qcov,tcov,evalue')
    ap.add_argument('--min-fragment-length',type=int,default=30)
    ap.add_argument('--output-dir',type=Path)
    args=ap.parse_args()
    root=args.root.resolve();out=(args.output_dir or root/'reports/combined/step11b').resolve();out.mkdir(parents=True,exist_ok=True)
    manifest=read_csv(root/'reports/combined/step10c/10c_unified_nai_pair_manifest.csv', ['unified_record_id','pdb_id','nb_sequence_id','ag_sequence_id'])
    pdb_index_path=out/'11b_ppiref_pdb_index.csv'
    seqmap_path=out/'11b_ppiref_fragment_sequence_sources.csv'
    seq_fasta=out/'11b_ppiref_unique_fragments.fasta'
    metrics=Counter(); evidence=defaultdict(list); pdb_ids=set(); seqids=set()
    if args.ppiref_dir:
        ppidir=args.ppiref_dir.resolve()
        if not ppidir.exists(): raise FileNotFoundError(ppidir)
        files=sorted(p for p in ppidir.rglob('*') if p.is_file() and p.name.lower().endswith(('.pdb','.pdb.gz')))
        if not files: raise ValueError(f'No .pdb/.pdb.gz found under {ppidir}; confirm the actual PPIRef directory')
        seqs={}; sources=[]; pdb_rows=[]
        for i,p in enumerate(files,1):
            pid=pdb_id_from_filename(p)
            if pid: pdb_ids.add(pid)
            else: metrics['unrecognized_pdb_filenames']+=1
            pdb_rows.append({'pdb_id':pid or '', 'relative_path':str(p.relative_to(ppidir))})
            try: chains=parse_ca_chains(p)
            except Exception as e:
                metrics['failed_pdb_reads']+=1
                if metrics['failed_pdb_reads']<=5:print('WARNING PDB_READ_ERROR',p,str(e))
                continue
            metrics['files_scanned']+=1
            for ch,seq in chains.items():
                if len(seq)<args.min_fragment_length:
                    metrics['short_fragments_skipped']+=1;continue
                sid='PF_'+hashlib.sha256(seq.encode()).hexdigest();seqs[sid]=seq
                sources.append({'fragment_id':sid,'pdb_id':pid or '', 'chain_auth':ch,'file':str(p.relative_to(ppidir)),'length':len(seq)})
                metrics['fragment_occurrences']+=1
            if i%10000==0: print(f'SCANNED {i}/{len(files)} PPIRef PDB files',flush=True)
        write_csv(pdb_index_path,['pdb_id','relative_path'],pdb_rows)
        write_csv(seqmap_path,['fragment_id','pdb_id','chain_auth','file','length'],sources)
        with seq_fasta.open('w') as f:
            for sid,seq in sorted(seqs.items()): f.write(f'>{sid}\n{seq}\n')
        metrics['unique_fragment_sequences']=len(seqs)
    elif pdb_index_path.exists():
        pdb_ids={r['pdb_id'].lower() for r in read_csv(pdb_index_path,['pdb_id']) if r['pdb_id']}
    else: raise ValueError('Provide --ppiref-dir to create index, or run it first and use --hits')

    # Only report sequence hits if an explicit MMseqs2 search result has been provided.
    best={}; raw_hits=0; malformed=0
    if args.hits:
        with args.hits.open(encoding='utf-8') as f:
            for line in f:
                parts=line.rstrip('\n').split('\t')
                if len(parts)<7:malformed+=1;continue
                q,t,identity,alen,qcov,tcov,evalue=parts[:7]
                if not t.startswith(('NB_','AG_')):malformed+=1;continue
                try: ident=float(identity); length=int(alen); qc=float(qcov); tc=float(tcov)
                except ValueError:malformed+=1;continue
                # Require substantial aligned sequence, not just a tiny fragment.
                if ident<0.90 or qc<0.80 or length<args.min_fragment_length:continue
                raw_hits+=1
                candidate=(ident,length,qc,tc,q)
                if t not in best or candidate>best[t]:best[t]=candidate
        metrics['retained_hit_rows']=raw_hits
        metrics['malformed_hit_rows']=malformed
        metrics['unique_nai_sequences_with_hit']=len(best)
    outrows=[]
    for r in manifest:
        pid=(r.get('pdb_id') or '').lower()
        nb=r.get('nb_sequence_id','');ag=r.get('ag_sequence_id','')
        n=best.get(nb);a=best.get(ag)
        v=dict(r)
        v.update({'ppiref_exact_pdb_overlap':str(pid in pdb_ids) if pid else 'UNKNOWN',
                  'ppiref_nb_fragment_hit':('TRUE' if n else 'FALSE') if args.hits else 'NOT_EVALUATED',
                  'ppiref_ag_fragment_hit':('TRUE' if a else 'FALSE') if args.hits else 'NOT_EVALUATED',
                  'ppiref_nb_best_identity':n[0] if n else '',
                  'ppiref_ag_best_identity':a[0] if a else '',
                  'ppiref_nb_best_aligned_length':n[1] if n else '',
                  'ppiref_ag_best_aligned_length':a[1] if a else '',
                  'ppiref_nb_best_subject_coverage':n[3] if n else '',
                  'ppiref_ag_best_subject_coverage':a[3] if a else ''})
        outrows.append(v)
    metrics['nai_rows']=len(outrows)
    metrics['nai_rows_with_exact_pdb_overlap']=sum(r['ppiref_exact_pdb_overlap']=='True' for r in outrows)
    metrics['nai_unique_pdb_overlap']=len({r['pdb_id'].lower() for r in outrows if r['ppiref_exact_pdb_overlap']=='True'})
    if args.hits:
        metrics['nai_rows_with_nb_fragment_hit']=sum(r['ppiref_nb_fragment_hit']=='TRUE' for r in outrows)
        metrics['nai_rows_with_ag_fragment_hit']=sum(r['ppiref_ag_fragment_hit']=='TRUE' for r in outrows)
    fields=list(outrows[0]) if outrows else []
    write_csv(out/'11b_nai_ppiref_overlap_manifest.csv',fields,outrows)
    summary={'metrics':dict(metrics),'sequence_search_performed':bool(args.hits),
             'notes':['Same PDB ID is an overlap flag, not necessarily the same assembly/interface.',
                      'MMseqs hits use partial PPIRef CA-extracted fragments; these are potential high-identity segment matches, not full-length homology proof.',
                      'No confirmed absence of sequence overlap without search; negative hits are limited by coverage, CA-only extraction and search sensitivity.',
                      'PPIRef self-supervised pretraining overlap is separately disclosed; it is not by itself fine-tune/test label leakage.',
                      'No records removed.']}
    (out/'11b_overlap_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print('SAVED',out)
if __name__=='__main__':main()
