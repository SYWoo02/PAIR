#!/usr/bin/env python3
import csv,gzip,json,hashlib,os,time,subprocess
from pathlib import Path
from collections import defaultdict,Counter
ROOT=Path(os.environ['ROOT']); V=Path(os.environ['V3']); O=V/'outputs'
F=O/'08f_dataset_split/run_20261208T174300_1182896'; D=Path(os.environ['IDIST_RUN']); S=O/'08b_sequence_inputs/run_20261208T145223_1090415'
P=ROOT/'data_curation/processed/ppiref'; out=O/'08g_pretraining_leakage'/('run_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid()));out.mkdir(parents=True);print('OUTPUT_DIR',out,flush=True)
def req(x,m):
    if not x:raise RuntimeError(m)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',newline='') as f:yield from csv.DictReader(f)
def write(p,rr,fields):
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
def unique(rr,k):
    d={}
    for r in rr:req(r[k] not in d,'duplicate '+k);d[r[k]]=r
    return d
def fasta(p):
    d={};k=None
    for l in p.read_text().splitlines():
        if l.startswith('>'):k=l[1:].split()[0];req(k not in d,'duplicate FASTA');d[k]=''
        elif l.strip():d[k]+=l.strip()
    return d
def savefa(p,d):p.write_text(''.join('>'+k+'\n'+v+'\n' for k,v in sorted(d.items())))
pins={}
for folder in (F,D,S):
    p=folder/'summary.json';pins[p]=sha(p);s=json.loads(p.read_text())
    for n,h in s['output_hashes'].items():req(sha(folder/n)==h,'hash '+n);pins[folder/n]=h
req(pins[F/'pair_split_manifest.csv']=='3d8bdbf2eaae78007ca5ac678a841d9d01fe16790fd196cc18baed7cee704a4b','split pin')
req(pins[D/'summary.json']=='d0441040951826aed82d5a5d6b70747c807f1cdc9a339e3b33706b8e1bbf48e7','iDist pin')
req(pins[S/'summary.json']=='a08a71e5454d703fd1f2d597c5962c13399b7a374515df8496c9a7f70c26a092','sequence pin')
evalr=[r for r in rows(F/'pair_split_manifest.csv') if r['split'] in ('VALIDATION','TEST')];ev=unique(evalr,'physical_pair_candidate_id');req(len(ev)==936,'evaluation count');epdb={r['pdb_id'].lower() for r in evalr}
manifest=P/'ppiref50k_training_interfaces.csv';meta=P/'ppiref50k_final_manifest.csv';seq=P/'ppiref_full_chain_sequences.csv'
# Resolve final manifest by required schema, never by guessed chain IDs.
if not meta.exists():
    candidates=[]
    for p in P.glob('*.csv'):
        with p.open() as f:header=next(csv.reader(f),[])
        if {'ppi_id','original_pdb_id','original_chain_ids','actual_structure_chain_1','actual_structure_chain_2'}<=set(header):candidates.append(p)
    req(len(candidates)==1,'ambiguous final manifest '+str(candidates));meta=candidates[0]
for p in (manifest,meta,seq):pins[p]=sha(p)
req(pins[manifest]==json.loads((D/'summary.json').read_text())['input_hashes'][str(manifest)],'PPIRef manifest changed')
m=list(rows(manifest));req(len(m)==51529,'manifest count');unique(m,'ppi_id');md=unique(rows(meta),'ppi_id');reg=unique(rows(D/'ppiref_input_registry.csv'),'interface_id');status=unique(rows(D/'ppiref_embedding_status.csv'),'interface_id');req(len(reg)==len(status)==len(m),'PPIRef registry count')
chain=defaultdict(list)
for r in rows(seq):
    for c in {r['label_chain_id'],r['auth_chain_id']}-{''}:chain[r['pdb_id'].lower(),c].append(r)
flags=defaultdict(set);targets={};owners=defaultdict(set);records=[]
for sid,r in reg.items():
    x=m[int(r['manifest_row'])-1];pid=x['ppi_id'];z=md[pid];pdb=z['original_pdb_id'].lower();req(Path(r['path']).resolve()==Path(x['interface_structure_path']).resolve(),'path mismatch '+pid)
    if pdb in epdb:flags[sid].add('PDB_EXACT')
    if status[sid]['status']!='PASS':flags[sid].add('IDIST_INCOMPLETE')
    ids=z['original_chain_ids'].split(';'); mapped=[]
    if len(ids)==2:
        for c in ids:
            a,sep,b=c.partition(':');rr=chain[pdb,b] if sep and a.lower()==pdb else []
            ss={v['full_sequence'].upper() for v in rr if v['full_sequence']}
            if len(ss)!=1:break
            s=next(iter(ss))
            if not s or set(s)-set('ACDEFGHIKLMNPQRSTVWY') :break
            k='T_'+hashlib.sha256(s.encode()).hexdigest();targets[k]=s;owners[k].add(sid);mapped.append(k)
    if len(mapped)!=2:flags[sid].add('CHAIN_MAPPING_OR_SEQUENCE_INCOMPLETE')
    records.append(dict(interface_id=sid,ppi_id=pid,pdb_id=pdb,path=r['path'],target_ids=';'.join(mapped)))
req(len(targets)>0,'no target sequences');savefa(out/'targets.fasta',targets)
for r in rows(D/'nai_ppiref_edges.csv.gz'):
    if r['nai_pair_id'] in ev and float(r['distance'])<=.04:flags[r['ppiref_interface_id']].add('IDIST_SIMILAR')
mm='mmseqs';hits=Counter();short_counts={};diagnostics={}
from Bio.Align import PairwiseAligner,substitution_matrices
aligner=PairwiseAligner();aligner.mode='local';aligner.substitution_matrix=substitution_matrices.load('BLOSUM62');aligner.open_gap_score=-11;aligner.extend_gap_score=-1
for kind,fn,threshold in [('NB','nanobody.fasta',.9),('AG','antigen.fasta',.5)]:
    allq=fasta(S/fn);q={k:allq[k] for k in {r[kind+'_sequence_id'] for r in evalr}};savefa(out/(kind+'.fasta'),q);print('SEARCH',kind,len(q),len(targets),flush=True)
    # Exact matches independent of search heuristics.
    for k,s in q.items():
        t='T_'+hashlib.sha256(s.encode()).hexdigest()
        for sid in owners.get(t,()):flags[sid].add(kind+'_EXACT')
    raw=out/(kind+'_hits.tsv');cmd=[mm,'easy-search',str(out/(kind+'.fasta')),str(out/'targets.fasta'),str(raw),str(out/('tmp_'+kind)),'--threads','16','--min-seq-id',str(threshold),'--seq-id-mode','0','--alignment-mode','3','-a','1','-c','0','--max-seqs',str(len(targets)),'--max-accept',str(len(targets)),'--max-rejected','2147483647','-s','7.5','-e','1000','--format-output','query,target,nident,alnlen,qcov,tcov,fident'];subprocess.run(cmd,check=True)
    def accept(k,t,identity,qc,tc):
        cov=min(qc,tc) if kind=='NB' or len(q[k])==len(targets[t]) else (qc if len(q[k])<len(targets[t]) else tc)
        if identity>=threshold and cov>=.8:
            hits[kind]+=1
            for sid in owners[t]:flags[sid].add(kind+'_SIMILAR')
    diag=Counter()
    with raw.open() as f:
        for l in f:
            k,t,n,a,qc,tc,fi=l.rstrip('\n').split('\t')
            n,a=int(n),int(a);qc,tc,fi=float(qc),float(tc),float(fi)
            req(a>0 and 0<=n<=a and 0<=qc<=1 and 0<=tc<=1 and 0<=fi<=1,'invalid alignment fields')
            identity=n/a
            req(abs(identity-fi)<=.0011,'nident/fident mismatch '+str((k,t,n,a,fi)))
            diag['raw_rows']+=1
            if identity<threshold:diag['identity_rejected']+=1
            else:
                diag['identity_pass']+=1
                before=hits[kind];accept(k,t,identity,qc,tc)
                diag['coverage_pass' if hits[kind]>before else 'coverage_rejected']+=1
    req(not diag['raw_rows'] or diag['identity_pass']>0,'all raw hits failed identity: '+kind)
    diagnostics[kind]=dict(diag);print('ALIGNMENT_DIAGNOSTICS',kind,json.dumps(diag),flush=True)
    # Short query fallback: direct local alignment, same first-best policy as 08C2.
    short={k:s for k,s in q.items() if len(s)<=15};short_counts[kind]=len(short)
    with (out/(kind+'_short_recovery.tsv')).open('w') as f:
        for k,s in short.items():
            for t,v in targets.items():
                if set(s)-set('ACDEFGHIKLMNPQRSTVWYX'):raise RuntimeError('unsupported query alphabet')
                aa=aligner.align(s,v)
                if aa.score<=0:continue
                a=aa[0];ix=a.indices;length=ix.shape[1];matches=sum(i>=0 and j>=0 and s[i]==v[j] and s[i]!='X' for i,j in zip(*ix));qc=(a.coordinates[0,-1]-a.coordinates[0,0])/len(s);tc=(a.coordinates[1,-1]-a.coordinates[1,0])/len(v)
                before=hits[kind];accept(k,t,matches/length,qc,tc)
                if hits[kind]>before:f.write(f'{k}\t{t}\t{matches/length}\t{qc}\t{tc}\n')
            print('SHORT_RECOVERY',kind,k,flush=True)
for r in records:
    ff=sorted(flags[r['interface_id']]);r.update(status='EXCLUDE' if ff else 'RETAIN_CANDIDATE',reasons=';'.join(ff))
write(out/'ppiref_leakage_manifest.csv',records,list(records[0]));counts=Counter(r['status'] for r in records);reasons=Counter(x for r in records for x in r['reasons'].split(';') if x)
req(all(sha(p)==h for p,h in pins.items()),'input changed');summary=dict(stage='V3-08G-R1',evaluation_pairs=len(ev),target_sequences=len(targets),counts=dict(counts),exclusion_reasons=dict(reasons),accepted_alignment_records={k:hits[k] for k in ('NB','AG')},alignment_diagnostics=diagnostics,short_query_counts=short_counts,eval_idist_incomplete=sum(r['embedding_coverage']!='COMPLETE' for r in evalr),eval_unknown_sequence=sum(int(r['NB_unknown_count'])>0 or int(r['AG_unknown_count'])>0 for r in evalr),detected_filter_completed=True,exhaustive_similarity_guaranteed=False,training_eligibility_modified=False,input_hashes={str(p):h for p,h in pins.items()},output_hashes={p.name:sha(p) for p in out.iterdir() if p.is_file()});(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if not k.endswith('hashes')},indent=2));print('V3-08G_COMPUTATION_COMPLETE')
