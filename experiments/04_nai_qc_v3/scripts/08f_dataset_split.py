#!/usr/bin/env python3
import csv,gzip,json,hashlib,os,time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
V=Path(os.environ['V3']); O=V/'outputs'
E=O/'08e2_integrated_clustering/run_20261208T173024_1176300'
S=O/'08b_sequence_inputs/run_20261208T145223_1090415'
M=O/'08c_mmseqs_similarity/run_20261208T145648_1092846'
C=O/'08c2_cdr_and_ag_recovery/run_20261208T145935_1094537'
D=Path(os.environ['IDIST_RUN'])
OUT=O/'08f_dataset_split'/('run_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid()))
OUT.mkdir(parents=True,exist_ok=False); print('OUTPUT_DIR',OUT,flush=True)
def req(x,msg):
    if not x: raise RuntimeError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
s=json.loads((E/'summary.json').read_text())
for p in [E]+[Path(k) for k in s['input_summary_hashes']]:
    if p!=E:req(sha(p/'summary.json')==s['input_summary_hashes'][str(p)],'summary hash '+str(p))
    for n,h in json.loads((p/'summary.json').read_text())['output_hashes'].items():req(sha(p/n)==h,'file hash '+str(p/n))
for p in [S,M,C,D]:req(str(p) in s['input_summary_hashes'],'unverified input '+str(p))
rows=read(S/'sequence_pair_mapping.csv'); P={r['physical_pair_candidate_id']:r for r in rows};req(len(P)==len(rows)==4682,'pair count')
review=read(E/'pair_review_registry.csv'); R={r['physical_pair_candidate_id']:r for r in review};req(len(R)==len(review) and set(R)==set(P),'review coverage')
mem=[r for r in read(E/'component_membership.csv') if r['scenario']=='P5']; G=defaultdict(list)
for r in mem:
    p=r['physical_pair_candidate_id'];req(r['flags']==R[p]['flags'],'flag mismatch');G[r['component_id']].append(p)
req(len(mem)==4682 and {r['physical_pair_candidate_id'] for r in mem}==set(P) and len(G)==294,'membership coverage')
ids=sorted(G,key=lambda g:(-len(G[g]),g));req(len(G[ids[0]])==2766,'largest component')
def strict(p):return P[p]['final_status']=='CANDIDATE' and not R[p]['flags'] and R[p]['embedding_coverage']=='COMPLETE'
def features(g):
    return [len(g),sum(P[p]['final_status']=='CANDIDATE' for p in g),sum(P[p]['high_confidence']=='1' for p in g),sum(strict(p) for p in g),sum(strict(p) and P[p]['high_confidence']=='1' for p in g)]
X=np.array([features(G[g]) for g in ids],dtype=float); totals=X.sum(0);req(list(totals[:3])==[4682,2877,966],'cohort counts')
T=np.array([.8,.1,.1])[:,None]*totals; scale=np.maximum(T,1); weights=np.array([1,1,1,2,2]); rng=np.random.default_rng(42)
def score(A):return float(np.sum(weights*((A-T)/scale)**2))
best=None
for trial in range(64):
    a=np.zeros(len(ids),dtype=int); A=np.zeros_like(T); A[0]=X[0]
    order=np.arange(1,len(ids)); order=order[np.argsort(-X[order,0]*rng.uniform(.7,1.3,len(order)))]
    for i in order:
        costs=[]
        for j in range(3):
            B=A.copy();B[j]+=X[i];costs.append(score(B))
        j=int(np.argmin(costs));a[i]=j;A[j]+=X[i]
    for sweep in range(20):
        changed=False
        for i in rng.permutation(np.arange(1,len(ids))):
            j=a[i]; old=score(A); choice=j
            for k in range(3):
                if k==j:continue
                B=A.copy();B[j]-=X[i];B[k]+=X[i];v=score(B)
                if v<old-1e-12:old=v;choice=k
            if choice!=j:A[j]-=X[i];A[choice]+=X[i];a[i]=choice;changed=True
        if not changed:break
    if best is None or score(A)<best[0]:best=(score(A),a.copy(),A.copy())
loss,a,A=best; names=['TRAIN','VALIDATION','TEST']; split={p:names[a[i]] for i,g in enumerate(ids) for p in G[g]};req(all(A[:,3]>0) and all(A[:,4]>0),'empty strict cohort')
# Independently check all stored primary edges, not just component IDs.
pm={r['physical_domain_id']:r['CDR3_profile_id'] for r in read(C/'cdr_profile_mapping.csv')}; idx={k:defaultdict(set) for k in ['PDB','NB','AG','CDR3']}
for p,r in P.items():
    for k,v in [('PDB',r['pdb_id'].lower()),('NB',r['NB_sequence_id']),('AG',r['AG_sequence_id']),('CDR3',pm[r['physical_domain_id']])]:
        if v:idx[k][v].add(split[p])
checks=Counter()
for k,groups in idx.items():
    for v,ss in groups.items():req(len(ss)==1,'cross split exact '+k+' '+v);checks[k+'_exact']+=1
for folder,file,k,aa,bb,t,cov in [(M,'NB_similarity_edges.csv','NB','sequence_a','sequence_b',.9,'BOTH_80'),(M,'AG_similarity_edges.csv','AG','sequence_a','sequence_b',.5,'SHORTER_80'),(C,'AG_recovery_edges.csv','AG','sequence_a','sequence_b',.5,'SHORTER_80'),(C,'CDR3_similarity_edges.csv','CDR3','profile_a','profile_b',.9,None)]:
    for r in read(folder/file):
        if float(r['identity'])>=t and (cov is None or r['coverage_policy']==cov):req(idx[k][r[aa]]==idx[k][r[bb]],'cross split '+file);checks[file]+=1
for r in read(D/'nai_pair_edges.csv.gz'):
    if float(r['distance'])<=.04:req(split[r['pair_a']]==split[r['pair_b']],'cross split iDist');checks['iDist']+=1
req(checks['iDist']==135644 and checks['NB_similarity_edges.csv']==327 and checks['AG_similarity_edges.csv']+checks['AG_recovery_edges.csv']==14224 and checks['CDR3_similarity_edges.csv']==20,'edge count mismatch')
output=[]
for g in ids:
    for p in sorted(G[g]):
        r=P[p];q=bool(R[p]['flags']) or R[p]['embedding_coverage']!='COMPLETE';output.append(dict(**r,component_id=g,split=split[p],similarity_flags=R[p]['flags'],embedding_coverage=R[p]['embedding_coverage'],similarity_quarantine=int(q),strict_candidate=int(strict(p))))
write(OUT/'pair_split_manifest.csv',output)
write(OUT/'component_split_manifest.csv',[dict(component_id=g,split=names[a[i]],pairs=int(X[i,0]),curated=int(X[i,1]),high=int(X[i,2]),strict_candidate=int(X[i,3]),strict_high=int(X[i,4])) for i,g in enumerate(ids)])
stats=[]
for j,n in enumerate(names):
    rr=[r for r in output if r['split']==n]; st=dict(split=n,components=int(sum(a==j)),full=int(A[j,0]),curated=int(A[j,1]),high=int(A[j,2]),strict_candidate=int(A[j,3]),strict_high=int(A[j,4]),similarity_quarantine=sum(r['similarity_quarantine'] for r in rr),original_hold=sum(r['final_status']=='HOLD' for r in rr));stats.append(st);print('SPLIT',json.dumps(st),flush=True)
write(OUT/'split_statistics.csv',stats)
summary=dict(stage='V3-08F',protocol='P5',seed=42,heuristic_trials=64,objective=loss,statistics=stats,checked_records=dict(checks),detected_cross_split_edges=0,split_completed=True,training_eligibility_modified=False,pretraining_leakage_filter_completed=False,input_summary_sha256=sha(E/'summary.json'),output_hashes={p.name:sha(p) for p in OUT.iterdir() if p.is_file()})
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2));print('V3-08F_COMPUTATION_COMPLETE')
