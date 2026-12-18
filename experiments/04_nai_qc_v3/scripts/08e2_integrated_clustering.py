#!/usr/bin/env python3
import csv,gzip,json,hashlib,os,time,math
from pathlib import Path
from collections import defaultdict,Counter
V=Path(os.environ['V3']); O=V/'outputs'
S=O/'08b_sequence_inputs/run_20261208T145223_1090415'
M=O/'08c_mmseqs_similarity/run_20261208T145648_1092846'
C=O/'08c2_cdr_and_ag_recovery/run_20261208T145935_1094537'
E=O/'08e1_idist_component_analysis/run_20261208T171915_1170443'
D=Path(os.environ['IDIST_RUN'])
OUT=O/'08e2_integrated_clustering'/('run_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid())); OUT.mkdir(parents=True)
print('OUTPUT_DIR',OUT,flush=True)
def req(x,msg):
    if not x: raise RuntimeError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    req(bool(rows),'empty output '+str(p))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
folders=[S,M,C,D,E]; hashes={str(p):sha(p/'summary.json') for p in folders}; summaries={p:json.loads((p/'summary.json').read_text()) for p in folders}
for p in folders:
    for n,h in summaries[p]['output_hashes'].items():req(sha(p/n)==h,'hash mismatch '+str(p/n))
req(summaries[M]['input_summary_sha256']==hashes[str(S)],'MMseqs provenance')
req(summaries[C]['input_summary_hashes']=={'sequence':hashes[str(S)],'mmseqs':hashes[str(M)]},'CDR provenance')
req(summaries[E]['input_summary_hashes']=={'sequence':hashes[str(S)],'idist':hashes[str(D)]},'iDist provenance')
rows=read(S/'sequence_pair_mapping.csv'); P={r['physical_pair_candidate_id']:r for r in rows};req(len(P)==len(rows)==4682,'pair count')
profiles=read(C/'cdr_profile_mapping.csv'); pm={r['physical_domain_id']:r for r in profiles};req(len(pm)==len(profiles)==3445,'domain count')
coverage=read(E/'pair_embedding_coverage.csv'); cv={r['physical_pair_candidate_id']:r['embedding_coverage_status'] for r in coverage};req(set(cv)==set(P),'coverage IDs')
review={r['physical_pair_candidate_id']:r['flags'] for r in read(C/'similarity_review_registry.csv')}
idx={k:defaultdict(list) for k in ['PDB','NB','AG','CDR3']}; flags={}
for p,r in P.items():
    pr=pm[r['physical_domain_id']]; f=set(filter(None,(r['sequence_flags']+';'+pr['flags']+';'+review.get(p,'')).split(';')))
    if cv[p]!='COMPLETE':f.add('IDIST_'+cv[p])
    flags[p]=sorted(f)
    for k,v in [('PDB',r['pdb_id'].lower()),('NB',r['NB_sequence_id']),('AG',r['AG_sequence_id']),('CDR3',pr['CDR3_profile_id'])]:
        if v:idx[k][v].append(p)
        else:req(k=='CDR3','missing '+k)
nb=read(M/'NB_similarity_edges.csv');ag=read(M/'AG_similarity_edges.csv');rec=read(C/'AG_recovery_edges.csv');cdr=read(C/'CDR3_similarity_edges.csv');dist=read(D/'nai_pair_edges.csv.gz')
for rr,k,a,b in [(nb,'NB','sequence_a','sequence_b'),(ag+rec,'AG','sequence_a','sequence_b'),(cdr,'CDR3','profile_a','profile_b')]:
    for r in rr:req(r[a] in idx[k] and r[b] in idx[k] and 0<=float(r['identity'])<=1,'invalid '+k+' edge')
for r in dist:req(r['pair_a'] in P and r['pair_b'] in P and 0<=float(r['distance'])<=.05,'invalid distance edge')
class UF:
    def __init__(self):self.p={p:p for p in P};self.n=dict.fromkeys(P,1)
    def find(self,x):
        while self.p[x]!=x:self.p[x]=self.p[self.p[x]];x=self.p[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:return
        if self.n[a]<self.n[b]:a,b=b,a
        self.p[b]=a;self.n[a]+=self.n[b]
base=dict(nb=.9,ag=.5,cdr=.9,d=.04,cov='SHORTER_80',recovery=True)
protocols={'P0':['PDB'],'P1':['PDB','NB','CDR3'],'P2':['PDB','AG'],'P3':['PDB','DIST'],'P4':['PDB','NB','AG','CDR3'],'P5':['PDB','NB','AG','CDR3','DIST']}
scenarios=[(k,v,base.copy()) for k,v in protocols.items()]
for k,vals in [('nb',[.8,.95]),('ag',[.3,.7,.9]),('cdr',[.8,1.]),('d',[.03,.05]),('cov',['BOTH_80']),('recovery',[False])]:
    for v in vals:scenarios.append(('P5_'+k+'_'+str(v),protocols['P5'],dict(base,**{k:v})))
stat=[];members=[];comps=[]
for name,active,t in scenarios:
    u=UF();counts=Counter()
    for k in active:
        if k in idx:
            for g in idx[k].values():
                for p in g[1:]:u.union(g[0],p);counts[k+'_exact_star']+=1
    def link(rr,k,a,b,threshold,policy=None):
        for r in rr:
            if float(r['identity'])>=threshold and (policy is None or r['coverage_policy']==policy):
                u.union(idx[k][r[a]][0],idx[k][r[b]][0]);counts[k+'_similarity_records']+=1
    if 'NB' in active:link(nb,'NB','sequence_a','sequence_b',t['nb'],'BOTH_80')
    if 'AG' in active:
        link(ag,'AG','sequence_a','sequence_b',t['ag'],t['cov'])
        if t['recovery']:link(rec,'AG','sequence_a','sequence_b',t['ag'],t['cov'])
    if 'CDR3' in active:link(cdr,'CDR3','profile_a','profile_b',t['cdr'])
    if 'DIST' in active:
        for r in dist:
            if float(r['distance'])<=t['d']:u.union(r['pair_a'],r['pair_b']);counts['DIST_records']+=1
    groups=defaultdict(list)
    for p in sorted(P):groups[u.find(p)].append(p)
    gs=sorted(groups.values(),key=lambda g:(-len(g),g[0]))
    def cohort(g):
        return dict(pairs=len(g),curated=sum(P[p]['final_status']=='CANDIDATE' for p in g),high=sum(P[p]['high_confidence']=='1' for p in g),idist_incomplete=sum(cv[p]!='COMPLETE' for p in g),review_flagged=sum(bool(flags[p]) for p in g),strict_candidate_unflagged=sum(P[p]['final_status']=='CANDIDATE' and not flags[p] for p in g))
    for i,g in enumerate(gs,1):
        cid=f'{name}_{i:05d}';comps.append(dict(scenario=name,component_id=cid,**cohort(g)))
        for p in g:members.append(dict(scenario=name,component_id=cid,physical_pair_candidate_id=p,flags=';'.join(flags[p])))
    s=dict(scenario=name,components=len(gs),singletons=sum(len(g)==1 for g in gs),largest_fraction=len(gs[0])/len(P),largest=cohort(gs[0]),top10_sizes=[len(g) for g in gs[:10]],settings=t,active=active,link_records=dict(counts));stat.append(s);print('SCENARIO',json.dumps(s),flush=True)
write(OUT/'component_membership.csv',members);write(OUT/'component_statistics.csv',comps)
write(OUT/'pair_review_registry.csv',[dict(physical_pair_candidate_id=p,flags=';'.join(flags[p]),embedding_coverage=cv[p]) for p in sorted(P)])
summary=dict(stage='V3-08E2',physical_pairs=len(P),scenarios=stat,flagged_pairs=sum(bool(f) for f in flags.values()),input_summary_hashes=hashes,split_completed=False,training_eligibility_modified=False,output_hashes={p.name:sha(p) for p in OUT.iterdir() if p.is_file()})
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('V3-08E2_COMPUTATION_COMPLETE',flush=True)
