#!/usr/bin/env python3
"""PAIR-3D Step 11-C: deterministic, auditable 90%-cluster-aware splits.

Makes three *alternative* partitions: NB-cold, AG-cold and pair-cold.
For every variant, keeps PDB IDs and exact pairs in one split as a guard.
Only complete NB/AG pairs are assigned; all records are retained.
A split label does NOT assert modality/QC training eligibility.
"""
import argparse,csv,json,hashlib,random
from pathlib import Path
from collections import Counter,defaultdict

def read_csv(p,req):
    with p.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f);missing=set(req)-set(reader.fieldnames or [])
        if missing:raise ValueError(f'{p}: missing {sorted(missing)}')
        return list(reader)

def output_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

class DSU:
    def __init__(self,n):self.parent=list(range(n));self.size=[1]*n
    def find(self,x):
        while self.parent[x]!=x:
            self.parent[x]=self.parent[self.parent[x]];x=self.parent[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:return
        if self.size[a]<self.size[b]:a,b=b,a
        self.parent[b]=a;self.size[a]+=self.size[b]

def split_records(rows,mode,seed,ratios):
    valid=[i for i,r in enumerate(rows) if r['nb_sequence_id'] and r['ag_sequence_id'] and r.get('pair_status','COMPLETE')=='COMPLETE']
    ds=DSU(len(rows));owners={}
    def link(tag,key,i):
        if not key:return
        k=(tag,key)
        if k in owners:ds.union(i,owners[k])
        else:owners[k]=i
    keycols={'nb_cold_90':'nb_cluster_90','ag_cold_90':'ag_cluster_90','pair_cold_90':'pair_cluster_90'}
    for i in valid:
        r=rows[i]
        link('primary',r[keycols[mode]],i)
        link('pdb',r.get('pdb_id','').lower(),i)
        link('exact_pair',r['exact_pair_group_id'],i)
    groups=defaultdict(list)
    for i in valid:groups[ds.find(i)].append(i)
    components=list(groups.values()); rng=random.Random(seed)
    # Deterministically rank by group size, then seeded tiebreaker.
    comps=[(len(v),rng.random(),v) for v in sorted(components,key=lambda g: min(g))]
    comps.sort(key=lambda x:(-x[0],x[1]))
    target=[len(valid)*r for r in ratios];count=[0,0,0];idx={}
    for size,_,members in comps:
        # Prefer underfilled partitions, penalize overshooting their target.
        scores=[]
        for j in range(3):
            new=count[j]+size
            deficit=max(target[j]-count[j],0)
            overshoot=max(new-target[j],0)
            scores.append((overshoot/max(target[j],1),-deficit/max(target[j],1),count[j]/max(target[j],1),j))
        chosen=min(range(3),key=lambda j:scores[j])
        count[chosen]+=size
        for i in members:idx[i]=('train','val','test')[chosen]
    # Improve score for typical groups by moving an entire group if it lowers L1 size error.
    for _ in range(3):
        changed=False
        for size,_,members in sorted(comps,key=lambda x:(x[0],x[1])):
            old=('train','val','test').index(idx[members[0]])
            best=old;best_error=sum(abs(count[k]-target[k]) for k in range(3))
            for j in range(3):
                if j==old:continue
                tmp=count.copy();tmp[old]-=size;tmp[j]+=size
                err=sum(abs(tmp[k]-target[k]) for k in range(3))
                if err+1e-9<best_error:best=j;best_error=err
            if best!=old:
                count[old]-=size;count[best]+=size
                for i in members:idx[i]=('train','val','test')[best]
                changed=True
        if not changed:break
    labels=[idx.get(i,'UNASSIGNED_INCOMPLETE') for i in range(len(rows))]
    # Independent leakage checks, including exact identity and raw PDB equality.
    tests={ 'pdb_id':'pdb_id','exact_pair_group_id':'exact_pair_group_id',
           'nb_sequence_id':'nb_sequence_id','ag_sequence_id':'ag_sequence_id',
           'nb_cluster_90':'nb_cluster_90','ag_cluster_90':'ag_cluster_90','pair_cluster_90':'pair_cluster_90'}
    leakage={}
    for name,col in tests.items():
        seen=defaultdict(set)
        for i in valid:
            v=rows[i].get(col,'').lower() if col=='pdb_id' else rows[i].get(col,'')
            if v:seen[v].add(labels[i])
        bad={k:sorted(v) for k,v in seen.items() if len(v)>1}
        leakage[name]={'cross_split_group_count':len(bad),'examples':list(bad.items())[:3]}
    intended=keycols[mode]
    assert leakage['pdb_id']['cross_split_group_count']==0
    assert leakage['exact_pair_group_id']['cross_split_group_count']==0
    assert leakage[intended]['cross_split_group_count']==0
    split_count=Counter(labels)
    feasible=all(split_count[k]>0 for k in ('train','val','test'))
    return labels,{'nonempty_train_val_test':feasible,
                   'split_balance_warning':('EMPTY_VAL_OR_TEST_OR_TRAIN; split is NOT usable' if not feasible else ''),
                   'split_counts':dict(split_count),
                   'component_count':len(comps),
                   'largest_component_rows':max((x[0] for x in comps),default=0),
                   'target_ratios':dict(zip(('train','val','test'),ratios)),
                   'leakage_audit':leakage,
                   'primary_cluster_constraint':intended}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--ratios',type=float,nargs=3,default=[.8,.1,.1],metavar=('TRAIN','VAL','TEST'))
    p.add_argument('--output-dir',type=Path)
    args=p.parse_args()
    if any(x<=0 for x in args.ratios) or abs(sum(args.ratios)-1)>1e-6:raise ValueError('--ratios must be positive and sum to 1')
    root=args.root.resolve();out=(args.output_dir or root/'reports/combined/step11c').resolve();out.mkdir(parents=True,exist_ok=True)
    source=root/'reports/combined/step10c/10c_unified_nai_pair_manifest.csv'
    mandatory=['unified_record_id','source_dataset','pdb_id','pair_status','nb_sequence_id','ag_sequence_id',
               'exact_pair_group_id','nb_cluster_90','ag_cluster_90','pair_cluster_90']
    rows=read_csv(source,mandatory)
    if len({r['unified_record_id'] for r in rows})!=len(rows):raise ValueError('Duplicate unified record IDs')
    for r in rows:
        if r['nb_sequence_id'] and r['ag_sequence_id'] and r['pair_status']=='COMPLETE':
            if not all(r[c] for c in ('nb_cluster_90','ag_cluster_90','pair_cluster_90','exact_pair_group_id')):
                raise ValueError('Missing cluster/exact group for '+r['unified_record_id'])
    variants={};outputs={}
    for mode in ('nb_cold_90','ag_cold_90','pair_cold_90'):
        labels,summ=split_records(rows,mode,args.seed,args.ratios)
        new=[]
        for r,label in zip(rows,labels):
            e=dict(r);e['assigned_split']=label;e['split_protocol']=mode
            e['training_eligibility']='NOT_ASSESSED' # do not overwrite original with an unjustified PASS
            new.append(e)
        file=out/f'11c_{mode}_manifest.csv'
        output_csv(file,new,list(new[0]) if new else [])
        variants[mode]=summ;outputs[mode]=str(file)
    summary={'total_records_preserved':len(rows),'complete_pair_rows':sum(bool(r['pair_status']=='COMPLETE' and r['nb_sequence_id'] and r['ag_sequence_id']) for r in rows),
             'seed':args.seed,'protocols':variants,'outputs':outputs,
             'notes':['Three ALTERNATIVE splits, do not combine their train/test files.',
                      'NB-cold protects 90% NB cluster identity; AG-cold protects 90% AG cluster identity; pair-cold protects 90% NB+AG cluster combinations.',
                      'Every protocol also groups exact pairs and the same PDB ID.',
                      'Individual sequence similarity across *different* MMseqs clusters is not guaranteed below 90%; cluster-based splits are not pairwise all-against-all sequence-identity audits.',
                      'PPIRef pretraining overlap needs a distinct overlap analysis; this file alone does not claim zero pretraining exposure.',
                      'All review rows are preserved; assigned split does NOT mean training-eligible.',
                      'If a giant component makes split ratios unsuitable, review summary before using partitions.']}
    (out/'11c_split_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print('SAVED',out)
if __name__=='__main__':main()
