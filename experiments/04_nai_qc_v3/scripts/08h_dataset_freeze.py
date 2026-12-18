#!/usr/bin/env python3
import csv,gzip,json,hashlib,os,tempfile,time
from pathlib import Path
from collections import Counter,defaultdict
O=Path(os.environ['V3'])/'outputs'
F=O/'08f_dataset_split/run_20261208T174300_1182896'
G=O/'08g_pretraining_leakage/run_20261208T174930_1186668'
L=O/'07f_final_eligibility/run_20261207T152930_362151'
def req(x,m):
    if not x: raise RuntimeError(m)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',newline='') as f:yield from csv.DictReader(f)
def unique(rr,k):
    d={}
    for r in rr:req(r[k] not in d,'duplicate '+k);d[r[k]]=r
    return d
def write(p,rr):
    req(bool(rr),'empty '+str(p))
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
pins={}
for folder in (F,G,L):
    p=folder/'summary.json';pins[p]=sha(p);s=json.loads(p.read_text())
    for n,h in s['output_hashes'].items():req(sha(folder/n)==h,'hash mismatch '+n);pins[folder/n]=h
f=json.loads((F/'summary.json').read_text());g=json.loads((G/'summary.json').read_text())
req(f['split_completed'] and f['detected_cross_split_edges']==0,'split failure')
req(g['stage']=='V3-08G-R1' and g['detected_filter_completed'] and g['accepted_alignment_records']=={'NB':142,'AG':1457},'filter failure')
req(pins[F/'pair_split_manifest.csv']=='3d8bdbf2eaae78007ca5ac678a841d9d01fe16790fd196cc18baed7cee704a4b','split pin')
req(pins[L/'summary.json']=='9ad08b445ab4ddea37d1b7563903928b8bbcb4e47539008f7903daa3ad805be0','label pin')
for p,h in g['input_hashes'].items():req(sha(Path(p))==h,'08G input changed '+p)
P='physical_pair_candidate_id';I='interface_group_id'
pairs=unique(rows(F/'pair_split_manifest.csv'),P); original=unique(rows(L/'final_pair_registry.csv'),P)
req(len(pairs)==4682 and len(original)==4701 and pairs.keys()<=original.keys(),'pair coverage')
components=defaultdict(set)
for p,r in pairs.items():
    components[r['component_id']].add(r['split']);req(r['final_status']==original[p]['final_status'] and r['high_confidence']==original[p]['high_confidence'],'cohort mismatch')
req(len(components)==294 and all(len(s)==1 for s in components.values()),'component crossing')
selected={p:r for p,r in pairs.items() if r['strict_candidate']=='1'}
for p,r in selected.items():req(r['final_status']=='CANDIDATE' and r['similarity_quarantine']=='0' and r['embedding_coverage']=='COMPLETE','strict mismatch')
req(Counter(r['split'] for r in selected.values())=={'TRAIN':2273,'VALIDATION':284,'TEST':284},'strict counts')
interfaces=unique(rows(L/'final_interface_registry.csv'),I);chosen=unique((r for r in interfaces.values() if r['final_status']=='CANDIDATE' and r[P] in selected),P)
req(chosen.keys()==selected.keys(),'representative coverage')
pre=unique(rows(G/'ppiref_leakage_manifest.csv'),'interface_id');req(len(pre)==51529,'PPIRef count');unique(pre.values(),'ppi_id')
ret=[r for r in pre.values() if r['status']=='RETAIN_CANDIDATE'];req(len(ret)==44165 and sum(r['status']=='EXCLUDE' for r in pre.values())==7364,'PPIRef status counts')
epdb={r['pdb_id'].lower() for r in pairs.values() if r['split']!='TRAIN'}
for r in ret:req(not r['reasons'] and r['pdb_id'].lower() not in epdb and Path(r['path']).is_file() and len(r['target_ids'].split(';'))==2,'retained PPIRef invalid')
root=O/'08h_dataset_freeze';root.mkdir(exist_ok=True);out=Path(tempfile.mkdtemp(prefix='.partial_',dir=root));print('WORK_DIR',out,flush=True)
write(out/'nai_all_pairs.csv',list(pairs.values()));write(out/'ppiref_all_interfaces.csv',list(pre.values()));write(out/'ppiref_pretrain_candidates.csv',ret)
for split in ('TRAIN','VALIDATION','TEST'):
    rr=[dict(r,interface_group_id=chosen[p][I],label_source=str(L/'final_residue_labels.csv.gz')) for p,r in selected.items() if r['split']==split];write(out/('nai_'+split.lower()+'_candidates.csv'),rr)
counts=Counter();seen=set();n=0; groups={r[I]:p for p,r in chosen.items()}
with gzip.open(out/'nai_5A_labels.csv.gz','wt',newline='') as fp:
    w=None
    for r in rows(L/'final_residue_labels.csv.gz'):
        if r[I] not in groups or float(r['cutoff_A'])!=5:continue
        p=groups[r[I]];req(r[P]==p,'label pair mismatch');side=r['side'];req(side in ('NB','AG'),'side');st=int(r['final_structure_strict_mask']);ob=int(r['final_structure_observed_mask']);req(0<=st<=ob<=1,'mask nesting');label=r['candidate_label'];req(not ob or label in ('0','1'),'invalid label');rr=dict(r,split=selected[p]['split']);
        if w is None:w=csv.DictWriter(fp,fieldnames=list(rr));w.writeheader()
        w.writerow(rr);n+=1;seen.add(p)
        if ob:counts[p,side,label]+=1
req(seen==selected.keys(),'label coverage')
for p in selected:
    for side in ('NB','AG'):req(all(counts[p,side,k]>0 for k in ('0','1')),'missing observed class '+p+' '+side)
req(all(sha(p)==h for p,h in pins.items()),'input changed')
s=dict(stage='V3-08H',dataset_manifest_frozen=True,training_eligibility_modified=False,model_input_validation_completed=False,ppiref_candidates=len(ret),nai_candidates=dict(Counter(r['split'] for r in selected.values())),label_rows=n,primary_cutoff_A=5,limitations=['Candidate manifest freeze only; model-specific input and label-mask validation pending','Observed negatives conditional; strict and observed masks retained','Detected similarity control only; 13 evaluation pairs have incomplete iDist and one unknown sequence in full evaluation pool','PPIRef CDR3 and foundation-model pretraining overlap not controlled'],input_hashes={str(p):h for p,h in pins.items()},output_hashes={p.name:sha(p) for p in out.iterdir()})
(out/'summary.json').write_text(json.dumps(s,indent=2)+'\n');dest=root/('run_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid()));out.rename(dest);print('OUTPUT_DIR',dest);print(json.dumps({k:v for k,v in s.items() if not k.endswith('hashes')},indent=2));print('V3-08H_COMPUTATION_COMPLETE')
