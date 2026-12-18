#!/usr/bin/env python3
import os,csv,gzip,json,hashlib,time,importlib.util,traceback
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial.distance import cdist
import gemmi
from ppiref.comparison import IDist
ROOT=Path(os.environ['ROOT']); V=ROOT/'experiments/04_nai_qc_v3'; O=V/'outputs'; B=O/'04_biological_partner_validation'
D=B/'04d_physical_interaction_evidence/run_20261204T144226_2274626'; E=B/'04e_integrated_partner_adjudication/run_20261204T150621_2296164'; F=O/'05_interface_extraction_characterization/run_20261204T160535_2313998'; C=B/'04c_biological_assembly_validation'; S=O/'00_input_registry/00f_structure_registry.csv'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def req(x,m):
    if not x:raise ValueError(m)
def rows(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',newline='') as f:yield from csv.DictReader(f)
def write(p,rr,fields):
    with (gzip.open if p.suffix=='.gz' else open)(p,'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
def key(r):return tuple(r[k] for k in ('physical_pair_candidate_id','assembly_id','nb_instance_id','ag_instance_id'))
def init():
    global model
    model=IDist(kind='amino_acid_one_hot',near_duplicate_threshold=.04)
def embed(job):
    sid,path=job
    try:
        z=np.asarray(model.embed(Path(path),store=False),dtype=np.float64)
        req(z.shape==(20,) and np.isfinite(z).all(),'invalid embedding')
        return sid,z,''
    except Exception as e:return sid,None,repr(e)
def main():
    out=O/'08d_interface_idist'/('run_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid()));out.mkdir(parents=True);print('OUTPUT_DIR',out,flush=True)
    pins={}
    for folder,name,h in [(D,'contact_evidence_summary.json','91f06f7b4499bb38aaf1601f07c6af66025a421e71cc8eb93a56731b5c579615'),(E,'partner_adjudication_summary.json','1baf0dcd07b4164a868a760e4a26888652e209d4bddfd2439e6a844fb52adaa0'),(F,'interface_extraction_summary.json','e7cd797a8d2c8f8e9ca069892c8ff576bda27fd9f52619080d021cc6801fa79d')]:
        p=folder/name;req(sha(p)==h,'summary hash '+name);s=json.loads(p.read_text());pins[p]=h;pins.update({folder/n:x for n,x in s['output_hashes'].items()});pins.update({Path(n):x for n,x in s['input_hashes'].items()})
    src=V/'scripts/04d_physical_interaction_evidence.py';pins[src]='8271b0aa4c2715b73eac2f44aa104374d12bc394800257c948d1f3e20eb65c99'
    for p,h in pins.items():req(sha(p)==h,'input hash '+str(p))
    spec=importlib.util.spec_from_file_location('up04d',src);up=importlib.util.module_from_spec(spec);spec.loader.exec_module(up)
    members={key(r):r for r in rows(E/'interface_equivalence_registry.csv.gz')};pairs={r['physical_pair_candidate_id']:r for r in rows(E/'biological_partner_registry.csv')};inst={r['chain_instance_id']:r for r in rows(C/'assembly_chain_instance_registry.csv.gz')};structures={r['pdb_id'].lower():r for r in rows(S)}
    req(len(members)==6111 and len({k[0] for k in members})==4682,'member cardinality')
    contacts=defaultdict(lambda:[set(),set()])
    for r in rows(D/'residue_pair_contact_evidence.csv.gz'):
        k=key(r);req(k in members and 0<=float(r['minimum_distance_A'])<=6,'contact mapping');contacts[k][0].add(r['nb_label_seq_id']);contacts[k][1].add(r['ag_label_seq_id'])
    req(contacts.keys()==members.keys(),'contact coverage')
    bypdb=defaultdict(list)
    for k in members:bypdb[pairs[k[0]]['pdb_id'].lower()].append(k)
    pdbdir=out/'interfaces';pdbdir.mkdir();registry=[];jobs=[]
    fields='label_asym_id label_entity_id label_seq_id label_comp_id label_atom_id label_alt_id type_symbol Cartn_x Cartn_y Cartn_z occupancy pdbx_PDB_model_num'.split()
    for i,(pdb,keys) in enumerate(sorted(bypdb.items()),1):
        raw=defaultdict(list);err=''
        try:
            st=structures[pdb];data=(ROOT/Path(st['selected_structure_path'])).read_bytes();data=gzip.decompress(data) if data[:2]==b'\x1f\x8b' else data;req(hashlib.sha256(data).hexdigest()==st['content_sha256'],'structure hash');block=gemmi.cif.read_string(data.decode()).sole_block()
            wanted=set()
            for k in keys:
                p=pairs[k[0]]
                for side,qs in zip(('nb','ag'),contacts[k]):
                    wanted.update((p['selected_model'],p[side+'_label_asym_id'],p[side+'_entity_id'],q) for q in qs)
            for a in up.cifrows(block,'_atom_site.',fields):
                z=(a['pdbx_PDB_model_num'] or '1',a['label_asym_id'],a['label_entity_id'],a['label_seq_id'])
                if z not in wanted or a['type_symbol'].upper() in {'H','D','T'}:continue
                try:
                    xyz=np.array([float(a[x]) for x in ('Cartn_x','Cartn_y','Cartn_z')]);occ=float(a['occupancy']);req(np.isfinite(xyz).all() and 0<occ<=1 and all(a[x] for x in ('type_symbol','label_atom_id','label_comp_id')),'atom')
                except (ValueError,TypeError):continue
                raw[z].append((a,xyz,occ))
        except Exception as e:err=repr(e)
        for k in keys:
            p=pairs[k[0]];sid=pdb+'_'+hashlib.sha256(json.dumps(k).encode()).hexdigest()[:24]+'_N_A';path=pdbdir/(sid+'.pdb');r=dict(interface_id=sid,physical_pair_candidate_id=k[0],interface_group_id=members[k]['interface_group_id'],pdb_id=pdb,assembly_id=k[1],nb_instance_id=k[2],ag_instance_id=k[3],representative=members[k]['representative'],path=str(path),status='HOLD',error='',atom_count=0)
            try:
                req(not err,err);lines=[];serial=0;allxyz=[];atomrows=[]
                for side,chain,iid,qs in zip(('nb','ag'),('N','A'),k[2:],contacts[k]):
                    ir=inst[iid];ch=p[side+'_label_asym_id'];entity=p[side+'_entity_id'];req(ir['label_asym_id']==ch and ir['entity_id']==entity and ir['assembly_id']==k[1] and ir['pdb_id'].lower()==pdb,'instance mismatch');R,t=up.transform(ir)
                    for q in sorted(qs,key=int):
                        rr=raw[p['selected_model'],ch,entity,q];req(rr and len({a['label_comp_id'] for a,x,o in rr})==1,'missing/ambiguous contact residue');alts=sorted({a['label_alt_id'] for a,x,o in rr if a['label_alt_id']});alt=max(alts,key=lambda z:sum(o for a,x,o in rr if a['label_alt_id']==z)) if alts else '';keep=[(a,x,o) for a,x,o in rr if not a['label_alt_id'] or a['label_alt_id']==alt];req(len({a['label_atom_id'] for a,x,o in keep})==len(keep),'duplicate atom');req(1<=int(q)<=9999,'PDB residue overflow')
                        for a,x,o in keep:
                            xyz=x@R.T+t;allxyz.append(xyz);atomrows.append((chain,q,a,o,xyz))
                center=np.mean(allxyz,axis=0)
                for chain,q,a,o,xyz in atomrows:
                    serial+=1;req(serial<=99999,'PDB atom overflow');x,y,z=xyz-center;req(all(-999.999<=v<=9999.999 for v in (x,y,z)),'PDB coordinate overflow');name=a['label_atom_id'];comp=a['label_comp_id'];el=a['type_symbol'].upper();req(len(name)<=4 and len(comp)<=3 and len(el)<=2,'PDB field overflow');name=((' '+name).ljust(4) if len(el)==1 and len(name)<4 and not name[0].isdigit() else name.ljust(4));lines.append(f'ATOM  {serial:5d} {name} {comp:>3s} {chain}{int(q):4d}    {x:8.3f}{y:8.3f}{z:8.3f}{o:6.2f}{0:6.2f}          {el:>2s}\n')
                path.write_text(''.join(lines)+'END\n');r.update(status='PDB_READY',atom_count=serial);jobs.append((sid,str(path)))
            except Exception as e:r['error']=repr(e)
            registry.append(r)
        if i%100==0:print('PDB_PROGRESS',i,len(bypdb),len(jobs),flush=True)
    write(out/'nai_interface_registry.csv',registry,list(registry[0]));print('NAI_PDB_READY',len(jobs),flush=True)
    # PPIRef paths: accept only a unique existing PDB path per manifest row.
    manifest=ROOT/'data_curation/processed/ppiref/ppiref50k_training_interfaces.csv';ppi=[];pj=[]
    if manifest.is_file():
        pins[manifest]=sha(manifest)
        for i,r in enumerate(rows(manifest),1):
            paths=set()
            for v in r.values():
                if v and v.lower().endswith('.pdb'):
                    for p in (Path(v),ROOT/Path(v),manifest.parent/Path(v)):
                        if p.is_file():paths.add(str(p.resolve()))
            sid=f'PPI_{i:06d}';path=next(iter(paths)) if len(paths)==1 else '';ppi.append(dict(interface_id=sid,manifest_row=i,path=path,status='PDB_READY' if path else 'HOLD_PATH',error='' if path else 'missing or ambiguous path'))
            if path:pj.append((sid,path))
    if ppi:write(out/'ppiref_input_registry.csv',ppi,list(ppi[0]))
    def compute(name,jobs):
        ids=[];vec=[];status=[]
        with ProcessPoolExecutor(max_workers=int(os.getenv('IDIST_WORKERS','8')),initializer=init) as ex:
            for i,(sid,z,error) in enumerate(ex.map(embed,jobs,chunksize=8),1):
                status.append(dict(interface_id=sid,status='PASS' if z is not None else 'HOLD',error=error))
                if z is not None:ids.append(sid);vec.append(z)
                if i%500==0:print('EMBED_PROGRESS',name,i,len(jobs),len(ids),flush=True)
        a=np.asarray(vec,dtype=np.float64).reshape(-1,20);np.savez_compressed(out/(name+'_embeddings.npz'),ids=np.asarray(ids,dtype=str),embeddings=a);write(out/(name+'_embedding_status.csv'),status,['interface_id','status','error']);return ids,a
    ni,nv=compute('nai',jobs);pi,pv=compute('ppiref',pj)
    lookup={r['interface_id']:r for r in registry};edges={};counts=Counter();cross=Counter()
    with gzip.open(out/'nai_instance_edges.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow(['interface_a','interface_b','distance'])
        for start in range(0,len(ni),256):
            d=cdist(nv[start:start+256],nv);ii,jj=np.where(d<=.05)
            for a,b in zip(ii,jj):
                x=start+int(a);y=int(b)
                if x>=y:continue
                dist=float(d[a,b]);w.writerow([ni[x],ni[y],dist]);p,q=sorted([lookup[ni[x]]['physical_pair_candidate_id'],lookup[ni[y]]['physical_pair_candidate_id']])
                if p!=q:edges[p,q]=min(edges.get((p,q),float('inf')),dist)
                for t in (.03,.04,.05):counts[str(t)]+=int(dist<=t)
    write(out/'nai_pair_edges.csv.gz',({'pair_a':p,'pair_b':q,'distance':d} for (p,q),d in sorted(edges.items())),['pair_a','pair_b','distance'])
    with gzip.open(out/'nai_ppiref_edges.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow(['nai_interface_id','nai_pair_id','ppiref_interface_id','distance'])
        for start in range(0,len(ni),128):
            d=cdist(nv[start:start+128],pv);ii,jj=np.where(d<=.05)
            for a,b in zip(ii,jj):
                sid=ni[start+int(a)];dist=float(d[a,b]);w.writerow([sid,lookup[sid]['physical_pair_candidate_id'],pi[int(b)],dist]);cross['0.05']+=1;cross['0.04']+=int(dist<=.04);cross['0.03']+=int(dist<=.03)
    passed=set(ni);holds=[r for r in registry if r['interface_id'] not in passed];write(out/'nai_hold_registry.csv',holds,list(registry[0]));req(all(sha(p)==h for p,h in pins.items()),'input changed')
    summary=dict(stage='V3-08D',nai_instances=len(registry),nai_pdb_ready=len(jobs),nai_embedding_pass=len(ni),nai_hold_instances=len(holds),nai_hold_pairs=len({r['physical_pair_candidate_id'] for r in holds}),ppiref_manifest_rows=len(ppi),ppiref_paths_ready=len(pj),ppiref_embedding_pass=len(pi),nai_instance_edges=dict(counts),nai_pair_edges={str(t):sum(d<=t for d in edges.values()) for t in (.03,.04,.05)},cross_edges=dict(cross),split_completed=False,training_eligibility_modified=False,all_embeddings_complete=len(ni)==6111 and len(pi)==51529,input_hashes={str(p):h for p,h in pins.items()},output_hashes={p.name:sha(p) for p in out.iterdir() if p.is_file()})
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if not k.endswith('hashes')},indent=2));print('V3-08D_COMPUTATION_COMPLETE',flush=True)
if __name__=='__main__':main()
