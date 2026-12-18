#!/usr/bin/env python3
"""PAIR-3D V3-04D: evidence only; no labels, crops or eligibility decisions."""
import csv, gzip, hashlib, json, os, time, tempfile, traceback
from pathlib import Path
from collections import defaultdict, Counter
from contextlib import ExitStack
import numpy as np
from Bio.PDB.kdtrees import KDTree
import gemmi

CUT = np.array([2.,3.5,4.,4.5,5.,6.])
ROOT = Path(os.environ['ROOT']).resolve(strict=True)
V3 = ROOT/'experiments/04_nai_qc_v3'
C = V3/'outputs/04_biological_partner_validation/04c_biological_assembly_validation'
OUT = C.parent/'04d_physical_interaction_evidence'
P = V3/'outputs/02_chain_vhh_domain/02c_integrated_domain_mapping/01_physical_domain_mapping'
S = V3/'outputs/00_input_registry/00f_structure_registry.csv'
POS = V3/'outputs/01_residue_chemistry/01d_03a_full_core/position_aligned_sequence_registry.csv.gz'
J = lambda x: json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf-8',newline='') as f:
        yield from csv.DictReader(f)
def index(rs,key):
    d={}
    for r in rs:
        k=key(r); require(k not in d,f'duplicate key {k}'); d[k]=r
    return d
def cifrows(b,cat,fields):
    t=b.find_mmcif_category(cat); ix={str(k):i for i,k in enumerate(t.tags)}
    for r in t:
        yield {k:gemmi.cif.as_string(r[ix[cat+k]]) if cat+k in ix else '' for k in fields}
def transform(r):
    a=np.asarray(json.loads(r['rotation_matrix_json']),dtype=np.float64).reshape(3,3)
    t=np.asarray(json.loads(r['translation_vector_json']),dtype=np.float64).reshape(3)
    require(np.isfinite(a).all() and np.isfinite(t).all(),'invalid transform')
    require(np.max(abs(a.T@a-np.eye(3)))<=1e-4 and abs(np.linalg.det(a)-1)<=1e-4,'nonrigid transform')
    return a,t

def geometry(x,y,rx,ry):
    # KD-tree radius query for contacts; exact minimum for noncontacts via blocks.
    tree=KDTree(np.ascontiguousarray(y,dtype=np.float64),10)
    minimum=float('inf'); counts=np.zeros(len(CUT),dtype=np.int64); contacts={}
    for i,point in enumerate(x):
        for hit in tree.search(np.ascontiguousarray(point),6.00000001):
            j=hit.index; delta=point-y[j]; d=float(delta@delta)
            if d>36.: continue
            minimum=min(minimum,d); counts += (d<=CUT*CUT)
            k=(rx[i],ry[j]); contacts[k]=min(contacts.get(k,float('inf')),d)
    if not contacts:
        # Exact nearest distance using a progressively shrinking search radius.
        delta=x[0]-y[0]; minimum=float(delta@delta)
        for point in x:
            for hit in tree.search(np.ascontiguousarray(point),minimum**.5+1e-8):
                delta=point-y[hit.index]; minimum=min(minimum,float(delta@delta))
    return minimum,counts,contacts

def selftest():
    m,c,r=geometry(np.array([[0.,0,0],[1,0,0]]),np.array([[5.,0,0],[20,0,0]]),['1','1'],['2','3'])
    require(m==16 and c.tolist()==[0,0,1,1,2,2] and r=={('1','2'):16},'geometry selftest')
    m,c,r=geometry(np.array([[0.,0,0]]),np.array([[7.,0,0]]),['1'],['2'])
    require(m==49 and not c.any() and not r,'noncontact selftest')

def read_atoms(b,targets,model):
    # Residue-coherent altloc: retain common atoms and one highest summed occupancy alternative.
    raw=defaultdict(list); flags=defaultdict(Counter)
    fields='label_asym_id label_entity_id label_seq_id label_comp_id label_atom_id label_alt_id type_symbol Cartn_x Cartn_y Cartn_z occupancy pdbx_PDB_model_num'.split()
    for r in cifrows(b,'_atom_site.',fields):
        ch=r['label_asym_id']; seq=r['label_seq_id']
        if ch not in targets or (r['pdbx_PDB_model_num'] or '1')!=model: continue
        entity,positions=targets[ch]
        if seq not in positions: continue
        if r['type_symbol'].upper() in {'H','D','T'}: continue
        try:
            require(r['label_entity_id']==entity,'entity mismatch')
            require(r['type_symbol'] and r['label_atom_id'] and r['label_comp_id'],'missing atom identity')
            xyz=tuple(float(r[k]) for k in ('Cartn_x','Cartn_y','Cartn_z')); occ=float(r['occupancy'])
            require(np.isfinite(xyz).all() and 0<occ<=1,'invalid coordinate or occupancy')
            raw[ch,seq].append((r['label_comp_id'],r['label_alt_id'],r['label_atom_id'],occ,xyz))
        except (ValueError,TypeError): flags[ch]['INVALID_MAPPED_ATOM_ROW']+=1
    result=defaultdict(list)
    for (ch,seq),rr in raw.items():
        comps={r[0] for r in rr}
        if len(comps)!=1:
            flags[ch]['AMBIGUOUS_COMPONENT_RESIDUE']+=1; continue
        alts=sorted({r[1] for r in rr if r[1]})
        alt=max(alts,key=lambda a:sum(r[3] for r in rr if r[1]==a)) if alts else ''
        if alts: flags[ch]['ALTLOC_RESIDUE']+=1
        chosen=[r for r in rr if not r[1] or r[1]==alt]
        if len({r[2] for r in chosen})!=len(chosen):
            flags[ch]['DUPLICATE_ATOM_RESIDUE']+=1; continue
        result[ch].extend((seq,r[4]) for r in chosen)
    return result,flags

def main():
    start=time.time(); selftest(); OUT.mkdir(parents=True,exist_ok=True)
    summary=C/'biological_assembly_summary.json'; prior=json.loads(summary.read_text())
    require(prior['final_consistency_pass'] and prior['registry_input_integrity_pass'],'upstream validation failed')
    names=['pair_assembly_validation_registry.csv','physical_interaction_candidates.csv','physical_interaction_deferred_registry.csv','pair_assembly_membership_registry.csv.gz','assembly_chain_instance_registry.csv.gz','source_linkage_hold_registry.csv']
    expected=['bae0a8cd7051db71f28f27e3fa135a8c7adf3bd2bbefd7b145dccaf56191c56c','5f5702cd3d120dacfdc2d93ff73758d81608ada4b191bfa70a1dfaf5a5c08405','134ed9b48a0f6bf3b8a43cb90dfa9d57c3a84e04358d997c2b98fd855521e524','e4e36513f4e0d42f573ccaa80ff8ccf31294259c4e794cdbe4aa2e841b69439e','8134dd3baf3a1c8c9cc70dde1d66dde687555eb2f523a9e84ce4060ac09780bd','7cfa8a3a69d7268c7b43481b9586640576a1a79c6ad2da820ac58a3a0f182c1a']
    domain=P/'physical_domain_registry.csv'; residues=P/'physical_domain_residue_registry.csv.gz'
    pins=dict(zip([C/n for n in names],expected)); pins.update({S:'413c2932e8bb05fc51ef797acf78aafdaf942cc62aac76ae59067e48324a12c2',POS:'0badf5e8ec46ff171a0f19c3be39a627bd3cdfb83e597b833266eaf2dee6775b',domain:'1ffb057af5958da9f4ffa52fd3b50a47d06b8d6cfa51550bfb332553640457a9',summary:'b65e5b07b63bfbe9a18d86b8d07dc00b3552191f7cb3d5c31bed809c8b0c6cde'})
    hashes={p:sha(p) for p in [*pins,residues]}
    for p,h in pins.items(): require(hashes[p]==h,f'input hash mismatch {p}')
    key=lambda r:r['physical_pair_candidate_id']
    pairs=index(rows(C/names[0]),key); candidates=index(rows(C/names[1]),key); deferred=index(rows(C/names[2]),key)
    require(len(pairs)==4701 and len(candidates)==4688 and len(deferred)==13 and not candidates.keys()&deferred.keys() and pairs.keys()==candidates.keys()|deferred.keys(),'pair partition')
    require(all(pairs[k]==r for k,r in (candidates|deferred).items()),'pair row mismatch')
    require(all(r['training_eligible']=='FALSE' for r in pairs.values()),'upstream eligibility')
    holds=list(rows(C/names[5])); require(len(holds)==85,'source holds')
    inst=index(rows(C/names[4]),lambda r:r['chain_instance_id']); mem=defaultdict(list)
    for r in rows(C/names[3]):
        if key(r) in candidates: mem[key(r)].append(r)
    require(sum(int(r['instance_pair_candidate_count']) for rr in mem.values() for r in rr)==45374,'instance count')
    structures=index(rows(S),lambda r:r['pdb_id'].lower()); domains=index(rows(domain),lambda r:r['physical_domain_id'])
    needed={r['physical_domain_id'] for r in candidates.values()}; dr=defaultdict(dict)
    for r in rows(residues):
        d=r['physical_domain_id']
        if d not in needed: continue
        p=r['label_seq_id']; require(p and p not in dr[d],'domain residue duplicate'); dr[d][p]=r
    agkeys={(r['pdb_id'].lower(),r['ag_label_asym_id']) for r in candidates.values()}; ap=defaultdict(dict)
    for r in rows(POS):
        k=(r['pdb_id'].lower(),r['label_asym_id'])
        if k in agkeys:
            p=r['label_seq_id']; require(p and p not in ap[k],'antigen residue duplicate'); ap[k][p]=r
    groups=defaultdict(list)
    for r in candidates.values(): groups[r['pdb_id'].lower()].append(r)
    statuses=Counter(); instance_status=Counter(); output_pairs=0; output_instances=0
    with tempfile.TemporaryDirectory(dir=OUT) as tmp, ExitStack() as stack:
        tmp=Path(tmp)
        def writer(name,fields):
            f=stack.enter_context((gzip.open if name.endswith('.gz') else open)(tmp/name,'wt',encoding='utf-8',newline='')); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); return w
        pw=writer('pair_contact_evidence.csv',list(next(iter(pairs.values())))+['contact_evidence_status','evaluated_instance_count','failed_instance_count','contact_instance_count_6A','contact_review_flags_json'])
        iw=writer('instance_contact_evidence.csv.gz',['physical_pair_candidate_id','assembly_id','nb_instance_id','ag_instance_id','status','minimum_distance_A','atom_pair_counts_json','residue_pair_counts_json','nb_contact_counts_json','ag_contact_counts_json','nb_region_counts_json','nb_observed_positions_json','ag_observed_positions_json','flags_json','error'])
        cw=writer('residue_pair_contact_evidence.csv.gz',['physical_pair_candidate_id','assembly_id','nb_instance_id','ag_instance_id','nb_label_seq_id','ag_label_seq_id','nb_imgt_label','nb_region','minimum_distance_A'])
        hw=writer('source_linkage_hold_registry.csv',list(holds[0])); hw.writerows(holds)
        def pairout(r,status,n=0,e=0,c=0,flags=()):
            nonlocal output_pairs
            pw.writerow(dict(r,contact_evidence_status=status,evaluated_instance_count=n,failed_instance_count=e,contact_instance_count_6A=c,contact_review_flags_json=J(list(flags)))); statuses[status]+=1; output_pairs+=1
        for r in deferred.values(): pairout(r,'HOLD_UPSTREAM_ASSEMBLY')
        for pi,(pdb,rr) in enumerate(sorted(groups.items()),1):
            structure_error=''; b=None; atomcache={}
            try:
                s=structures[pdb]; path=Path(s['selected_structure_path']); path=path if path.is_absolute() else ROOT/path
                data=path.read_bytes(); data=gzip.decompress(data) if data[:2]==b'\x1f\x8b' else data
                require(hashlib.sha256(data).hexdigest()==s['content_sha256'],'structure hash mismatch')
                b=gemmi.cif.read_string(data.decode()).sole_block(); require(gemmi.cif.as_string(b.find_value('_entry.id')).lower()==pdb,'entry mismatch')
            except Exception as exc: structure_error=str(exc)
            for r in rr:
                k=key(r); d=r['physical_domain_id']; nb=r['nb_label_asym_id']; ag=r['ag_label_asym_id']; model=r['selected_model']; n=e=c=0; pf=set(); pair_error=structure_error
                try:
                    require(not pair_error,pair_error); require(nb!=ag,'same label asym requires separate policy')
                    dm=dr[d]; am=ap[pdb,ag]; dd=domains[d]
                    require(len(dm)==int(dd['domain_length']) and len(am)==int(r['ag_polymer_length']),'mapping length mismatch')
                    require(dd['pdb_id'].lower()==pdb and dd['label_asym_id']==nb and dd['entity_id']==r['nb_entity_id'],'domain identity mismatch')
                    require(all(x['pdb_id'].lower()==pdb and x['label_asym_id']==nb and x['entity_id']==r['nb_entity_id'] for x in dm.values()),'domain residue identity mismatch')
                    require(all(x['entity_id']==r['ag_entity_id'] for x in am.values()),'antigen entity mismatch')
                    cachekey=(d,ag,model)
                    if cachekey not in atomcache: atomcache[cachekey]=read_atoms(b,{nb:(r['nb_entity_id'],dm),ag:(r['ag_entity_id'],am)},model)
                    atoms,fl=atomcache[cachekey]; require(atoms[nb] and atoms[ag],'no usable heavy atoms')
                    rx,x=zip(*atoms[nb]); ry,y=zip(*atoms[ag]); x=np.array(x); y=np.array(y)
                    for ch in (nb,ag):
                        pf.update(f'{ch}:{f}' for f in fl[ch])
                    if len(set(rx))<len(dm) or len(set(ry))<len(am): pf.add('PARTIAL_RESIDUE_OBSERVATION')
                except Exception as exc: pair_error=str(exc)
                seen=set()
                for m in mem[k]:
                    aid=m['assembly_id']; ni=json.loads(m['nb_chain_instance_ids_json']); ai=json.loads(m['ag_chain_instance_ids_json'])
                    require(len(ni)*len(ai)==int(m['instance_pair_candidate_count']),'membership cardinality mismatch')
                    for u in ni:
                        for v in ai:
                            require((aid,u,v) not in seen,'duplicate instance pair'); seen.add((aid,u,v)); output_instances+=1
                            base=dict(physical_pair_candidate_id=k,assembly_id=aid,nb_instance_id=u,ag_instance_id=v)
                            try:
                                require(not pair_error,pair_error); require(u!=v,'self instance')
                                for z,ch,entity in [(u,nb,r['nb_entity_id']),(v,ag,r['ag_entity_id'])]:
                                    ir=inst[z]; require(ir['pdb_id'].lower()==pdb and ir['assembly_id']==aid and ir['label_asym_id']==ch and ir['entity_id']==entity,'instance identity mismatch')
                                a,t=transform(inst[u]); aa,tt=transform(inst[v]); xx=x@a.T+t; yy=y@aa.T+tt
                                md,ac,rc=geometry(xx,yy,rx,ry)
                                rp=[]; nc=[]; gc=[]; regions=[]
                                for cutoff in CUT:
                                    ks=[z for z,val in rc.items() if val<=cutoff**2]; ns={z[0] for z in ks}; gs={z[1] for z in ks}
                                    rp.append(len(ks)); nc.append(len(ns)); gc.append(len(gs)); regions.append(dict(Counter(dm[z]['region'] for z in ns)))
                                require(all(a<=b for a,b in zip(rp,rp[1:])) and rp[-1]==len(rc),'contact consistency')
                                for (i,j),val in sorted(rc.items()): cw.writerow(dict(base,nb_label_seq_id=i,ag_label_seq_id=j,nb_imgt_label=dm[i]['imgt_label'],nb_region=dm[i]['region'],minimum_distance_A=repr(val**.5)))
                                status='OBSERVED_CONTACT_6A' if rc else 'NO_OBSERVED_CONTACT_6A'; n+=1; c+=bool(rc)
                                iw.writerow(dict(base,status=status,minimum_distance_A=repr(md**.5),atom_pair_counts_json=J(ac.tolist()),residue_pair_counts_json=J(rp),nb_contact_counts_json=J(nc),ag_contact_counts_json=J(gc),nb_region_counts_json=J(regions),nb_observed_positions_json=J(sorted(set(rx))),ag_observed_positions_json=J(sorted(set(ry))),flags_json=J(sorted(pf))))
                            except Exception as exc:
                                e+=1; status='HOLD_INSTANCE_ERROR'; iw.writerow(dict(base,status=status,error=str(exc),flags_json=J(sorted(pf))))
                            instance_status[status]+=1
                require(len(seen)==int(r['instance_pair_candidate_count']),'pair instance count mismatch')
                pairout(r,'HOLD_INCOMPLETE_EVIDENCE' if e else ('OBSERVED_CONTACT_6A' if c else 'NO_OBSERVED_CONTACT_6A'),n,e,c,sorted(pf))
            if pi%25==0 or pi==len(groups): print('STRUCTURES',pi,'/',len(groups),'INSTANCES',output_instances,'STATUSES',dict(statuses),flush=True)
        require(output_pairs==4701 and output_instances==45374,'output cardinality')
        stack.close()
        require(all(sha(p)==h for p,h in hashes.items()),'input changed during run')
        report=dict(stage='V3-04D',policy='CONTACT_EVIDENCE_V1',cutoffs_A=CUT.tolist(),pair_count=output_pairs,instance_count=output_instances,pair_status_counts=dict(statuses),instance_status_counts=dict(instance_status),source_holds=len(holds),training_eligible_count=0,final_cardinality_pass=True,input_integrity_pass=True,input_hashes={str(p):h for p,h in hashes.items()},output_hashes={p.name:sha(p) for p in tmp.iterdir()},elapsed_seconds=time.time()-start)
        (tmp/'contact_evidence_summary.json').write_text(json.dumps(report,indent=2)+'\n')
        # Publish as a new immutable run directory, never overwrite previous results.
        dest=OUT/('run_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid())); dest.mkdir()
        for p in sorted(tmp.iterdir(),key=lambda p:p.name=='contact_evidence_summary.json'): os.replace(p,dest/p.name)
        print('OUTPUT_DIR',dest); print(json.dumps(report,indent=2)); print('V3-04D COMPLETE')
if __name__=='__main__': main()
