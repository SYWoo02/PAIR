#!/usr/bin/env python3
"""V3-05 evidence extraction; no final labels, cropping or eligibility decisions."""
import csv,gzip,json,hashlib,os,time,math,itertools,tempfile,shutil
from pathlib import Path
from collections import Counter,defaultdict
from contextlib import ExitStack
import numpy as np
import gemmi
J=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
CUT=(4.,4.5,5.,6.)
def req(x,m):
    if not x: raise ValueError(m)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with (gzip.open if str(p).endswith('.gz') else open)(p,'rt',encoding='utf-8',newline='') as f:yield from csv.DictReader(f)
def idx(rr,key):
    d={}
    for r in rr:
        k=key(r);req(k not in d,f'duplicate {k}');d[k]=r
    return d
def pk(r):return r['physical_pair_candidate_id']
def ik(r):return tuple(r[k] for k in ('physical_pair_candidate_id','assembly_id','nb_instance_id','ag_instance_id'))
def jac(a,b):return len(a&b)/len(a|b) if a|b else None
def grouping(keys,edge):
    groups=[]
    for z in sorted(keys):
        matches=[g for g in groups if all(edge(z,w) for w in g)]
        if len(matches)==1:matches[0].append(z)
        else:groups.append([z])
    return groups
def labels(contact,t):
    c={k for k,d in contact.items() if d<=t};return c,{k[0] for k in c},{k[1] for k in c}
def masks(dm,ca):
    order=sorted(dm,key=lambda x:int(dm[x]['domain_sequence_index']))
    req(len({int(dm[x]['domain_sequence_index']) for x in order})==len(order),'duplicate domain index')
    cdr={x for x in order if dm[x]['region'].upper() in {'CDR1','CDR2','CDR3'}}
    req(cdr and all(any(dm[x]['region'].upper()==f'CDR{i}' for x in cdr) for i in (1,2,3)),'missing CDR annotation')
    ci={int(dm[x]['domain_sequence_index']) for x in cdr};flank={x for x in order if any(abs(int(dm[x]['domain_sequence_index'])-i)<=2 for i in ci)}
    seed=flank&ca.keys();req(seed,'no observed CDR context seed')
    result={'S0':set(order),'S1':cdr,'S2':flank}
    for s,r in [('S3',4),('S4',6),('S5',8)]:
        result[s]=flank|{x for x,v in ca.items() if any(float(np.sum((v-ca[y])**2))<=r*r for y in seed)}
    return result

def selftest():
    c={('1','2'):4.5,('3','2'):5.1};req(labels(c,4.5)==({('1','2')},{'1'},{'2'}),'label test')
    req(grouping([1,2,3],lambda a,b:abs(a-b)<=1)==[[1,2],[3]],'complete-link test')
    dm={str(i):{'domain_sequence_index':str(i),'region':f'CDR{i}' if i<=3 else 'FR4'} for i in range(1,9)}
    ca={str(i):np.array([float(i),0,0]) for i in range(1,9)};m=masks(dm,ca);req(m['S1']<=m['S2']<=m['S3']<=m['S4']<=m['S5']<=m['S0'],'mask test')

def main():
    start=time.time();selftest();root=Path(os.environ['ROOT']).resolve(strict=True);v=root/'experiments/04_nai_qc_v3';base=v/'outputs/04_biological_partner_validation';D=base/'04d_physical_interaction_evidence/run_20261204T144226_2274626';E=base/'04e_integrated_partner_adjudication/run_20261204T150621_2296164';P=v/'outputs/02_chain_vhh_domain/02c_integrated_domain_mapping/01_physical_domain_mapping';POS=v/'outputs/01_residue_chemistry/01d_03a_full_core/position_aligned_sequence_registry.csv.gz';S=v/'outputs/00_input_registry/00f_structure_registry.csv'
    sf=E/'partner_adjudication_summary.json';req(sha(sf)=='1baf0dcd07b4164a868a760e4a26888652e209d4bddfd2439e6a844fb52adaa0','04E summary hash');s=json.loads(sf.read_text());req(s['final_cardinality_pass'] and s['input_integrity_pass'],'04E validation')
    pins={Path(p):h for p,h in s['input_hashes'].items()};pins.update({E/n:h for n,h in s['output_hashes'].items()});pins[sf]=sha(sf)
    for p,h in pins.items():req(sha(p)==h,f'hash mismatch {p}')
    # Reuse exact upstream conformer selection, without executing its main().
    import importlib.util
    src=v/'scripts/04d_physical_interaction_evidence.py';req(sha(src)=='8271b0aa4c2715b73eac2f44aa104374d12bc394800257c948d1f3e20eb65c99','04D script hash');pins[src]=sha(src)
    spec=importlib.util.spec_from_file_location('upstream04d',src);up=importlib.util.module_from_spec(spec);spec.loader.exec_module(up)
    pairs=idx(rows(E/'biological_partner_registry.csv'),pk);cand=idx(rows(E/'interface_extraction_candidates.csv'),lambda r:r['interface_group_id']);inst=idx(rows(E/'instance_contact_characterization.csv.gz'),ik);members=idx(rows(E/'interface_equivalence_registry.csv.gz'),ik)
    req(len(pairs)==4701 and len(cand)==5072 and len(inst)==len(members)==6111 and inst.keys()==members.keys(),'cardinality');req(len({pk(r) for r in cand.values()})==4682,'pair coverage')
    req(all(r['training_eligible']=='FALSE' for r in pairs.values()) and all(r['training_eligible']=='FALSE' for r in cand.values()),'eligibility')
    bypair=defaultdict(list);contacts=defaultdict(dict)
    for k in inst:bypair[k[0]].append(k)
    for r in rows(D/'residue_pair_contact_evidence.csv.gz'):
        k=ik(r);q=(r['nb_label_seq_id'],r['ag_label_seq_id']);d=float(r['minimum_distance_A']);req(k in inst and q not in contacts[k] and math.isfinite(d) and 0<=d<=6,'contact row');contacts[k][q]=d
    req(sum(map(len,contacts.values()))==364019 and contacts.keys()==inst.keys(),'contact cardinality')
    for k,r in inst.items():
        for i,t in enumerate(CUT,2):
            c,n,a=labels(contacts[k],t);req([len(c),len(n),len(a)]==[json.loads(r[f])[i] for f in ('residue_pair_counts_json','nb_contact_counts_json','ag_contact_counts_json')],'cutoff mismatch')
    cmp=defaultdict(dict)
    for r in rows(E/'interface_pairwise_comparisons.csv.gz'):
        a,b=tuple(json.loads(r['instance_a_json'])),tuple(json.loads(r['instance_b_json']));req(a<b and a[0]==b[0]==pk(r) and a in inst and b in inst and (a,b) not in cmp[a[0]],'comparison identity');cmp[a[0]][a,b]=tuple(float(r[f]) for f in ('relative_rotation_max_abs','relative_translation_norm_A','common_contact_max_delta_A','contact_jaccard'))
    req(sum(map(len,cmp.values()))==77511,'comparison count')
    domains=defaultdict(dict);pos=defaultdict(dict);needed={r['physical_domain_id'] for r in cand.values()};agkeys={(r['pdb_id'].lower(),r['ag_label_asym_id']) for r in cand.values()};nbkeys={(r['pdb_id'].lower(),r['nb_label_asym_id']) for r in cand.values()}
    for r in rows(P/'physical_domain_residue_registry.csv.gz'):
        if r['physical_domain_id'] in needed:
            d=domains[r['physical_domain_id']];q=r['label_seq_id'];req(q not in d,'domain duplicate');d[q]=r
    for r in rows(POS):
        k=(r['pdb_id'].lower(),r['label_asym_id'])
        if k in agkeys|nbkeys:
            q=r['label_seq_id'];req(q not in pos[k],'position duplicate');pos[k][q]=r
    structures=idx(rows(S),lambda r:r['pdb_id'].lower());out=v/'outputs/05_interface_extraction_characterization';out.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.partial_',dir=out));counts=Counter();errors=[];flagcounts=Counter();hist=Counter();sensitivity=Counter();coordhash={}
    with ExitStack() as stack:
        def writer(name,fields):
            f=stack.enter_context((gzip.open if name.endswith('.gz') else open)(tmp/name,'wt',encoding='utf-8',newline=''));w=csv.DictWriter(f,fieldnames=fields.split());w.writeheader();return w
        rw=writer('residue_label_candidates.csv.gz','interface_group_id physical_pair_candidate_id side label_seq_id sequence_index aa imgt_label region observed_heavy_atom label_4A label_4p5A label_5A label_6A training_eligible')
        cw=writer('residue_pair_contacts.csv.gz','interface_group_id nb_label_seq_id ag_label_seq_id minimum_distance_A')
        st=writer('interface_statistics.csv','interface_group_id physical_pair_candidate_id cutoff_A contact_pairs paratope epitope nb_length ag_length nb_observed ag_observed nb_region_counts_json')
        cs=writer('cutoff_sensitivity.csv','interface_group_id cutoff_a_A cutoff_b_A contact_jaccard paratope_jaccard epitope_jaccard')
        mw=writer('cropping_mask_candidates.csv.gz','interface_group_id label_seq_id ca_available S0 S1 S2 S3 S4 S5')
        ms=writer('cropping_strategy_statistics.csv','interface_group_id strategy cutoff_A selected_residues selected_ca full_ca paratope_retained paratope_total fr_retained fr_total contact_pairs_retained contact_pairs_total')
        amb=writer('multi_interface_ambiguity.csv.gz','physical_pair_candidate_id group_a group_b cutoff_A contact_jaccard paratope_jaccard epitope_jaccard')
        eq=writer('equivalence_sensitivity.csv','physical_pair_candidate_id rotation_tol translation_tol_A distance_tol_A group_count')
        reg=writer('interface_registry.csv','interface_group_id physical_pair_candidate_id extraction_status cropping_status training_eligible')
        for p,r in pairs.items():
            for f in set(json.loads(r['partner_review_flags_json'])):flagcounts[f]+=1
            keys=bypair[p];hist[int(r['interface_group_count'])]+=1
            if not keys:continue
            req(len(cmp[p])==len(keys)*(len(keys)-1)//2,'missing comparison')
            for tol in (1e-6,1e-5,1e-4,1e-3,1e-2):
                def edge(a,b):
                    x,y,z,j=cmp[p][tuple(sorted((a,b)))];return x<=tol and y<=tol and z<=tol and contacts[a].keys()==contacts[b].keys()
                gs=grouping(keys,edge);sensitivity[str(tol)]+=len(gs);eq.writerow(dict(physical_pair_candidate_id=p,rotation_tol=tol,translation_tol_A=tol,distance_tol_A=tol,group_count=len(gs)))
                if tol==1e-5:req({frozenset(g) for g in gs}=={frozenset(z for z in keys if members[z]['interface_group_id']==gid) for gid in {members[z]['interface_group_id'] for z in keys}},'baseline grouping mismatch')
        byp=defaultdict(list);bypdb=defaultdict(list)
        for gid,r in cand.items():byp[pk(r)].append(gid);bypdb[r['pdb_id'].lower()].append(gid)
        for p,gg in byp.items():
            for a,b in itertools.combinations(sorted(gg),2):
                for t in CUT:
                    x=labels(contacts[ik(cand[a])],t);y=labels(contacts[ik(cand[b])],t);amb.writerow(dict(physical_pair_candidate_id=p,group_a=a,group_b=b,cutoff_A=t,contact_jaccard=jac(x[0],y[0]),paratope_jaccard=jac(x[1],y[1]),epitope_jaccard=jac(x[2],y[2])))
        for n,(pdb,gg) in enumerate(sorted(bypdb.items()),1):
            block=None;structure_error='';cache={}
            try:
                sr=structures[pdb];path=Path(sr['selected_structure_path']);path=path if path.is_absolute() else root/path;data=path.read_bytes();data=gzip.decompress(data) if data[:2]==b'\x1f\x8b' else data;h=hashlib.sha256(data).hexdigest();req(h==sr['content_sha256'],'structure content hash');coordhash[pdb]=h;block=gemmi.cif.read_string(data.decode()).sole_block();req(gemmi.cif.as_string(block.find_value('_entry.id')).lower()==pdb,'entry mismatch')
            except Exception as e:structure_error=str(e)
            for gid in gg:
                r=cand[gid];p=pairs[pk(r)];k=ik(r);req(members[k]['interface_group_id']==gid and members[k]['representative']=='TRUE','representative mismatch');dm=domains[r['physical_domain_id']];nb=r['nb_label_asym_id'];ag=r['ag_label_asym_id'];am=pos[pdb,ag];nm=pos[pdb,nb];obsN=set(json.loads(inst[k]['nb_observed_positions_json']));obsA=set(json.loads(inst[k]['ag_observed_positions_json']));c=contacts[k];ll={t:labels(c,t) for t in CUT}
                req(dm.keys()<=nm.keys() and obsN<=dm.keys() and obsA<=am.keys() and len(am)==int(p['ag_polymer_length']),'mapping coverage');req(all(i in obsN and j in obsA for i,j in c),'contact mapping')
                for side,mp,seq,obs,i in [('NB',dm,nm,obsN,1),('AG',am,am,obsA,2)]:
                    for q,d in mp.items():
                        z=dict(interface_group_id=gid,physical_pair_candidate_id=pk(r),side=side,label_seq_id=q,sequence_index=d['domain_sequence_index'] if side=='NB' else d['sequence_index'],aa=seq[q]['position_aligned_aa'],imgt_label=d.get('imgt_label',''),region=d.get('region',''),observed_heavy_atom=int(q in obs),training_eligible='FALSE')
                        for t,f in zip(CUT,['label_4A','label_4p5A','label_5A','label_6A']):z[f]='POSITIVE_OBSERVED' if q in ll[t][i] else 'NO_OBSERVED_CONTACT' if q in obs else 'UNKNOWN_UNOBSERVED'
                        rw.writerow(z);counts['residue_rows']+=1
                for (i,j),d in c.items():cw.writerow(dict(interface_group_id=gid,nb_label_seq_id=i,ag_label_seq_id=j,minimum_distance_A=repr(d)));counts['contact_rows']+=1
                for t,(cc,nn,aa) in ll.items():st.writerow(dict(interface_group_id=gid,physical_pair_candidate_id=pk(r),cutoff_A=t,contact_pairs=len(cc),paratope=len(nn),epitope=len(aa),nb_length=len(dm),ag_length=len(am),nb_observed=len(obsN),ag_observed=len(obsA),nb_region_counts_json=J(Counter(dm[q]['region'] for q in nn))))
                for a,b in itertools.combinations(CUT,2):cs.writerow(dict(interface_group_id=gid,cutoff_a_A=a,cutoff_b_A=b,contact_jaccard=jac(ll[a][0],ll[b][0]),paratope_jaccard=jac(ll[a][1],ll[b][1]),epitope_jaccard=jac(ll[a][2],ll[b][2])))
                status='PASS_CONTEXT_CANDIDATES'
                try:
                    req(not structure_error,structure_error);ck=(r['physical_domain_id'],ag,r['selected_model'])
                    if ck not in cache:
                        # Same atom selection as 04D; recover CA identity with identical selection rules.
                        atoms,_=up.read_atoms(block,{nb:(p['nb_entity_id'],dm),ag:(p['ag_entity_id'],am)},r['selected_model']);raw=defaultdict(list)
                        fields='label_asym_id label_entity_id label_seq_id label_comp_id label_atom_id label_alt_id type_symbol Cartn_x Cartn_y Cartn_z occupancy pdbx_PDB_model_num'.split()
                        for a in up.cifrows(block,'_atom_site.',fields):
                            if a['label_asym_id']!=nb or a['label_seq_id'] not in dm or (a['pdbx_PDB_model_num'] or '1')!=r['selected_model'] or a['type_symbol'].upper() in {'H','D','T'}:continue
                            try:
                                xyz=np.array([float(a[f]) for f in ('Cartn_x','Cartn_y','Cartn_z')]);o=float(a['occupancy']);req(a['label_entity_id']==p['nb_entity_id'] and a['type_symbol'] and a['label_atom_id'] and a['label_comp_id'] and np.isfinite(xyz).all() and 0<o<=1,'invalid atom');raw[a['label_seq_id']].append((a['label_comp_id'],a['label_alt_id'],a['label_atom_id'],o,xyz))
                            except (ValueError,TypeError):continue
                        ca={}
                        for q,rr in raw.items():
                            if len({a[0] for a in rr})!=1:continue
                            alts=sorted({a[1] for a in rr if a[1]});alt=max(alts,key=lambda x:sum(a[3] for a in rr if a[1]==x)) if alts else '';chosen=[a for a in rr if not a[1] or a[1]==alt]
                            if len({a[2] for a in chosen})!=len(chosen):continue
                            for a in chosen:
                                if a[2]=='CA':ca[q]=a[4]
                        cache[ck]=(ca,{q for q,_ in atoms[nb]},{q for q,_ in atoms[ag]})
                    ca,on,oa=cache[ck];req(on==obsN and oa==obsA and ca.keys()<=obsN,'coordinate observation mismatch');m=masks(dm,ca)
                    for q in dm:mw.writerow(dict(interface_group_id=gid,label_seq_id=q,ca_available=int(q in ca),**{s:int(q in x) for s,x in m.items()}))
                    for s,x in m.items():
                        for t,(cc,nn,aa) in ll.items():
                            fr={q for q in nn if dm[q]['region'].upper().startswith('FR')};ms.writerow(dict(interface_group_id=gid,strategy=s,cutoff_A=t,selected_residues=len(x),selected_ca=len(x&ca.keys()),full_ca=len(ca),paratope_retained=len(nn&x),paratope_total=len(nn),fr_retained=len(fr&x),fr_total=len(fr),contact_pairs_retained=sum(i in x for i,j in cc),contact_pairs_total=len(cc)))
                except Exception as e:status='HOLD_CONTEXT';errors.append(dict(interface_group_id=gid,error=str(e)))
                reg.writerow(dict(interface_group_id=gid,physical_pair_candidate_id=pk(r),extraction_status='EXTRACTED_EVIDENCE',cropping_status=status,training_eligible='FALSE'));counts[status]+=1;counts['interfaces']+=1
            if n%100==0 or n==len(bypdb):print('STRUCTURES',n,'/',len(bypdb),'INTERFACES',counts['interfaces'],flush=True)
        fw=writer('review_flag_distribution.csv','flag physical_pair_count');fw.writerows(dict(flag=f,physical_pair_count=n) for f,n in sorted(flagcounts.items()))
        ew=writer('context_hold_registry.csv','interface_group_id error');ew.writerows(errors)
    req(counts['interfaces']==5072 and sensitivity['1e-05']==5072,'final cardinality');req(all(sha(p)==h for p,h in pins.items()),'input changed')
    for name in ('source_linkage_hold_registry.csv','interface_extraction_deferred.csv','interface_extraction_candidates.csv'):shutil.copyfile(E/name,tmp/name)
    policy={'cutoffs':{'type':'LITERATURE_INSPIRED_CUSTOM','values_A':CUT,'note':'4.5 PECAN; 5 NanoBind distance convention not verified identical; 6 extended context; no final selection'},'equivalence':{'type':'CUSTOM_POLICY','note':'joint tolerance sweep; exact contact set; deterministic complete-link; not biological similarity'},'context':{'type':'CUSTOM_POLICY','note':'CA-only neighborhood of CDR +/-2, not exact PECAN reproduction; sequence membership distinct from CA node availability; no partner information'},'labels':{'type':'CUSTOM_POLICY','note':'observed contact evidence only; no-contact is not validated negative; partner missingness unresolved'},'limitations':['no independent assembly reconstruction','no alternate conformer sensitivity','no final label validity mask','no split or parameter selection','no actual graph node eligibility or model evaluation','context retention statistics are pre-split descriptive evidence only']}
    (tmp/'methodological_decision_registry.json').write_text(json.dumps(policy,indent=2)+'\n');(tmp/'structure_content_hashes.json').write_text(json.dumps(coordhash,indent=2)+'\n')
    report=dict(stage='V3-05',counts=dict(counts),pair_count=4682,group_count_histogram=dict(hist),equivalence_group_counts=dict(sensitivity),context_hold_count=len(errors),training_eligible_count=0,final_cardinality_pass=True,input_integrity_pass=True,input_hashes={str(p):h for p,h in pins.items()},output_hashes={p.name:sha(p) for p in tmp.iterdir()},elapsed_seconds=time.time()-start)
    (tmp/'interface_extraction_summary.json').write_text(json.dumps(report,indent=2)+'\n');dest=out/('run_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid()));tmp.rename(dest);print('OUTPUT_DIR',dest);print(json.dumps(report,indent=2));print('V3-05 COMPLETE')
if __name__=='__main__':main()
