#!/usr/bin/env python3
"""V3-06 completion evidence pass. No biological eligibility approval."""
import csv,gzip,json,hashlib,os,time,tempfile,shutil,sys,itertools
from pathlib import Path
from collections import defaultdict,Counter
from contextlib import ExitStack
import numpy as np
from Bio.PDB.kdtrees import KDTree
import gemmi
CUT=(4.,4.5,5.,6.)
FIELDS=('label_4A','label_4p5A','label_5A','label_6A')
AA=dict(zip('ACDEFGHIKLMNPQRSTVWY', ['ALA','CYS','ASP','GLU','PHE','GLY','HIS','ILE','LYS','LEU','MET','ASN','PRO','GLN','ARG','SER','THR','VAL','TRP','TYR']))
SIDE=dict(zip('ACDEFGHIKLMNPQRSTVWY',['CB','CB SG','CB CG OD1 OD2','CB CG CD OE1 OE2','CB CG CD1 CD2 CE1 CE2 CZ','','CB CG ND1 CD2 CE1 NE2','CB CG1 CG2 CD1','CB CG CD CE NZ','CB CG CD1 CD2','CB CG SD CE','CB CG OD1 ND2','CB CG CD','CB CG CD OE1 NE2','CB CG CD NE CZ NH1 NH2','CB OG','CB OG1 CG2','CB CG1 CG2','CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2','CB CG CD1 CD2 CE1 CE2 CZ OH']))
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with (gzip.open if str(p).endswith('.gz') else open)(p,'rt',newline='',encoding='utf8') as f:yield from csv.DictReader(f)
def req(x,m):
    if not x:raise ValueError(m)
def ik(r):return tuple(r[k] for k in ('physical_pair_candidate_id','assembly_id','nb_instance_id','ag_instance_id'))
def j(x):return json.dumps(x,separators=(',',':'),sort_keys=True)
def conformers(rr,aa,invalid=False):
    if invalid or not rr or len({r[0] for r in rr})!=1:return [],False,False
    alts=sorted({r[1] for r in rr if r[1]}) or ['']; out=[]
    for a in alts:
        chosen=[r for r in rr if not r[1] or r[1]==a]; names={r[2] for r in chosen}
        if len(names)!=len(chosen):return [],False,False
        out.append((a,chosen))
    out.sort(key=lambda z:(-sum(r[3] for r in z[1] if r[1]==z[0]),z[0]))
    bb=all({'N','CA','C','O'}<={r[2] for r in z[1]} for z in out)
    complete=aa in AA and rr[0][0]==AA[aa] and all(({'N','CA','C','O'}|set(SIDE[aa].split()))<={r[2] for r in z[1]} for z in out)
    return out,bb,complete

def maps(a,b):
    # Atom tuples: residue, conformer, coordinate. All conformer combinations are
    # an overapproximation; robust residue-pair contacts require every combination.
    possible={}; combos=defaultdict(dict)
    if not a or not b:return possible,combos
    y=np.ascontiguousarray([r[2] for r in b],dtype=float);tree=KDTree(y,10)
    for q,c,x in a:
        x=np.ascontiguousarray(x,dtype=float)
        for hit in tree.search(x,6.00000001):
            r,d,_=b[hit.index];delta=x-y[hit.index];dist=float(np.sqrt(delta@delta))
            if dist>6:continue
            k=(q,r);possible[k]=min(possible.get(k,99),dist);z=combos[k];z[c,d]=min(z.get((c,d),99),dist)
    return possible,combos

def robust_maps(combos,n,a):
    return {k:max(z.values()) for k,z in combos.items() if len(z)==len(n[k[0]])*len(a[k[1]])}
def atoms(conf,R,t,primary=False):
    return [(q,c,np.asarray(r[4])@R.T+t) for q,cc in conf.items() for c,rr in (cc[:1] if primary else cc) for r in rr]
def selftest():
    rr=[('GLY','','CA',1,(0,0,0)),('GLY','A','N',.5,(0,0,0)),('GLY','B','N',.5,(8,0,0))]
    c,bb,full=conformers(rr,'G');assert len(c)==2 and not bb and not full
    p,z=maps([('1','A',[0,0,0]),('1','B',[10,0,0])],[('2','',[3,0,0])]);assert p['1','2']==3 and not robust_maps(z,{'1':[1,2]},{'2':[1]})
    print('SELF_TEST_PASS')
def main():
    selftest();root=Path(os.environ['ROOT']);v=Path(os.environ['V3']);o=v/'outputs';base=o/'04_biological_partner_validation';e=base/'04e_integrated_partner_adjudication/run_20261204T150621_2296164';d=base/'04d_physical_interaction_evidence/run_20261204T144226_2274626';c=base/'04c_biological_assembly_validation';f=o/'05_interface_extraction_characterization/run_20261204T160535_2313998';m=o/'02_chain_vhh_domain/02c_integrated_domain_mapping';first=o/'06_integrated_label_reliability/run_20261204T173754_2394755';s=first/'label_reliability_summary.json'
    req(sha(s)=='dce1255de14efa14bba315e9bf6d2b400ec78765998f9d518466df47804ff71c','first pass hash');prior=json.loads(s.read_text());pins={Path(p):h for p,h in prior['input_hashes'].items()};pins.update({first/n:h for n,h in prior['output_hashes'].items()});pins[s]=sha(s)
    for p,h in pins.items():req(sha(p)==h,'input hash '+str(p))
    out=o/'06_completion';out.mkdir(exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.partial_',dir=out));counts=Counter();pairs={r['physical_pair_candidate_id']:r for r in rows(e/'biological_partner_registry.csv')};cand={r['interface_group_id']:r for r in rows(e/'interface_extraction_candidates.csv')};members=defaultdict(list)
    for r in rows(e/'interface_equivalence_registry.csv.gz'):members[r['physical_pair_candidate_id']].append(ik(r))
    transforms={r['chain_instance_id']:(np.array(json.loads(r['rotation_matrix_json'])).reshape(3,3),np.array(json.loads(r['translation_vector_json']))) for r in rows(c/'assembly_chain_instance_registry.csv.gz')}
    structures={r['pdb_id'].lower():r for r in rows(o/'00_input_registry/00f_structure_registry.csv')};pos=defaultdict(dict);domains=defaultdict(dict)
    for r in rows(o/'01_residue_chemistry/01d_03a_full_core/position_aligned_sequence_registry.csv.gz'):pos[r['pdb_id'].lower(),r['label_asym_id']][r['label_seq_id']]=r
    for r in rows(m/'01_physical_domain_mapping/physical_domain_residue_registry.csv.gz'):domains[r['physical_domain_id']][r['label_seq_id']]=r
    stored=defaultdict(dict)
    for r in rows(d/'residue_pair_contact_evidence.csv.gz'):stored[ik(r)][r['nb_label_seq_id'],r['ag_label_seq_id']]=float(r['minimum_distance_A'])
    bypdb=defaultdict(list)
    for p in members:bypdb[pairs[p]['pdb_id'].lower()].append(p)
    gids=defaultdict(list)
    for g,r in cand.items():gids[r['physical_pair_candidate_id']].append(g)
    req(len(pairs)==4701 and len(cand)==5072 and sum(map(len,members.values()))==6111,'cardinality')
    with ExitStack() as st:
        def writer(name,fields):
            h=st.enter_context((gzip.open if name.endswith('.gz') else open)(tmp/name,'wt',newline='',encoding='utf8'));w=csv.writer(h);w.writerow(fields.split());return w
        rec=writer('source_mapping_recovery.csv.gz','source_id source_index domain_id label_seq_id status training_eligible');src={r['v3_source_record_id']:r for r in rows(m/'02a_04_integrated_evidence/integrated_source_domain_registry.csv')};existing=defaultdict(set)
        for r in rows(m/'02a_04_integrated_evidence/integrated_source_residue_mapping.csv.gz'):existing[r['v3_source_record_id'],r['source_sequence_index']].add((r['physical_domain_id'],r['label_seq_id']))
        conditional=defaultdict(list)
        for r in rows(m/'02a_03a_02_constrained_correspondence/conditional_residue_mapping.csv.gz'):conditional[r['v3_source_record_id']].append(r)
        for sid,rr in conditional.items():
            sr=src.get(sid,{});rr.sort(key=lambda r:int(r['source_sequence_index']));ok=len(rr)==int(sr.get('source_length',-1)) and [int(r['source_sequence_index']) for r in rr]==list(range(1,len(rr)+1));prev=0
            for r in rr:
                q=r['label_seq_id'];z=pos[r['pdb_id'].lower(),r['label_asym_id']].get(q,{});idx=int(r['full_sequence_index']);k=(sid,r['source_sequence_index']);target=(r['physical_domain_id'],q)
                ok=ok and sr.get('physical_domain_id')==target[0] and sr.get('domain_identity_supported')=='TRUE' and sr.get('pdb_id','').lower()==r['pdb_id'].lower() and sr.get('label_asym_id')==r['label_asym_id'] and z.get('position_aligned_aa')==r['source_amino_acid'] and z.get('sequence_index')==str(idx) and idx>prev and (q in domains[target[0]])==(r['inside_supported_domain']=='TRUE') and (not existing[k] or existing[k]=={target});prev=idx
            for r in rr:
                status='RECOVERY_CANDIDATE_SEQUENCE_CHECKED' if ok else 'HOLD_MAPPING';rec.writerow([sid,r['source_sequence_index'],r['physical_domain_id'],r['label_seq_id'],status,'FALSE']);counts[status]+=1
        w=writer('coordinate_completeness.csv.gz','physical_pair_candidate_id side label_seq_id conformer_count backbone_complete standard_heavy_complete invalid_atom_row ca_all_conformers')
        ev=writer('instance_recalculation.csv','physical_pair_candidate_id assembly_id nb_instance_id ag_instance_id status max_distance_delta_A short_distance_lt_2A')
        bm=writer('binding_mode_registry.csv','physical_pair_candidate_id cutoff_A distinct_positive_maps empty_maps status')
        lab=writer('label_validity_masks.csv.gz','interface_group_id physical_pair_candidate_id side label_seq_id cutoff_A observed_label consensus_status coordinate_evidence_mask label_validity_mask training_eligible')
        eq=writer('equivalence_verification_registry.csv','physical_pair_candidate_id instance_a_json instance_b_json rotation_delta translation_delta_A same_contact_map status')
        errors=writer('hold_registry.csv','physical_pair_candidate_id reason')
        for n,(pdb,pp) in enumerate(sorted(bypdb.items()),1):
            try:
                sr=structures[pdb];path=Path(sr['selected_structure_path']);path=path if path.is_absolute() else root/path;data=path.read_bytes();data=gzip.decompress(data) if data[:2]==b'\x1f\x8b' else data;req(hashlib.sha256(data).hexdigest()==sr['content_sha256'],'structure hash');block=gemmi.cif.read_string(data.decode()).sole_block();req(gemmi.cif.as_string(block.find_value('_entry.id')).lower()==pdb,'entry mismatch');table=block.find_mmcif_category('_atom_site.');ix={str(k).split('.',1)[1]:i for i,k in enumerate(table.tags)};raw=defaultdict(list);bad=set();needed={pairs[p][k] for p in pp for k in ('nb_label_asym_id','ag_label_asym_id')}
                for row in table:
                    def get(k):return gemmi.cif.as_string(row[ix[k]]) if k in ix else ''
                    ch=get('label_asym_id');q=get('label_seq_id');model=get('pdbx_PDB_model_num') or '1'
                    if ch not in needed or q not in pos[pdb,ch] or get('type_symbol').upper() in {'H','D','T'}:continue
                    key=(model,ch,q)
                    try:
                        xyz=tuple(float(get(k)) for k in ('Cartn_x','Cartn_y','Cartn_z'));occ=float(get('occupancy'));req(np.isfinite(xyz).all() and 0<occ<=1 and get('label_atom_id') and get('type_symbol') and get('label_entity_id')==pos[pdb,ch][q]['entity_id'],'invalid atom');raw[key].append((get('label_comp_id'),get('label_alt_id'),get('label_atom_id'),occ,xyz))
                    except (ValueError,TypeError):bad.add(key)
            except Exception as ex:
                for p in pp:errors.writerow([p,str(ex)]);counts['HOLD_PAIR']+=1
                continue
            for p in pp:
                try:
                    r=pairs[p];nb=r['nb_label_asym_id'];ag=r['ag_label_asym_id'];model=r['selected_model'];conf=[];quality=[];positions=[domains[r['physical_domain_id']],pos[pdb,ag]]
                    for side,ch,mp in zip(('NB','AG'),(nb,ag),positions):
                        cc={};qq={}
                        for q in mp:
                            key=(model,ch,q);aa=pos[pdb,ch][q]['position_aligned_aa'];co,bb,full=conformers(raw[key],aa,key in bad);ca=bool(co) and all('CA' in {x[2] for x in rr} for _,rr in co);qq[q]=(bb,full,ca);w.writerow([p,side,q,len(co),int(bb),int(full),int(key in bad),int(ca)]);
                            if co:cc[q]=co
                        conf.append(cc);quality.append(qq)
                    nconf,aconf=conf;results={};poses={};allok=True
                    for k in members[p]:
                        rn,tn=transforms[k[2]];ra,ta=transforms[k[3]];poses[k]=(np.linalg.solve(rn,ra),np.linalg.solve(rn,ta-tn));na=atoms(nconf,rn,tn);aa=atoms(aconf,ra,ta);possible,combos=maps(na,aa);robust=robust_maps(combos,nconf,aconf);primary,_=maps(atoms(nconf,rn,tn,True),atoms(aconf,ra,ta,True));old=stored[k];delta=max((abs(primary[x]-old[x]) for x in primary.keys()&old.keys()),default=0);ok=primary.keys()==old.keys() and delta<=1e-5;allok &=ok;results[k]=(primary,possible,robust);ev.writerow([*k,'PASS_STORED_TRANSFORM_RECALC' if ok else 'HOLD_CONTACT_DISAGREEMENT',delta,int(any(x<2 for x in possible.values()))]);counts['instance_recalculated']+=1;counts['instance_disagreement']+=not ok
                    for a,b in itertools.combinations(sorted(results),2):
                        x,y=poses[a];u,z=poses[b];eq.writerow([p,j(a),j(b),float(np.max(abs(x-u))),float(np.linalg.norm(y-z)),int(results[a][0].keys()==results[b][0].keys()),'STORED_TRANSFORMS_ONLY'])
                    for t in CUT:
                        mm=[frozenset(q for q,x in z[0].items() if x<=t) for z in results.values()];bm.writerow([p,t,len(set(mm)-{frozenset()}),sum(not x for x in mm),'HOLD_BIOLOGICAL_MODE_UNRESOLVED']);states=[]
                        for i in (0,1):
                            poss=[{q[i] for q,x in z[1].items() if x<=t} for z in results.values()];rob=[{q[i] for q,x in z[2].items() if x<=t} for z in results.values()];states.append((set.union(*poss),set.intersection(*rob)))
                        for g in gids[p]:
                            k=ik(cand[g]);primary=results[k][0]
                            for i,side in enumerate(('NB','AG')):
                                observed={q[i] for q,x in primary.items() if x<=t};poss,rob=states[i];other_complete=all(z[1] for z in quality[1-i].values());short=any(x<2 for x in results[k][1].values())
                                for q in positions[i]:
                                    obs='POSITIVE_OBSERVED' if q in observed else 'NO_OBSERVED_CONTACT' if q in conf[i] else 'UNKNOWN_UNOBSERVED';status='ROBUST_POSITIVE_OBSERVED' if q in rob else 'UNKNOWN_MODE_OR_ALTLOC' if q in poss else 'COMPLETE_OBSERVED_NONCONTACT' if quality[i][q][1] and other_complete else 'UNKNOWN_INCOMPLETE_COORDINATES';mask=int(allok and not short and status in {'ROBUST_POSITIVE_OBSERVED','COMPLETE_OBSERVED_NONCONTACT'});lab.writerow([g,p,side,q,t,obs,status,mask,0,'FALSE']);counts['label_rows']+=1;counts['coordinate_evidence_mask_positive']+=mask
                    counts['processed_pairs']+=1
                except Exception as ex:errors.writerow([p,repr(ex)]);counts['HOLD_PAIR']+=1
            if n%50==0:print('STRUCTURES',n,'/',len(bypdb),dict(counts),flush=True)
    req(all(sha(p)==h for p,h in pins.items()),'input changed');shutil.copyfile(f/'source_linkage_hold_registry.csv',tmp/'source_linkage_hold_registry.csv');shutil.copyfile(f/'interface_extraction_deferred.csv',tmp/'interface_extraction_deferred.csv');report={'stage':'V3-06_COMPLETION_EVIDENCE','counts':dict(counts),'expected_label_rows':11115252,'coverage_complete':counts['label_rows']==11115252 and counts['HOLD_PAIR']==0,'training_eligible_count':0,'final_label_validation_pass':False,'limitations':['Stored assembly transforms only; no independent assembly expansion','All positive instances only; no full assembly scan','Altloc Cartesian residue-pair envelope conservative; no joint conformer probabilities','Standard amino acid expected heavy atoms excluding terminal OXT; modified residues unresolved','Local QC short-distance flag only, not steric clash or full geometry validation','Mapping recovery candidates only, source sequence independently unverified','Coordinate evidence mask is not approved training label mask','Pair errors may leave partial evidence rows; exclude all HOLD pairs'],'input_hashes':{str(p):h for p,h in pins.items()},'output_hashes':{p.name:sha(p) for p in tmp.iterdir()}};(tmp/'completion_summary.json').write_text(json.dumps(report,indent=2));dest=out/('run_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid()));tmp.rename(dest);print('OUTPUT_DIR',dest);print('V3-06 COMPLETION EVIDENCE WRITTEN; FINAL ADJUDICATION HOLD')
if __name__=='__main__':
    if '--self-test' in sys.argv:selftest()
    else:main()
