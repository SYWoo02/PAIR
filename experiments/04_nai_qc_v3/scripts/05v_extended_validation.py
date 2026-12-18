#!/usr/bin/env python3
"""V3-05V pilot: frozen-coordinate contact cross-check and structural figures."""
import os,csv,json,gzip,hashlib,random,importlib.util,traceback,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import gemmi
import pymol
from pymol import cmd
ROOT=Path(os.environ['ROOT']).resolve(); V=ROOT/'experiments/04_nai_qc_v3'; O=V/'outputs'; F=O/'05_interface_extraction_characterization/run_20261204T160535_2313998'; B=O/'04_biological_partner_validation'; E=B/'04e_integrated_partner_adjudication/run_20261204T150621_2296164'; C=B/'04c_biological_assembly_validation'; S=O/'00_input_registry/00f_structure_registry.csv'; CUT=[4.,4.5,5.,6.]; TAG=['4A','4p5A','5A','6A']
def req(x,m):
    if not x: raise ValueError(m)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with (gzip.open if str(p).endswith('.gz') else open)(p,'rt',newline='') as f:yield from csv.DictReader(f)
def write(p,rr,fields):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def main():
    sf=F/'interface_extraction_summary.json'; s=json.loads(sf.read_text());req(s['stage']=='V3-05' and s['input_integrity_pass'] and s['final_cardinality_pass'],'summary status')
    pins={Path(p):h for p,h in s['input_hashes'].items()};pins.update({F/n:h for n,h in s['output_hashes'].items()})
    for p,h in pins.items():req(sha(p)==h,f'hash mismatch {p}')
    src=V/'scripts/04d_physical_interaction_evidence.py';req(sha(src)=='8271b0aa4c2715b73eac2f44aa104374d12bc394800257c948d1f3e20eb65c99','04D source hash')
    spec=importlib.util.spec_from_file_location('up04d',src);up=importlib.util.module_from_spec(spec);spec.loader.exec_module(up)
    cand={r['interface_group_id']:r for r in rows(F/'interface_extraction_candidates.csv')}; pairs={r['physical_pair_candidate_id']:r for r in rows(E/'biological_partner_registry.csv')};req(len(cand)==5072,'candidate count')
    categories=defaultdict(set); eqpairs=set(); eqgroups={}
    def pick(name, ranked, n):
        seen=set()
        for g in ranked:
            k=cand[g]['physical_pair_candidate_id']
            if k in seen:continue
            categories[g].add(name);seen.add(k)
            if len(seen)==n:break
        req(len(seen)==n,'insufficient '+name)
    stats={r['interface_group_id']:r for r in rows(F/'interface_statistics.csv') if float(r['cutoff_A'])==5}
    fr=lambda g:sum(v for k,v in json.loads(stats[g]['nb_region_counts_json']).items() if k.upper().startswith('FR'))
    pick('FR_RICH',sorted((g for g in stats if fr(g)>0),key=lambda g:(-fr(g),g)),3)
    crop={r['interface_group_id']:r for r in rows(F/'cropping_strategy_statistics.csv') if r['strategy']=='S5' and float(r['cutoff_A'])==5}
    loss=lambda g:int(crop[g]['paratope_total'])-int(crop[g]['paratope_retained'])
    pick('CROP_FAILURE',sorted((g for g in crop if loss(g)>0),key=lambda g:(-loss(g),g)),2)
    sens=[r for r in rows(F/'cutoff_sensitivity.csv') if float(r['cutoff_a_A'])==4.5 and float(r['cutoff_b_A'])==5 and r['contact_jaccard'] not in ('','None')]
    pick('CUTOFF_SENSITIVE',[r['interface_group_id'] for r in sorted(sens,key=lambda r:(float(r['contact_jaccard']),r['interface_group_id']))],2)
    bypair=defaultdict(list)
    for g,r in cand.items():bypair[r['physical_pair_candidate_id']].append(g)
    for prefix in ('0d8faf','136672','515264','a961e6','c24a18','fc8c20'):
        kk=[k for k in bypair if k.startswith('PC_'+prefix)];req(len(kk)==1,'ambiguous prefix '+prefix);k=kk[0];eqpairs.add(k)
        gg=sorted(bypair[k]);eqgroups[k]=gg
        # Render one representative per exact 5A contact map, selected below.
    amb=[r for r in rows(F/'multi_interface_ambiguity.csv.gz') if float(r['cutoff_A'])==5 and r['contact_jaccard'] not in ('','None') and float(r['contact_jaccard'])==0 and r['physical_pair_candidate_id'] not in eqpairs]
    seen=set()
    for r in sorted(amb,key=lambda r:(r['physical_pair_candidate_id'],r['group_a'],r['group_b'])):
        k=r['physical_pair_candidate_id']
        if k in seen:continue
        seen.add(k)
        for g in (r['group_a'],r['group_b']):categories[g].add('DISTINCT_CONTACT_MAP')
        if len(seen)==2:break
    req(len(seen)==2,'distinct pool')
    flags=lambda g:json.loads(pairs[cand[g]['physical_pair_candidate_id']]['partner_review_flags_json'])
    pick('ALTLOC_REVIEW',sorted(g for g in cand if any('ALTLOC' in f for f in flags(g))),1)
    pick('MISSING_OBSERVATION',sorted((g for g,r in stats.items() if int(r['nb_observed'])<int(r['nb_length']) or int(r['ag_observed'])<int(r['ag_length'])),key=lambda g:(-(1-int(stats[g]['nb_observed'])/int(stats[g]['nb_length'])),g)),1)
    pilot=O/'05v_structure_validation/run_20261204T163634_2343749/selected_cases.csv'
    for r in rows(pilot):
        if r['pdb'].lower()=='9ubr':categories[r['group']].add('9UBR_PARTNER_REVIEW')
    req(any('9UBR_PARTNER_REVIEW' in v for v in categories.values()),'9UBR missing')
    maps=defaultdict(set)
    eg={g for gg in eqgroups.values() for g in gg}
    for r in rows(F/'residue_pair_contacts.csv.gz'):
        if r['interface_group_id'] in eg and float(r['minimum_distance_A'])<=5:maps[r['interface_group_id']].add((r['nb_label_seq_id'],r['ag_label_seq_id']))
    for k,gg in eqgroups.items():
        seen=set()
        for g in gg:
            m=frozenset(maps[g])
            if m not in seen:categories[g].add('NUMERICAL_MAP_REP');seen.add(m)
    chosen=set(categories)
    labels=defaultdict(lambda:defaultdict(dict)); contacts=defaultdict(dict); masks=defaultdict(dict)
    for r in rows(F/'residue_label_candidates.csv.gz'):
        if r['interface_group_id'] in chosen:labels[r['interface_group_id']][r['side']][r['label_seq_id']]=r
    for r in rows(F/'residue_pair_contacts.csv.gz'):
        if r['interface_group_id'] in chosen:contacts[r['interface_group_id']][r['nb_label_seq_id'],r['ag_label_seq_id']]=float(r['minimum_distance_A'])
    for r in rows(F/'cropping_mask_candidates.csv.gz'):
        if r['interface_group_id'] in chosen:masks[r['interface_group_id']][r['label_seq_id']]=r
    inst={r['chain_instance_id']:r for r in rows(C/'assembly_chain_instance_registry.csv.gz')}; structures={r['pdb_id'].lower():r for r in rows(S)}
    out=O/'05v_extended_validation'/('run_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid()));out.mkdir(parents=True);print('OUTPUT_DIR',out,flush=True)
    selected=[]; agreement=[]; diff=[]; errors=[]
    pymol.finish_launching(['pymol','-cq'])
    for i,g in enumerate(sorted(chosen),1):
        r=cand[g];p=pairs[r['physical_pair_candidate_id']];pdb=r['pdb_id'].lower();d=out/f'CASE_{i:03d}_{pdb}';d.mkdir();selected.append(dict(categories=";".join(sorted(categories[g])),case=d.name,group=g,pair=r['physical_pair_candidate_id'],pdb=pdb,assembly=r['assembly_id'],nb=r['nb_label_asym_id'],ag=r['ag_label_asym_id'],nb_instance=r['nb_instance_id'],ag_instance=r['ag_instance_id']))
        try:
            st=structures[pdb];path=ROOT/Path(st['selected_structure_path']);data=path.read_bytes();data=gzip.decompress(data) if data[:2]==b'\x1f\x8b' else data;req(hashlib.sha256(data).hexdigest()==st['content_sha256'],'structure hash')
            block=gemmi.cif.read_string(data.decode()).sole_block();req(gemmi.cif.as_string(block.find_value('_entry.id')).lower()==pdb,'entry mismatch')
            nb,ag=r['nb_label_asym_id'],r['ag_label_asym_id']; targets={nb:(p['nb_entity_id'],labels[g]['NB']),ag:(p['ag_entity_id'],labels[g]['AG'])};req(nb!=ag,'same chain')
            upstream,_=up.read_atoms(block,targets,r['selected_model']); raw=defaultdict(list)
            fields='label_asym_id label_entity_id label_seq_id label_comp_id label_atom_id label_alt_id type_symbol Cartn_x Cartn_y Cartn_z occupancy pdbx_PDB_model_num'.split()
            for a in up.cifrows(block,'_atom_site.',fields):
                ch=a['label_asym_id'];q=a['label_seq_id']
                if ch not in targets or q not in targets[ch][1] or (a['pdbx_PDB_model_num'] or '1')!=r['selected_model'] or a['type_symbol'].upper() in {'H','D','T'}:continue
                try:
                    xyz=tuple(float(a[k]) for k in ('Cartn_x','Cartn_y','Cartn_z'));occ=float(a['occupancy'])
                    if a['label_entity_id']!=targets[ch][0] or not all(a[k] for k in ('type_symbol','label_atom_id','label_comp_id')) or not np.isfinite(xyz).all() or not 0<occ<=1:continue
                except (ValueError,TypeError):continue
                raw[ch,q].append((a,xyz,occ))
            doc=gemmi.cif.Document(); b=doc.add_new_block('pair3d');b.set_pair('_entry.id','pair3d');loop=b.init_loop('_atom_site.','group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id auth_comp_id auth_asym_id auth_atom_id pdbx_PDB_model_num'.split()); expected={}; mapping=[]; serial=0
            for side,ch,chain,ikey in [('NB',nb,'N','nb_instance_id'),('AG',ag,'A','ag_instance_id')]:
                ir=inst[r[ikey]];req(ir['label_asym_id']==ch and ir['assembly_id']==r['assembly_id'] and ir['pdb_id'].lower()==pdb and ir['entity_id']==targets[ch][0],'instance identity');R,t=up.transform(ir);recovered=[]
                for (c,q),rr in raw.items():
                    if c!=ch or len({a['label_comp_id'] for a,_,_ in rr})!=1:continue
                    alts=sorted({a['label_alt_id'] for a,_,_ in rr if a['label_alt_id']});alt=max(alts,key=lambda z:sum(o for a,_,o in rr if a['label_alt_id']==z)) if alts else ''; keep=[(a,x,o) for a,x,o in rr if not a['label_alt_id'] or a['label_alt_id']==alt]
                    if len({a['label_atom_id'] for a,_,_ in keep})!=len(keep):continue
                    for a,x,o in keep:
                        recovered.append((q,x));xyz=np.asarray(x)@R.T+t;serial+=1;name=a['label_atom_id'];comp=a['label_comp_id'];expected[chain,q,name]=xyz
                        loop.add_row(['ATOM',str(serial),a['type_symbol'],gemmi.cif.quote(name),'.',gemmi.cif.quote(comp),chain,'1' if chain=='N' else '2',q,'?',*[format(v,'.12f') for v in xyz],str(o),'0',q,gemmi.cif.quote(comp),chain,gemmi.cif.quote(name),'1'])
                req(recovered==upstream[ch],'atom policy mismatch');obs={q for q,x in recovered};req(obs=={q for q,z in labels[g][side].items() if z['observed_heavy_atom']=='1'},'observed mapping mismatch')
                for q,z in labels[g][side].items():mapping.append(dict(chain=chain,original_chain=ch,**z))
            doc.write_file(str(d/'complex.cif'));write(d/'residue_mapping.csv',mapping,list(mapping[0]));cmd.reinitialize();cmd.load(str(d/'complex.cif'),'complex');atoms=cmd.get_model('complex',1).atom;actual={(a.chain,a.resi,a.name):np.array(a.coord) for a in atoms};req(len(atoms)==len(actual)==len(expected) and actual.keys()==expected.keys(),'PyMOL atom mapping mismatch');err=max(float(np.linalg.norm(actual[k]-expected[k])) for k in expected);req(err<=0.002,'coordinate roundtrip mismatch')
            cmd.select('nb','complex and chain N');cmd.select('ag','complex and chain A');cmd.hide('everything','all');cmd.show('cartoon','complex');cmd.bg_color('white');cmd.set('ray_opaque_background',1);cmd.set('antialias',2);cmd.orient('complex');cmd.zoom('complex',4);view=cmd.get_view()
            def sel(name,chain,ids):
                cmd.select(name,f'complex and chain {chain} and resi '+ '+'.join(sorted(ids)) if ids else 'none')
            def render(name):
                cmd.set_view(view);cmd.png(str(d/(name+'.png')),width=1400,height=1000,ray=1)
            def base():
                cmd.hide('everything','all');cmd.show('cartoon','complex');cmd.color('cyan','nb');cmd.color('gray70','ag')
            base();render('complex_overview')
            for region,color in [('CDR1','green'),('CDR2','blue'),('CDR3','magenta')]:
                sel('region_'+region,'N',{q for q,z in labels[g]['NB'].items() if z['region'].upper()==region});cmd.color(color,'region_'+region)
            render('imgt_regions'); idx={a.index:(a.chain,a.resi) for a in atoms}
            for cutoff,tag in zip(CUT,TAG):
                ref={k for k,v in contacts[g].items() if v<=cutoff};pn={a for a,b in ref};pa={b for a,b in ref};req(pn=={q for q,z in labels[g]['NB'].items() if z['label_'+tag]=='POSITIVE_OBSERVED'} and pa=={q for q,z in labels[g]['AG'].items() if z['label_'+tag]=='POSITIVE_OBSERVED'},'V3 labels inconsistent')
                cmd.select('pymol_nb_'+tag,f'byres (nb within {cutoff} of ag)');cmd.select('pymol_ag_'+tag,f'byres (ag within {cutoff} of nb)');qn={a.resi for a in cmd.get_model('pymol_nb_'+tag).atom};qa={a.resi for a in cmd.get_model('pymol_ag_'+tag).atom};qp={(idx[a[1]][1],idx[b[1]][1]) for a,b in cmd.find_pairs('nb','ag',state1=1,state2=1,cutoff=cutoff,mode=0)}
                for kind,x,y in [('NB',pn,qn),('AG',pa,qa),('PAIR',ref,qp)]:
                    agreement.append(dict(case=d.name,cutoff=cutoff,kind=kind,v3=len(x),pymol=len(y),intersection=len(x&y),jaccard=len(x&y)/len(x|y) if x|y else '',exact=x==y,coordinate_max_error_A=err))
                    for source,ss in [('V3_ONLY',x-y),('PYMOL_ONLY',y-x)]:
                        for q in sorted(ss):diff.append(dict(case=d.name,cutoff=cutoff,kind=kind,source=source,residue=json.dumps(q)))
                sel('v3_nb_'+tag,'N',pn);sel('v3_ag_'+tag,'A',pa);base();cmd.show('sticks','v3_nb_'+tag+' or v3_ag_'+tag);cmd.color('orange','v3_nb_'+tag);cmd.color('salmon','v3_ag_'+tag);render('interface_'+tag)
            pn={a for (a,b),v in contacts[g].items() if v<=5};fr={q for q in pn if labels[g]['NB'][q]['region'].upper().startswith('FR')};base();sel('fr_paratope','N',fr);cmd.show('sticks','fr_paratope');cmd.color('orange','fr_paratope');render('framework_contacts')
            for strategy in ('S0','S1','S4','S5'):
                base();keep={q for q,z in masks[g].items() if z[strategy]=='1'};sel('context_'+strategy,'N',keep);sel('lost_'+strategy,'N',pn-keep);cmd.color('gray80','nb');cmd.color('teal','context_'+strategy);cmd.show('sticks','lost_'+strategy);cmd.color('red','lost_'+strategy);render('context_'+strategy)
            base();cmd.show('sticks','v3_nb_5A or v3_ag_5A');cmd.color('orange','v3_nb_5A');cmd.color('salmon','v3_ag_5A');cmd.zoom('v3_nb_5A or v3_ag_5A',4) if pn else None;cmd.png(str(d/'interface_closeup.png'),width=1400,height=1000,ray=1);cmd.save(str(d/'validation.pse'));(d/'validation.pml').write_text('load validation.pse\n')
            print('CASE_COMPLETE',d.name,flush=True)
        except Exception as exc:
            errors.append(dict(case=d.name,error=str(exc)));traceback.print_exc()
    # Preserve all upstream instance comparisons for the six problematic pairs.
    comparisons=[r for r in rows(E/'interface_pairwise_comparisons.csv.gz') if r['physical_pair_candidate_id'] in eqpairs]
    write(out/'equivalence_comparisons.csv',comparisons,list(comparisons[0]))
    er=[r for r in rows(F/'equivalence_sensitivity.csv') if r['physical_pair_candidate_id'] in eqpairs]
    write(out/'equivalence_sensitivity.csv',er,list(er[0]))
    mr=[r for r in rows(E/'interface_equivalence_registry.csv.gz') if r['physical_pair_candidate_id'] in eqpairs]
    write(out/'equivalence_members.csv',mr,list(mr[0]))
    write(out/'selected_cases.csv',selected,list(selected[0]));write(out/'contact_agreement.csv',agreement,'case cutoff kind v3 pymol intersection jaccard exact coordinate_max_error_A'.split());write(out/'residue_disagreement.csv',diff,'case cutoff kind source residue'.split());write(out/'case_errors.csv',errors,['case','error']);req(all(sha(p)==h for p,h in pins.items()),'input changed');report=dict(stage='V3-05V_EXTENDED',selected=len(selected),completed=len(selected)-len(errors),comparison_rows=len(agreement),exact_rows=sum(r['exact'] for r in agreement),disagreement_rows=len(diff),errors=errors,input_summary_sha256=sha(sf),training_eligible_count=0,pass_contact_crosscheck=not errors and len(agreement)==12*len(selected) and not diff,limitations=['shared atom selection and assembly transforms; not independent assembly validation','targeted cases; no population inference; equivalence comparisons reused, not independently recomputed; full assembly partner scan and alternate conformer analysis deferred','PyMOL float coordinate precision; mismatches require boundary investigation','PML reloads saved session only']);dump(out/'validation_summary.json',report);print(json.dumps(report,indent=2),flush=True);print('V3-05V EXTENDED COMPLETE',flush=True);cmd.quit(0 if report['pass_contact_crosscheck'] else 2)
if __name__=='__main__':main()
