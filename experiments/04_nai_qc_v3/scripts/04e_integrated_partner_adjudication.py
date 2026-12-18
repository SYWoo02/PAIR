#!/usr/bin/env python3
"""V3-04E conservative evidence adjudication; no new labels or coordinates."""
import csv,gzip,json,hashlib,os,time,math,itertools,tempfile,shutil
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
ROOT=Path(os.environ['ROOT']).resolve(strict=True)
BASE=ROOT/'experiments/04_nai_qc_v3/outputs/04_biological_partner_validation'
D=BASE/'04d_physical_interaction_evidence/run_20261204T144226_2274626'
OUT=BASE/'04e_integrated_partner_adjudication'
CUT=[2.,3.5,4.,4.5,5.,6.]
# Conservative numerical tolerances, not biological equivalence thresholds.
POSE_TOL=1e-5; DIST_TOL=1e-5
J=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def req(x,msg):
    if not x: raise ValueError(msg)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf-8',newline='') as f:yield from csv.DictReader(f)
def idx(rs,key):
    d={}
    for r in rs:
        k=key(r);req(k not in d,f'duplicate {k}');d[k]=r
    return d
def pk(r):return r['physical_pair_candidate_id']
def ik(r):return tuple(r[k] for k in ('physical_pair_candidate_id','assembly_id','nb_instance_id','ag_instance_id'))
def pose(r):
    a=np.array(json.loads(r['rotation_matrix_json']),dtype=float).reshape(3,3);t=np.array(json.loads(r['translation_vector_json']),dtype=float).reshape(3)
    req(np.isfinite(a).all() and np.isfinite(t).all(),'nonfinite transform');req(np.max(abs(a.T@a-np.eye(3)))<=1e-4 and abs(np.linalg.det(a)-1)<=1e-4,'nonrigid transform')
    return a,t
def relative(a,b):
    R,t=a;S,u=b
    return np.linalg.solve(R,S),np.linalg.solve(R,u-t)
def compare(a,b):
    ra,ta,ca=a;rb,tb,cb=b
    rot=float(np.max(abs(ra-rb)));trans=float(np.linalg.norm(ta-tb));common=ca.keys()&cb.keys();union=ca.keys()|cb.keys()
    delta=max((abs(ca[k]-cb[k]) for k in common),default=0.)
    j=len(common)/len(union) if union else 1.
    same=ca.keys()==cb.keys() and delta<=DIST_TOL and rot<=POSE_TOL and trans<=POSE_TOL
    return same,rot,trans,delta,j

def main():
    start=time.time();sfile=D/'contact_evidence_summary.json';req(sha(sfile)=='91f06f7b4499bb38aaf1601f07c6af66025a421e71cc8eb93a56731b5c579615','04D summary hash')
    s=json.loads(sfile.read_text());req(s['stage']=='V3-04D' and s['final_cardinality_pass'] and s['input_integrity_pass'] and s['cutoffs_A']==CUT,'04D summary invalid')
    pins={Path(p):h for p,h in s['input_hashes'].items()};pins.update({D/n:h for n,h in s['output_hashes'].items()});pins[sfile]=sha(sfile)
    for p,h in pins.items():req(sha(p)==h,f'hash mismatch {p}')
    C=BASE/'04c_biological_assembly_validation'
    pairs=idx(rows(D/'pair_contact_evidence.csv'),pk);old=idx(rows(C/'pair_assembly_validation_registry.csv'),pk)
    instances=idx(rows(D/'instance_contact_evidence.csv.gz'),ik);chains=idx(rows(C/'assembly_chain_instance_registry.csv.gz'),lambda r:r['chain_instance_id'])
    req(len(pairs)==4701 and len(instances)==45374 and pairs.keys()==old.keys(),'cardinality')
    for k,r in pairs.items():req(all(r[f]==v for f,v in old[k].items()) and r['training_eligible']=='FALSE',f'upstream row {k}')
    expected=set()
    for r in rows(C/'pair_assembly_membership_registry.csv.gz'):
        if pairs[pk(r)]['contact_evidence_status']=='HOLD_UPSTREAM_ASSEMBLY':continue
        for u,v in itertools.product(json.loads(r['nb_chain_instance_ids_json']),json.loads(r['ag_chain_instance_ids_json'])):
            k=(pk(r),r['assembly_id'],u,v);req(k not in expected,'duplicate membership');expected.add(k)
    req(expected==instances.keys(),'instance membership mismatch')
    req(Counter(r['status'] for r in instances.values())==s['instance_status_counts'],'instance status mismatch')
    req(Counter(r['contact_evidence_status'] for r in pairs.values())==s['pair_status_counts'],'pair status mismatch')
    contacts=defaultdict(dict);regions={};nrows=0
    for r in rows(D/'residue_pair_contact_evidence.csv.gz'):
        k=ik(r);q=(r['nb_label_seq_id'],r['ag_label_seq_id']);d=float(r['minimum_distance_A']);req(k in instances and instances[k]['status']=='OBSERVED_CONTACT_6A' and q not in contacts[k] and math.isfinite(d) and 0<=d<=6,'invalid residue contact')
        contacts[k][q]=d;rk=(k[0],q[0]);val=(r['nb_imgt_label'],r['nb_region']);req(regions.setdefault(rk,val)==val,'region mismatch');nrows+=1
    bypair=defaultdict(list);features={};poses={};boundary=0
    for k,r in instances.items():
        bypair[k[0]].append(k);p=pairs[k[0]]
        for z,side in [(k[2],'nb'),(k[3],'ag')]:
            c=chains[z];req(c['pdb_id']==p['pdb_id'] and c['assembly_id']==k[1] and c['label_asym_id']==p[side+'_label_asym_id'] and c['entity_id']==p[side+'_entity_id'],'chain provenance mismatch')
        if r['status']=='HOLD_INSTANCE_ERROR':req(bool(r['error']) and k not in contacts,'invalid error row');continue
        ca=contacts.get(k,{});md=float(r['minimum_distance_A']);req(math.isfinite(md) and md>=0,'invalid min distance')
        req(bool(ca)==(r['status']=='OBSERVED_CONTACT_6A'),'contact status mismatch')
        req(abs(md-min(ca.values()))<=1e-10 if ca else md>=6,'min distance mismatch')
        obsN=set(json.loads(r['nb_observed_positions_json']));obsA=set(json.loads(r['ag_observed_positions_json']))
        req(all(i in obsN and j in obsA for i,j in ca),'unobserved contact')
        arrays=[json.loads(r[f]) for f in ('atom_pair_counts_json','residue_pair_counts_json','nb_contact_counts_json','ag_contact_counts_json','nb_region_counts_json')]
        req(all(len(a)==6 for a in arrays),'cutoff array length')
        for i,c in enumerate(CUT):
            # sqrt serialization can round across a cutoff: accept only boundary-local differences.
            low={q for q,d in ca.items() if d<c-1e-12};high={q for q,d in ca.items() if d<=c+1e-12}
            lo=[len(low),len({q[0] for q in low}),len({q[1] for q in low})];hi=[len(high),len({q[0] for q in high}),len({q[1] for q in high})]
            req(all(lo[j]<=arrays[j+1][i]<=hi[j] for j in range(3)),'cutoff count mismatch');req(arrays[0][i]>=arrays[1][i],'atom count below residue count')
            reglo=Counter(regions[k[0],q][1] for q in {x[0] for x in low});reghi=Counter(regions[k[0],q][1] for q in {x[0] for x in high});reg=arrays[4][i]
            req(sum(reg.values())==arrays[2][i] and all(reglo.get(q,0)<=reg.get(q,0)<=reghi.get(q,0) for q in set(reg)|set(reglo)|set(reghi)),'region count mismatch')
            boundary+=low!=high
        req(all(all(x<=y for x,y in zip(a,a[1:])) for a in arrays[:4]),'nonmonotonic counts')
        if ca:
            for z in k[2:]:
                if z not in poses:poses[z]=pose(chains[z])
            R,t=relative(poses[k[2]],poses[k[3]]);features[k]=(R,t,ca)
    req(len(features)==6111,'positive instance count')
    OUT.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.partial_',dir=OUT))
    def write(name,rr,fields=None):
        rr=list(rr);fields=fields or list(rr[0]);
        with (gzip.open if name.endswith('.gz') else open)(tmp/name,'wt',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
    groups=[];members=[];comparisons=[];results=[];candidates=[];chars=[];exceptions=[]
    for k,p in sorted(pairs.items()):
        kk=sorted(bypair[k]);pos=[z for z in kk if z in features];err=[z for z in kk if instances[z]['status']=='HOLD_INSTANCE_ERROR'];neg=[z for z in kk if instances[z]['status']=='NO_OBSERVED_CONTACT_6A']
        req(len(kk)==int(p['evaluated_instance_count'])+int(p['failed_instance_count']) and len(err)==int(p['failed_instance_count']) and len(pos)==int(p['contact_instance_count_6A']),'pair count mismatch')
        flags=set(json.loads(p['contact_review_flags_json'])); upstream=p['contact_evidence_status'];expected_status='HOLD_UPSTREAM_ASSEMBLY' if not kk else 'HOLD_INCOMPLETE_EVIDENCE' if err else 'OBSERVED_CONTACT_6A' if pos else 'NO_OBSERVED_CONTACT_6A';req(upstream==expected_status,'pair status mismatch')
        # Complete-link grouping: every member must agree, avoiding transitive chaining.
        local=[]; ambiguous=False
        for z in pos:
            matches=[]
            for i,g in enumerate(local):
                if all(compare(features[z],features[w])[0] for w in g):matches.append(i)
            if len(matches)==1:local[matches[0]].append(z)
            else:
                if len(matches)>1:ambiguous=True
                local.append([z])
        for a,b in itertools.combinations(pos,2):
            same,rot,trans,delta,j=compare(features[a],features[b]);ca=contacts[a];cb=contacts[b]
            def overlap(i):
                x={q[i] for q in ca};y={q[i] for q in cb};return len(x&y)/len(x|y)
            comparisons.append(dict(physical_pair_candidate_id=k,instance_a_json=J(a),instance_b_json=J(b),numerical_equivalence=same,relative_rotation_max_abs=rot,relative_translation_norm_A=trans,common_contact_max_delta_A=delta,contact_jaccard=j,paratope_jaccard=overlap(0),epitope_jaccard=overlap(1)))
        if len(local)>1:flags.add('MULTIPLE_UNMERGED_INTERFACE_GROUPS')
        if ambiguous:flags.add('AMBIGUOUS_GROUP_MEMBERSHIP')
        if any(float(instances[z]['minimum_distance_A'])<2 for z in pos):flags.add('SHORT_DISTANCE_LT_2A')
        if pos and any(json.loads(instances[z]['residue_pair_counts_json'])[2]==0 for z in pos):flags.add('NO_CONTACT_AT_4A_IN_SOME_INSTANCE')
        for field,want in [('antigen_identity_status','PASS_ANTIGEN_IDENTITY'),('structural_qc_status','PASS'),('vhh_identity_status','PASS')]:
            # Preserve exact upstream status; do not guess undocumented PASS vocabulary.
            if field=='antigen_identity_status' and p[field]!=want:flags.add('UPSTREAM_ANTIGEN_IDENTITY_REVIEW')
            elif field!='antigen_identity_status' and ('REVIEW' in p[field] or 'HOLD' in p[field]):flags.add('UPSTREAM_'+field.upper()+'_REVIEW')
        if err:status='HOLD_INCOMPLETE_EVIDENCE'
        elif not kk:status='HOLD_UPSTREAM'
        elif not pos:status='REVIEW_NO_CONTACT'
        elif len(local)>1:status='REVIEW_MULTIPLE_INTERFACES'
        elif flags:status='REVIEW_PARTNER_EVIDENCE'
        else:status='PASS_PARTNER_SUPPORTED'
        route='EXTRACT_EVIDENCE' if pos and not err else 'DEFER'
        result=dict(p,partner_adjudication_status=status,partner_review_flags_json=J(sorted(flags)),interface_group_count=len(local),interface_extraction_route=route,biological_partner_validated='FALSE',training_eligible='FALSE');results.append(result)
        for z in err+([] if pos else neg):exceptions.append(dict(instances[z]))
        for i,g in enumerate(local,1):
            rep=min(g);gid='IG_'+hashlib.sha256(J([k,i]).encode()).hexdigest()[:24]
            group=dict(physical_pair_candidate_id=k,interface_group_id=gid,representative_instance_json=J(rep),member_count=len(g),member_instances_json=J(g),group_status='NUMERICALLY_EQUIVALENT' if len(g)>1 else 'SINGLETON_UNMERGED',partner_adjudication_status=status,interface_extraction_route=route,training_eligible='FALSE');groups.append(group)
            if route=='EXTRACT_EVIDENCE':candidates.append(dict(group,pdb_id=p['pdb_id'],physical_domain_id=p['physical_domain_id'],nb_label_asym_id=p['nb_label_asym_id'],ag_label_asym_id=p['ag_label_asym_id'],selected_model=p['selected_model'],assembly_id=rep[1],nb_instance_id=rep[2],ag_instance_id=rep[3]))
            for z in g:members.append(dict(physical_pair_candidate_id=k,interface_group_id=gid,assembly_id=z[1],nb_instance_id=z[2],ag_instance_id=z[3],representative=str(z==rep).upper()))
        for z in pos:chars.append(dict(instances[z]))
    req(len(results)==4701 and len(members)==6111 and sum(g['member_count'] for g in groups)==6111,'final cardinality')
    req(len({ik(r) for r in members})==6111,'duplicate group membership')
    req(all(sha(p)==h for p,h in pins.items()),'input changed')
    write('biological_partner_registry.csv',results);write('biological_partner_review_registry.csv',[r for r in results if r['partner_adjudication_status'].startswith('REVIEW')],list(results[0]));write('biological_partner_hold_registry.csv',[r for r in results if r['partner_adjudication_status'].startswith('HOLD')],list(results[0]));write('interface_group_registry.csv',groups);write('representative_interface_registry.csv',groups);write('interface_equivalence_registry.csv.gz',members);write('interface_pairwise_comparisons.csv.gz',comparisons);write('interface_extraction_candidates.csv',candidates);write('interface_extraction_deferred.csv',[r for r in results if r['interface_extraction_route']=='DEFER'],list(results[0]));write('instance_contact_characterization.csv.gz',chars);write('contact_exception_registry.csv',exceptions,list(next(iter(instances.values()))));shutil.copyfile(D/'source_linkage_hold_registry.csv',tmp/'source_linkage_hold_registry.csv')
    report=dict(stage='V3-04E',policy='CONSERVATIVE_NUMERICAL_EQUIVALENCE_V1',pair_count=len(results),positive_instance_count=len(members),interface_group_count=len(groups),merged_instance_count=len(members)-len(groups),pairwise_comparison_count=len(comparisons),pair_status_counts=dict(Counter(r['partner_adjudication_status'] for r in results)),route_counts=dict(Counter(r['interface_extraction_route'] for r in results)),extraction_candidate_group_count=len(candidates),source_holds=85,residue_contact_rows=nrows,boundary_sensitive_instance_cutoffs=boundary,pose_tolerance=POSE_TOL,distance_tolerance_A=DIST_TOL,biological_partner_validated_count=0,training_eligible_count=0,final_cardinality_pass=True,input_integrity_pass=True,input_hashes={str(p):h for p,h in pins.items()},output_hashes={p.name:sha(p) for p in tmp.iterdir()},elapsed_seconds=time.time()-start)
    (tmp/'partner_adjudication_summary.json').write_text(json.dumps(report,indent=2)+'\n');dest=OUT/('run_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid()));tmp.rename(dest);print('OUTPUT_DIR',dest);print(json.dumps(report,indent=2));print('V3-04E COMPLETE')
if __name__=='__main__':main()
