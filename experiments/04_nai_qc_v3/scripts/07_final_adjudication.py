#!/usr/bin/env python3
"""Evidence-based operational dataset selection; not independent biological certification."""
import csv,gzip,json,hashlib,os,time,tempfile,sys,itertools,shutil
from pathlib import Path
from collections import Counter,defaultdict
from contextlib import ExitStack

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def req(x,m):
    if not x:raise ValueError(m)
def rows(p):
    with (gzip.open if str(p).endswith('.gz') else open)(p,'rt',newline='') as f:yield from csv.DictReader(f)
def index(p,k):
    d={}
    for r in rows(p):
        q=k(r);req(q not in d,'duplicate '+str(q));d[q]=r
    return d
def key(r):return r['physical_pair_candidate_id']
def ik(r):return tuple(r[k] for k in ('physical_pair_candidate_id','assembly_id','nb_instance_id','ag_instance_id'))
def gates(r,src,bad,held,mode):
    f=[]
    if r['interface_extraction_route']!='EXTRACT_EVIDENCE':f.append('UPSTREAM_DEFERRED')
    if r['vhh_identity_status'] not in ('VHH_SUPPORTED','VHH_STRONGLY_SUPPORTED'):f.append('VHH_IDENTITY_UNRESOLVED')
    if not src or not any(s['identity_next_stage_route']=='PRIMARY_STRUCTURAL_QC' and s['partner_linkage_status']=='LINKED_PARTNER_CANDIDATE' and s['v3_source_record_id'] not in pending for s in src):f.append('NO_SUPPORTED_SOURCE_ROUTE')
    if r['antigen_identity_status']!='PASS_ANTIGEN_IDENTITY':f.append('ANTIGEN_IDENTITY_REVIEW')
    if r['assembly_membership_confirmed']!='TRUE' or r['assembly_status']!='PASS_SHARED_ASSEMBLY':f.append('ASSEMBLY_REVIEW')
    if r['contact_evidence_status']!='OBSERVED_CONTACT_6A':f.append('CONTACT_EVIDENCE_UNRESOLVED')
    if bad:f.append('CONTACT_DISAGREEMENT')
    if held:f.append('COMPLETION_HOLD')
    if r['structural_qc_status'] not in ('STRUCTURAL_PASS_PROVISIONAL',):f.append('STRUCTURAL_QC_REVIEW')
    if mode is None or int(mode['distinct_positive_maps'])!=1 or int(mode['empty_maps'])!=0:f.append('MODE_UNRESOLVED_AT_5A')
    return f
pending=set()
def selftest():
    r=dict(interface_extraction_route='EXTRACT_EVIDENCE',vhh_identity_status='VHH_SUPPORTED',antigen_identity_status='PASS_ANTIGEN_IDENTITY',assembly_membership_confirmed='TRUE',assembly_status='PASS_SHARED_ASSEMBLY',contact_evidence_status='OBSERVED_CONTACT_6A',structural_qc_status='STRUCTURAL_PASS_PROVISIONAL');s=[dict(identity_next_stage_route='PRIMARY_STRUCTURAL_QC',partner_linkage_status='LINKED_PARTNER_CANDIDATE',v3_source_record_id='s')];m=dict(distinct_positive_maps='1',empty_maps='0');assert not gates(r,s,False,False,m);assert 'STRUCTURAL_QC_REVIEW' in gates(dict(r,structural_qc_status='STRUCTURAL_REVIEW'),s,False,False,m);assert 'STRUCTURAL_QC_REVIEW' in gates(dict(r,structural_qc_status='HOLD_NO_VALID_CA'),s,False,False,m);assert 'CONTACT_DISAGREEMENT' in gates(r,s,True,False,m);assert 'MODE_UNRESOLVED_AT_5A' in gates(r,s,False,False,None);print('SELF_TEST_PASS')
def main():
    selftest();o=Path(os.environ['V3'])/'outputs';a=o/'06r_label_policy_refinement/run_20261207T144429_338662';c=o/'06_completion/run_20261204T174950_2398926';e=o/'04_biological_partner_validation/04e_integrated_partner_adjudication/run_20261204T150621_2296164';s=a/'refinement_summary.json';req(sha(s)=='2ee831df83ce2dae5f9fed754c0049449bd84f8cc9cdf557911241f1ab64986c','summary mismatch');prior=json.loads(s.read_text());pins={Path(p):h for p,h in prior['input_hashes'].items()};pins.update({a/n:h for n,h in prior['output_hashes'].items()});pins[s]=sha(s)
    source=o/'04_biological_partner_validation/04a_source_domain_partner_linkage/source_partner_candidate_registry.csv';pins[source]='1d63e3023e7010407e83629dfa986af12ce3742b5c689db6476ba12185189363'
    for p,h in pins.items():req(sha(p)==h,'hash mismatch '+str(p))
    pairs=index(e/'biological_partner_registry.csv',key);groups=index(e/'interface_extraction_candidates.csv',lambda r:r['interface_group_id']);bad=set(index(a/'pair_contact_disagreement.csv',key));held={key(r) for r in rows(c/'hold_registry.csv')};modes=index(c/'binding_mode_registry.csv',lambda r:(key(r),float(r['cutoff_A'])));ev=index(c/'instance_recalculation.csv',ik);sources=defaultdict(list)
    for r in rows(source):
        if key(r) in pairs:sources[key(r)].append(r)
    for r in rows(c/'source_mapping_recovery.csv.gz'):pending.add(r['source_id'])
    req((len(pairs),len(groups),len(bad),len(ev))==(4701,5072,67,6111),'cardinality')
    reasons={p:gates(r,sources[p],p in bad,p in held,modes.get((p,5.0))) for p,r in pairs.items()};bygroup=defaultdict(Counter);total=old=0;seen=set();root=o/'07_final_adjudication';root.mkdir(exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.partial_',dir=root))
    # First pass: count usable labels per group and side, requiring a CA for structural model supervision.
    for p,rr in itertools.groupby(rows(a/'refined_label_candidates.csv.gz'),key):
        req(p not in seen and p in pairs,'pair order');seen.add(p);local=set()
        for r in rr:
            g=r['interface_group_id'];cut=float(r['cutoff_A']);side=r['side'];k=(g,cut,side,r['label_seq_id']);req(k not in local and key(groups[g])==p,'label key');local.add(k);total+=1;old+=int(r['coordinate_evidence_mask']);req(cut in (4,4.5,5,6) and side in ('NB','AG'),'label schema')
            if cut==5 and r['structure_ca_mask']=='1' and r['observed_candidate_mask']=='1':bygroup[g][side,r['candidate_label']]+=1
    req((total,old,len(seen))==(11115252,3095806,4682),'label coverage')
    # Multiple numerical groups are not automatically independent examples. Hold rather than guess.
    gr={};counts=Counter();accepted=set()
    for g,r in groups.items():
        p=key(r);f=list(reasons[p]);
        if int(pairs[p]['interface_group_count'])!=1:f.append('MULTIPLE_NUMERICAL_GROUPS')
        if ev[ik(r)]['short_distance_lt_2A']=='1':f.append('SHORT_DISTANCE_REVIEW')
        if not all(bygroup[g][side,y]>0 for side in ('NB','AG') for y in ('0','1')):f.append('INSUFFICIENT_BOTH_CLASS_CA_LABELS')
        gr[g]=f
        if not f:accepted.add(g)
        counts.update(set(f))
    def write(name,fields,data):
        with open(tmp/name,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
    def group_row(g,r):return dict(r,adjudication_status='OPERATIONAL_CANDIDATE' if g in accepted else 'HOLD',hold_reasons='|'.join(gr[g]),training_eligible='FALSE',nb_positive=bygroup[g]['NB','1'],nb_negative=bygroup[g]['NB','0'],ag_positive=bygroup[g]['AG','1'],ag_negative=bygroup[g]['AG','0'])
    groups_by_pair=defaultdict(list)
    for g,r in groups.items():groups_by_pair[key(r)].append(g)
    gg=[group_row(g,r) for g,r in groups.items()];write('final_interface_registry.csv',list(gg[0]),gg);ap={key(groups[g]) for g in accepted};pp=[dict(r,adjudication_status='OPERATIONAL_CANDIDATE' if p in ap else 'HOLD',hold_reasons='|'.join(sorted(set(reasons[p])|{z for g in groups_by_pair[p] for z in gr[g]})),training_eligible='FALSE') for p,r in pairs.items()];write('final_pair_adjudication.csv',list(pp[0]),pp);write('exclusion_and_hold_registry.csv',list(pp[0]),[r for r in pp if key(r) not in ap]);write('final_training_eligibility.csv',['physical_pair_candidate_id','adjudication_status','training_eligible'],[{k:r[k] for k in ('physical_pair_candidate_id','adjudication_status','training_eligible')} for r in pp]);stats=Counter();n=0
    with gzip.open(tmp/'final_residue_labels.csv.gz','wt',newline='') as f:
        w=None
        for r in rows(a/'refined_label_candidates.csv.gz'):
            ok=r['interface_group_id'] in accepted and r['structure_ca_mask']=='1';strict=int(ok and r['strict_candidate_mask']=='1');obs=int(ok and r['observed_candidate_mask']=='1');extra=dict(operational_strict_mask=strict,operational_observed_mask=obs,primary_cutoff=int(float(r['cutoff_A'])==5),training_eligible='FALSE');rr=dict(r,**extra)
            if w is None:w=csv.DictWriter(f,fieldnames=list(rr));w.writeheader()
            w.writerow(rr);n+=1;stats[r['cutoff_A'],r['side'],r['refined_tier'],strict,obs]+=1
    req(n==total,'output coverage');write('adjudicated_label_distribution.csv',['cutoff_A','side','tier','strict_mask','observed_mask','count'],[dict(zip(('cutoff_A','side','tier','strict_mask','observed_mask','count'),(*k,v))) for k,v in sorted(stats.items())]);
    for name in ('source_mapping_recovery.csv.gz','source_linkage_hold_registry.csv','interface_extraction_deferred.csv'):shutil.copyfile(c/name,tmp/name)
    for p,h in pins.items():req(sha(p)==h,'input changed '+str(p))
    report=dict(stage='V3-07_OPERATIONAL_ADJUDICATION',pairs=len(pairs),groups=len(groups),rows=n,operational_candidate_pairs=len(ap),operational_candidate_groups=len(accepted),training_eligible_count=0,final_label_validation_pass=False,hold_reason_group_counts=counts,source_mapping_pending_ids=len(pending),structural_status_counts=Counter(r['structural_qc_status'] for r in pairs.values()),limitations=['Operational selection only; no independent biological or source annotation certification','All unresolved mapping candidates preserved; alternate supported source route allowed','Single numerical group and shared assembly required; conservative provisional policy','Conditional negatives describe observed atoms only','CA required for both supervision masks; strict and observed share candidate cohort','No split or leakage verification; training eligibility remains false'],input_hashes={str(p):h for p,h in pins.items()},output_hashes={p.name:sha(p) for p in tmp.iterdir()});(tmp/'final_adjudication_summary.json').write_text(json.dumps(report,indent=2));dest=root/('run_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid()));tmp.rename(dest);print('OUTPUT_DIR',dest);print('V3-07 OPERATIONAL ADJUDICATION COMPLETE')
if __name__=='__main__':
    if '--self-test' in sys.argv:selftest()
    else:main()
