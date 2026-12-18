#!/usr/bin/env python3
"""Consolidate existing evidence, without coordinate recalculation or biological certification."""
import csv,gzip,json,hashlib,os,time,tempfile,sys,shutil
from pathlib import Path
from collections import Counter,defaultdict

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def req(ok,msg):
    if not ok:raise ValueError(msg)
def rows(p):
    with (gzip.open if str(p).endswith('.gz') else open)(p,'rt',newline='') as f:yield from csv.DictReader(f)
def idx(p,k):
    d={}
    for r in rows(p):
        v=r[k];req(v not in d,'duplicate '+v);d[v]=r
    return d
P='physical_pair_candidate_id';G='interface_group_id'
def flags(r):return set(filter(None,r['hold_reasons'].split('|')))
def decide(r,linked,counts):
    f=flags(r);hard=f-{'STRUCTURAL_QC_REVIEW','MULTIPLE_NUMERICAL_GROUPS','NO_SUPPORTED_SOURCE_ROUTE','INSUFFICIENT_BOTH_CLASS_CA_LABELS'}
    if r['structural_qc_status'] not in {'STRUCTURAL_REVIEW','STRUCTURAL_PASS_PROVISIONAL'}:hard.add('STRUCTURE_STATUS_HOLD')
    if not linked:hard.add('NO_LINKED_NONPENDING_SOURCE')
    if not all(counts[s,y]>0 for s in ('NB','AG') for y in ('0','1')):hard.add('INSUFFICIENT_BOTH_CLASS_LABELS')
    if not all(counts[s,'CA']>0 for s in ('NB','AG')):hard.add('NO_CA_ON_PARTNER')
    return hard

def selftest():
    r=dict(hold_reasons='STRUCTURAL_QC_REVIEW|MULTIPLE_NUMERICAL_GROUPS|NO_SUPPORTED_SOURCE_ROUTE',structural_qc_status='STRUCTURAL_REVIEW');c=Counter({(s,y):1 for s in ('NB','AG') for y in ('0','1','CA')});assert not decide(r,True,c);assert decide(r,False,c);assert 'CONTACT_DISAGREEMENT' in decide(dict(r,hold_reasons='CONTACT_DISAGREEMENT'),True,c);assert decide(dict(r,structural_qc_status='HOLD_NO_VALID_CA'),True,c);print('SELF_TEST_PASS')
def main():
    selftest();o=Path(os.environ['V3'])/'outputs';b=o/'07_final_adjudication/run_20261207T151524_354818';a=o/'06r_label_policy_refinement/run_20261207T144429_338662';c=o/'06_completion/run_20261204T174950_2398926';s=b/'final_adjudication_summary.json';req(sha(s)=='d4144f133991ae10b9939e9854d86117ca8a0885d37952e269fc31bff37e23b1','wrong V3-07 summary');prior=json.loads(s.read_text());pins={Path(p):h for p,h in prior['input_hashes'].items()};pins.update({b/n:h for n,h in prior['output_hashes'].items()});pins[s]=sha(s)
    for p,h in pins.items():req(sha(p)==h,'hash mismatch '+str(p))
    pairs=idx(b/'final_pair_adjudication.csv',P);groups=idx(b/'final_interface_registry.csv',G);core={g for g,r in groups.items() if r['adjudication_status']=='OPERATIONAL_CANDIDATE'};req((len(pairs),len(groups),len(core))==(4701,5072,966),'cardinality');pending={r['source_id'] for r in rows(c/'source_mapping_recovery.csv.gz')};linked=set();source=o/'04_biological_partner_validation/04a_source_domain_partner_linkage/source_partner_candidate_registry.csv'
    for r in rows(source):
        if r['partner_linkage_status']=='LINKED_PARTNER_CANDIDATE' and r['v3_source_record_id'] not in pending:linked.add(r[P])
    modes={(r[P],float(r['cutoff_A'])):r for r in rows(c/'binding_mode_registry.csv')};counts=defaultdict(Counter);n=0;seen=set();local=set();last=None
    for r in rows(a/'refined_label_candidates.csv.gz'):
        p=r[P];g=r[G];req(groups[g][P]==p,'pair/group mismatch');k=(g,r['cutoff_A'],r['side'],r['label_seq_id']);
        if p!=last:req(p not in seen,'noncontiguous pair');seen.add(p);local=set();last=p
        req(k not in local,'duplicate label');local.add(k);n+=1
        if float(r['cutoff_A'])==5:
            if r['structure_ca_mask']=='1':counts[g][r['side'],'CA']+=1
            if r['observed_candidate_mask']=='1':counts[g][r['side'],r['candidate_label']]+=1
    req(n==11115252 and len(seen)==4682,'label coverage');hard={};by=defaultdict(list)
    for g,r in groups.items():
        p=r[P];rr=dict(pairs[p],hold_reasons=r['hold_reasons']);f=decide(rr,p in linked,counts[g]);m=modes.get((p,5.0));
        if not m or int(m['distinct_positive_maps'])!=1 or int(m['empty_maps'])!=0:f.add('MODE_UNRESOLVED_AT_5A')
        hard[g]=f
        if not f:by[p].append(g)
    selected=set()
    for p,gg in by.items():selected.add(min(gg,key=lambda g:(g not in core,-sum(counts[g].values()),g)))
    req(core<=selected,'core retention failed');req(len(selected)==len({groups[g][P] for g in selected}),'duplicate selected pair');root=o/'07f_final_eligibility';root.mkdir(exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.partial_',dir=root));stats=Counter();reasons=Counter();ap={groups[g][P] for g in selected}
    def write(name,data):
        with open(tmp/name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    gg=[]
    for g,r in groups.items():
        status='CANDIDATE' if g in selected else 'REDUNDANT_5A_MAP' if not hard[g] else 'HOLD';reasons.update(hard[g]);gg.append(dict(r,final_status=status,high_confidence=int(g in core),final_hold_reasons='|'.join(sorted(hard[g])),training_eligible='FALSE'))
    write('final_interface_registry.csv',gg);pp=[dict(r,final_status='CANDIDATE' if p in ap else 'HOLD',high_confidence=int(any(groups[g][P]==p for g in core)),training_eligible='FALSE') for p,r in pairs.items()];write('final_pair_registry.csv',pp);write('hold_registry.csv',[r for r in pp if r['final_status']=='HOLD'])
    n2=0
    with gzip.open(tmp/'final_residue_labels.csv.gz','wt',newline='') as f:
        w=None
        for r in rows(a/'refined_label_candidates.csv.gz'):
            ok=r[G] in selected;st=int(ok and r['strict_candidate_mask']=='1');ob=int(ok and r['observed_candidate_mask']=='1');ca=int(r['structure_ca_mask']);req(st<=ob,'mask nesting');rr=dict(r,final_strict_mask=st,final_observed_mask=ob,final_structure_strict_mask=st*ca,final_structure_observed_mask=ob*ca,high_confidence=int(r[G] in core),training_eligible='FALSE');
            if w is None:w=csv.DictWriter(f,fieldnames=list(rr));w.writeheader()
            w.writerow(rr);n2+=1;stats[r['cutoff_A'],r['side'],r['refined_tier'],st,ob,ca]+=1
    req(n2==n,'output coverage');write('label_distribution.csv',[dict(zip(('cutoff_A','side','tier','strict_mask','observed_mask','ca_mask','count'),(*k,v))) for k,v in sorted(stats.items())]);
    for name in ('source_mapping_recovery.csv.gz','source_linkage_hold_registry.csv','interface_extraction_deferred.csv'):shutil.copyfile(c/name,tmp/name)
    for p,h in pins.items():req(sha(p)==h,'input changed '+str(p))
    report=dict(stage='V3-07F',pairs=len(pairs),groups=len(groups),rows=n2,candidate_pairs=len(ap),core_retained=len(core),additional_pairs=len(ap)-len(core),hold_pairs=len(pairs)-len(ap),hold_reason_group_counts=dict(reasons),training_eligible_count=0,limitations=['Operational candidates only; no independent biological certification','Structural REVIEW retained with existing CA/backbone masks; local geometry defects not newly localized','Linked nonpending source replaces primary route requirement; VHH and antigen gates retained','Exact primary 5A contact map equivalence only; representative chosen by core then usable counts; not equivalence at other cutoffs','Multiple distinct modes, short distance and disagreement remain held','No leakage or split validation'],input_hashes={str(p):h for p,h in pins.items()},output_hashes={p.name:sha(p) for p in tmp.iterdir()});(tmp/'summary.json').write_text(json.dumps(report,indent=2));dest=root/('run_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid()));tmp.rename(dest);print('OUTPUT_DIR',dest);print('V3-07F COMPLETE')
if __name__=='__main__':
    if '--self-test' in sys.argv:selftest()
    else:main()
