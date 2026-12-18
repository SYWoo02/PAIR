#!/usr/bin/env python3
"""V3-06R: non-destructive observed-label policy comparison, not final approval."""
import csv,gzip,json,hashlib,os,time,itertools,tempfile,sys
from pathlib import Path
from collections import Counter,defaultdict
from contextlib import ExitStack

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with (gzip.open if str(p).endswith('.gz') else open)(p,'rt',newline='') as f:yield from csv.DictReader(f)
def require(x,msg):
    if not x:raise ValueError(msg)
def key(r):return tuple(r[k] for k in ('physical_pair_candidate_id','assembly_id','nb_instance_id','ag_instance_id'))
def classify(obs,status,own,other,agree,short,held):
    reasons=[]
    if not agree:reasons.append('PAIR_CONTACT_DISAGREEMENT')
    if short:reasons.append('GROUP_SHORT_DISTANCE')
    if held:reasons.append('PAIR_HOLD')
    if not own:reasons.append('OWN_HEAVY_INCOMPLETE')
    if not other:reasons.append('PARTNER_HEAVY_INCOMPLETE')
    if status=='UNKNOWN_MODE_OR_ALTLOC':reasons.append('MODE_OR_ALTLOC')
    if obs=='UNKNOWN_UNOBSERVED':reasons.append('UNOBSERVED')
    strict=int(agree and not short and status in ('ROBUST_POSITIVE_OBSERVED','COMPLETE_OBSERVED_NONCONTACT'))
    tier='UNKNOWN'
    if agree and not short and not held:
        if obs=='POSITIVE_OBSERVED' and status=='ROBUST_POSITIVE_OBSERVED':tier='ROBUST_OBSERVED_POSITIVE'
        elif obs=='NO_OBSERVED_CONTACT' and own:
            if status=='COMPLETE_OBSERVED_NONCONTACT' and other:tier='COMPLETE_OBSERVED_NEGATIVE'
            elif status=='UNKNOWN_INCOMPLETE_COORDINATES' and not other:tier='CONDITIONAL_OBSERVED_NEGATIVE'
    return strict,tier,reasons

def selftest():
    assert classify('NO_OBSERVED_CONTACT','UNKNOWN_INCOMPLETE_COORDINATES',True,False,True,False,False)[:2]==(0,'CONDITIONAL_OBSERVED_NEGATIVE')
    assert classify('NO_OBSERVED_CONTACT','UNKNOWN_MODE_OR_ALTLOC',True,False,True,False,False)[1]=='UNKNOWN'
    assert classify('POSITIVE_OBSERVED','ROBUST_POSITIVE_OBSERVED',False,False,True,False,False)[1]=='ROBUST_OBSERVED_POSITIVE'
    assert classify('NO_OBSERVED_CONTACT','UNKNOWN_INCOMPLETE_COORDINATES',False,False,True,False,False)[1]=='UNKNOWN'
    assert classify('NO_OBSERVED_CONTACT','COMPLETE_OBSERVED_NONCONTACT',True,True,False,False,False)[1]=='UNKNOWN'
    print('SELF_TEST_PASS')

def main():
    selftest();v=Path(os.environ['V3']);o=v/'outputs';src=o/'06_completion/run_20261204T174950_2398926';s=src/'completion_summary.json'
    require(sha(s)=='e5f3d95b5546546bf8a13ca19c9951e1bfc3f9b7919945a1648beabddab434b4','summary hash mismatch');prior=json.loads(s.read_text());require(prior['coverage_complete'],'incomplete input')
    pins={Path(p):h for p,h in prior['input_hashes'].items()};pins.update({src/n:h for n,h in prior['output_hashes'].items()});pins[s]=sha(s)
    for p,h in pins.items():require(sha(p)==h,'hash mismatch '+str(p))
    e=o/'04_biological_partner_validation/04e_integrated_partner_adjudication/run_20261204T150621_2296164';groups={r['interface_group_id']:key(r) for r in rows(e/'interface_extraction_candidates.csv')};ev={};bad=set();held={r['physical_pair_candidate_id'] for r in rows(src/'hold_registry.csv')}
    for r in rows(src/'instance_recalculation.csv'):
        k=key(r);require(k not in ev,'duplicate instance');ev[k]=r['short_distance_lt_2A']=='1'
        if r['status']!='PASS_STORED_TRANSFORM_RECALC':bad.add(k[0])
    require(len(ev)==6111 and len(groups)==5072,'instance/group cardinality')
    out=o/'06r_label_policy_refinement';out.mkdir(exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.partial_',dir=out));stats=Counter();reasons=Counter();overlap=Counter();pairs=defaultdict(Counter);seen=set();total=oldtotal=0
    qgroups=itertools.groupby(rows(src/'coordinate_completeness.csv.gz'),lambda r:r['physical_pair_candidate_id'])
    with ExitStack() as st:
        f=st.enter_context(gzip.open(tmp/'refined_label_candidates.csv.gz','wt',newline=''));w=None
        for p,rr in itertools.groupby(rows(src/'label_validity_masks.csv.gz'),lambda r:r['physical_pair_candidate_id']):
            require(p not in seen,'noncontiguous pair');seen.add(p);qp,qr=next(qgroups);require(qp==p,'quality order mismatch');quality={}
            for r in qr:
                k=(r['side'],r['label_seq_id']);require(k not in quality,'duplicate quality');quality[k]=r
            full={side:all(r['standard_heavy_complete']=='1' for (a,b),r in quality.items() if a==side) for side in ('NB','AG')};require({a for a,b in quality}=={'NB','AG'},'missing side')
            local=set()
            for r in rr:
                g=r['interface_group_id'];side=r['side'];q=r['label_seq_id'];cut=r['cutoff_A'];k=(g,side,q,cut);require(k not in local,'duplicate label');local.add(k);require(groups[g][0]==p,'group mismatch');z=quality[side,q];own=z['standard_heavy_complete']=='1';other=full['AG' if side=='NB' else 'NB'];obs=r['observed_label'];status=r['consensus_status'];old,tier,why=classify(obs,status,own,other,p not in bad,ev[groups[g]],p in held);require(old==int(r['coordinate_evidence_mask']),'old mask reconstruction mismatch '+str(k));total+=1;oldtotal+=old
                strict_candidate=int(tier in ('ROBUST_OBSERVED_POSITIVE','COMPLETE_OBSERVED_NEGATIVE'));observed_candidate=int(tier!='UNKNOWN');label='1' if tier=='ROBUST_OBSERVED_POSITIVE' else '0' if observed_candidate else ''
                extra={'refined_tier':tier,'candidate_label':label,'strict_candidate_mask':strict_candidate,'observed_candidate_mask':observed_candidate,'structure_ca_mask':z['ca_all_conformers'],'backbone_mask':z['backbone_complete'],'own_heavy_complete':int(own),'partner_heavy_complete':int(other),'reason_flags':'|'.join(why)}
                if w is None:w=csv.DictWriter(f,fieldnames=list(r)+list(extra));w.writeheader()
                w.writerow(dict(r,**extra));stats[cut,side,obs,tier,old]+=1;pairs[p][cut,side,tier]+=1
                if not old:
                    for reason in why:reasons[cut,side,reason]+=1
                    overlap[cut,side,'|'.join(why) or 'UNCLASSIFIED']+=1
            if len(seen)%250==0:print('PAIRS',len(seen),'ROWS',total,flush=True)
        require(next(qgroups,None) is None,'unused quality rows')
    require(total==11115252 and oldtotal==3095806 and len(seen)==4682,'coverage mismatch')
    def write(name,header,data):
        with open(tmp/name,'w',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(data)
    write('label_distribution.csv',['cutoff_A','side','observed_label','refined_tier','old_mask','count'],[(*k,n) for k,n in sorted(stats.items())]);write('mask_failure_reasons.csv',['cutoff_A','side','reason','count'],[(*k,n) for k,n in sorted(reasons.items())]);write('mask_failure_overlap.csv',['cutoff_A','side','reason_combination','count'],[(*k,n) for k,n in sorted(overlap.items())]);write('pair_label_counts.csv',['physical_pair_candidate_id','cutoff_A','side','tier','count'],[(p,*k,n) for p,c in sorted(pairs.items()) for k,n in sorted(c.items())]);write('pair_contact_disagreement.csv',['physical_pair_candidate_id'],[(p,) for p in sorted(bad)])
    summary={}
    for (cut,side,obs,tier,old),n in stats.items():
        a=summary.setdefault(cut,{}).setdefault(side,Counter());a['rows']+=n;a['old_mask']+=old*n;a[tier]+=n;a['observed_candidate_mask']+=n*(tier!='UNKNOWN')
    for p,h in pins.items():require(sha(p)==h,'input changed '+str(p))
    report={'stage':'V3-06R_POLICY_COMPARISON','rows':total,'old_mask':oldtotal,'disagreement_pairs':len(bad),'by_cutoff_side':summary,'training_eligible_count':0,'final_label_validation_pass':False,'limitations':['Conditional negatives are observed noncontacts, not certified biological negatives; no local distance bounds available','No new coordinate calculation; pair disagreement and group short-distance gates retained','Reason counts overlap and are not causal attribution; overlap table partitions failed rows','No source mapping or biological partner approval','No training mask changed'],'input_hashes':{str(p):h for p,h in pins.items()},'output_hashes':{p.name:sha(p) for p in tmp.iterdir()}}
    (tmp/'refinement_summary.json').write_text(json.dumps(report,indent=2));dest=out/('run_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid()));tmp.rename(dest);print('OUTPUT_DIR',dest);print('V3-06R COMPLETE; FINAL ADJUDICATION HOLD')
if __name__=='__main__':
    if '--self-test' in sys.argv:selftest()
    else:main()
