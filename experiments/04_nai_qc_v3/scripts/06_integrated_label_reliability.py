#!/usr/bin/env python3
"""V3-06 evidence integration, conservative first pass; unresolved modules explicitly HOLD."""
import csv,gzip,json,hashlib,os,time,tempfile,shutil,itertools
from pathlib import Path
from collections import defaultdict,Counter
from contextlib import ExitStack

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',newline='',encoding='utf-8') as f:yield from csv.DictReader(f)
def require(ok,msg):
    if not ok:raise ValueError(msg)
def group(keys,edge):
    out=[];amb=0
    for k in keys:
        matches=[g for g in out if all(edge(k,j) for j in g)]
        if len(matches)==1:matches[0].append(k)
        else:out.append([k]);amb+=len(matches)>1
    return out,amb

def consensus(values):
    s=set(values)
    return next(iter(s)) if len(s)==1 else 'UNKNOWN_MODE_OR_OBSERVATION_DEPENDENT'

def selftest():
    assert group([0,2,1],lambda a,b:abs(a-b)<=1)[1]==1
    assert consensus(['POSITIVE_OBSERVED','NO_OBSERVED_CONTACT']).startswith('UNKNOWN')
    assert consensus(['UNKNOWN_UNOBSERVED'])=='UNKNOWN_UNOBSERVED'

def main():
    selftest();v=Path(os.environ['V3']).resolve(strict=True);o=v/'outputs';b=o/'04_biological_partner_validation';e=b/'04e_integrated_partner_adjudication/run_20261204T150621_2296164';d=b/'04d_physical_interaction_evidence/run_20261204T144226_2274626';f=o/'05_interface_extraction_characterization/run_20261204T160535_2313998';m=o/'02_chain_vhh_domain/02c_integrated_domain_mapping';i=m/'02a_04_integrated_evidence';s=f/'interface_extraction_summary.json'
    require(sha(s)=='e7cd797a8d2c8f8e9ca069892c8ff576bda27fd9f52619080d021cc6801fa79d','05 summary hash');summary=json.loads(s.read_text());pins={Path(p):h for p,h in summary['input_hashes'].items()};pins.update({f/n:h for n,h in summary['output_hashes'].items()});pins[s]=sha(s)
    extra=[i/'integrated_source_domain_registry.csv',i/'integrated_source_residue_mapping.csv.gz',m/'02a_03a_02_constrained_correspondence/conditional_residue_mapping.csv.gz',d/'residue_pair_contact_evidence.csv.gz']
    for p in extra:pins.setdefault(p,sha(p))
    for p,h in pins.items():require(sha(p)==h,f'hash mismatch {p}')
    out=o/'06_integrated_label_reliability';out.mkdir(exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.partial_',dir=out));counts=Counter();cut=(4.,4.5,5.,6.);fields=('label_4A','label_4p5A','label_5A','label_6A');pk=lambda r:r['physical_pair_candidate_id'];ik=lambda r:tuple(r[k] for k in ('physical_pair_candidate_id','assembly_id','nb_instance_id','ag_instance_id'))
    pairs={pk(r):r for r in rows(e/'biological_partner_registry.csv')};members=defaultdict(list);contacts=defaultdict(dict);comparisons=defaultdict(dict);gids=defaultdict(list)
    for r in rows(e/'interface_equivalence_registry.csv.gz'):members[pk(r)].append(ik(r))
    for r in rows(d/'residue_pair_contact_evidence.csv.gz'):contacts[ik(r)][r['nb_label_seq_id'],r['ag_label_seq_id']]=float(r['minimum_distance_A'])
    for r in rows(e/'interface_pairwise_comparisons.csv.gz'):
        a,b=tuple(json.loads(r['instance_a_json'])),tuple(json.loads(r['instance_b_json']));comparisons[pk(r)][tuple(sorted((a,b)))]=max(float(r[k]) for k in ('relative_rotation_max_abs','relative_translation_norm_A','common_contact_max_delta_A'))
    for r in rows(e/'interface_extraction_candidates.csv'):gids[pk(r)].append(r['interface_group_id'])
    require(len(pairs)==4701 and sum(map(len,members.values()))==6111 and sum(map(len,gids.values()))==5072,'cardinality')
    maps=defaultdict(set)
    for r in rows(f/'residue_pair_contacts.csv.gz'):maps[r['interface_group_id']].add((r['nb_label_seq_id'],r['ag_label_seq_id'],float(r['minimum_distance_A'])))
    with ExitStack() as st:
        def writer(name,cols):
            p=tmp/name;h=st.enter_context((gzip.open if p.suffix=='.gz' else open)(p,'wt',newline='',encoding='utf-8'));w=csv.DictWriter(h,fieldnames=cols.split());w.writeheader();return w
        a=writer('equivalence_verification_registry.csv','physical_pair_candidate_id tolerance forward_groups reverse_groups forward_ambiguous reverse_ambiguous partition_order_dependent status')
        for p,ks in members.items():
            for t in (1e-6,1e-5,1e-4,1e-3,1e-2):
                def edge(x,y):return comparisons[p][tuple(sorted((x,y)))]<=t and contacts[x].keys()==contacts[y].keys()
                x,u=group(sorted(ks),edge);y,w=group(sorted(ks,reverse=True),edge);dep={frozenset(z) for z in x}!={frozenset(z) for z in y};a.writerow(dict(physical_pair_candidate_id=p,tolerance=t,forward_groups=len(x),reverse_groups=len(y),forward_ambiguous=u,reverse_ambiguous=w,partition_order_dependent=dep,status='HOLD_INDEPENDENT_TRANSFORM_RECALCULATION'));counts['order_dependent_sweeps']+=dep
        b=writer('binding_mode_registry.csv','physical_pair_candidate_id cutoff_A group_count distinct_positive_maps empty_groups status')
        for p in pairs:
            for t in cut:
                mm=[frozenset((x,y) for x,y,z in maps[g] if z<=t) for g in gids[p]];n=len(set(mm)-{frozenset()});b.writerow(dict(physical_pair_candidate_id=p,cutoff_A=t,group_count=len(mm),distinct_positive_maps=n,empty_groups=sum(not x for x in mm),status='HOLD_BIOLOGICAL_MODE_UNRESOLVED'))
        sr=writer('source_label_reconciliation.csv.gz','v3_source_record_id physical_domain_id source_sequence_index label_seq_id status training_eligible')
        integrated=defaultdict(set)
        for r in rows(extra[1]):integrated[r['v3_source_record_id'],r['source_sequence_index']].add((r['physical_domain_id'],r['label_seq_id']))
        for r in rows(extra[2]):
            k=r['v3_source_record_id'],r['source_sequence_index'];q=r['physical_domain_id'],r['label_seq_id'];status='MATCH_EXISTING' if integrated[k]=={q} else 'HOLD_CONFLICT' if integrated[k] else 'HOLD_MISSING_CONDITIONAL_MAPPING';sr.writerow(dict(v3_source_record_id=k[0],physical_domain_id=q[0],source_sequence_index=k[1],label_seq_id=q[1],status=status,training_eligible='FALSE'));counts[status]+=1
        # Consensus over representative groups only, not independent biological modes.
        states=defaultdict(lambda:[set() for _ in cut]);seen=Counter()
        for r in rows(f/'residue_label_candidates.csv.gz'):
            k=pk(r),r['side'],r['label_seq_id'];seen[k]+=1
            for j,field in enumerate(fields):states[k][j].add(r[field])
        w=writer('residue_label_reliability.csv.gz','interface_group_id physical_pair_candidate_id side label_seq_id cutoff_A observed_label representative_consensus observed_heavy_atom sequence_mask structure_mask label_validity_mask uncertainty_mask coordinate_status altloc_status local_qc_status training_eligible')
        for r in rows(f/'residue_label_candidates.csv.gz'):
            k=pk(r),r['side'],r['label_seq_id'];require(seen[k]==len(gids[k[0]]),'representative coverage');counts['residue_rows']+=1
            for j,t in enumerate(cut):
                w.writerow(dict(interface_group_id=r['interface_group_id'],physical_pair_candidate_id=k[0],side=k[1],label_seq_id=k[2],cutoff_A=t,observed_label=r[fields[j]],representative_consensus=consensus(states[k][j]),observed_heavy_atom=r['observed_heavy_atom'],sequence_mask=int(r['aa'] in 'ACDEFGHIKLMNPQRSTVWY' and len(r['aa'])==1),structure_mask='',label_validity_mask=0,uncertainty_mask=1,coordinate_status='HOLD_ATOM_COMPLETENESS',altloc_status='HOLD_ALTLOC_RECALCULATION',local_qc_status='HOLD_LOCAL_QC',training_eligible='FALSE'))
    require(counts['residue_rows']==2778813,'residue cardinality');require(all(sha(p)==h for p,h in pins.items()),'input changed')
    shutil.copyfile(f/'source_linkage_hold_registry.csv',tmp/'source_linkage_hold_registry.csv');shutil.copyfile(f/'interface_extraction_deferred.csv',tmp/'interface_extraction_deferred.csv')
    report=dict(stage='V3-06_FIRST_PASS',counts=dict(counts),training_eligible_count=0,final_label_validation_pass=False,limitations=['06A stored comparisons only','06B representative contact maps only; biological partner unresolved','06C/D/E not implemented; explicit HOLD','06F conditional mapping discrepancy only; no annotation validation','06G no approved labels'],input_hashes={str(p):h for p,h in pins.items()},output_hashes={p.name:sha(p) for p in tmp.iterdir()});(tmp/'label_reliability_summary.json').write_text(json.dumps(report,indent=2));dest=out/('run_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid()));tmp.rename(dest);print('OUTPUT_DIR',dest);print('V3-06 FIRST PASS COMPLETE; FINAL LABEL VALIDATION HOLD')
if __name__=='__main__':
    import sys
    if '--self-test' in sys.argv:selftest();print('SELF_TEST_PASS')
    else:main()
