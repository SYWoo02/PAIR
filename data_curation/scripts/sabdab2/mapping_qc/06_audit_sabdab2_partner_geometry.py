#!/usr/bin/env python3
"""Diagnostic NB–AG chain geometry audit for SAbDab2.

Only MAPPED residue keys are used. Reports heavy-atom nearest contacts at 5/8/10 Å,
not paratope/epitope labels or biological-partner validity. First model of atom_site.
Requires gemmi, scipy, numpy. Tested for syntax only; validate a small sample first.
"""
import argparse, csv, json, math, sqlite3, tempfile
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from scipy.spatial import cKDTree
import gemmi

def rows(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)

def clean(v): return str(v or '').strip()
def seqkey(v):
    try: return str(int(clean(v)))
    except (ValueError, TypeError): return None

def build_db(db, base):
    db.execute('CREATE TABLE mapped(instance TEXT, side TEXT, chain TEXT, seq TEXT)')
    buf=[]
    for side, fn in [('NB','sabdab2_full_nanobody_residue_mapping.csv'),('AG','sabdab2_full_antigen_residue_mapping.csv')]:
        for r in rows(base/fn):
            if clean(r.get('mapping_status')) != 'MAPPED': continue
            chain=clean(r.get('original_label_chain'))
            seq=seqkey(r.get('original_label_seq_id'))
            if not chain or seq is None: continue
            buf.append((clean(r['instance']),side,chain,seq))
            if len(buf)>=50000:
                db.executemany('INSERT INTO mapped VALUES (?,?,?,?)',buf); buf=[]
    if buf: db.executemany('INSERT INTO mapped VALUES (?,?,?,?)',buf)
    db.execute('CREATE INDEX mapped_by_instance ON mapped(instance)')
    db.commit()

def load_coords(path, needed):
    block=gemmi.cif.read_file(str(path)).sole_block()
    a=block.get_mmcif_category('_atom_site.')
    if not a: raise ValueError('missing _atom_site')
    required=['label_asym_id','label_seq_id','type_symbol','Cartn_x','Cartn_y','Cartn_z']
    missing=[v for v in required if v not in a]
    if missing: raise ValueError('missing atom_site fields: '+','.join(missing))
    n=len(a['label_asym_id'])
    models=a.get('pdbx_PDB_model_num',['1']*n)
    first_model=next((clean(v) for v in models if clean(v) not in ('','.','?')), '1')
    occ=a.get('occupancy',['1']*n)
    alt=a.get('label_alt_id',['.']*n)
    out=defaultdict(list)
    invalid=0
    for i in range(n):
        if clean(models[i]) != first_model: continue
        chain=clean(a['label_asym_id'][i]); seq=seqkey(a['label_seq_id'][i])
        if seq is None or (chain,seq) not in needed: continue
        if clean(a['type_symbol'][i]).upper() in ('H','D'): continue
        try:
            o=float(occ[i]); xyz=[float(a[k][i]) for k in ('Cartn_x','Cartn_y','Cartn_z')]
        except (ValueError,TypeError): invalid+=1; continue
        if o<=0 or not all(map(math.isfinite,xyz)): invalid+=1; continue
        # Avoid duplicate alternate-location atoms. Keep primary A or unlabelled.
        if clean(alt[i]) not in ('','.','?','A'): continue
        out[(chain,seq)].append(xyz)
    return {k: np.asarray(v,dtype=np.float64) for k,v in out.items()}, invalid

def flatten(residue_xyz, chain):
    pts=[]; residue_ids=[]
    for (c,seq), arr in residue_xyz.items():
        if c != chain: continue
        pts.extend(arr)
        residue_ids.extend([seq]*len(arr))
    return np.asarray(pts,dtype=np.float64).reshape((-1,3)), residue_ids

def evaluate_pair(residue_xyz, nb_chain, ag_chain):
    nb, ni=flatten(residue_xyz, nb_chain)
    ag, ai=flatten(residue_xyz, ag_chain)
    if not len(nb) or not len(ag): return None
    tree=cKDTree(ag)
    distances, nearest=tree.query(nb, k=1, workers=1)
    minimum=float(distances.min())
    out={'min_heavy_distance_A':round(minimum,3),
         'nb_residues_with_coordinates':len(set(ni)), 'ag_residues_with_coordinates':len(set(ai))}
    # Pair enumeration at 10 Å, and stratify by threshold; not a label export.
    nb_atom_idx=tree.query_ball_point(nb,10.0)
    pairs=set(); min_by_pair={}
    for i,js in enumerate(nb_atom_idx):
        for j in js:
            key=(ni[i],ai[j]); d=float(np.linalg.norm(nb[i]-ag[j]))
            if key not in min_by_pair or d < min_by_pair[key]: min_by_pair[key]=d
    for cutoff in (5,8,10):
        hits={p for p,d in min_by_pair.items() if d<=cutoff}
        out[f'residue_pairs_le_{cutoff}A']=len(hits)
        out[f'nb_contact_residues_le_{cutoff}A']=len({p[0] for p in hits})
        out[f'ag_contact_residues_le_{cutoff}A']=len({p[1] for p in hits})
    return out

def save_csv(path, data, cols):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore'); w.writeheader(); w.writerows(data)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('./data_curation'))
    p.add_argument('--limit',type=int,default=0)
    args=p.parse_args()
    base=args.root/'processed/sabdab2'
    report=args.root/'reports/sabdab2/partner_geometry_qc'; report.mkdir(parents=True,exist_ok=True)
    inputs=list(rows(base/'sabdab2_full_instance_mapping.csv'))
    if args.limit: inputs=inputs[:args.limit]
    summary=Counter(); output=[]
    fields=['instance','pdb_id','nb_chain','ag_chain','status','min_heavy_distance_A',
            'nb_residues_with_coordinates','ag_residues_with_coordinates']
    for cutoff in (5,8,10):
        fields += [f'residue_pairs_le_{cutoff}A',f'nb_contact_residues_le_{cutoff}A',f'ag_contact_residues_le_{cutoff}A']
    fields+=['detail']
    with tempfile.TemporaryDirectory(prefix='sabdab2_partner_qc_') as tmp:
        db=sqlite3.connect(str(Path(tmp)/'mapped.sqlite'))
        print('INDEXING MAPPED RESIDUES...',flush=True); build_db(db,base)
        cache_path=None; cache_res=None
        for idx,item in enumerate(inputs,1):
            inst=clean(item['instance']); pdb=clean(item.get('pdb_id'))
            matches=db.execute('SELECT DISTINCT side,chain,seq FROM mapped WHERE instance=?',(inst,)).fetchall()
            by_side={'NB':defaultdict(set),'AG':defaultdict(set)}
            for side,chain,seq in matches: by_side[side][chain].add(seq)
            nbc=sorted(by_side['NB']); agc=sorted(by_side['AG'])
            if not nbc or not agc:
                output.append(dict(instance=inst,pdb_id=pdb,status='MISSING_MAPPED_SIDE',detail=f'NB={len(nbc)}, AG={len(agc)}'))
                summary['MISSING_MAPPED_SIDE']+=1; continue
            raw=clean(item.get('source_structure_path')); path=Path(raw) if raw else None
            if path is not None and not path.is_absolute(): path=args.root/path
            if path is None or not path.is_file():
                output.append(dict(instance=inst,pdb_id=pdb,status='FILE_MISSING'))
                summary['FILE_MISSING']+=1; continue
            needed={(c,s) for side in by_side.values() for c,seqs in side.items() for s in seqs}
            # Do not reuse cached coordinates across different needed masks.
            try: coords,invalid=load_coords(path,needed)
            except Exception as e:
                output.append(dict(instance=inst,pdb_id=pdb,status='PARSE_FAILED',detail=str(e)[:300]))
                summary['PARSE_FAILED']+=1; continue
            for nc in nbc:
                for ac in agc:
                    d={'instance':inst,'pdb_id':pdb,'nb_chain':nc,'ag_chain':ac,'detail':f'invalid_atoms={invalid}'}
                    if nc==ac:
                        d['status']='SAME_CHAIN_MAPPING'; summary[d['status']]+=1
                    else:
                        result=evaluate_pair(coords,nc,ac)
                        if result is None:
                            d['status']='NO_COORDINATES_FOR_PAIR'; summary[d['status']]+=1
                        else:
                            d.update(result)
                            d['status']='CONTACT_LE_5A' if result['residue_pairs_le_5A'] else ('NEAR_5_TO_10A' if result['residue_pairs_le_10A'] else 'DISTANT_GT_10A')
                            summary[d['status']]+=1
                    output.append(d)
            if idx%100==0 or idx==len(inputs): print(f'PROCESSED {idx}/{len(inputs)}',flush=True)
    save_csv(report/'06_partner_geometry_pairs.csv',output,fields)
    obj={'processed_instances':len(inputs),'evaluated_chain_pair_rows':len(output),
         'status_counts':dict(summary),
         'limitations':['First model asymmetric-unit coordinates only: not a biological assembly test',
                        'Contact is geometric proximity, not proof of biological binding',
                        'Only MAPPED residue keys; missing/unobserved residues excluded from geometry, not labeled negative',
                        '5/8/10 Å counts are diagnostics, not downstream labels',
                        'Only altloc A/blank atoms and positive occupancy used',
                        'Possible duplicate interface observations from repeated structures require later deduplication']}
    with open(report/'06_partner_geometry_summary.json','w',encoding='utf-8') as f: json.dump(obj,f,indent=2,ensure_ascii=False)
    print(json.dumps(obj,indent=2,ensure_ascii=False))
    print('SAVED',report/'06_partner_geometry_pairs.csv')
    print('SAVED',report/'06_partner_geometry_summary.json')

if __name__=='__main__': main()
