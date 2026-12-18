#!/usr/bin/env python3
"""SAbDab2 residue identity audit against mmCIF _atom_site labels.

Non-destructive diagnostic. Default: 100 P1 instances. --scope all audits all 3391.
Requires gemmi; does not establish NB-AG pairing, assembly, or contact labels.
"""
import argparse
import csv
import json
import math
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import gemmi


def norm(s):
    return str(s or '').strip()


def present(s):
    return norm(s).lower() not in {'', '.', '?', 'nan', 'none', 'null', 'na'}


def seqid(s):
    try:
        return str(int(norm(s)))
    except (TypeError, ValueError):
        return None


def records(path):
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def save_csv(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def aa(comp):
    comp = norm(comp).upper()
    if not present(comp):
        return None
    # Only standard one-letter identities count as strict matches.
    entry = gemmi.find_tabulated_residue(comp)
    letter = entry.one_letter_code.upper() if entry else '?'
    return letter if len(letter) == 1 and letter in 'ACDEFGHIKLMNPQRSTVWY' else None


def aa_from_column(s):
    s = norm(s).upper()
    return s if len(s) == 1 and s in 'ACDEFGHIKLMNPQRSTVWY' else aa(s)


def atom_map(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    cat = block.get_mmcif_category('_atom_site.')
    if not cat or not cat.get('label_asym_id') or not cat.get('label_seq_id'):
        raise ValueError('_atom_site.label_asym_id/label_seq_id absent')
    count = len(cat['label_asym_id'])
    def col(name, default=''):
        v = cat.get(name)
        return v if v and len(v) == count else [default] * count
    chains, seqs, comps, elems = [col(k) for k in ('label_asym_id','label_seq_id','label_comp_id','type_symbol')]
    auths, models, occupancies = col('auth_asym_id'), col('pdbx_PDB_model_num','1'), col('occupancy','1')
    xx, yy, zz = col('Cartn_x'), col('Cartn_y'), col('Cartn_z')
    first_model = next((norm(x) for x in models if present(x)), '1')
    out = defaultdict(lambda: {'comp':set(), 'auth':set(), 'heavy':0,'finite_heavy':0})
    for i in range(count):
        if norm(models[i]) != first_model: continue
        chain, sid = norm(chains[i]), seqid(seqs[i])
        if not chain or sid is None: continue
        key = (chain,sid)
        entry = out[key]
        if present(comps[i]): entry['comp'].add(norm(comps[i]).upper())
        if present(auths[i]): entry['auth'].add(norm(auths[i]))
        try: occupancy = float(occupancies[i])
        except (ValueError, TypeError): occupancy = 0
        if not math.isfinite(occupancy) or occupancy <= 0: continue
        if norm(elems[i]).upper() in ('H','D'): continue
        entry['heavy'] += 1
        try:
            xyz = (float(xx[i]), float(yy[i]), float(zz[i]))
            if all(map(math.isfinite, xyz)): entry['finite_heavy'] += 1
        except (ValueError, TypeError): pass
    return out


def build_db(db, nbpath, agpath):
    db.execute('CREATE TABLE r (instance TEXT, side TEXT, chain TEXT, seq TEXT, auth TEXT, '
               'refaa TEXT, obsaa TEXT, vhaa TEXT)')
    for path, side in [(nbpath,'NB'),(agpath,'AG')]:
        batch=[]
        for row in records(path):
            if norm(row.get('mapping_status')) != 'MAPPED': continue
            batch.append((norm(row.get('instance')), side,
                norm(row.get('original_label_chain')), seqid(row.get('original_label_seq_id')),
                norm(row.get('original_auth_chain')),
                norm(row.get('original_reference_amino_acid')),
                norm(row.get('original_observed_amino_acid')),
                norm(row.get('vh_amino_acid')) if side == 'NB' else ''))
            if len(batch) >= 30000:
                db.executemany('INSERT INTO r VALUES (?,?,?,?,?,?,?,?)', batch); batch=[]
        if batch: db.executemany('INSERT INTO r VALUES (?,?,?,?,?,?,?,?)', batch)
    db.execute('CREATE INDEX by_instance ON r(instance)')
    db.commit()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('./data_curation'))
    p.add_argument('--scope', choices=['p1','all'], default='p1')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--max-examples', type=int, default=3000)
    args=p.parse_args()
    root=args.root
    base=root/'processed/sabdab2'
    tris={r['instance']:r for r in records(root/'reports/sabdab2/curation_triage/04_joint_qc_triage.csv')}
    instances=[r for r in records(base/'sabdab2_full_instance_mapping.csv') if
               args.scope=='all' or tris.get(r['instance'],{}).get('triage_priority','').startswith('P1_')]
    if args.limit: instances=instances[:args.limit]
    outdir=root/'reports/sabdab2/identity_qc'
    outdir.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='sabdab2_aa_') as tmp:
        db=sqlite3.connect(str(Path(tmp)/'residues.sqlite'))
        print('INDEXING MAPPED RESIDUES...', flush=True)
        build_db(db, base/'sabdab2_full_nanobody_residue_mapping.csv',
                      base/'sabdab2_full_antigen_residue_mapping.csv')
        summaries=[]; examples=[]; allissues=Counter()
        previous=None; amap=None; parseerr=''
        for n, inst in enumerate(instances,1):
            iid=norm(inst['instance']); source=norm(inst.get('source_structure_path'))
            path=Path(source) if present(source) else None
            if path is not None and not path.is_absolute(): path=root/path
            if path != previous:
                parseerr=''; amap=None
                try:
                    if not path or not path.is_file(): raise FileNotFoundError(str(path))
                    amap=atom_map(path)
                except Exception as exc: parseerr=f'{type(exc).__name__}: {exc}'[:300]
                previous=path
            counts=Counter(); issues=Counter()
            for side,chain,seq,auth,ref,obs,vh in db.execute('SELECT side,chain,seq,auth,refaa,obsaa,vhaa FROM r WHERE instance=?',(iid,)):
                counts[f'{side}_mapped']+=1
                if amap is None:
                    continue
                flags=[]
                entry=amap.get((chain,seq)) if chain and seq is not None else None
                if entry is None or entry['heavy']==0:
                    flags.append('MAPPED_NO_HEAVY_ATOM')
                else:
                    counts[f'{side}_heavy_present']+=1
                    if entry['finite_heavy']==0: flags.append('NONFINITE_ATOM_COORDINATES')
                    if present(auth) and entry['auth'] and auth not in entry['auth']: flags.append('AUTH_CHAIN_MISMATCH')
                    mm_aa={aa(x) for x in entry['comp']}
                    mm_aa.discard(None)
                    if len(mm_aa)>1: flags.append('MICROHETEROGENEITY')
                    if not mm_aa: flags.append('NONSTANDARD_OR_UNKNOWN_ATOM_IDENTITY')
                    for field, value in [('REFERENCE',ref),('OBSERVED',obs),('VH',vh)]:
                        # Empty observed/VH values are not identity mismatch.
                        if not present(value): continue
                        a=aa_from_column(value)
                        if a is None:
                            flags.append(f'{field}_NONCANONICAL_OR_UNKNOWN')
                        elif mm_aa and a not in mm_aa:
                            flags.append(f'{field}_AA_MISMATCH')
                    if mm_aa and not flags: counts[f'{side}_identity_checked']+=1
                for flag in set(flags): issues[f'{side}_{flag}']+=1; allissues[f'{side}_{flag}']+=1
                if flags and len(examples)<args.max_examples:
                    examples.append({'instance':iid,'pdb_id':norm(inst['pdb_id']), 'side':side,
                        'label_chain':chain,'label_seq_id':seq,'auth_chain_mapping':auth,
                        'reference_aa':ref,'observed_aa':obs,'vh_aa':vh,
                        'atom_comp_ids':';'.join(sorted(entry['comp'])) if entry else '',
                        'atom_auth_chains':';'.join(sorted(entry['auth'])) if entry else '',
                        'issues':';'.join(sorted(set(flags)))})
            summaries.append({'instance':iid,'pdb_id':norm(inst['pdb_id']),
                'triage_priority':tris.get(iid,{}).get('triage_priority',''),
                'structure_path':str(path) if path else '', 'parse_error':parseerr,
                'nb_mapped':counts['NB_mapped'],'ag_mapped':counts['AG_mapped'],
                'nb_heavy_present':counts['NB_heavy_present'],
                'ag_heavy_present':counts['AG_heavy_present'],
                'nb_identity_checked':counts['NB_identity_checked'],
                'ag_identity_checked':counts['AG_identity_checked'],
                'identity_status':'REVIEW' if issues or parseerr else 'CHECKED_NO_ISSUE',
                'issue_counts_json':json.dumps(dict(issues),ensure_ascii=False,sort_keys=True)})
            if n % 20==0 or n==len(instances): print(f'PROCESSED {n}/{len(instances)}',flush=True)
        db.close()
    save_csv(outdir/'05_residue_identity_instance_audit.csv',summaries,
             list(summaries[0]) if summaries else ['instance'])
    save_csv(outdir/'05_residue_identity_issue_examples.csv',examples,
             list(examples[0]) if examples else ['instance','pdb_id','side','label_chain','label_seq_id','issues'])
    summary={'scope':args.scope,'processed_instances':len(summaries),
         'identity_review_instances':sum(x['identity_status']=='REVIEW' for x in summaries),
         'issue_residue_counts':dict(allissues),
         'examples_stored':len(examples),
         'notes':['MAPPED rows only; UNOBSERVED deliberately not classified as negative',
             'atom_site first model only; comp_id microheterogeneity/modified residues require review',
             'No contacts or biological assembly validation; no exclusions decided',
             'Reference-versus-observed inconsistencies are diagnostic, not automatic errors']}
    (outdir/'05_residue_identity_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    for filename in ('05_residue_identity_instance_audit.csv', '05_residue_identity_issue_examples.csv',
                     '05_residue_identity_summary.json'):
        print('SAVED',outdir/filename)

if __name__=='__main__': main()
