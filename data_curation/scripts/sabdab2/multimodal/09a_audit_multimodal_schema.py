#!/usr/bin/env python3
"""PAIR-3D Step 9-A: SAbDab2 multimodal schema / join-cardinality audit.

Read-only. No contact/paratope/epitope labels or embeddings are generated.
Only Python standard library required. Large antigen residue CSV is streamed.

Join policy:
 - instance metadata: instance (verify instance->pdb_id)
 - partner pair: instance,pdb_id,nb_label_chain,ag_label_chain
 - NB sequence residue: instance,vh_sequence_index (8-C)
 - AG structure residue: instance,original_label_chain,original_label_seq_id
   (original_entity_id retained; do not equate label_seq_id to ESM-C position yet)
 - Antigen tokens are aliases, not necessarily distinct biological chains.
"""
import argparse, csv, json, sqlite3, tempfile, os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REQUIRED = {
    'instance': ['instance','pdb_id','source_structure_path','nanobody_mapping_status','antigen_mapping_status'],
    'pair': ['instance','pdb_id','nb_label_chain','ag_label_chain','partner_qc_status'],
    'nb': ['instance','pdb_id','vh_sequence_index','vh_amino_acid','original_label_chain',
           'original_label_seq_id','structure_mapping_status','imgt_assignment_status'],
    'ag': ['instance','pdb_id','antigen_token','original_label_chain','original_label_seq_id',
           'original_entity_id','original_reference_amino_acid','original_observed_amino_acid','mapping_status'],
    'token': ['instance','pdb_id','antigen_token','resolution_status','original_label_chain'],
}



# PAIR-3D: transparent CSV / CSV.GZ input support.
def _pair3d_resolve_input(path):
    from pathlib import Path
    path = Path(path)
    if path.is_file():
        return path
    gz = Path(str(path) + ".gz")
    if gz.is_file():
        return gz
    raise FileNotFoundError(path)


def _pair3d_exists(path):
    from pathlib import Path
    path = Path(path)
    return path.is_file() or Path(str(path) + ".gz").is_file()


def _pair3d_open_csv(path, *args, **kwargs):
    import gzip

    path = _pair3d_resolve_input(path)
    mode = args[0] if args else kwargs.pop("mode", "r")
    rest = args[1:] if args else ()

    if path.suffix == ".gz":
        if "b" not in mode and "t" not in mode:
            mode += "t"
        return gzip.open(path, mode, *rest, **kwargs)

    return path.open(mode, *rest, **kwargs)



def reader(path, required):
    if not _pair3d_exists(path):
        raise FileNotFoundError(f'Input missing: {path}')
    f=_pair3d_open_csv(path, 'r',encoding='utf-8-sig',newline='')
    r=csv.DictReader(f)
    missing=set(required)-set(r.fieldnames or [])
    if missing:
        f.close();raise ValueError(f'Missing columns in {path}: {sorted(missing)}')
    return f,r


def clean(v): return (v or '').strip()


def write_csv(path, rows, columns):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path)
    ap.add_argument('--progress-every',type=int,default=500000)
    a=ap.parse_args(); root=a.root
    paths={
        'instance':root/'processed/sabdab2/sabdab2_full_instance_mapping.csv',
        'pair':root/'reports/sabdab2/partner_assembly_qc/step7d/07d_partner_qc_pair_manifest.csv',
        'nb':root/'reports/sabdab2/cdr_qc/step8c/08c_imgt_structure_residue_mapping.csv',
        'ag':root/'processed/sabdab2/sabdab2_full_antigen_residue_mapping.csv',
        'token':root/'reports/sabdab2/sabdab2_full_antigen_token_audit.csv',
    }
    out=a.output_dir or root/'reports/sabdab2/multimodal_qc/step9a'
    out.mkdir(parents=True,exist_ok=True)
    issue=Counter(); counts=Counter(); examples=defaultdict(list)
    def flag(kind, detail):
        issue[kind]+=1
        if len(examples[kind])<5: examples[kind].append(detail)

    instances={}
    f,r=reader(paths['instance'], REQUIRED['instance'])
    with f:
        for row in r:
            iid=clean(row['instance']); pdb=clean(row['pdb_id']).lower()
            counts['instance_rows']+=1
            if not iid or not pdb: flag('INSTANCE_EMPTY_KEY',{'instance':iid,'pdb_id':pdb})
            if iid in instances: flag('DUPLICATE_INSTANCE',{'instance':iid})
            instances[iid]={'pdb_id':pdb,'structure_path':clean(row['source_structure_path']),
                            'nb_mapping_status':clean(row['nanobody_mapping_status']),
                            'ag_mapping_status':clean(row['antigen_mapping_status'])}
    pairs=set(); pair_ag=set(); pair_instances=Counter(); ag_to_nb=defaultdict(set)
    pair_status=Counter()
    f,r=reader(paths['pair'],REQUIRED['pair'])
    with f:
        for row in r:
            iid,pdb,nb,ag=(clean(row[c]) for c in ('instance','pdb_id','nb_label_chain','ag_label_chain'))
            pdb=pdb.lower(); k=(iid,pdb,nb,ag);counts['pair_rows']+=1
            if k in pairs:flag('DUPLICATE_PAIR_KEY',{'key':k})
            pairs.add(k);pair_instances[iid]+=1
            if ag:pair_ag.add((iid,ag));ag_to_nb[(iid,ag)].add(nb)
            if iid not in instances:flag('PAIR_ORPHAN_INSTANCE',{'key':k})
            elif instances[iid]['pdb_id']!=pdb:flag('PAIR_PDB_MISMATCH',{'key':k})
            if not nb or not ag:counts['pair_missing_chain_key']+=1
            pair_status[clean(row['partner_qc_status'])]+=1

    nb_index=set(); nb_chain=defaultdict(set); nb_per_instance=Counter(); nb_status=Counter()
    f,r=reader(paths['nb'],REQUIRED['nb'])
    with f:
        for row in r:
            iid=clean(row['instance']); ix=clean(row['vh_sequence_index']); pdb=clean(row['pdb_id']).lower()
            k=(iid,ix);counts['nb_residue_rows']+=1;nb_per_instance[iid]+=1
            if k in nb_index:flag('DUPLICATE_NB_SEQUENCE_KEY',{'key':k})
            nb_index.add(k)
            if iid not in instances:flag('NB_ORPHAN_INSTANCE',{'instance':iid})
            elif instances[iid]['pdb_id']!=pdb:flag('NB_PDB_MISMATCH',{'instance':iid,'pdb_id':pdb})
            chain=clean(row['original_label_chain'])
            if chain:nb_chain[iid].add(chain)
            nb_status[clean(row['structure_mapping_status'])]+=1
            if clean(row['imgt_assignment_status'])=='ASSIGNED':counts['nb_imgt_assigned']+=1

    # Token metadata: multiple tokens may resolve to same protein chain. Preserve token provenance.
    token_chains=defaultdict(set); token_per_instance=Counter(); token_status=Counter()
    f,r=reader(paths['token'],REQUIRED['token'])
    with f:
        for row in r:
            iid=clean(row['instance']);token=clean(row['antigen_token']);chain=clean(row['original_label_chain'])
            token_per_instance[iid]+=1;counts['antigen_token_rows']+=1
            token_status[clean(row['resolution_status'])]+=1
            if chain:token_chains[iid].add(chain)
            if iid not in instances:flag('TOKEN_ORPHAN_INSTANCE',{'instance':iid,'token':token})

    # Stream large antigen mapping, only retain per-chain summaries and residue-key fingerprints.
    ag_by_chain=defaultdict(lambda: {'rows':0,'mapped':0,'unobserved':0,'noncanonical':0,
                                     'missing_seq_key':0,'aa_disagreements':0,'entities':set(),
                                     'tokens':set(),'seqids':set(),'duplicate_rows':0})
    # Key includes token because separate antigen tokens can legitimately target same chain.
    # Disk-backed index prevents memory blowup across >2 million antigen rows.
    tmp_db=tempfile.NamedTemporaryFile(prefix='pair3d_09a_',suffix='.sqlite',delete=False)
    tmp_db_path=tmp_db.name;tmp_db.close()
    conn=sqlite3.connect(tmp_db_path)
    conn.execute('CREATE TABLE seen (instance TEXT, token TEXT, chain TEXT, seq TEXT, PRIMARY KEY(instance,token,chain,seq)) WITHOUT ROWID')
    ag_status=Counter(); ag_instances=set()
    f,r=reader(paths['ag'],REQUIRED['ag'])
    with f:
        for row in r:
            counts['ag_residue_rows']+=1
            if a.progress_every>0 and counts['ag_residue_rows']%a.progress_every==0:
                print(f"ANTIGEN ROWS {counts['ag_residue_rows']:,}",flush=True)
            iid=clean(row['instance']);pdb=clean(row['pdb_id']).lower();chain=clean(row['original_label_chain'])
            seq=clean(row['original_label_seq_id']);entity=clean(row['original_entity_id'])
            token=clean(row['antigen_token']);status=clean(row['mapping_status'])
            ag_instances.add(iid);ag_status[status]+=1
            if iid not in instances:flag('AG_ORPHAN_INSTANCE',{'instance':iid})
            elif instances[iid]['pdb_id']!=pdb:flag('AG_PDB_MISMATCH',{'instance':iid,'pdb_id':pdb})
            if not chain:
                counts['ag_rows_missing_chain']+=1;continue
            c=ag_by_chain[(iid,chain)];c['rows']+=1;c['tokens'].add(token)
            if entity:c['entities'].add(entity)
            if status=='MAPPED':c['mapped']+=1
            if status=='UNOBSERVED':c['unobserved']+=1
            if status=='NONCANONICAL_REFERENCE':c['noncanonical']+=1
            if not seq:
                c['missing_seq_key']+=1
                if status=='MAPPED':flag('AG_MAPPED_MISSING_SEQ_KEY',{'instance':iid,'chain':chain,'token':token})
            else:
                c['seqids'].add(seq)
                kt=(iid,token,chain,seq)
                try:
                    conn.execute('INSERT INTO seen VALUES (?,?,?,?)',kt)
                except sqlite3.IntegrityError:
                    c['duplicate_rows']+=1
                    if c['duplicate_rows']<=2:flag('AG_DUPLICATE_WITHIN_TOKEN',{'instance':iid,'token':token,'chain':chain,'seq':seq})
            ref=clean(row['original_reference_amino_acid']).upper();obs=clean(row['original_observed_amino_acid']).upper()
            # Ref/obs may differ for biological reasons; report, do not overwrite or exclude.
            if ref and obs and ref!=obs:c['aa_disagreements']+=1

    conn.close();os.unlink(tmp_db_path)
    ag_rows=[];missing_ag_pair=0;not_in_pair=0
    for (iid,chain),c in sorted(ag_by_chain.items()):
        is_pair=(iid,chain) in pair_ag
        if not is_pair:not_in_pair+=1
        entities=sorted(c['entities']);tokens=sorted(c['tokens'])
        ag_rows.append({
          'instance':iid,'pdb_id':instances.get(iid,{}).get('pdb_id',''),
          'ag_label_chain':chain,'in_partner_pair_manifest':str(is_pair),
          'partner_pair_nb_chain_count':len(ag_to_nb.get((iid,chain),())),
          'mapped_residue_rows':c['mapped'],'unobserved_residue_rows':c['unobserved'],
          'noncanonical_residue_rows':c['noncanonical'],'all_residue_rows':c['rows'],
          'distinct_label_seq_ids':len(c['seqids']),
          'distinct_antigen_tokens':len(tokens),'antigen_tokens':';'.join(tokens),
          'entity_ids':';'.join(entities),'missing_seq_key_rows':c['missing_seq_key'],
          'duplicate_residue_rows_within_token':c['duplicate_rows'],
          'reference_observed_aa_disagreements':c['aa_disagreements'],
          'sequence_reconstruction_readiness':'NEEDS_POLYMER_SEQUENCE_CHECK',
        })
    for iid,chain in pair_ag:
        if (iid,chain) not in ag_by_chain:missing_ag_pair+=1;flag('PAIR_AG_CHAIN_WITH_NO_RESIDUES',{'instance':iid,'ag_chain':chain})
    for iid in instances:
        if iid not in nb_per_instance:flag('INSTANCE_NO_NB_RESIDUES',{'instance':iid})
        if iid not in ag_instances:counts['instances_without_ag_residue_rows']+=1

    report={
      'generated_utc':datetime.now(timezone.utc).isoformat(),
      'input_paths':{k:str(v) for k,v in paths.items()},
      'counts':dict(counts),
      'unique_instances':len(instances),'unique_partner_pair_keys':len(pairs),
      'unique_nb_residue_keys':len(nb_index),'unique_ag_instance_chain_keys':len(ag_by_chain),
      'partner_ag_chains_without_residue_rows':missing_ag_pair,
      'ag_instance_chains_not_in_partner_manifest':not_in_pair,
      'partner_status_counts':dict(pair_status),'nb_mapping_status_counts':dict(nb_status),
      'ag_mapping_status_counts':dict(ag_status),'antigen_token_resolution_status_counts':dict(token_status),
      'issues':dict(issue),'issue_examples':dict(examples),
      'proposed_keys':{
         'instance':['instance'],
         'partner_pair':['instance','pdb_id','nb_label_chain','ag_label_chain'],
         'nb_sequence_residue':['instance','vh_sequence_index'],
         'ag_structure_residue':['instance','original_label_chain','original_label_seq_id'],
         'ag_token_observation':['instance','antigen_token','original_label_chain','original_label_seq_id'],
         'assembly_copy':'assembly_id + operator_sequence + original_chain_id (future, if needed)',
      },
      'cautions':[
        'This is a schema/cardinality audit, NOT an antigen sequence reconstruction.',
        'Antigen label_seq_id is the polymer entity sequence index in mmCIF when present; verify entity_poly_seq against actual residues and ESM-C input before declaring it a canonical model index.',
        'An antigen protein chain can have multiple antigen tokens: avoid multiplying residues through token or partner joins.',
        'Shared antigen chains across multiple NB pairs must remain separate pair contexts, not duplicated sequence identities.',
        'No partner status constitutes experimentally confirmed binding; no exclusions or labels assigned.',
        'Assembly operator/copy IDs are not merged into source-chain identifiers.',
      ]
    }
    write_csv(out/'09a_antigen_chain_inventory.csv',ag_rows,
      ['instance','pdb_id','ag_label_chain','in_partner_pair_manifest','partner_pair_nb_chain_count',
       'mapped_residue_rows','unobserved_residue_rows','noncanonical_residue_rows','all_residue_rows',
       'distinct_label_seq_ids','distinct_antigen_tokens','antigen_tokens','entity_ids',
       'missing_seq_key_rows','duplicate_residue_rows_within_token',
       'reference_observed_aa_disagreements','sequence_reconstruction_readiness'])
    (out/'09a_schema_join_audit_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['counts','unique_instances','unique_partner_pair_keys',
          'unique_nb_residue_keys','unique_ag_instance_chain_keys',
          'partner_ag_chains_without_residue_rows','ag_instance_chains_not_in_partner_manifest','issues']},
          ensure_ascii=False,indent=2))
    print('SAVED',out/'09a_antigen_chain_inventory.csv')
    print('SAVED',out/'09a_schema_join_audit_summary.json')

if __name__=='__main__':main()
