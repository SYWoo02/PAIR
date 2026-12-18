#!/usr/bin/env python3
"""PAIR-3D Step 9-B: antigen polymer sequence reconstruction and mapping audit.

Inputs (from SAbDab2 curation):
 - processed/sabdab2/sabdab2_full_instance_mapping.csv
 - processed/sabdab2/sabdab2_full_antigen_residue_mapping.csv
 - reports/sabdab2/multimodal_qc/step9a/09a_antigen_chain_inventory.csv

Reads _struct_asym and _entity_poly_seq from source mmCIF, and checks _atom_site
sequence IDs for observed status (first model; altloc A/blank, occupancy >0).
Output is non-destructive. No interface/contact/paratope/epitope labels are made.
No automated exclusions. No inference of full biological antigen sequence beyond
what is recorded as the *construct's* polymer sequence in the source mmCIF.

Requires gemmi. Uses disk-backed SQLite for the 2M-row input mapping.
"""
import argparse
import csv
import hashlib
import json
import math
import sqlite3
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import gemmi

MISSING = {'', '.', '?', 'none', 'null', 'nan'}
AA20 = set('ACDEFGHIKLMNPQRSTVWY')


def norm(v):
    s = str(v if v is not None else '').strip()
    return '' if s.lower() in MISSING else s


def nint(v):
    try:
        n = int(norm(v))
        return n if n > 0 else None
    except ValueError:
        return None


def canonical_residue(mon):
    """Return (AA token, type). Lower-case gemmi codes denote modified residues.

    Keep noncanonical residues explicitly marked, without silently normalizing
    chemically modified residues to their parent amino acid.
    """
    mon = norm(mon).upper()
    if not mon:
        return 'X', 'MISSING_MONOMER'
    rec = gemmi.find_tabulated_residue(mon)
    code = rec.one_letter_code
    if len(code) == 1 and code in AA20 and rec.is_standard():
        return code, 'CANONICAL'
    return 'X', f'NONCANONICAL_{mon}'


def csv_reader(path, required):
    with path.open(newline='', encoding='utf-8-sig') as h:
        r = csv.DictReader(h)
        absent = set(required) - set(r.fieldnames or ())
        if absent:
            raise ValueError(f'{path}: missing columns {sorted(absent)}')
        for row in r:
            yield row


def write_row(writer, **kw):
    writer.writerow(kw)


def extract_cif(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    struct = block.get_mmcif_category('_struct_asym.')
    poly = block.get_mmcif_category('_entity_poly_seq.')
    if not struct or not poly:
        raise ValueError('missing _struct_asym or _entity_poly_seq')
    chain_to_entity = {}
    for chain, entity in zip(struct.get('id', []), struct.get('entity_id', [])):
        chain_to_entity[norm(chain)] = norm(entity)
    entities = defaultdict(dict)
    duplicates = []
    columns = ['entity_id', 'num', 'mon_id']
    if any(x not in poly for x in columns):
        raise ValueError('incomplete _entity_poly_seq columns')
    for entity, pos, mon in zip(*(poly[x] for x in columns)):
        entity, num, mon = norm(entity), nint(pos), norm(mon).upper()
        if not entity or num is None:
            continue
        if num in entities[entity] and entities[entity][num] != mon:
            duplicates.append((entity, num))
        entities[entity][num] = mon
    # First-model observed heavy-atom residue keys; no actual coordinates used.
    atom = block.get_mmcif_category('_atom_site.')
    observed = set()
    if atom and 'label_asym_id' in atom and 'label_seq_id' in atom:
        n = len(atom['label_asym_id'])
        models = atom.get('pdbx_PDB_model_num', ['1'] * n)
        first_model = next((norm(x) for x in models if norm(x)), '1')
        elements = atom.get('type_symbol', [''] * n)
        alt = atom.get('label_alt_id', ['.'] * n)
        occs = atom.get('occupancy', ['1'] * n)
        for i in range(n):
            if norm(models[i]) != first_model or norm(elements[i]).upper() in ('H', 'D'):
                continue
            if norm(alt[i]).upper() not in ('', 'A'):
                continue
            try:
                if float(norm(occs[i]) or '0') <= 0:
                    continue
            except ValueError:
                continue
            idx = nint(atom['label_seq_id'][i])
            if idx is not None:
                observed.add((norm(atom['label_asym_id'][i]), idx))
    return chain_to_entity, entities, observed, duplicates


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--limit', type=int, default=0, help='First N instance IDs (0=all). Test runs overwrite default outputs; use --output-dir.')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--progress-every', type=int, default=250)
    args = p.parse_args()
    root = args.root
    input_instances = root / 'processed/sabdab2/sabdab2_full_instance_mapping.csv'
    input_ag = root / 'processed/sabdab2/sabdab2_full_antigen_residue_mapping.csv'
    input_inventory = root / 'reports/sabdab2/multimodal_qc/step9a/09a_antigen_chain_inventory.csv'
    out = args.output_dir or root / 'reports/sabdab2/multimodal_qc/step9b'
    out.mkdir(parents=True, exist_ok=True)

    instances = {}
    for row in csv_reader(input_instances, ['instance','pdb_id','source_structure_path']):
        inst = norm(row['instance'])
        if inst in instances:
            raise ValueError(f'duplicate instance {inst}')
        instances[inst] = {'pdb_id':norm(row['pdb_id']).lower(), 'path':norm(row['source_structure_path'])}
    if args.limit:
        selected = set(list(instances)[:args.limit])
    else:
        selected = set(instances)

    inventory = {}
    for row in csv_reader(input_inventory, ['instance','ag_label_chain','in_partner_pair_manifest']):
        key = (norm(row['instance']), norm(row['ag_label_chain']))
        if key[0] not in selected:
            continue
        if key in inventory:
            raise ValueError(f'duplicate antigen chain inventory {key}')
        inventory[key] = row

    with tempfile.TemporaryDirectory(prefix='pair3d_09b_') as td:
        db = sqlite3.connect(str(Path(td) / 'ag_map.sqlite'))
        db.execute('PRAGMA synchronous=OFF')
        db.execute('CREATE TABLE ag (instance TEXT, chain TEXT, seq INTEGER, entity TEXT, token TEXT, ref_aa TEXT, observed_aa TEXT, status TEXT)')
        buf = []; mapped_input_count = 0
        for row in csv_reader(input_ag, ['instance','original_label_chain','original_label_seq_id','original_entity_id','antigen_token','original_reference_amino_acid','original_observed_amino_acid','mapping_status']):
            inst = norm(row['instance'])
            if inst not in selected:
                continue
            mapped_input_count += 1
            buf.append((inst,norm(row['original_label_chain']),nint(row['original_label_seq_id']),norm(row['original_entity_id']),norm(row['antigen_token']),norm(row['original_reference_amino_acid']).upper(),norm(row['original_observed_amino_acid']).upper(),norm(row['mapping_status'])))
            if len(buf)>=20000:
                db.executemany('INSERT INTO ag VALUES (?,?,?,?,?,?,?,?)',buf); buf.clear()
        if buf: db.executemany('INSERT INTO ag VALUES (?,?,?,?,?,?,?,?)',buf)
        db.execute('CREATE INDEX ag_lookup ON ag(instance,chain,seq)')
        db.commit()

        chain_f = out/'09b_antigen_chain_sequences.csv'
        res_f = out/'09b_antigen_residue_alignment.csv'
        review_f = out/'09b_antigen_sequence_review.csv'
        chain_cols = ['instance','pdb_id','ag_label_chain','entity_id','source_structure_path','in_partner_pair_manifest',
                      'sequence','sequence_length','sequence_sha256','canonical_residue_count','noncanonical_residue_count',
                      'observed_heavy_residue_count','mapped_residue_count','unobserved_residue_count','unknown_mapping_count',
                      'mapping_row_count','mapped_aa_mismatch_count','mapping_entity_mismatch_count',
                      'duplicate_mapping_alias_count','missing_poly_seq_positions','qc_status','issues']
        res_cols = ['instance','pdb_id','ag_label_chain','entity_id','sequence_index','polymer_mon_id','polymer_aa',
                    'polymer_aa_status','observed_heavy_atom','mapping_row_count','mapping_statuses','antigen_tokens',
                    'mapping_reference_aa','mapping_observed_aa','sequence_mapping_status']
        review_cols=['instance','pdb_id','ag_label_chain','issue','details','source_structure_path']
        totals = Counter(); issue_counts = Counter(); examples=defaultdict(list)
        seen_hashes=set()
        with chain_f.open('w',newline='',encoding='utf-8') as cfile, \
             res_f.open('w',newline='',encoding='utf-8') as rfile, \
             review_f.open('w',newline='',encoding='utf-8') as vfile:
            wc=csv.DictWriter(cfile,fieldnames=chain_cols);wc.writeheader()
            wr=csv.DictWriter(rfile,fieldnames=res_cols);wr.writeheader()
            wv=csv.DictWriter(vfile,fieldnames=review_cols);wv.writeheader()
            cached_path=None; cached_value=None
            for k,(inst,chain) in enumerate(sorted(inventory),1):
                meta=instances[inst]; path=Path(meta['path'])
                if args.progress_every and k%args.progress_every==0:
                    print(f'PROCESSED {k}/{len(inventory)} AG INSTANCE-CHAINS',flush=True)
                problems=[]
                def issue(label,details=''):
                    problems.append(label);issue_counts[label]+=1
                    if len(examples[label])<5:examples[label].append({'instance':inst,'chain':chain,'details':details})
                    wv.writerow(dict(instance=inst,pdb_id=meta['pdb_id'],ag_label_chain=chain,issue=label,details=details,source_structure_path=str(path)))
                if not path.is_file():
                    issue('STRUCTURE_FILE_NOT_FOUND')
                    cif=None
                else:
                    try:
                        if str(path)!=cached_path:
                            cached_value=extract_cif(path);cached_path=str(path)
                        cif=cached_value
                    except Exception as e:
                        issue('CIF_PARSE_ERROR',str(e)[:300]);cif=None
                entity=''; sequence=''; rows=[]; missing_seq=0; mapped=unobs=unknown=0
                noncanon=canonical=observed_count=aa_mismatch=entity_mismatch=alias_duplicates=0
                ag_mapped=list(db.execute('SELECT seq,entity,token,ref_aa,observed_aa,status FROM ag WHERE instance=? AND chain=? ORDER BY seq', (inst,chain)))
                by_num=defaultdict(list)
                for seq,ent,tok,ref,obs,status in ag_mapped:
                    if seq is None: issue('AG_MAPPING_MISSING_SEQ_ID',f'token={tok}');continue
                    by_num[seq].append((ent,tok,ref,obs,status))
                if cif:
                    chain_to_entity, entity_sequences, observed, poly_dups = cif
                    entity=chain_to_entity.get(chain,'')
                    if not entity:
                        issue('CHAIN_NOT_IN_STRUCT_ASYM')
                    polymer=entity_sequences.get(entity,{})
                    if not polymer:
                        issue('POLYMER_SEQUENCE_MISSING',f'entity={entity}')
                    for e,num in poly_dups:
                        if e==entity: issue('POLYMER_DUPLICATE_SEQ_ID',str(num))
                    if polymer:
                        max_num=max(polymer)
                        missing_seq=sum(i not in polymer for i in range(1,max_num+1))
                        if missing_seq: issue('POLYMER_SEQUENCE_INDEX_GAPS',str(missing_seq))
                        # We preserve sequence positions even if polymer index gaps exist.
                        sequence=''.join(canonical_residue(polymer.get(i,''))[0] for i in range(1,max_num+1))
                        for idx in range(1,max_num+1):
                            mon=polymer.get(idx,'')
                            aa,aa_status=canonical_residue(mon)
                            canonical += int(aa_status=='CANONICAL')
                            noncanon += int(aa_status!='CANONICAL')
                            seen = (chain,idx) in observed
                            observed_count += int(seen)
                            token_rows=by_num.get(idx,[])
                            if len(token_rows)>1:
                                alias_duplicates += len(token_rows)-1
                            status_values={x[-1] for x in token_rows}
                            if 'MAPPED' in status_values:mapped+=1
                            elif 'UNOBSERVED' in status_values:unobs+=1
                            elif token_rows:unknown+=1
                            aa_disagree = False
                            for ent,tok,ref,obs,status in token_rows:
                                if ent and ent!=entity:
                                    entity_mismatch+=1
                                if ref in AA20 and aa_status=='CANONICAL' and ref!=aa:
                                    aa_disagree=True
                            if aa_disagree:aa_mismatch+=1
                            wr.writerow(dict(instance=inst,pdb_id=meta['pdb_id'],ag_label_chain=chain,
                                entity_id=entity,sequence_index=idx,polymer_mon_id=mon,polymer_aa=aa,
                                polymer_aa_status=aa_status,observed_heavy_atom=int(seen),
                                mapping_row_count=len(token_rows),mapping_statuses=';'.join(sorted(status_values)),
                                antigen_tokens=';'.join(sorted({x[1] for x in token_rows})),
                                mapping_reference_aa=';'.join(sorted({x[2] for x in token_rows if x[2]})),
                                mapping_observed_aa=';'.join(sorted({x[3] for x in token_rows if x[3]})),
                                sequence_mapping_status='MATCHED' if token_rows else 'POLYMER_ONLY'))
                            totals['output_residue_rows']+=1
                        out_of_range=[seq for seq in by_num if seq not in polymer]
                        if out_of_range:issue('MAPPING_SEQ_ID_OUTSIDE_POLYMER',f'n={len(out_of_range)}, example={out_of_range[:5]}')
                        if aa_mismatch:issue('REFERENCE_AA_MISMATCH',f'n={aa_mismatch}')
                        if entity_mismatch:issue('ENTITY_ID_MISMATCH',f'n={entity_mismatch}')
                        # Do not mistake shared tokens for duplicate physical residues.
                        if noncanon:issue('NONCANONICAL_POLYMER_RESIDUES',f'n={noncanon}')
                        if mapped==0:issue('NO_MAPPED_ANTIGEN_RESIDUE')
                if not cif or not sequence:
                    status='REVIEW_NO_POLYMER_SEQUENCE'
                elif any(x in problems for x in ['POLYMER_SEQUENCE_INDEX_GAPS','MAPPING_SEQ_ID_OUTSIDE_POLYMER','REFERENCE_AA_MISMATCH','ENTITY_ID_MISMATCH','CHAIN_NOT_IN_STRUCT_ASYM','POLYMER_DUPLICATE_SEQ_ID']):
                    status='REVIEW_ALIGNMENT'
                elif noncanon:
                    status='PARTIAL_NONCANONICAL'
                elif mapped==0:
                    status='REVIEW_NO_MAPPED_RESIDUES'
                else:
                    status='CANONICAL_ALIGNED'
                seqhash=hashlib.sha256(sequence.encode()).hexdigest() if sequence else ''
                if seqhash:seen_hashes.add(seqhash)
                wc.writerow(dict(instance=inst,pdb_id=meta['pdb_id'],ag_label_chain=chain,
                    entity_id=entity,source_structure_path=str(path),
                    in_partner_pair_manifest=norm(inventory[(inst,chain)].get('in_partner_pair_manifest')),
                    sequence=sequence,sequence_length=len(sequence),sequence_sha256=seqhash,
                    canonical_residue_count=canonical,noncanonical_residue_count=noncanon,
                    observed_heavy_residue_count=observed_count,mapped_residue_count=mapped,
                    unobserved_residue_count=unobs,unknown_mapping_count=unknown,
                    mapping_row_count=len(ag_mapped),mapped_aa_mismatch_count=aa_mismatch,
                    mapping_entity_mismatch_count=entity_mismatch,duplicate_mapping_alias_count=alias_duplicates,
                    missing_poly_seq_positions=missing_seq,qc_status=status,issues=';'.join(sorted(set(problems)))))
                totals['processed_chain_keys']+=1
                totals['qc_'+status]+=1
                totals['total_reference_length']+=len(sequence)
                totals['noncanonical_positions']+=noncanon
                totals['mapped_unique_positions']+=mapped
                totals['unobserved_unique_positions']+=unobs
                totals['unmatched_mapping_keys']+=sum(seq not in (cif[1].get(entity,{}) if cif else {}) for seq in by_num)
        report={
            'generated_utc':datetime.now(timezone.utc).isoformat(),
            'input_files':{'instance':str(input_instances),'antigen_mapping':str(input_ag),'inventory':str(input_inventory)},
            'selected_instances':len(selected),'inventory_chain_keys':len(inventory),
            'input_antigen_mapping_rows':mapped_input_count,
            'unique_reconstructed_sequences':len(seen_hashes),
            'counts':dict(totals),'issue_chain_counts':dict(issue_counts),'issue_examples':dict(examples),
            'outputs':[str(chain_f),str(res_f),str(review_f)],
            'notes':[
                'Polymer sequence reflects mmCIF construct, not necessarily native full-length antigen.',
                'Noncanonical/missing monomers represented by X with explicit status; not silently normalized for embedding.',
                'Sequence index is _entity_poly_seq.num; joins to label_seq_id only after this audit.',
                'Duplicate antigen tokens may point to a single physical residue; not treated as separate residues.',
                'No contacts, labels, geometry, deduplication, or exclusions generated.'
            ]
        }
        summary=out/'09b_antigen_sequence_summary.json'
        summary.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k not in ('issue_examples','input_files')},indent=2,ensure_ascii=False))
        print('SAVED',summary)
        db.close()

if __name__=='__main__':
    main()
