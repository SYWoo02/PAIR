#!/usr/bin/env python3
"""PAIR-3D SAbDab2 STEP 06-B: full chain & residue mapping (no contact QC).

Reads the STEP 06-A per-instance structure source manifest and reuses the
validated pilot functions in 13_map_sabdab2_pilot_residues.py. Does not alter
source data. Writes an instance summary, residue maps, antigen-token audit,
and JSON summary. Use --limit 20 for a smoke test; --limit 0 for full run.
"""
import argparse
import csv
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'processed/sabdab2'
REPORT = ROOT / 'reports/sabdab2'
PILOT = ROOT / 'scripts/sabdab2/13_map_sabdab2_pilot_residues.py'
MANIFEST = DATA / 'sabdab2_nai_structure_source_manifest.csv'


def import_pilot():
    spec = importlib.util.spec_from_file_location('pair3d_pilot_mapping', PILOT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot import pilot helper: {PILOT}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clean(value):
    return str(value or '').strip().strip("'\"")


def pdb_id(value):
    value = clean(value).lower()
    if value.startswith('pdb_'):
        value = re.sub(r'^pdb_0+', '', value)
    if not re.fullmatch(r'[a-z0-9]{4}', value):
        raise ValueError(f'Bad PDB ID: {value}')
    return value


def structure_path(value):
    p = Path(clean(value))
    if p.is_absolute():
        return p
    for base in (ROOT, ROOT.parent):
        if (base / p).is_file():
            return base / p
    return ROOT / p


def split_antigens(raw):
    return list(dict.fromkeys(x.strip() for x in re.split(r'[|,;\s]+', clean(raw)) if x.strip()))


def choose_nb(chains, hchain, vh, helper):
    exact = [c for c in chains.values() if c['auth'] == hchain]
    base = re.sub(r'\d+$', '', hchain)
    stripped = [c for c in chains.values() if c['auth'] == base] if base != hchain else []
    preferred = exact if exact else stripped
    rank_pool = preferred or list(chains.values())
    if not rank_pool:
        return None, None, 'NO_PROTEIN_CHAIN'
    ranked = sorted((helper.align_vh(vh, c) for c in rank_pool),
                    key=lambda a: (a['score'], a['coverage'], a['identity']), reverse=True)
    best = ranked[0]
    unique = len(ranked) == 1 or best['score'] - ranked[1]['score'] > 0.01
    if not preferred:
        status = 'NO_AUTH_MATCH_REVIEW'
    elif not unique:
        status = 'AMBIGUOUS_NB_REVIEW'
    elif best['coverage'] < .80 or best['identity'] < .90:
        status = 'LOW_ALIGNMENT_REVIEW'
    else:
        status = 'MAPPED'
    return best['chain'], best, status


def resolve_antigen(chains, token):
    exact = [c for c in chains.values() if c['auth'] == token]
    base = re.sub(r'\d+$', '', token)
    fallback = [c for c in chains.values() if c['auth'] == base] if base != token else []
    candidates = exact or fallback
    if not candidates:
        return None, 'NO_PROTEIN_AUTH_MATCH'
    if len(candidates) > 1:
        return None, 'AMBIGUOUS_PROTEIN_AUTH_MATCH'
    return candidates[0], 'PROTEIN_AUTH_MATCH' if exact else 'PROTEIN_AUTH_BASE_MATCH_REVIEW'


def writer(path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('w', newline='', encoding='utf-8')
    obj = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
    obj.writeheader()
    return handle, obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=20,
                    help='number of instances; 0 = full 3391 (default 20)')
    ap.add_argument('--progress', type=int, default=100)
    args = ap.parse_args()
    if args.limit < 0:
        ap.error('--limit must be >= 0')

    helper = import_pilot()
    with MANIFEST.open(encoding='utf-8-sig', newline='') as fh:
        all_rows = list(csv.DictReader(fh))
    rows = all_rows[:args.limit] if args.limit else all_rows
    suffix = f'_test{args.limit}' if args.limit else ''
    instance_file = DATA / f'sabdab2_full_instance_mapping{suffix}.csv'
    nb_file = DATA / f'sabdab2_full_nanobody_residue_mapping{suffix}.csv'
    ag_file = DATA / f'sabdab2_full_antigen_residue_mapping{suffix}.csv'
    tok_file = REPORT / f'sabdab2_full_antigen_token_audit{suffix}.csv'
    summary_file = REPORT / f'sabdab2_full_mapping_summary{suffix}.json'

    instance_fields = ['instance','pdb_id','source_structure_status','source_structure_path',
                       'sabdab2_hchain','nanobody_label_chain','nanobody_auth_chain',
                       'nanobody_mapping_status','vh_length','vh_alignment_identity',
                       'vh_alignment_coverage','vh_mapped_positions',
                       'vh_residue_status_counts','antigen_tokens','antigen_protein_chains',
                       'antigen_mapping_status','antigen_residue_count','error']
    nb_fields = ['instance','pdb_id','sabdab2_hchain','vh_sequence_index','vh_amino_acid',
                 'original_label_chain','original_auth_chain','original_entity_id',
                 'original_label_seq_id','original_reference_amino_acid',
                 'original_observed_amino_acid','mapping_status']
    ag_fields = ['instance','pdb_id','antigen_token','original_label_chain',
                 'original_auth_chain','original_entity_id','original_label_seq_id',
                 'original_reference_amino_acid','original_observed_amino_acid','mapping_status']
    token_fields = ['instance','pdb_id','antigen_token','resolution_status',
                    'original_label_chain','original_auth_chain']

    cache_path = None
    cache_chains = None
    # A single-structure cache. Sorting by PDB reduces mmCIF parsing when there
    # are multiple instances per structure, while preserving the set of samples.
    rows = sorted(rows, key=lambda x: (clean(x.get('PDB')), clean(x.get('INSTANCE'))))
    instance_counts = Counter()
    nb_res_counts = Counter()
    ag_res_counts = Counter()
    antigen_token_counts = Counter()
    nbs = ags = 0

    handles = []
    try:
        h_inst, w_inst = writer(instance_file, instance_fields); handles.append(h_inst)
        h_nb, w_nb = writer(nb_file, nb_fields); handles.append(h_nb)
        h_ag, w_ag = writer(ag_file, ag_fields); handles.append(h_ag)
        h_tok, w_tok = writer(tok_file, token_fields); handles.append(h_tok)

        for idx, row in enumerate(rows, 1):
            instance = clean(row.get('INSTANCE') or row.get('candidate_id'))
            pdb = pdb_id(row.get('PDB'))
            vh = ''.join(clean(row.get('VH')).upper().split())
            hchain = clean(row.get('Hchain'))
            tokens = split_antigens(row.get('antigen_chain'))
            path = structure_path(row.get('source_structure_path'))
            outcome = dict(instance=instance, pdb_id=pdb,
                           source_structure_status=clean(row.get('source_structure_status')),
                           source_structure_path=str(path), sabdab2_hchain=hchain,
                           nanobody_label_chain='', nanobody_auth_chain='',
                           nanobody_mapping_status='', vh_length=len(vh),
                           vh_alignment_identity='', vh_alignment_coverage='',
                           vh_mapped_positions=0, vh_residue_status_counts='',
                           antigen_tokens='|'.join(tokens), antigen_protein_chains='',
                           antigen_mapping_status='', antigen_residue_count=0, error='')
            try:
                if not path.is_file():
                    raise FileNotFoundError(f'Missing structure: {path}')
                if cache_path != str(path):
                    # Pilot reader accepts a PDB ID and expects a local original .cif.gz.
                    # Temporarily point its CIF_DIR at the validated inventory source.
                    # For reused DeepNano .cif, read through gemmi by writing no files:
                    # use helper's read_structure on files in original_cif or an adapted
                    # gemmi reader which parses arbitrary source paths.
                    chains = read_any_structure(path, helper)
                    cache_chains, cache_path = chains, str(path)
                chains = cache_chains
                if not vh or re.search(r'[^A-Z]', vh):
                    raise ValueError('Missing or invalid VH')
                chain, best, nb_status = choose_nb(chains, hchain, vh, helper)
                outcome['nanobody_mapping_status'] = nb_status
                if chain:
                    outcome['nanobody_label_chain'] = chain['label']
                    outcome['nanobody_auth_chain'] = chain['auth']
                if best:
                    outcome['vh_alignment_identity'] = round(best['identity'], 6)
                    outcome['vh_alignment_coverage'] = round(best['coverage'], 6)
                    outcome['vh_mapped_positions'] = len(best['mapping'])
                nb_counts = Counter()
                for i, amino in enumerate(vh):
                    pos = best['mapping'].get(i) if best and nb_status == 'MAPPED' else None
                    ref = chain['ref'].get(pos) if pos is not None else None
                    obs = chain['observed'].get(pos, set()) if pos is not None else set()
                    if nb_status != 'MAPPED':
                        state = 'CHAIN_MAPPING_REVIEW'
                    elif pos is None:
                        state = 'VH_UNALIGNED'
                    else:
                        state = helper.status_for(ref, obs, amino)
                    nb_counts[state] += 1
                    w_nb.writerow(dict(instance=instance,pdb_id=pdb,sabdab2_hchain=hchain,
                                       vh_sequence_index=i+1,vh_amino_acid=amino,
                                       original_label_chain=chain['label'] if chain else '',
                                       original_auth_chain=chain['auth'] if chain else '',
                                       original_entity_id=chain['entity'] if chain else '',
                                       original_label_seq_id=pos if pos is not None else '',
                                       original_reference_amino_acid=ref or '',
                                       original_observed_amino_acid='|'.join(sorted(obs)),
                                       mapping_status=state))
                    nbs += 1
                nb_res_counts.update(nb_counts)
                outcome['vh_residue_status_counts'] = json.dumps(dict(nb_counts), separators=(',',':'))

                protein_chains = {}
                unresolved, ambiguous = 0, 0
                for token in tokens:
                    agchain, tok_status = resolve_antigen(chains, token)
                    antigen_token_counts[tok_status] += 1
                    w_tok.writerow(dict(instance=instance, pdb_id=pdb, antigen_token=token,
                                        resolution_status=tok_status,
                                        original_label_chain=agchain['label'] if agchain else '',
                                        original_auth_chain=agchain['auth'] if agchain else ''))
                    if agchain is None:
                        unresolved += 1
                        if tok_status.startswith('AMBIGUOUS'):
                            ambiguous += 1
                        continue
                    if tok_status != 'PROTEIN_AUTH_MATCH':
                        ambiguous += 1
                    # Avoid duplicate residue output if multiple tokens refer to one chain.
                    protein_chains.setdefault(agchain['label'], (token, agchain))
                for label, (token, ac) in protein_chains.items():
                    for pos in ac['positions']:
                        ref = ac['ref'][pos]
                        obs = ac['observed'].get(pos,set())
                        state = helper.status_for(ref, obs)
                        w_ag.writerow(dict(instance=instance,pdb_id=pdb,antigen_token=token,
                                           original_label_chain=ac['label'],
                                           original_auth_chain=ac['auth'], original_entity_id=ac['entity'],
                                           original_label_seq_id=pos,
                                           original_reference_amino_acid=ref,
                                           original_observed_amino_acid='|'.join(sorted(obs)),
                                           mapping_status=state))
                        ag_res_counts[state] += 1
                        ags += 1
                        outcome['antigen_residue_count'] += 1
                outcome['antigen_protein_chains'] = '|'.join(sorted(protein_chains))
                if not protein_chains:
                    outcome['antigen_mapping_status'] = 'NO_PROTEIN_ANTIGEN_REVIEW'
                elif ambiguous:
                    outcome['antigen_mapping_status'] = 'AMBIGUOUS_ANTIGEN_REVIEW'
                elif unresolved:
                    outcome['antigen_mapping_status'] = 'PARTIAL_PROTEIN_ANTIGEN'
                else:
                    outcome['antigen_mapping_status'] = 'PROTEIN_ANTIGEN_MAPPED'
            except Exception as exc:
                outcome['error'] = f'{type(exc).__name__}: {exc}'[:500]
                if not outcome['nanobody_mapping_status']:
                    outcome['nanobody_mapping_status'] = 'STRUCTURE_OR_SEQUENCE_ERROR'
                if not outcome['antigen_mapping_status']:
                    outcome['antigen_mapping_status'] = 'STRUCTURE_OR_SEQUENCE_ERROR'
            instance_counts[(outcome['nanobody_mapping_status'], outcome['antigen_mapping_status'])] += 1
            w_inst.writerow(outcome)
            if idx % args.progress == 0 or idx == len(rows):
                print(f'PROCESSED {idx}/{len(rows)} NB_MAPPED='
                      f'{sum(n for (nb,ag),n in instance_counts.items() if nb=="MAPPED")} '
                      f'AG_WITH_PROTEIN='
                      f'{sum(n for (nb,ag),n in instance_counts.items() if ag in ("PROTEIN_ANTIGEN_MAPPED","PARTIAL_PROTEIN_ANTIGEN"))} '
                      f'ERRORS={sum(n for (nb,ag),n in instance_counts.items() if "ERROR" in nb or "ERROR" in ag)}', flush=True)
    finally:
        for h in handles:
            h.close()

    nb_dist, ag_dist = Counter(), Counter()
    for (nb, ag), count in instance_counts.items():
        nb_dist[nb] += count
        ag_dist[ag] += count
    summary = {
        'instances':len(rows),
        'nanobody_mapping_status_counts':dict(nb_dist),
        'antigen_mapping_status_counts':dict(ag_dist),
        'antigen_token_resolution_status_counts':dict(antigen_token_counts),
        'nanobody_residue_status_counts':dict(nb_res_counts),
        'antigen_residue_status_counts':dict(ag_res_counts),
        'nanobody_residue_rows':nbs,'antigen_residue_rows':ags,
        'contact_qc_performed':False,'imgt_numbering_verified':False,
        'noncanonical_ccd_parent_verified':False,
        'note':'Only protein antigen auth-chain matches are mapped. Unresolved antigen tokens are retained for review. Chain mapping is provisional until contact QC.'
    }
    summary_file.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\n=== SAbDab2 FULL CHAIN/RESIDUE MAPPING ===')
    print('Instances:',len(rows))
    print('Nanobody:',dict(nb_dist))
    print('Antigen:',dict(ag_dist))
    print('Antigen tokens:',dict(antigen_token_counts))
    print('NB residue status:',dict(nb_res_counts))
    print('AG residue status:',dict(ag_res_counts))
    print('Saved:', instance_file,nb_file,ag_file,tok_file,summary_file)


def read_any_structure(path, helper):
    # Reuse the pilot's already-validated residue mapping interpretation while
    # allowing either compressed SAbDab2 files or DeepNano .cif paths.
    import gemmi
    from collections import defaultdict
    block = gemmi.cif.read_file(str(path)).sole_block()
    polymer_types = {
        clean(e):clean(t).lower() for e,t in zip(
            block.find_values('_entity_poly.entity_id'),
            block.find_values('_entity_poly.type'))
    }
    polymer = defaultdict(dict)
    table = block.find(['_entity_poly_seq.entity_id','_entity_poly_seq.num','_entity_poly_seq.mon_id'])
    if not table:
        raise RuntimeError('Missing _entity_poly_seq')
    for entity, pos, mon in table:
        if polymer_types.get(clean(entity))=='polypeptide(l)':
            polymer[clean(entity)][int(pos)] = helper.aa(mon)
    observed = defaultdict(lambda:defaultdict(set))
    chain_info = {}
    atoms = block.find(['_atom_site.label_asym_id','_atom_site.auth_asym_id',
                        '_atom_site.label_entity_id','_atom_site.label_seq_id',
                        '_atom_site.label_comp_id','_atom_site.pdbx_PDB_model_num'])
    if not atoms:
        raise RuntimeError('Missing _atom_site')
    first = None
    for label,auth,entity,pos,mon,model in atoms:
        model=clean(model)
        if first is None: first=model
        if model!=first or clean(entity) not in polymer: continue
        if clean(pos) in ('?','.',''):continue
        label,entity=clean(label),clean(entity)
        observed[label][int(pos)].add(helper.aa(mon))
        info=chain_info.setdefault(label,{'auth':set(),'entity':set()})
        info['auth'].add(clean(auth));info['entity'].add(entity)
    chains={}
    for label,info in chain_info.items():
        if len(info['auth'])!=1 or len(info['entity'])!=1:continue
        entity=next(iter(info['entity']))
        positions=sorted(polymer[entity])
        chains[label]={'label':label,'auth':next(iter(info['auth'])),
                       'entity':entity,'positions':positions,
                       'sequence':''.join(polymer[entity][p] for p in positions),
                       'ref':polymer[entity],'observed':observed[label]}
    return chains


if __name__=='__main__':
    main()
