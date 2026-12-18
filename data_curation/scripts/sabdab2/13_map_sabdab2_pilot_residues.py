import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import gemmi
from Bio.Align import PairwiseAligner
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'processed/sabdab2'
REPORT = ROOT / 'reports/sabdab2'
CIF_DIR = ROOT / 'raw/sabdab2/original_cif'


def load_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def clean(s):
    return str(s or '').strip().strip("'\"")


def aa(mon):
    # Noncanonical residues are explicitly represented as X, not silently matched.
    val = seq1(clean(mon).upper(), undef_code='X')
    return val if len(val) == 1 else 'X'


def read_structure(pdb):
    path = CIF_DIR / f'{pdb}.cif.gz'
    with gzip.open(path, 'rt') as fh:
        block = gemmi.cif.read_string(fh.read()).sole_block()

    polymer_types = {
        clean(entity): clean(typ).lower()
        for entity, typ in zip(
            block.find_values('_entity_poly.entity_id'),
            block.find_values('_entity_poly.type'))
    }

    polymer = defaultdict(dict)
    rows = block.find([
        '_entity_poly_seq.entity_id',
        '_entity_poly_seq.num',
        '_entity_poly_seq.mon_id',
    ])
    if not rows:
        raise RuntimeError(f'{pdb}: missing _entity_poly_seq')
    for entity, pos, mon in rows:
        if polymer_types.get(clean(entity)) == 'polypeptide(l)':
            polymer[clean(entity)][int(pos)] = aa(mon)

    observed = defaultdict(lambda: defaultdict(set))
    chain_info = {}
    atoms = block.find([
        '_atom_site.label_asym_id',
        '_atom_site.auth_asym_id',
        '_atom_site.label_entity_id',
        '_atom_site.label_seq_id',
        '_atom_site.label_comp_id',
        '_atom_site.pdbx_PDB_model_num',
    ])
    if not atoms:
        raise RuntimeError(f'{pdb}: missing _atom_site')
    first_model = None
    for label, auth, entity, pos, mon, model in atoms:
        model = clean(model)
        if first_model is None:
            first_model = model
        if model != first_model or clean(entity) not in polymer:
            continue
        if clean(pos) in {'?', '.', ''}:
            continue
        label, entity = clean(label), clean(entity)
        observed[label][int(pos)].add(aa(mon))
        info = chain_info.setdefault(label, {'auth': set(), 'entity': set()})
        info['auth'].add(clean(auth))
        info['entity'].add(entity)

    chains = {}
    for label, info in chain_info.items():
        if len(info['auth']) != 1 or len(info['entity']) != 1:
            continue
        entity = next(iter(info['entity']))
        positions = sorted(polymer[entity])
        chains[label] = {
            'label': label,
            'auth': next(iter(info['auth'])),
            'entity': entity,
            'positions': positions,
            'sequence': ''.join(polymer[entity][p] for p in positions),
            'ref': polymer[entity],
            'observed': observed[label],
        }
    return chains


def align_vh(query, chain):
    aligner = PairwiseAligner(mode='local')
    aligner.match_score = 2
    aligner.mismatch_score = -2
    aligner.open_gap_score = -8
    aligner.extend_gap_score = -0.5
    aln = aligner.align(query, chain['sequence'])[0]
    mapping = {}
    identity = 0
    comparable = 0
    for (qs, qe), (ts, te) in zip(*aln.aligned):
        for qi, ti in zip(range(qs, qe), range(ts, te)):
            pos = chain['positions'][ti]
            mapping[qi] = pos
            a, b = query[qi], chain['ref'][pos]
            if a != 'X' and b != 'X':
                comparable += 1
                identity += (a == b)
    return {
        'chain': chain,
        'mapping': mapping,
        'coverage': len(mapping) / len(query),
        'identity': identity / comparable if comparable else 0,
        'score': float(aln.score),
    }


def status_for(reference_aa, observed_aas, expected_aa=None):
    if reference_aa == 'X':
        return 'NONCANONICAL_REFERENCE'
    if expected_aa is not None and expected_aa != reference_aa:
        return 'SEQUENCE_MISMATCH'
    if not observed_aas:
        return 'UNOBSERVED'
    if len(observed_aas) != 1:
        return 'OBSERVED_AMBIGUOUS'
    observed_aa = next(iter(observed_aas))
    if observed_aa == 'X':
        return 'NONCANONICAL_OBSERVED'
    return 'MAPPED' if observed_aa == reference_aa else 'OBSERVED_MISMATCH'


def main():
    pilots = load_csv(DATA / 'sabdab2_nai_structure_pilot.csv')
    metadata = {r['INSTANCE']: r for r in load_csv(DATA / 'sabdab2_nai_metadata_candidates.csv')}
    antigen_rows = load_csv(REPORT / 'pilot_protein_antigen_resolution.csv')
    ag_by_instance = defaultdict(list)
    for r in antigen_rows:
        if r['status'] == 'PROTEIN_AUTH_MATCH':
            ag_by_instance[(r['pdb_id'], r['instance'])].append(r)

    nb_out, ag_out, summary_rows = [], [], []
    for p in pilots:
        pdb, instance = p['pdb_id'], p['sabdab2_instance']
        vh = ''.join(clean(metadata[instance]['VH']).upper().split())
        if not vh or re.search(r'[^A-Z]', vh):
            raise ValueError(f'{instance}: unexpected VH sequence')
        chains = read_structure(pdb)
        hchain = p['sabdab2_hchain']
        auth_match = [c for c in chains.values() if c['auth'] == hchain]
        base = re.sub(r'\d+$', '', hchain)
        split_match = [c for c in chains.values() if c['auth'] == base] if base != hchain else []
        preferred = auth_match or split_match
        candidates = preferred if preferred else list(chains.values())
        ranked = sorted((align_vh(vh, c) for c in candidates),
                        key=lambda x: (x['score'], x['coverage'], x['identity']), reverse=True)
        best = ranked[0] if ranked else None
        unique_best = len(ranked) == 1 or (ranked[0]['score'] - ranked[1]['score'] > 0.01)
        good = bool(preferred and unique_best and best and best['coverage'] >= 0.80 and best['identity'] >= 0.90)
        chain = best['chain'] if best else None
        nb_counts = Counter()
        for i, residue in enumerate(vh):
            mapped_pos = best['mapping'].get(i) if good else None
            ref = chain['ref'].get(mapped_pos) if mapped_pos is not None else None
            observed = chain['observed'].get(mapped_pos, set()) if mapped_pos is not None else set()
            if not good:
                status = 'CHAIN_MAPPING_REVIEW'
            elif mapped_pos is None:
                status = 'VH_UNALIGNED'
            else:
                status = status_for(ref, observed, residue)
            nb_counts[status] += 1
            nb_out.append({
                'pdb_id': pdb, 'instance': instance, 'sabdab2_hchain': hchain,
                'vh_sequence_index': i + 1, 'vh_amino_acid': residue,
                'original_label_chain': chain['label'] if chain else '',
                'original_auth_chain': chain['auth'] if chain else '',
                'original_entity_id': chain['entity'] if chain else '',
                'original_label_seq_id': mapped_pos or '',
                'original_reference_amino_acid': ref or '',
                'original_observed_amino_acid': '|'.join(sorted(observed)),
                'mapping_status': status,
            })

        ag_count = 0
        ag_issue = 0
        for ag in ag_by_instance[(pdb, instance)]:
            labels = clean(ag['original_label_chain']).split('|')
            if len(labels) != 1 or labels[0] not in chains:
                ag_issue += 1
                continue
            ac = chains[labels[0]]
            for pos in ac['positions']:
                ref = ac['ref'][pos]
                obs = ac['observed'].get(pos, set())
                status = status_for(ref, obs)
                ag_count += 1
                ag_out.append({
                    'pdb_id': pdb, 'instance': instance,
                    'antigen_token': ag['antigen_token'],
                    'original_label_chain': ac['label'],
                    'original_auth_chain': ac['auth'],
                    'original_entity_id': ac['entity'],
                    'original_label_seq_id': pos,
                    'original_reference_amino_acid': ref,
                    'original_observed_amino_acid': '|'.join(sorted(obs)),
                    'mapping_status': status,
                })

        item = {
            'pdb_id': pdb, 'instance': instance,
            'nanobody_chain': chain['label'] if chain else '',
            'vh_length': len(vh),
            'vh_alignment_identity': round(best['identity'], 4) if best else 0,
            'vh_alignment_coverage': round(best['coverage'], 4) if best else 0,
            'nanobody_mapping_status': 'CANDIDATE_MAPPED' if good else 'REVIEW',
            'nanobody_residue_status_counts': dict(nb_counts),
            'antigen_polymer_residues': ag_count,
            'antigen_chain_mapping_issues': ag_issue,
        }
        summary_rows.append(item)
        print(pdb, instance, 'NB=', item['nanobody_chain'],
              'identity=', item['vh_alignment_identity'],
              'coverage=', item['vh_alignment_coverage'],
              'NB_Status=', dict(nb_counts),
              'AG_residues=', ag_count, flush=True)

    DATA.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    def write_csv(path, rows):
        if not rows:
            raise RuntimeError(f'No rows for {path}')
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    nb_path = DATA / 'sabdab2_pilot_nanobody_residue_mapping.csv'
    ag_path = DATA / 'sabdab2_pilot_antigen_residue_mapping.csv'
    write_csv(nb_path, nb_out)
    write_csv(ag_path, ag_out)
    summary_path = REPORT / 'sabdab2_pilot_residue_mapping_summary.json'
    summary_path.write_text(json.dumps({
        'pilot_instances': len(pilots),
        'nanobody_residue_rows': len(nb_out),
        'antigen_residue_rows': len(ag_out),
        'nanobody_mapping_status_counts': dict(Counter(r['mapping_status'] for r in nb_out)),
        'antigen_mapping_status_counts': dict(Counter(r['mapping_status'] for r in ag_out)),
        'per_instance': summary_rows,
        'imgt_numbering_verified': False,
        'processed_sabdab2_structure_verified': False,
        'note': 'Mapping is sequence-alignment-based and provisional; CCD noncanonical parents not yet validated.'
    }, indent=2), encoding='utf-8')
    print('\n=== PILOT RESIDUE MAPPING ===')
    print('Instances:', len(pilots), 'Nanobody rows:', len(nb_out), 'Antigen rows:', len(ag_out))
    print('Nanobody status:', dict(Counter(r['mapping_status'] for r in nb_out)))
    print('Antigen status:', dict(Counter(r['mapping_status'] for r in ag_out)))
    print('Saved:', nb_path, ag_path, summary_path)

if __name__ == '__main__':
    main()
