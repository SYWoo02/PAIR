#!/usr/bin/env python3
"""PAIR-3D NAI pilot Step 02-B: read-only curated metadata vs mmCIF audit.

Does NOT apply assembly transforms, claim biological assembly correctness,
or validate DeepNano binding-site sequence indices.
"""
import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1


def read_rows(path):
    with path.open('r', encoding='utf-8-sig', newline='') as h:
        return list(csv.DictReader(h))


def read_selected_maps(path, instances):
    out = defaultdict(list)
    with path.open('r', encoding='utf-8-sig', newline='') as h:
        for row in csv.DictReader(h):
            if row.get('instance', '') in instances:
                out[row['instance']].append(row)
    return out


def cv(d, name):
    v = d.get(name, [])
    if isinstance(v, list):
        return v
    return [v] if v is not None else []


def valid(v):
    return str(v).strip() not in ('', '.', '?', 'None')


def to_aa(comp):
    if not valid(comp):
        return None
    s = str(comp).strip().upper()
    if len(s) == 1 and s in 'ACDEFGHIKLMNPQRSTVWY':
        return s
    if s == 'MSE':
        return 'M'
    if s == 'SEC':
        return 'U'
    if s == 'PYL':
        return 'O'
    result = seq1(s, undef_code='?')
    return result if result != '?' and len(result) == 1 else None


def load_cif(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as h:
            return MMCIF2Dict(h)
    return MMCIF2Dict(str(path))


def atom_index(cif):
    labels = cv(cif, '_atom_site.label_asym_id')
    auths = cv(cif, '_atom_site.auth_asym_id')
    seqs = cv(cif, '_atom_site.label_seq_id')
    comps = cv(cif, '_atom_site.label_comp_id')
    elems = cv(cif, '_atom_site.type_symbol')
    models = cv(cif, '_atom_site.pdbx_PDB_model_num')
    n = len(labels)
    if not n:
        raise ValueError('empty _atom_site.label_asym_id')
    if any(len(col) != n for col in (auths, seqs, comps, elems)):
        raise ValueError('inconsistent atom_site required column sizes')
    if len(models) != n:
        if models:
            raise ValueError('inconsistent model column size')
        models = ['1'] * n
    model = models[0]
    auth_by_chain = defaultdict(set)
    residues = defaultdict(lambda: defaultdict(set))
    atoms_by_chain = Counter()
    for lab, auth, seq, comp, elem, mod in zip(labels, auths, seqs, comps, elems, models):
        if mod != model or str(elem).upper() in {'H', 'D'}:
            continue
        auth_by_chain[lab].add(auth)
        atoms_by_chain[lab] += 1
        if valid(seq):
            residues[lab][str(seq)].add(str(comp).upper())
    return model, auth_by_chain, residues, atoms_by_chain


def parse_operator_expression(expr):
    """Return operator IDs when syntax is simple; otherwise None (review).

    Supports e.g. 1, (1-3), (1,2), (1-3)(4,5). This is a membership
    check, NOT expansion or validation of operator application/order.
    """
    if not valid(expr):
        return set()
    s = str(expr).replace(' ', '')
    if not re.fullmatch(r'[A-Za-z0-9_(),-]+', s):
        return None
    tokens = [x for x in re.split(r'[(),]', s) if x]
    if not tokens or s.count('(') != s.count(')'):
        return None
    result = set()
    for t in tokens:
        if '-' in t:
            m = re.fullmatch(r'(\d+)-(\d+)', t)
            if not m:
                return None
            a, b = int(m.group(1)), int(m.group(2))
            if a > b or b - a > 10000:
                return None
            result.update(str(v) for v in range(a, b + 1))
        else:
            result.add(t)
    return result


def inspect_assembly(cif, row):
    ids = cv(cif, '_pdbx_struct_assembly_gen.assembly_id')
    chains = cv(cif, '_pdbx_struct_assembly_gen.asym_id_list')
    exprs = cv(cif, '_pdbx_struct_assembly_gen.oper_expression')
    oper_ids = set(cv(cif, '_pdbx_struct_oper_list.id'))
    nb = row['nb_chain']; ag = row['ag_chain']
    recorded_aid = (row.get('assembly_id') or '').strip()
    out = {'assembly_id_recorded': recorded_aid,
           'assembly_metadata_status': 'REVIEW',
           'assembly_detail': '',
           'shared_assembly_ids': '',
           'operator_ids_missing': '',
           'assembly_operator_applied': 'FALSE'}
    if not (ids and len(ids) == len(chains) == len(exprs)):
        out['assembly_detail'] = 'assembly_gen missing or inconsistent'
        return out
    members = defaultdict(set)
    op_by_assembly_chain = defaultdict(set)
    missing = set()
    invalid_expr = False
    for aid, asym, expr in zip(ids, chains, exprs):
        chset = {c.strip() for c in asym.split(',') if c.strip()}
        members[aid].update(chset)
        ops = parse_operator_expression(expr)
        if ops is None:
            invalid_expr = True
        else:
            missing |= (ops - oper_ids)
            for c in chset:
                op_by_assembly_chain[(aid, c)].update(ops)
    shared = sorted(aid for aid, cset in members.items() if nb in cset and ag in cset)
    out['shared_assembly_ids'] = ';'.join(shared)
    out['operator_ids_missing'] = ';'.join(sorted(missing))
    if missing:
        out['assembly_metadata_status'] = 'FAIL'
        out['assembly_detail'] = 'assembly_gen references missing operator IDs'
    elif recorded_aid and recorded_aid not in shared:
        out['assembly_metadata_status'] = 'FAIL'
        out['assembly_detail'] = 'recorded assembly ID does not include both chains'
    elif invalid_expr:
        out['assembly_detail'] = 'complex/unknown operator expression; manual review'
    elif not shared:
        out['assembly_detail'] = 'no shared generated assembly for both chains'
    else:
        # Check operator-ID references only, not exact operator sequence/copy.
        all_recorded_ok = True
        unverifiable = False
        for role, chain in (('nb', nb), ('ag', ag)):
            raw = (row.get(role + '_operator_sequence') or '').strip()
            if not raw:
                continue
            ids_in_record = parse_operator_expression(raw)
            if ids_in_record is None:
                unverifiable = True
                continue
            relevant = set()
            for aid in ([recorded_aid] if recorded_aid else shared):
                relevant |= op_by_assembly_chain.get((aid, chain), set())
            if not ids_in_record.issubset(relevant):
                all_recorded_ok = False
        if not all_recorded_ok:
            out['assembly_metadata_status'] = 'FAIL'
            out['assembly_detail'] = 'recorded operator IDs not among generated chain operators'
        elif unverifiable:
            out['assembly_detail'] = 'operator sequence syntax needs review'
        elif not recorded_aid:
            out['assembly_metadata_status'] = 'REVIEW'
            out['assembly_detail'] = 'shared assembly exists; no specific assembly selected'
        else:
            out['assembly_metadata_status'] = 'PASS'
            out['assembly_detail'] = 'assembly/chain/operator ID metadata consistent; coordinates not transformed'
    return out


def compare_map(map_rows, chain, observed, role):
    """Compare original_label_seq_id to observed atom_site.label_seq_id + AA.

    Missing coordinates are REVIEW (not contradictions). Wrong observed
    residue identity is FAIL when a sequence character is available.
    """
    pref = role + '_'
    positions = defaultdict(list)
    for r in map_rows:
        if str(r.get('original_label_chain', '')).strip() != chain:
            continue
        seq = r.get('original_label_seq_id', '')
        if valid(seq):
            positions[str(seq)].append(r)
    counts = Counter()
    examples = []
    for seq, entries in positions.items():
        if seq not in observed:
            counts['not_observed'] += 1
            continue
        current = {to_aa(x) for x in observed[seq]}
        current.discard(None)
        expected = set()
        for entry in entries:
            aa = to_aa(entry.get('original_observed_amino_acid'))
            if aa:
                expected.add(aa)
        if len(expected) > 1 or len(current) > 1:
            counts['identity_ambiguous'] += 1
            examples.append('%s:%s vs %s' % (seq, sorted(expected), sorted(current)))
        elif expected and current:
            if expected == current:
                counts['identity_match'] += 1
            else:
                counts['identity_mismatch'] += 1
                examples.append('%s:%s vs %s' % (seq, sorted(expected), sorted(current)))
        else:
            counts['identity_unchecked'] += 1
    total = len(positions)
    out = {
        pref + 'expected_positions': total,
        pref + 'observed_positions': len(observed),
        pref + 'position_overlap': total - counts['not_observed'],
        pref + 'identity_match': counts['identity_match'],
        pref + 'identity_mismatch': counts['identity_mismatch'],
        pref + 'identity_ambiguous': counts['identity_ambiguous'],
        pref + 'identity_unchecked': counts['identity_unchecked'],
        pref + 'not_observed': counts['not_observed'],
        pref + 'mismatch_examples': ';'.join(examples[:8]),
    }
    if not total:
        out[pref + 'mapping_status'] = 'REVIEW'
    elif counts['identity_mismatch']:
        out[pref + 'mapping_status'] = 'FAIL'
    elif counts['not_observed'] or counts['identity_ambiguous'] or counts['identity_unchecked']:
        out[pref + 'mapping_status'] = 'REVIEW'
    else:
        out[pref + 'mapping_status'] = 'PASS'
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project-root', default=None,
                    help='PAIR-3D root (default: script parent directory auto-discovery)')
    args = ap.parse_args()
    root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parents[3]
    data = root / 'data_curation'
    pilot = root / 'experiments/01_nai_interface_pilot'
    selected = read_rows(pilot / 'outputs/selection/pilot_20_manifest.csv')
    instances = {r['instance'] for r in selected if r['source_dataset'] == 'SAbDab2'}
    nbmaps = read_selected_maps(data / 'processed/sabdab2/sabdab2_full_nanobody_residue_mapping.csv', instances)
    agmaps = read_selected_maps(data / 'processed/sabdab2/sabdab2_full_antigen_residue_mapping.csv', instances)
    instmap = {r['instance']: r for r in read_rows(data / 'processed/sabdab2/sabdab2_full_instance_mapping.csv')
               if r.get('instance') in instances}
    dnqcs = {r['sample_id']: r for r in read_rows(data / 'processed/deepnano/deepnano_interface_contact_qc.csv')}
    outdir = pilot / 'outputs/structure_resolution'
    outdir.mkdir(parents=True, exist_ok=True)
    results = []
    for row in selected:
        out = {k: row.get(k, '') for k in ('pilot_id', 'selection_group', 'source_dataset',
                   'instance', 'pdb_id', 'nb_chain', 'ag_chain', 'assembly_id')}
        out['structure_path'] = row['structure_path']
        out['structure_file_exists'] = Path(row['structure_path']).is_file()
        out['coordinate_frame'] = 'source_asymmetric_unit'
        out['overall_status'] = 'REVIEW'
        try:
            cif = load_cif(Path(row['structure_path']))
            model, auth, observed, atom_counts = atom_index(cif)
            nb, ag = row['nb_chain'], row['ag_chain']
            out['inspected_model'] = model
            out['nb_heavy_atoms'] = atom_counts.get(nb, 0)
            out['ag_heavy_atoms'] = atom_counts.get(ag, 0)
            out['nb_auth_in_cif'] = ';'.join(sorted(auth.get(nb, set())))
            out['ag_auth_in_cif'] = ';'.join(sorted(auth.get(ag, set())))
            out['chain_status'] = 'PASS' if atom_counts.get(nb, 0) and atom_counts.get(ag, 0) else 'FAIL'
            if row['source_dataset'] == 'SAbDab2':
                instance = row['instance']
                m = instmap.get(instance, {})
                expected_nb_auth = str(m.get('nanobody_auth_chain') or '').strip()
                expected_nb_label = str(m.get('nanobody_label_chain') or '').strip()
                if expected_nb_label and expected_nb_label != nb:
                    out['chain_status'] = 'FAIL'
                if expected_nb_auth and expected_nb_auth not in auth.get(nb, set()):
                    out['chain_status'] = 'FAIL'
                out['expected_nb_auth_from_mapping'] = expected_nb_auth
                out['expected_nb_label_from_mapping'] = expected_nb_label
                out.update(compare_map(nbmaps.get(instance, []), nb, observed.get(nb, {}), 'nb'))
                out.update(compare_map(agmaps.get(instance, []), ag, observed.get(ag, {}), 'ag'))
            else:
                q = dnqcs.get(row['instance'], {})
                expected_nb_auth = str(q.get('nanobody_chain_auth') or '').strip()
                expected_ag_auth = str(q.get('antigen_chain_auth') or '').strip()
                out['expected_nb_auth_from_qc'] = expected_nb_auth
                out['expected_ag_auth_from_qc'] = expected_ag_auth
                if expected_nb_auth and expected_nb_auth not in auth.get(nb, set()):
                    out['chain_status'] = 'FAIL'
                if expected_ag_auth and expected_ag_auth not in auth.get(ag, set()):
                    out['chain_status'] = 'FAIL'
                out['nb_mapping_status'] = 'NOT_ASSESSED'
                out['ag_mapping_status'] = 'NOT_ASSESSED'
            out.update(inspect_assembly(cif, row))
            checks = [out.get('chain_status'), out.get('assembly_metadata_status')]
            if row['source_dataset'] == 'SAbDab2':
                checks += [out['nb_mapping_status'], out['ag_mapping_status']]
            out['overall_status'] = 'FAIL' if 'FAIL' in checks else 'REVIEW' if 'REVIEW' in checks else 'PASS_METADATA_ONLY'
        except Exception as e:
            out['overall_status'] = 'ERROR'
            out['error'] = '%s: %s' % (type(e).__name__, e)
        results.append(out)
        print('{:<14} {:<20} {:<18} CHAIN={:<6} NBMAP={:<12} AGMAP={:<12} ASM={:<6}'.format(
            row['pilot_id'], row['selection_group'], out['overall_status'],
            out.get('chain_status', '-'), out.get('nb_mapping_status', '-'),
            out.get('ag_mapping_status', '-'), out.get('assembly_metadata_status', '-')))
    fields = sorted({key for r in results for key in r})
    csv_path = outdir / '02b_curated_mmcif_consistency.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as h:
        w = csv.DictWriter(h, fieldnames=fields)
        w.writeheader(); w.writerows(results)
    summary = {
        'total': len(results),
        'overall_status_counts': dict(Counter(r['overall_status'] for r in results)),
        'chain_status_counts': dict(Counter(r.get('chain_status', 'ERROR') for r in results)),
        'assembly_metadata_status_counts': dict(Counter(r.get('assembly_metadata_status', 'ERROR') for r in results)),
        'sabd_ab_nb_mapping_counts': dict(Counter(r['nb_mapping_status'] for r in results
            if r['source_dataset'] == 'SAbDab2' and 'nb_mapping_status' in r)),
        'sabd_ab_ag_mapping_counts': dict(Counter(r['ag_mapping_status'] for r in results
            if r['source_dataset'] == 'SAbDab2' and 'ag_mapping_status' in r)),
        'disclaimer': 'Metadata audit only: no assembly coordinate transforms, DeepNano residue index alignment, or final label eligibility decision.'
    }
    summary_path = outdir / '02b_consistency_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n===== SUMMARY =====')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print('CSV:', csv_path)
    print('Summary:', summary_path)
    print('Read-only: source curation and structures unchanged.')

if __name__ == '__main__':
    main()
