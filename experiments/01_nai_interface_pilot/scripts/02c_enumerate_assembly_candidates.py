#!/usr/bin/env python3
"""PAIR-3D NAI Pilot 02c-1: enumerate mmCIF biological assembly copy pairs.

READ-ONLY audit. No coordinate transformations, contact calculation or biological
partner/label eligibility decisions are made here.

Required: Biopython (Bio.PDB.MMCIF2Dict). Python >=3.8.
"""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

MAX_OPERATIONS_PER_EXPRESSION = 10000
MAX_PAIRS_PER_INSTANCE = 100000


class AssemblyFormatError(ValueError):
    pass


def column(cif, key):
    v = cif.get(key)
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def table(cif, columns, required=True):
    values = [column(cif, name) for name in columns]
    if all(not x for x in values):
        if required:
            raise AssemblyFormatError('Missing table: ' + columns[0])
        return []
    lengths = [len(v) for v in values]
    if not all(n == lengths[0] and n > 0 for n in lengths):
        raise AssemblyFormatError('Inconsistent table columns {}: {}'.format(columns, lengths))
    return [dict(zip(columns, row)) for row in zip(*values)]


def load_cif(path):
    if path.suffix == '.gz':
        with gzip.open(str(path), 'rt', encoding='utf-8') as fh:
            return MMCIF2Dict(fh)
    return MMCIF2Dict(str(path))


def valid(x):
    return str(x).strip() not in ('', '.', '?', 'None')


def parse_group(content):
    """Parse comma-separated operator IDs and numeric ID ranges in a group."""
    if not content.strip():
        raise AssemblyFormatError('Empty operator group')
    ids = []
    for token in content.split(','):
        token = token.strip()
        if not token:
            raise AssemblyFormatError('Empty operator in ' + repr(content))
        match = re.fullmatch(r'(\d+)\s*-\s*(\d+)', token)
        if match:
            lo, hi = map(int, match.groups())
            if hi < lo or hi - lo + 1 > MAX_OPERATIONS_PER_EXPRESSION:
                raise AssemblyFormatError('Invalid/large operator range: ' + token)
            ids.extend(str(n) for n in range(lo, hi + 1))
        elif re.fullmatch(r'[A-Za-z0-9_]+', token):
            ids.append(token)
        else:
            raise AssemblyFormatError('Unsupported operator ID: ' + repr(token))
    if len(ids) > MAX_OPERATIONS_PER_EXPRESSION:
        raise AssemblyFormatError('Too many operators in group')
    # Preserve order, and remove duplicate IDs with no additional physical copy.
    return list(dict.fromkeys(ids))


def parse_expression(expression):
    """Return operator tuples in written order (leftmost applied last).

    wwPDB convention: (1,2)(3,4) => (1,3),(1,4),(2,3),(2,4),
    with coordinates transformed from right to left in Step 02c-2.
    """
    expression = re.sub(r'\s+', '', str(expression))
    if not expression or expression in ('.', '?'):
        raise AssemblyFormatError('Missing operator expression')
    if '(' not in expression and ')' not in expression:
        groups = [parse_group(expression)]
    else:
        matches = list(re.finditer(r'\(([^()]*)\)', expression))
        if not matches or ''.join(m.group(0) for m in matches) != expression:
            raise AssemblyFormatError('Unsupported expression syntax: ' + expression)
        groups = [parse_group(m.group(1)) for m in matches]
    count = 1
    for group in groups:
        count *= len(group)
        if count > MAX_OPERATIONS_PER_EXPRESSION:
            raise AssemblyFormatError('Operator expression exceeds safety limit: ' + expression)
    return list(itertools.product(*groups))


def get_operator_ids(cif):
    rows = table(cif, ['_pdbx_struct_oper_list.id'], required=False)
    return {r['_pdbx_struct_oper_list.id'] for r in rows}


def get_models_and_chains(cif):
    cols = ['_atom_site.label_asym_id', '_atom_site.pdbx_PDB_model_num', '_atom_site.type_symbol']
    labels = column(cif, cols[0])
    if not labels:
        raise AssemblyFormatError('Missing _atom_site.label_asym_id')
    models = column(cif, cols[1])
    elements = column(cif, cols[2])
    if not models:
        models = ['1'] * len(labels)
    if not elements or len(models) != len(labels) or len(elements) != len(labels):
        raise AssemblyFormatError('Invalid _atom_site model or element columns')
    # Follow 02a preflight: first model encountered, not lexical sort.
    model = models[0]
    observed = set()
    for label, mdl, element in zip(labels, models, elements):
        if mdl == model and element.upper() not in ('H', 'D'):
            observed.add(label)
    return model, observed


def read_manifest(path):
    with path.open('r', encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def candidate_key(pilot_id, assembly_id, nb, ag):
    raw = json.dumps([pilot_id, assembly_id, nb['chain'], list(nb['ops']), ag['chain'], list(ag['ops'])], separators=(',', ':'))
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()[:20]


def process_instance(row):
    pilot = row['pilot_id']
    nb_label = row['nb_chain'].strip()
    ag_label = row['ag_chain'].strip()
    result = {
        'pilot_id': pilot, 'selection_group': row['selection_group'],
        'source_dataset': row['source_dataset'], 'pdb_id': row['pdb_id'],
        'instance': row['instance'], 'nb_label_chain': nb_label, 'ag_label_chain': ag_label,
        'manifest_assembly_id': row.get('assembly_id', '').strip(),
        'manifest_nb_operator': row.get('nb_operator_sequence', '').strip(),
        'manifest_ag_operator': row.get('ag_operator_sequence', '').strip(),
        'candidate_assembly_count': 0, 'candidate_copy_pair_count': 0,
        'candidate_assembly_ids': '', 'all_assembly_ids': '',
        'selected_assembly_id': '', 'selection_status': 'NOT_SELECTED',
        'coordinates_transformed': False, 'contact_computed': False,
        'status': 'NOT_EVALUATED', 'issues': '',
    }
    candidate_rows = []
    copy_rows = []
    issues = []
    try:
        path = Path(row['structure_path'])
        if not path.is_file():
            raise AssemblyFormatError('Structure file missing: ' + str(path))
        cif = load_cif(path)
        model, observed = get_models_and_chains(cif)
        result['model_id'] = model
        result['nb_observed_in_asu'] = nb_label in observed
        result['ag_observed_in_asu'] = ag_label in observed
        if nb_label not in observed or ag_label not in observed:
            raise AssemblyFormatError('NB or AG label chain lacks heavy atoms in selected model')

        assembly_rows = table(cif, [
            '_pdbx_struct_assembly_gen.assembly_id',
            '_pdbx_struct_assembly_gen.asym_id_list',
            '_pdbx_struct_assembly_gen.oper_expression',
        ], required=False)
        if not assembly_rows:
            result['status'] = 'NO_ASSEMBLY_METADATA'
            return candidate_rows, copy_rows, result
        known_ids = get_operator_ids(cif)
        if not known_ids:
            result['status'] = 'NO_OPERATOR_METADATA'
            return candidate_rows, copy_rows, result

        assemblies = defaultdict(lambda: {'NB': {}, 'AG': {}})
        all_ids = set()
        for i, ar in enumerate(assembly_rows, start=1):
            aid = ar['_pdbx_struct_assembly_gen.assembly_id'].strip()
            all_ids.add(aid)
            chains = [c.strip() for c in ar['_pdbx_struct_assembly_gen.asym_id_list'].split(',')]
            if not any(c in (nb_label, ag_label) for c in chains):
                continue
            try:
                ops_list = parse_expression(ar['_pdbx_struct_assembly_gen.oper_expression'])
            except AssemblyFormatError as exc:
                issues.append('gen_row_{}:{}'.format(i, exc))
                continue
            unknown = {x for ops in ops_list for x in ops} - known_ids
            if unknown:
                issues.append('gen_row_{}:unknown_operators={}'.format(i, ','.join(sorted(unknown))))
                continue
            for chain, role in ((nb_label, 'NB'), (ag_label, 'AG')):
                if chain not in chains:
                    continue
                for ops in ops_list:
                    # If a chain appears in multiple gen rows with the same
                    # operator tuple, it is one copy; retain all source rows.
                    key = (chain, ops)
                    dest = assemblies[aid][role]
                    if key not in dest:
                        dest[key] = {'chain': chain, 'ops': ops, 'gen_rows': []}
                    dest[key]['gen_rows'].append(i)
        result['all_assembly_ids'] = ','.join(sorted(all_ids))
        common = []
        for aid in sorted(all_ids):
            nb_copies = list(assemblies[aid]['NB'].values())
            ag_copies = list(assemblies[aid]['AG'].values())
            for role, copies in (('NB', nb_copies), ('AG', ag_copies)):
                for copy in copies:
                    copy_rows.append({
                        'pilot_id': pilot, 'assembly_id': aid, 'model_id': model,
                        'role': role, 'label_asym_id': copy['chain'],
                        'operator_sequence_json': json.dumps(copy['ops']),
                        'gen_row_indices_json': json.dumps(copy['gen_rows']),
                    })
            if not nb_copies or not ag_copies:
                continue
            common.append(aid)
            if len(nb_copies) * len(ag_copies) + len(candidate_rows) > MAX_PAIRS_PER_INSTANCE:
                issues.append('candidate_pair_limit_exceeded_assembly_' + aid)
                result['status'] = 'ENUMERATION_LIMIT_REVIEW'
                break
            for nb, ag in itertools.product(nb_copies, ag_copies):
                candidate_rows.append({
                    'pilot_id': pilot, 'selection_group': row['selection_group'],
                    'source_dataset': row['source_dataset'], 'pdb_id': row['pdb_id'],
                    'instance': row['instance'], 'model_id': model,
                    'assembly_id': aid,
                    'candidate_id': candidate_key(pilot, aid, nb, ag),
                    'nb_label_asym_id': nb['chain'], 'ag_label_asym_id': ag['chain'],
                    'nb_operator_sequence_json': json.dumps(nb['ops']),
                    'ag_operator_sequence_json': json.dumps(ag['ops']),
                    'nb_gen_row_indices_json': json.dumps(nb['gen_rows']),
                    'ag_gen_row_indices_json': json.dumps(ag['gen_rows']),
                    'operator_application_order': 'right_to_left',
                    'metadata_only': 'TRUE', 'coordinates_transformed': 'FALSE',
                    'distance_A': '', 'biological_partner_confirmed': 'NOT_ASSESSED',
                    'candidate_status': 'VALID_METADATA_CANDIDATE',
                })

        result['candidate_assembly_ids'] = ','.join(common)
        result['candidate_assembly_count'] = len(common)
        result['candidate_copy_pair_count'] = len(candidate_rows)
        if result['status'] != 'ENUMERATION_LIMIT_REVIEW':
            if issues:
                result['status'] = 'INCOMPLETE_METADATA_REVIEW'
            elif not common:
                result['status'] = 'NO_SHARED_ASSEMBLY_REVIEW'
            elif len(candidate_rows) == 1:
                result['status'] = 'ONE_METADATA_CANDIDATE'
            else:
                result['status'] = 'MULTIPLE_METADATA_CANDIDATES'
        result['issues'] = '; '.join(issues)
        return candidate_rows, copy_rows, result
    except Exception as exc:
        result['status'] = 'ERROR'
        result['issues'] = '{}: {}'.format(type(exc).__name__, exc)
        return candidate_rows, copy_rows, result


def write_csv(path, records, fields):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=None)
    parser.add_argument('--manifest', type=Path, default=None)
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()
    root = (args.project_root or Path(__file__).resolve().parents[3]).resolve()
    pilot = root / 'experiments/01_nai_interface_pilot'
    manifest = args.manifest or pilot / 'outputs/selection/pilot_20_manifest.csv'
    out = args.output_dir or pilot / 'outputs/structure_resolution'
    out.mkdir(parents=True, exist_ok=True)
    chosen = read_manifest(manifest)
    if len(chosen) != 20:
        print('WARNING: input manifest contains {} instances, expected 20'.format(len(chosen)))
    all_candidates, all_copies, summaries = [], [], []
    for row in chosen:
        candidates, copies, summary = process_instance(row)
        all_candidates.extend(candidates)
        all_copies.extend(copies)
        summaries.append(summary)
        print('{:<15} {:<22} {:<33} assemblies={:<3} copy_pairs={:<5} {}'.format(
            summary['pilot_id'], summary['selection_group'], summary['status'],
            summary['candidate_assembly_count'], summary['candidate_copy_pair_count'],
            summary['issues'][:95]))

    candidate_fields = [
        'pilot_id','selection_group','source_dataset','pdb_id','instance','model_id',
        'assembly_id','candidate_id','nb_label_asym_id','ag_label_asym_id',
        'nb_operator_sequence_json','ag_operator_sequence_json',
        'nb_gen_row_indices_json','ag_gen_row_indices_json','operator_application_order',
        'metadata_only','coordinates_transformed','distance_A',
        'biological_partner_confirmed','candidate_status',
    ]
    summary_fields = [
        'pilot_id','selection_group','source_dataset','pdb_id','instance',
        'nb_label_chain','ag_label_chain','model_id','manifest_assembly_id',
        'manifest_nb_operator','manifest_ag_operator','nb_observed_in_asu',
        'ag_observed_in_asu','all_assembly_ids','candidate_assembly_ids',
        'candidate_assembly_count','candidate_copy_pair_count',
        'selected_assembly_id','selection_status','coordinates_transformed',
        'contact_computed','status','issues',
    ]
    copy_fields = ['pilot_id','assembly_id','model_id','role','label_asym_id',
                   'operator_sequence_json','gen_row_indices_json']
    write_csv(out / '02c_assembly_candidates.csv', all_candidates, candidate_fields)
    write_csv(out / '02c_assembly_chain_copies.csv', all_copies, copy_fields)
    write_csv(out / '02c_assembly_enumeration_per_instance.csv', summaries, summary_fields)
    report = {
        'instances': len(summaries), 'candidate_copy_pairs': len(all_candidates),
        'chain_copy_records': len(all_copies),
        'status_counts': dict(Counter(r['status'] for r in summaries)),
        'critical_assumptions': [
            'Uses first atom_site model in file; no model-selection adjudication',
            'No assembly is selected by this stage',
            'No coordinates transformed; no distance or contact computation',
            'Copy pairs are metadata candidates, not validated binding partners',
            'No shared assembly is flagged for manual review, never rescued by ASU contact',
            'Expressions applied right-to-left in coordinate transformation stage',
        ],
    }
    (out / '02c_assembly_enumeration_summary.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n===== ENUMERATION SUMMARY =====')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print('Output folder:', out)
    print('Original curation files and source structures unchanged.')

if __name__ == '__main__':
    main()
