#!/usr/bin/env python3
"""SAbDab2 Step 7-C: actual biological-assembly transformed geometry for P3 pairs.

Reads Step 7-B P3 queue and source mmCIF. Builds chain copies from
_pdbx_struct_assembly_gen and _pdbx_struct_oper_list, then measures distances
between every NB/AG copy pair IN THE SAME ASSEMBLY. No automatic exclusions.

Dependencies: gemmi, numpy, scipy. Does not modify inputs.
"""
import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree


def norm(v):
    s = str(v or '').strip()
    return '' if s in ('?', '.') else s


def read_csv(p):
    with p.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(p, rows, columns):
    with p.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def cif_rows(block, name):
    d = block.get_mmcif_category(name)
    if not d:
        return []
    length = len(next(iter(d.values())))
    return [{k: norm(v[i]) for k, v in d.items()} for i in range(length)]


def read_cif(path):
    if str(path).endswith('.gz'):
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            return gemmi.cif.read_string(f.read()).sole_block()
    return gemmi.cif.read_file(str(path)).sole_block()


def parse_range_list(s):
    result = []
    for tok in s.split(','):
        tok = tok.strip()
        if not tok:
            continue
        if re.fullmatch(r'\d+-\d+', tok):
            a, b = map(int, tok.split('-'))
            if b < a or b-a > 2000:
                raise ValueError('Unsupported operator range ' + tok)
            result.extend(map(str, range(a, b+1)))
        else:
            result.append(tok)
    return result


def operator_sequences(expression):
    s = norm(expression).replace(' ', '')
    if not s:
        raise ValueError('Empty assembly operator expression')
    # (1-3)(4,5) -> cartesian products, operations applied right to left
    groups = re.findall(r'\(([^()]*)\)', s)
    if groups:
        if ''.join('('+g+')' for g in groups) != s:
            raise ValueError('Unsupported operator expression: ' + s)
        seqs = [()]
        for g in groups:
            values = parse_range_list(g)
            seqs = [p+(x,) for p in seqs for x in values]
            if len(seqs) > 10000:
                raise ValueError('Too many operator combinations')
        return seqs
    return [(x,) for x in parse_range_list(s)]


def read_ops(block):
    ops = {}
    for r in cif_rows(block, '_pdbx_struct_oper_list.'):
        oid = r.get('id', '')
        if not oid:
            continue
        R = np.array([[float(r[f'matrix[{i}][{j}]']) for j in (1,2,3)] for i in (1,2,3)], dtype=float)
        t = np.array([float(r[f'vector[{i}]']) for i in (1,2,3)], dtype=float)
        ops[oid] = (R, t)
    return ops


def combine_operations(seq, ops):
    # Transform x by rightmost operator first: A(B(x)) for (A)(B).
    R, t = np.eye(3), np.zeros(3)
    for oid in reversed(seq):
        Ri, ti = ops[oid]
        R, t = Ri @ R, Ri @ t + ti
    return R, t


def atom_coords(block, chains):
    grouped = defaultdict(list)
    seen = set()
    first_model = None
    for r in cif_rows(block, '_atom_site.'):
        if r.get('group_PDB') != 'ATOM':
            continue
        model = r.get('pdbx_PDB_model_num') or '1'
        if first_model is None:
            first_model = model
        if model != first_model:
            continue
        chain = r.get('label_asym_id', '')
        if chain not in chains:
            continue
        elem = (r.get('type_symbol') or '').upper()
        if elem in ('H','D'):
            continue
        alt = r.get('label_alt_id', '')
        if alt not in ('', 'A'):
            continue
        try:
            occ = float(r.get('occupancy') or '1')
            xyz = tuple(float(r[f'Cartn_{ax}']) for ax in ('x','y','z'))
            if occ <= 0 or not np.all(np.isfinite(xyz)):
                continue
        except (ValueError, KeyError):
            continue
        residue = r.get('label_seq_id', '')
        atom = r.get('label_atom_id', '')
        key = (chain, residue, atom)
        if key in seen:
            continue
        seen.add(key)
        grouped[chain].append(xyz)
    return {c: np.asarray(v, dtype=float).reshape(-1,3) for c,v in grouped.items()}


def min_distance(a, b):
    if len(a) == 0 or len(b) == 0:
        return None, 0
    # Tree gives exact closest inter-set atom distance, without allocating N*M.
    d, _ = cKDTree(b).query(a, k=1, workers=1)
    return float(np.min(d)), int(np.sum(d <= 5.0))


def validate_row(row, block, max_copies):
    nb = norm(row['nb_label_chain']); ag = norm(row['ag_label_chain'])
    if not nb or not ag:
        return {'assembly_geometry_status':'CHAIN_ID_MISSING'}
    gen = cif_rows(block, '_pdbx_struct_assembly_gen.')
    ops = read_ops(block)
    if not gen or not ops:
        return {'assembly_geometry_status':'ASSEMBLY_METADATA_INSUFFICIENT'}
    copies = defaultdict(lambda: defaultdict(set))
    errors = []
    for r in gen:
        aid = r.get('assembly_id')
        asym = {x.strip() for x in r.get('asym_id_list','').split(',') if x.strip()}
        selected = asym & {nb, ag}
        if not aid or not selected:
            continue
        try:
            sequences = operator_sequences(r.get('oper_expression'))
            for seq in sequences:
                missing = [x for x in seq if x not in ops]
                if missing:
                    raise ValueError('Unknown operation ID(s): ' + ','.join(missing))
                for ch in selected:
                    copies[aid][ch].add(seq)
        except (ValueError,KeyError) as exc:
            errors.append(f'{aid}:{exc}')
    if errors:
        return {'assembly_geometry_status':'OPERATOR_PARSE_ERROR', 'assembly_errors':';'.join(errors)[:400]}
    if sum(len(c) for v in copies.values() for c in v.values()) > max_copies:
        return {'assembly_geometry_status':'COPY_LIMIT_EXCEEDED'}
    coords = atom_coords(block, {nb, ag})
    if nb not in coords or ag not in coords:
        return {'assembly_geometry_status':'SOURCE_ATOMS_MISSING', 'nb_atom_count':len(coords.get(nb, [])), 'ag_atom_count':len(coords.get(ag, []))}
    best = None
    examined = 0
    eligible_asm = 0
    for aid, chain_seqs in copies.items():
        if nb not in chain_seqs or ag not in chain_seqs:
            continue
        eligible_asm += 1
        ncopy = {seq: coords[nb] @ combine_operations(seq, ops)[0].T + combine_operations(seq, ops)[1] for seq in chain_seqs[nb]}
        acopy = {seq: coords[ag] @ combine_operations(seq, ops)[0].T + combine_operations(seq, ops)[1] for seq in chain_seqs[ag]}
        for ns, nc in ncopy.items():
            for aseq, ac in acopy.items():
                examined += 1
                dist, nwithin = min_distance(nc, ac)
                if dist is not None and (best is None or dist < best['assembly_min_distance_A']):
                    best = {'assembly_id':aid, 'nb_operator_sequence':'*'.join(ns),
                            'ag_operator_sequence':'*'.join(aseq), 'assembly_min_distance_A':round(dist, 4),
                            'nb_atoms_within_5A_of_ag':nwithin}
    if best is None:
        return {'assembly_geometry_status':'NO_SHARED_GENERATED_ASSEMBLY', 'shared_assemblies_reconstructed':eligible_asm,
                'copy_pairs_tested':examined, 'nb_atom_count':len(coords[nb]), 'ag_atom_count':len(coords[ag])}
    distance = best['assembly_min_distance_A']
    status = 'ASSEMBLY_CONTACT_LE_5A' if distance <= 5 else 'ASSEMBLY_NEAR_5_TO_10A' if distance <= 10 else 'ASSEMBLY_DISTANT_GT_10A'
    return {'assembly_geometry_status':status, 'shared_assemblies_reconstructed':eligible_asm,
            'copy_pairs_tested':examined, 'nb_atom_count':len(coords[nb]), 'ag_atom_count':len(coords[ag]), **best}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('./data_curation'))
    ap.add_argument('--input', type=Path)
    ap.add_argument('--output-dir', type=Path)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max-copies', type=int, default=1000)
    args = ap.parse_args()
    path = args.input or args.root / 'reports/sabdab2/partner_assembly_qc/step7b/07b_assembly_reconstruction_queue.csv'
    out_dir = args.output_dir or args.root / 'reports/sabdab2/partner_assembly_qc/step7c'
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_csv(path)
    if args.limit:
        rows = rows[:args.limit]
    cache = {}
    results = []
    for idx, row in enumerate(rows, 1):
        r = dict(row)
        raw = norm(row.get('source_structure_path'))
        source = Path(raw) if raw else None
        if source and not source.is_absolute():
            source = args.root / source
        try:
            if source is None or not source.is_file():
                status = {'assembly_geometry_status':'SOURCE_FILE_MISSING'}
            else:
                if str(source) not in cache:
                    cache[str(source)] = read_cif(source)
                status = validate_row(row, cache[str(source)], args.max_copies)
        except Exception as exc:
            status = {'assembly_geometry_status':'VALIDATION_ERROR', 'assembly_errors':str(exc)[:400]}
        r.update(status)
        results.append(r)
        print(f"PROCESSED {idx}/{len(rows)} {row.get('pdb_id','')} {r['assembly_geometry_status']}", flush=True)
    fields = list(rows[0].keys()) if rows else []
    fields += [x for x in ['assembly_geometry_status','assembly_errors','assembly_id','nb_operator_sequence',
                            'ag_operator_sequence','assembly_min_distance_A','shared_assemblies_reconstructed',
                            'copy_pairs_tested','nb_atom_count','ag_atom_count','nb_atoms_within_5A_of_ag'] if x not in fields]
    write_csv(out_dir/'07c_assembly_geometry_audit.csv', results, fields)
    unresolved = [r for r in results if r['assembly_geometry_status'] != 'ASSEMBLY_CONTACT_LE_5A']
    write_csv(out_dir/'07c_assembly_review_queue.csv', unresolved, fields)
    summary = {'input':str(path),'evaluated_pair_rows':len(results),
               'evaluated_unique_pdb':len({r.get('pdb_id') for r in results}),
               'status_counts':dict(Counter(r['assembly_geometry_status'] for r in results)),
               'review_rows':len(unresolved),
               'notes':['Only previously triaged P3 pairs are evaluated',
                        'Atom-site first-model and alternate location A/blank; positive occupancy',
                        'Operators applied to label_asym_id chain copies; minimum over pairs of copies in same annotated assembly',
                        'No inference of biological binding, no filtering or labels',
                        'Asymmetric-unit contact and reconstructed assembly contact are different measurements']}
    (out_dir/'07c_assembly_geometry_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for name in ('07c_assembly_geometry_audit.csv','07c_assembly_review_queue.csv','07c_assembly_geometry_summary.json'):
        print('SAVED',out_dir/name)

if __name__ == '__main__':
    main()
