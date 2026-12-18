#!/usr/bin/env python3
"""SAbDab2 mmCIF coordinate QC against previously generated residue mappings.

Validates label_asym_id/label_seq_id references to _atom_site, not contact labels.
Does not decide final training eligibility or treat UNOBSERVED as negative labels.
Requires: pip install gemmi
"""
import argparse
import csv
import json
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

try:
    import gemmi
except ImportError as exc:
    raise SystemExit('Install gemmi first: python3 -m pip install gemmi') from exc


def clean(x):
    return (x or '').strip()


def present(x):
    return clean(x).lower() not in {'', '?', '.', 'nan', 'none', 'null', 'na'}


def parse_int(x):
    try:
        return str(int(clean(x)))
    except (ValueError, TypeError):
        return None


def csvrows(path):
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def make_residue_index(db, nbfile, agfile):
    db.execute('CREATE TABLE residues (instance TEXT, side TEXT, chain TEXT, seq TEXT, auth TEXT, status TEXT)')
    for source, side in [(nbfile, 'NB'), (agfile, 'AG')]:
        buf = []
        for r in csvrows(source):
            buf.append((clean(r['instance']), side, clean(r['original_label_chain']),
                        parse_int(r['original_label_seq_id']), clean(r['original_auth_chain']),
                        clean(r['mapping_status'])))
            if len(buf) >= 30000:
                db.executemany('INSERT INTO residues VALUES (?,?,?,?,?,?)', buf)
                buf.clear()
        if buf:
            db.executemany('INSERT INTO residues VALUES (?,?,?,?,?,?)', buf)
    db.execute('CREATE INDEX idx_inst ON residues(instance)')
    db.commit()


def read_atom_index(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    data = block.get_mmcif_category('_atom_site.')
    if not data:
        raise ValueError('mmCIF has no _atom_site records')
    n = len(data.get('label_asym_id', []))
    if not n or 'label_seq_id' not in data:
        raise ValueError('missing _atom_site.label_asym_id or label_seq_id')
    chain = data['label_asym_id']
    seq = data['label_seq_id']
    auth = data.get('auth_asym_id', [''] * n)
    atoms = data.get('type_symbol', [''] * n)
    atom_names = data.get('label_atom_id', [''] * n)
    alt = data.get('label_alt_id', [''] * n)
    occupancy = data.get('occupancy', ['1'] * n)
    keys = defaultdict(lambda: {'heavy': 0, 'ca': 0, 'auth': set(), 'altloc': 0})
    chains = set()
    for j in range(n):
        c = clean(chain[j]); s = parse_int(seq[j])
        if not c or s is None:
            continue
        chains.add(c)
        try:
            occ = float(occupancy[j])
        except (ValueError, TypeError):
            occ = 0.0
        if occ <= 0:
            continue
        k = keys[(c, s)]
        if present(auth[j]):
            k['auth'].add(clean(auth[j]))
        if clean(atoms[j]).upper() not in ('H', 'D'):
            k['heavy'] += 1
        if clean(atom_names[j]).upper() == 'CA' and clean(atoms[j]).upper() == 'C':
            k['ca'] += 1
        if present(alt[j]):
            k['altloc'] += 1
    return keys, chains, n


def dump_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('./data_curation'))
    p.add_argument('--limit', type=int, default=0, help='Limit number of instances; 0 means all')
    args = p.parse_args()
    root = args.root
    base = root / 'processed/sabdab2'
    reportdir = root / 'reports/sabdab2/structure_qc'
    reportdir.mkdir(parents=True, exist_ok=True)
    instances = list(csvrows(base / 'sabdab2_full_instance_mapping.csv'))
    if args.limit:
        instances = instances[:args.limit]

    # Temporary SQLite index avoids retaining ~2 million residue records in Python memory.
    with tempfile.TemporaryDirectory(prefix='sabdab2_qc_') as temp:
        db = sqlite3.connect(str(Path(temp) / 'residues.sqlite'))
        print('INDEXING RESIDUE MAPPINGS ...', flush=True)
        make_residue_index(db, base / 'sabdab2_full_nanobody_residue_mapping.csv',
                           base / 'sabdab2_full_antigen_residue_mapping.csv')
        cache_path = None
        atom_index = None
        chainset = None
        atom_count = 0
        results = []
        issue_counts = Counter()
        for k, instance in enumerate(instances, 1):
            ident = clean(instance['instance'])
            raw_path = clean(instance.get('source_structure_path'))
            path = Path(raw_path) if present(raw_path) else None
            if path and not path.is_absolute():
                path = root / path
            issues = set()
            stats = defaultdict(Counter)
            if path is None or not path.is_file():
                issues.add('FILE_MISSING')
                atom_index = None
            else:
                if cache_path != path:
                    try:
                        atom_index, chainset, atom_count = read_atom_index(path)
                    except Exception as exc:
                        atom_index = None
                        issues.add('MMCIF_PARSE_FAILED')
                        parse_error = f'{type(exc).__name__}: {exc}'[:300]
                    else:
                        parse_error = ''
                    cache_path = path
            if atom_index is not None:
                for side, chain, seq, auth, status in db.execute(
                    'SELECT side,chain,seq,auth,status FROM residues WHERE instance=?', (ident,)
                ):
                    stats[side]['rows'] += 1
                    if status != 'MAPPED':
                        continue
                    stats[side]['mapped'] += 1
                    if not present(chain) or seq is None:
                        stats[side]['missing_residue_key'] += 1
                        continue
                    entry = atom_index.get((chain, seq))
                    if not entry or entry['heavy'] == 0:
                        stats[side]['mapped_without_heavy_atoms'] += 1
                        continue
                    stats[side]['mapped_with_heavy_atoms'] += 1
                    if entry['ca']:
                        stats[side]['mapped_with_ca'] += 1
                    if present(auth) and entry['auth'] and auth not in entry['auth']:
                        stats[side]['auth_chain_mismatch'] += 1
                    if entry['altloc']:
                        stats[side]['mapped_with_altloc'] += 1
                for side in ('NB', 'AG'):
                    if stats[side]['mapped'] == 0:
                        issues.add(f'{side}_NO_MAPPED_RESIDUES')
                    if stats[side]['mapped_without_heavy_atoms']:
                        issues.add(f'{side}_MAPPED_COORDINATE_MISSING')
                    if stats[side]['auth_chain_mismatch']:
                        issues.add(f'{side}_AUTH_CHAIN_MISMATCH')
                    if stats[side]['missing_residue_key']:
                        issues.add(f'{side}_MISSING_RESIDUE_KEY')
            for issue in issues:
                issue_counts[issue] += 1
            result = {'instance': ident, 'pdb_id': clean(instance['pdb_id']),
                      'source_structure_path': str(path) if path else '',
                      'file_exists': bool(path and path.is_file()),
                      'parsed': atom_index is not None,
                      'atom_site_rows': atom_count if atom_index is not None else 0,
                      'nb_mapped': stats['NB']['mapped'],
                      'nb_with_heavy_atoms': stats['NB']['mapped_with_heavy_atoms'],
                      'nb_with_ca': stats['NB']['mapped_with_ca'],
                      'nb_mapped_missing_coordinates': stats['NB']['mapped_without_heavy_atoms'],
                      'nb_auth_chain_mismatches': stats['NB']['auth_chain_mismatch'],
                      'ag_mapped': stats['AG']['mapped'],
                      'ag_with_heavy_atoms': stats['AG']['mapped_with_heavy_atoms'],
                      'ag_with_ca': stats['AG']['mapped_with_ca'],
                      'ag_mapped_missing_coordinates': stats['AG']['mapped_without_heavy_atoms'],
                      'ag_auth_chain_mismatches': stats['AG']['auth_chain_mismatch'],
                      'coordinate_audit_status': 'REVIEW' if issues else 'COORDINATE_PASS',
                      'issues': ';'.join(sorted(issues)),
                      'parse_error': parse_error if 'MMCIF_PARSE_FAILED' in issues else ''}
            results.append(result)
            if k % 100 == 0 or k == len(instances):
                print(f'PROCESSED {k}/{len(instances)} COORDINATE_PASS={sum(x["coordinate_audit_status"] == "COORDINATE_PASS" for x in results)}', flush=True)
        db.close()

    dump_csv(reportdir / '03_structure_coordinate_audit.csv', results)
    dump_csv(reportdir / '03_structure_review_queue.csv',
             [r for r in results if r['coordinate_audit_status'] == 'REVIEW'])
    summary = {'processed_instances': len(results),
               'coordinate_pass_instances': sum(r['coordinate_audit_status'] == 'COORDINATE_PASS' for r in results),
               'review_instances': sum(r['coordinate_audit_status'] == 'REVIEW' for r in results),
               'issue_instance_counts': dict(issue_counts),
               'total_nb_mapped_missing_coordinates': sum(r['nb_mapped_missing_coordinates'] for r in results),
               'total_ag_mapped_missing_coordinates': sum(r['ag_mapped_missing_coordinates'] for r in results),
               'limitations': [
                   'Does not verify residue amino-acid identity versus mmCIF sequence',
                   'Does not verify Euclidean coordinate values or geometric contacts',
                   'Does not resolve biological assemblies or chain-partner validity',
                   'Does not label paratopes or epitopes',
                   'COORDINATE_PASS is not final dataset eligibility',
               ]}
    (reportdir / '03_structure_qc_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('SAVED', reportdir / '03_structure_coordinate_audit.csv')
    print('SAVED', reportdir / '03_structure_review_queue.csv')
    print('SAVED', reportdir / '03_structure_qc_summary.json')


if __name__ == '__main__':
    main()
