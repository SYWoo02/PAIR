#!/usr/bin/env python3
"""STEP 06-A: inventory and optionally download SAbDab2 candidate mmCIF structures.

Read-only on existing source files. Reuse pilot and DeepNano structures first.
Saves unique-PDB and instance manifests, plus JSON summary. No files removed.
"""
import argparse
import csv
import gzip
import json
import re
import shutil
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import gemmi

ROOT = Path(__file__).resolve().parents[2]
SAB = ROOT / 'processed/sabdab2/sabdab2_nai_metadata_candidates.csv'
DEEP = ROOT / 'processed/deepnano/deepnano_curated_metadata.csv'
PILOT_DIR = ROOT / 'raw/sabdab2/original_cif'
OUT_CSV = ROOT / 'reports/sabdab2/sabdab2_structure_inventory.csv'
OUT_INST = ROOT / 'processed/sabdab2/sabdab2_nai_structure_source_manifest.csv'
OUT_JSON = ROOT / 'reports/sabdab2/sabdab2_structure_inventory_summary.json'


def load(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def pdb_normalize(s):
    s = str(s or '').strip().lower()
    if s.startswith('pdb_'):
        s = re.sub(r'^pdb_0+', '', s)
    return s


def get_pdb(row, cols):
    # Normalize CSV column names to lowercase.
    row = {
        str(k).strip().lower(): v
        for k, v in row.items()
    }

    for key in cols:
        v = row.get(key)
        if v and str(v).strip():
            value = pdb_normalize(v)
            if re.fullmatch(r'[a-z0-9]{4}', value):
                return value
    # Allow extraction from SAbDab ID, e.g. pdb_000010ne-B1
    for key in ('instance', 'candidate_id', 'sabdab_id', 'sabdab2_id', 'sabdab2_instance_id', 'id'):
        v = str(row.get(key, '')).lower()
        m = re.search(r'pdb_0*([a-z0-9]{4})(?:-|$)', v)
        if m:
            return m.group(1)
    raise ValueError(f'PDB ID not found: {row}')


def real_path(value):
    p = Path(str(value))
    if p.is_absolute():
        return p
    for base in (ROOT, ROOT.parent):
        candidate = base / p
        if candidate.is_file():
            return candidate
    return ROOT / p


def valid_cif(path):
    if not path.is_file() or path.stat().st_size == 0:
        return False, 'MISSING_OR_EMPTY'
    try:
        block = gemmi.cif.read_file(str(path)).sole_block()
        if not block.find_values('_atom_site.Cartn_x'):
            return False, 'NO_ATOM_COORDINATES'
        if not block.find_values('_entity_poly_seq.entity_id'):
            return False, 'NO_POLYMER_SEQUENCE'
        return True, ''
    except Exception as e:
        return False, f'PARSE_ERROR: {str(e)[:100]}'


def download(pdb, target, retries=3, timeout=45):
    url = f'https://files.rcsb.org/download/{pdb}.cif.gz'
    tmp = target.with_name(target.name + '.part')
    target.parent.mkdir(parents=True, exist_ok=True)
    error = ''
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'PAIR-3D-NAI-Curation/1.0'})
            with urllib.request.urlopen(req, timeout=timeout) as response, tmp.open('wb') as dest:
                shutil.copyfileobj(response, dest)
            with gzip.open(tmp, 'rb') as f:
                if not f.read(4096).lstrip().startswith(b'data_'):
                    raise ValueError('not a gzip-compressed mmCIF file')
            ok, reason = valid_cif(tmp)
            # gemmi may not recognise a .part suffix; rename for validation.
            if not ok and reason.startswith('PARSE_ERROR'):
                # A temporary .cif.gz is needed for implementations relying on extension.
                staged = target.with_name(target.stem + '.staged.cif.gz')
                tmp.replace(staged)
                ok, reason = valid_cif(staged)
                if ok:
                    staged.replace(target)
                    return True, ''
                staged.replace(tmp)
            elif ok:
                tmp.replace(target)
                return True, ''
            raise ValueError(reason)
        except Exception as e:
            error = str(e)[:240]
            tmp.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(min(2 ** attempt, 8))
    return False, error


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--download', action='store_true', help='download missing PDB structures')
    parser.add_argument('--limit', type=int, default=0, help='max missing PDBs to attempt; 0=all')
    args = parser.parse_args()

    instances = load(SAB)
    deepnano = load(DEEP)
    by_pdb = defaultdict(list)
    for row in instances:
        by_pdb[get_pdb(row, ('pdb_id', 'pdb', 'pdb_code', 'pdbid'))].append(row)
    deep_paths = defaultdict(set)
    for row in deepnano:
        pdb = get_pdb(row, ('pdb_id', 'pdb', 'pdb_code', 'pdbid'))
        if row.get('structure_path'):
            deep_paths[pdb].add(real_path(row['structure_path']))

    results = []
    missing = []
    for pdb in sorted(by_pdb):
        pilot = PILOT_DIR / f'{pdb}.cif.gz'
        paths = [('SABDAB2_ORIGINAL_CIF', pilot)]
        paths += [('DEEPNANO_CIF_REUSED', p) for p in sorted(deep_paths.get(pdb, []))]
        source = 'MISSING'
        path_used = ''
        errors = []
        for label, path in paths:
            if not path.is_file():
                continue
            good, error = valid_cif(path)
            if good:
                source = label
                path_used = str(path)
                break
            errors.append(f'{label}: {error}')
        row = {'pdb_id': pdb, 'instance_count': len(by_pdb[pdb]),
               'source_status': source, 'structure_path': path_used,
               'check_note': '; '.join(errors)}
        results.append(row)
        if source == 'MISSING':
            missing.append(row)

    print('=== STRUCTURE INVENTORY (BEFORE DOWNLOAD) ===')
    print('Instances:', len(instances), 'Unique PDB:', len(by_pdb))
    for status, count in sorted(Counter(r['source_status'] for r in results).items()):
        print(f'{status}: {count}')
    print('Missing PDB:', len(missing))

    if args.download:
        attempt_rows = missing[:args.limit] if args.limit else missing
        for i, row in enumerate(attempt_rows, 1):
            pdb = row['pdb_id']
            dest = PILOT_DIR / f'{pdb}.cif.gz'
            ok, err = download(pdb, dest)
            if ok:
                row['source_status'] = 'RCSB_DOWNLOADED'
                row['structure_path'] = str(dest)
                row['check_note'] = ''
            else:
                row['source_status'] = 'DOWNLOAD_FAILED'
                row['check_note'] = err
            if i % 50 == 0 or i == len(attempt_rows):
                print(f'DOWNLOAD_ATTEMPTED {i}/{len(attempt_rows)}', flush=True)

    fields = ['pdb_id', 'instance_count', 'source_status', 'structure_path', 'check_note']
    write_csv(OUT_CSV, results, fields)
    result_idx = {r['pdb_id']: r for r in results}
    instance_manifest = []
    for pdb, entries in by_pdb.items():
        source = result_idx[pdb]
        for row in entries:
            item = dict(row)
            item['source_structure_path'] = source['structure_path']
            item['source_structure_status'] = source['source_status']
            item['source_structure_note'] = source['check_note']
            instance_manifest.append(item)
    inst_fields = list(instances[0]) + ['source_structure_path', 'source_structure_status', 'source_structure_note']
    write_csv(OUT_INST, instance_manifest, inst_fields)

    status_counts = dict(Counter(r['source_status'] for r in results))
    summary = {
        'candidate_instances': len(instances), 'unique_pdb': len(by_pdb),
        'source_status_pdb_counts': status_counts,
        'usable_pdb': sum(v for k, v in status_counts.items() if k in {'SABDAB2_ORIGINAL_CIF', 'DEEPNANO_CIF_REUSED', 'RCSB_DOWNLOADED'}),
        'notes': [
            'DEEPNANO_CIF_REUSED is syntactically valid but not yet verified identical to RCSB original.',
            'No structural chain mapping or contact QC was performed in this step.',
            'PDBs can be rechecked using this script without downloading again.'
        ]}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n=== STRUCTURE INVENTORY (FINAL) ===')
    for status, count in sorted(status_counts.items()):
        print(f'{status}: {count}')
    print('Usable PDB:', summary['usable_pdb'], '/', len(by_pdb))
    print('Saved:', OUT_CSV)
    print('Saved:', OUT_INST)
    print('Saved:', OUT_JSON)


if __name__ == '__main__':
    main()
