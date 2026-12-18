#!/usr/bin/env python3
"""Re-audit Step 11-B PPIRef50K overlap with missing index interfaces.

Exact PDB-ID overlap is computed from ALL JSON interface IDs (complete).
Fragment sequence hits are re-filtered from existing full-ppi_6A hits and are
PARTIAL if any PPIRef50K interface is absent from the index. Missing hit never
proves absence of overlap. No source files or split assignments are modified.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def load_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        yield from csv.DictReader(handle)


def write_csv(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def stem(filename):
    n = Path(filename).name
    if n.endswith('.pdb.gz'):
        return n[:-7]
    if n.endswith('.pdb'):
        return n[:-4]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--subset-json', type=Path, required=True)
    parser.add_argument('--ppiref-dir', type=Path, help='Optional raw ppi_6A folder to audit missing files')
    parser.add_argument('--full-step11b-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    source = (args.full_step11b_dir or root/'reports/combined/step11b').resolve()
    out = (args.output_dir or root/'reports/combined/step11b_ppiref50k').resolve()
    out.mkdir(parents=True, exist_ok=True)

    subset = json.loads(args.subset_json.read_text(encoding='utf-8'))
    ids = subset.get('folds', {}).get('whole')
    if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
        raise ValueError('Expected nonempty unique folds.whole list')
    selected = set(ids)
    bad_ids = [i for i in ids if not isinstance(i, str) or not re.fullmatch(r'[0-9A-Za-z]{4}_.+_.+', i)]
    if bad_ids:
        raise ValueError(f'Invalid subset interface IDs: {bad_ids[:5]}')
    # Splitting on first underscore is safe for the 4-character PDB identifier.
    all_subset_pdbs = {x[:4].lower() for x in selected}

    required = {
        'index': source/'11b_ppiref_pdb_index.csv',
        'provenance': source/'11b_ppiref_fragment_sequence_sources.csv',
        'hits': source/'11b_ppiref_vs_nai_hits.tsv',
        'manifest': root/'reports/combined/step10c/10c_unified_nai_pair_manifest.csv',
    }
    missing_inputs = [str(p) for p in required.values() if not p.is_file()]
    if missing_inputs:
        raise FileNotFoundError('Required input files not found: '+', '.join(missing_inputs))

    found = defaultdict(list)
    for row in load_csv(required['index']):
        file_stem = stem(row.get('relative_path', ''))
        if file_stem in selected:
            found[file_stem].append(row)
    missing_ids = sorted(selected - set(found))
    duplicate_index = {x: len(v) for x,v in found.items() if len(v)>1}
    matched_paths = {r['relative_path'] for rs in found.values() for r in rs}

    # Optional real filesystem audit without assuming every path is available.
    raw_file_exists = Counter()
    if args.ppiref_dir:
        folder = args.ppiref_dir.resolve()
        if not folder.is_dir():
            raise NotADirectoryError(folder)
        for id_ in missing_ids:
            # PPIRef convention: ppi_6A / <PDB middle chars> / <interface>.pdb.
            # Check any already-existing path by looking under the directory once.
            raw_file_exists['missing_index_ids_checked'] += 1
        raw_names = set()
        for p in folder.rglob('*'):
            if p.is_file() and (p.name.endswith('.pdb') or p.name.endswith('.pdb.gz')):
                s = stem(p.name)
                if s in selected and s in set(missing_ids):
                    raw_names.add(s)
        raw_file_exists['missing_index_ids_found_on_disk'] = len(raw_names)
        raw_file_exists['missing_index_ids_absent_on_disk'] = len(missing_ids)-len(raw_names)
    else:
        raw_names = set()

    source_counts = Counter()
    fragids = set()
    for r in load_csv(required['provenance']):
        if r.get('file') in matched_paths:
            source_counts['selected_fragment_occurrences'] += 1
            if r.get('fragment_id'):
                fragids.add(r['fragment_id'])

    best = {}
    stats = Counter()
    filtered_lines = []
    with required['hits'].open(encoding='utf-8') as handle:
        for line in handle:
            cols = line.rstrip('\n').split('\t')
            if len(cols)<7:
                stats['malformed_input_hit_rows'] += 1
                continue
            query, target, identity, align_length, query_cov, target_cov = cols[:6]
            if query not in fragids:
                continue
            stats['selected_fragment_hit_rows'] += 1
            if not target.startswith(('NB_', 'AG_')):
                stats['malformed_selected_hit_rows'] += 1
                continue
            try:
                identity = float(identity)
                align_length = int(align_length)
                query_cov = float(query_cov)
                target_cov = float(target_cov)
            except ValueError:
                stats['malformed_selected_hit_rows'] += 1
                continue
            if identity < 0.90 or query_cov < 0.80 or align_length < 30:
                continue
            stats['retained_hit_rows'] += 1
            filtered_lines.append(line)
            candidate = (identity,align_length,query_cov,target_cov,query)
            if target not in best or best[target] < candidate:
                best[target] = candidate

    (out/'11b50k_filtered_fragment_hits.tsv').write_text(''.join(filtered_lines),encoding='utf-8')
    missing_rows = [{'interface_id': x, 'pdb_id':x[:4].lower(),
                     'observed_in_raw_folder': 'TRUE' if x in raw_names else 'FALSE' if args.ppiref_dir else 'NOT_CHECKED'}
                    for x in missing_ids]
    write_csv(out/'11b50k_missing_interface_ids.csv', ['interface_id','pdb_id','observed_in_raw_folder'], missing_rows)

    totals=Counter()
    output=[]
    for row in load_csv(required['manifest']):
        pdb_id = (row.get('pdb_id') or '').lower()
        nb = best.get(row.get('nb_sequence_id'))
        ag = best.get(row.get('ag_sequence_id'))
        record = dict(row)
        record.update({
            'ppiref50k_exact_pdb_overlap': str(pdb_id in all_subset_pdbs) if pdb_id else 'UNKNOWN',
            'ppiref50k_nb_fragment_hit_observed': str(bool(nb)),
            'ppiref50k_ag_fragment_hit_observed': str(bool(ag)),
            'ppiref50k_fragment_search_completeness': 'PARTIAL_INDEX' if missing_ids else 'FULL_INDEX_REUSED_SEARCH',
            'ppiref50k_nb_best_fragment_id': nb[4] if nb else '',
            'ppiref50k_ag_best_fragment_id': ag[4] if ag else '',
            'ppiref50k_nb_best_identity': nb[0] if nb else '',
            'ppiref50k_ag_best_identity': ag[0] if ag else '',
        })
        output.append(record)
        totals['nai_rows_with_exact_pdb_overlap'] += pdb_id in all_subset_pdbs
        totals['nai_rows_with_nb_fragment_hit_observed'] += bool(nb)
        totals['nai_rows_with_ag_fragment_hit_observed'] += bool(ag)
    if not output:
        raise ValueError('Empty NAI manifest')
    write_csv(out/'11b50k_nai_overlap_manifest.csv',list(output[0]),output)
    unique_nai_pdb_overlap = len({r.get('pdb_id','').lower() for r in output if r.get('pdb_id','').lower() in all_subset_pdbs})
    metrics = {
        'subset_interface_ids':len(selected),
        'subset_unique_pdb_ids_from_json':len(all_subset_pdbs),
        'matched_interface_files_in_index':len(found),
        'missing_interface_files_in_index':len(missing_ids),
        'matched_interface_fraction':round(len(found)/len(selected),6),
        'duplicate_index_matches':len(duplicate_index),
        'selected_fragment_occurrences':source_counts['selected_fragment_occurrences'],
        'selected_unique_fragment_sequences':len(fragids),
        'unique_nai_sequences_with_observed_hit':len(best),
        'nai_rows':len(output),
        'nai_unique_pdb_overlap':unique_nai_pdb_overlap,
        **dict(stats), **dict(totals), **dict(raw_file_exists),
    }
    summary = {
        'metrics':metrics,
        'audit_status': 'COMPLETE_PDB_ID_OVERLAP__PARTIAL_FRAGMENT_EVIDENCE' if missing_ids else 'COMPLETE_PDB_ID_OVERLAP__REUSED_FRAGMENT_EVIDENCE',
        'issues': {'missing_interface_index_rows':len(missing_ids),'duplicate_interface_index_rows':len(duplicate_index)},
        'notes':[
            'Exact PDB-ID overlap is derived from ALL folds.whole interface IDs, regardless of local file availability.',
            'Fragment hits are re-filtered from previous search results. An absent hit is NOT a negative homology verdict.',
            'Missing interface files may cause undercounted fragment hits; existing full-search sensitivities also apply.',
            'PDB-ID overlap does not prove same chain-pair or interface.',
            'The subset JSON must match the ACTUAL self-supervised pretraining selection before exposure conclusions are final.',
            'Existing NAI split manifests and original data remain unchanged.'
        ]
    }
    (out/'11b50k_overlap_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print('SAVED',out)

if __name__=='__main__':
    main()
