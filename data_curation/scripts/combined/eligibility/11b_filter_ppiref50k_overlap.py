#!/usr/bin/env python3
"""Filter existing Step 11-B full-ppi_6A evidence to PPIRef50K interface IDs.

Reuses the full index, fragment provenance and MMseqs raw hits. Does not rerun MMseqs.
Caveat: easy-search results are search-relative and may omit some hits found
when searching the filtered subset independently. This is a *reuse audit*,
not an exhaustive fresh homology search.
"""
import argparse, csv, json, re
from pathlib import Path
from collections import Counter, defaultdict


def rows(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def write_rows(path, fieldnames, data):
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fieldnames,extrasaction='ignore')
        w.writeheader();w.writerows(data)


def stem_of(path):
    name=Path(path).name
    if name.lower().endswith('.pdb.gz'): return name[:-7]
    if name.lower().endswith('.pdb'): return name[:-4]
    return None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--subset-json',type=Path,required=True)
    p.add_argument('--full-step11b-dir',type=Path)
    p.add_argument('--output-dir',type=Path)
    args=p.parse_args()
    root=args.root.resolve()
    inp=(args.full_step11b_dir or root/'reports/combined/step11b').resolve()
    out=(args.output_dir or root/'reports/combined/step11b_ppiref50k').resolve()
    out.mkdir(parents=True, exist_ok=True)
    data=json.loads(args.subset_json.read_text(encoding='utf-8'))
    if not isinstance(data,dict) or not isinstance(data.get('folds'),dict) or not isinstance(data['folds'].get('whole'),list):
        raise ValueError('Expected JSON structure {"folds":{"whole":["3hch_A_B",...]}}')
    ids=data['folds']['whole']; selected=set(ids)
    if len(selected)!=len(ids): raise ValueError(f'Duplicate interface IDs in JSON: {len(ids)-len(selected)}')
    if not selected: raise ValueError('Empty PPIRef50K subset')
    if any(not re.match(r'^[0-9A-Za-z]{4}_.+_.+$', x) for x in ids):
        raise ValueError('Unexpected member ID; inspect subset schema')

    index=inp/'11b_ppiref_pdb_index.csv'
    provenance=inp/'11b_ppiref_fragment_sequence_sources.csv'
    hits=inp/'11b_ppiref_vs_nai_hits.tsv'
    manifest=root/'reports/combined/step10c/10c_unified_nai_pair_manifest.csv'
    for f in (index,provenance,hits,manifest):
        if not f.is_file():raise FileNotFoundError(f)
    found=defaultdict(list); malformed_paths=0
    for r in rows(index):
        name=stem_of(r.get('relative_path',''))
        if name is None:
            malformed_paths+=1
            continue
        if name in selected:found[name].append(r)
    missing=sorted(selected-set(found))
    duplicates={k:len(v) for k,v in found.items() if len(v)>1}
    if missing or duplicates:
        report={'selected_interfaces':len(selected),'matched':len(found),'missing_count':len(missing),
                'missing_examples':missing[:25],'duplicate_match_count':len(duplicates),
                'duplicate_examples':dict(list(duplicates.items())[:20])}
        (out/'11b50k_mapping_problem.json').write_text(json.dumps(report,indent=2))
        raise RuntimeError(f'Subset-to-index matching incomplete: {report}; do not treat results as final')

    selected_paths={r['relative_path'] for rr in found.values() for r in rr}
    selected_pdbs={r['pdb_id'].lower() for rr in found.values() for r in rr if r.get('pdb_id')}
    selected_fragment_ids=set(); source_counts=Counter()
    for r in rows(provenance):
        if r.get('file') in selected_paths:
            selected_fragment_ids.add(r['fragment_id'])
            source_counts['selected_fragment_occurrences']+=1
    if not selected_fragment_ids:
        raise RuntimeError('No selected fragment provenance found; check file path compatibility')

    best={}; filtered=[]; stats=Counter()
    with hits.open(encoding='utf-8') as f:
        for line in f:
            parts=line.rstrip('\n').split('\t')
            if len(parts)<7:
                stats['malformed_hit_rows']+=1
                continue
            q,t,identity,alen,qcov,tcov,evalue=parts[:7]
            if q not in selected_fragment_ids:continue
            stats['raw_hits_with_selected_fragment_id']+=1
            if not t.startswith(('NB_','AG_')):
                stats['malformed_selected_hit_rows']+=1;continue
            try: ident=float(identity); length=int(alen); qc=float(qcov); tc=float(tcov)
            except ValueError:
                stats['malformed_selected_hit_rows']+=1;continue
            if ident<.90 or qc<.80 or length<30: continue
            stats['retained_hit_rows']+=1
            filtered.append(line)
            candidate=(ident,length,qc,tc,q)
            if t not in best or candidate>best[t]:best[t]=candidate
    (out/'11b50k_filtered_fragment_hits.tsv').write_text(''.join(filtered),encoding='utf-8')
    outrows=[]; totals=Counter()
    for r in rows(manifest):
        pid=(r.get('pdb_id') or '').lower()
        nb=best.get(r.get('nb_sequence_id',''))
        ag=best.get(r.get('ag_sequence_id',''))
        v=dict(r)
        v.update({'ppiref50k_exact_pdb_overlap':str(pid in selected_pdbs) if pid else 'UNKNOWN',
                  'ppiref50k_nb_fragment_hit':str(bool(nb)),
                  'ppiref50k_ag_fragment_hit':str(bool(ag)),
                  'ppiref50k_nb_best_fragment_id':nb[4] if nb else '',
                  'ppiref50k_ag_best_fragment_id':ag[4] if ag else '',
                  'ppiref50k_nb_best_identity':nb[0] if nb else '',
                  'ppiref50k_ag_best_identity':ag[0] if ag else ''})
        outrows.append(v)
        if pid in selected_pdbs:totals['nai_rows_with_exact_pdb_overlap']+=1
        if nb:totals['nai_rows_with_nb_fragment_hit']+=1
        if ag:totals['nai_rows_with_ag_fragment_hit']+=1
    if len(outrows)!=5819:
        print('NOTICE: NAI manifest length differs from prior 5819:',len(outrows))
    outcsv=out/'11b50k_nai_overlap_manifest.csv'
    write_rows(outcsv,list(outrows[0]),outrows)
    summary={
        'subset_json':str(args.subset_json),'subset_source':data.get('source'),
        'metrics':{'subset_interface_ids':len(selected),'matched_interface_files':len(found),
                   'subset_unique_pdb_ids':len(selected_pdbs),
                   'subset_fragment_occurrences':source_counts['selected_fragment_occurrences'],
                   'subset_unique_fragment_sequences':len(selected_fragment_ids),
                   'unique_nai_sequences_with_hit':len(best),
                   'nai_rows':len(outrows),
                   'nai_unique_pdb_overlap':len({r['pdb_id'].lower() for r in outrows if r['ppiref50k_exact_pdb_overlap']=='True'}),
                   **dict(stats),**dict(totals)},
        'issues':{'missing_subset_interfaces':len(missing),'ambiguous_subset_interfaces':len(duplicates)},
        'notes':[
          'PDB overlap restricted to interface IDs listed in folds.whole, using full-index file paths.',
          'Fragment hits filtered from the previously run MMseqs easy-search on all ppi_6A fragments. This is fast reused evidence, not a fresh subset-specific sensitive search.',
          'A fragment sequence may appear in both selected and nonselected PPIRef interfaces; it is counted when provenance confirms at least one selected interface.',
          'PPIRef50K subset is only the planned pretraining set if the actual training loader uses this JSON.',
          'No records, labels, splits or source data modified.'
        ]}
    (out/'11b50k_overlap_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('SAVED',out)

if __name__=='__main__':main()
