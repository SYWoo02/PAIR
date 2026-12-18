#!/usr/bin/env python3
"""SAbDab2 step 7: conservative partner-annotation and assembly-metadata audit.

This is *not* an assembly-coordinate reconstruction or experimental binding
validation. Never interprets a common assembly ID as proof of physical contact
between two specific transformed chain copies.

Inputs: previous SAbDab2 instance/token and geometry audit CSVs.
Outputs: per-chain-pair evidence + review queue + JSON summary.
Requires: gemmi (pip install gemmi). Source CSVs are never modified.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from functools import lru_cache

import gemmi


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, data, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(data)


def norm(x):
    t = str(x or '').strip()
    return '' if t in ('?', '.') else t


def category_rows(block, name):
    d = block.get_mmcif_category(name)
    if not d:
        return []
    n = len(next(iter(d.values())))
    return [{k: norm(v[i]) for k, v in d.items()} for i in range(n)]


@lru_cache(maxsize=256)
def assembly_metadata(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    struct_asym = category_rows(block, '_struct_asym.')
    poly = category_rows(block, '_entity_poly.')
    entity_kind = {r.get('entity_id'): r.get('type', '') for r in poly}
    chain_entity = {r.get('id'): r.get('entity_id', '') for r in struct_asym}
    assemblies = {r.get('id'): r for r in category_rows(block, '_pdbx_struct_assembly.') if r.get('id')}
    gens = category_rows(block, '_pdbx_struct_assembly_gen.')
    members = defaultdict(list)
    for r in gens:
        aid = r.get('assembly_id')
        if not aid:
            continue
        chains = {v.strip() for v in r.get('asym_id_list', '').split(',') if v.strip()}
        members[aid].append({'chains': chains, 'op': r.get('oper_expression', '')})
    return chain_entity, entity_kind, assemblies, members


def assembly_evidence(nb, ag, members):
    shared, separate = [], []
    for aid, groups in members.items():
        n_groups = [g for g in groups if nb in g['chains']]
        a_groups = [g for g in groups if ag in g['chains']]
        if n_groups and a_groups:
            shared.append(aid)
            # Same gen-row, same operation expression is stronger evidence of
            # *co-membership*, not proof of specific close-contact transforms.
            if any(n is a for n in n_groups for a in a_groups):
                separate.append(aid)
    return sorted(shared), sorted(separate)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('./data_curation'))
    ap.add_argument('--limit', type=int, default=0, help='test only first N instances')
    ap.add_argument('--output-dir', type=Path, default=None)
    args = ap.parse_args()
    root = args.root
    base = root / 'processed/sabdab2'
    report = args.output_dir or root / 'reports/sabdab2/partner_assembly_qc'
    report.mkdir(parents=True, exist_ok=True)
    instances = read_csv(base / 'sabdab2_full_instance_mapping.csv')
    if args.limit:
        instances = instances[:args.limit]
    chosen = {r['instance'] for r in instances}
    geometry_file = root / 'reports/sabdab2/partner_geometry_qc/06_partner_geometry_pairs.csv'
    token_file = root / 'reports/sabdab2/sabdab2_full_antigen_token_audit.csv'
    if not geometry_file.exists() or not token_file.exists():
        ap.error('Missing Step 6 geometry CSV or antigen token audit CSV')
    geom = [r for r in read_csv(geometry_file) if r.get('instance') in chosen]
    tokens = defaultdict(list)
    for r in read_csv(token_file):
        if r.get('instance') in chosen:
            tokens[r['instance']].append(r)
    geometry_by_inst = defaultdict(list)
    for r in geom:
        geometry_by_inst[r['instance']].append(r)

    rows = []
    counts = Counter()
    issue_inst = defaultdict(set)
    for idx, inst in enumerate(instances, 1):
        iid = inst['instance']
        raw = norm(inst.get('source_structure_path'))
        path = Path(raw) if raw else None
        if path is not None and not path.is_absolute():
            path = root / path
        meta, error = None, ''
        if path is None or not path.is_file():
            error = 'STRUCTURE_FILE_MISSING'
        else:
            try:
                meta = assembly_metadata(path)
            except Exception as ex:
                error = 'MMCIF_PARSE_FAILED: ' + str(ex)[:160]
        # Evidence based on original SAbDab2 antigen tokens; a resolved token
        # can support the label chain, but does not prove specific partner binding.
        authentic_ag_chains = {norm(t.get('original_label_chain')) for t in tokens[iid]
                                if t.get('resolution_status') == 'PROTEIN_AUTH_MATCH'}
        for pair in geometry_by_inst[iid]:
            nb, ag = norm(pair.get('nb_chain')), norm(pair.get('ag_chain'))
            issues = []
            if error:
                issues.append(error.split(':')[0])
            if not nb or not ag:
                issues.append('UNRESOLVED_CHAIN_PAIR')
            if nb and nb == ag:
                issues.append('NB_AG_SAME_LABEL_CHAIN')
            if ag and ag not in authentic_ag_chains:
                issues.append('AG_CHAIN_NOT_IN_RESOLVED_ANNOTATION')
            if pair.get('status') != 'CONTACT_LE_5A':
                issues.append('GEOMETRY_' + (pair.get('status') or 'UNKNOWN'))
            shared, same_gen, n_poly, a_poly = [], [], '', ''
            asm_count, asm_details = 0, ''
            if meta:
                chain_entity, entity_kind, assemblies, members = meta
                if nb and nb not in chain_entity:
                    issues.append('NB_NOT_IN_STRUCT_ASYM')
                if ag and ag not in chain_entity:
                    issues.append('AG_NOT_IN_STRUCT_ASYM')
                n_poly = entity_kind.get(chain_entity.get(nb), '')
                a_poly = entity_kind.get(chain_entity.get(ag), '')
                if n_poly and not n_poly.lower().startswith('polypeptide'):
                    issues.append('NB_NOT_POLYPEPTIDE')
                if a_poly and not a_poly.lower().startswith('polypeptide'):
                    issues.append('AG_NOT_POLYPEPTIDE')
                asm_count = len(assemblies)
                shared, same_gen = assembly_evidence(nb, ag, members)
                if not assemblies or not members:
                    issues.append('ASSEMBLY_METADATA_MISSING')
                elif nb and ag and not shared:
                    issues.append('NO_SHARED_ANNOTATED_ASSEMBLY')
                asm_details = ';'.join(f'{aid}:{assemblies.get(aid, {}).get("details", "")}' for aid in shared)
            else:
                issues.append('ASSEMBLY_NOT_EVALUATED')
            # REVIEW: structural metadata mismatch, geometry anomaly or missing evidence.
            # METADATA_CANDIDATE: no detected contradictions, NEVER a verified binder.
            status = 'REVIEW' if issues else 'METADATA_CANDIDATE'
            out = {
                'instance': iid, 'pdb_id': inst.get('pdb_id', ''),
                'nb_label_chain': nb, 'ag_label_chain': ag,
                'geometry_status': pair.get('status', ''),
                'min_heavy_distance_A': pair.get('min_heavy_distance_A', ''),
                'antigen_token_support': str(bool(ag and ag in authentic_ag_chains)),
                'nb_entity_poly_type': n_poly, 'ag_entity_poly_type': a_poly,
                'assembly_record_count': asm_count,
                'shared_assembly_ids': ';'.join(shared),
                'same_assembly_gen_row_ids': ';'.join(same_gen),
                'shared_assembly_details': asm_details,
                'status': status, 'issues': ';'.join(sorted(set(issues))),
                'source_structure_path': raw,
            }
            rows.append(out)
            counts[status] += 1
            for issue in set(issues):
                issue_inst[issue].add(iid)
        if not geometry_by_inst[iid]:
            rows.append({'instance': iid, 'pdb_id': inst.get('pdb_id', ''),
                         'status': 'REVIEW', 'issues': 'NO_GEOMETRY_ROW',
                         'source_structure_path': raw})
            counts['REVIEW'] += 1
            issue_inst['NO_GEOMETRY_ROW'].add(iid)
        if idx % 100 == 0 or idx == len(instances):
            print(f'PROCESSED {idx}/{len(instances)}', flush=True)
    fields = ['instance','pdb_id','nb_label_chain','ag_label_chain','geometry_status',
              'min_heavy_distance_A','antigen_token_support','nb_entity_poly_type',
              'ag_entity_poly_type','assembly_record_count','shared_assembly_ids',
              'same_assembly_gen_row_ids','shared_assembly_details','status','issues',
              'source_structure_path']
    write_csv(report / '07_partner_assembly_audit.csv', rows, fields)
    review = [r for r in rows if r['status'] == 'REVIEW']
    write_csv(report / '07_partner_review_queue.csv', review, fields)
    result = {
        'processed_instances': len(instances),
        'evaluated_rows': len(rows),
        'status_counts': dict(counts),
        'review_instance_count': len({r['instance'] for r in review}),
        'issue_instance_counts': {k: len(v) for k,v in sorted(issue_inst.items())},
        'limitations': [
            'Assembly metadata membership only: no operator transforms applied',
            'Shared assembly ID or assembly_gen row is NOT proof of the same physical partner pair',
            'Antigen token support is annotation consistency, not experimental binding evidence',
            'Asymmetric-unit geometry from Step 6, not assembly-coordinate geometry',
            'No label assignment, no exclusion, no duplicate removal',
            'Missing assembly metadata is REVIEW, not automatic exclusion',
        ],
    }
    (report / '07_partner_assembly_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    for file in ('07_partner_assembly_audit.csv','07_partner_review_queue.csv','07_partner_assembly_summary.json'):
        print('SAVED', report / file)


if __name__ == '__main__':
    main()
