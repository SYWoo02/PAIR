#!/usr/bin/env python3
"""PAIR-3D Step 10-B-2-C: QC MMseqs2 clusters and map back to source samples.

Read-only audit; does not merge proteins, remove records, split datasets or create labels.
Inputs: Step 10-B-2-A FASTA/mapping/pair links; Step 10-B-2-B easy-cluster TSVs.
Python standard library only.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROLES = {'NB': 'nanobody_all_unique.fasta', 'AG': 'antigen_all_unique.fasta'}
LEVELS = (95, 90, 70)


def load_csv(path, required):
    if not path.is_file():
        raise FileNotFoundError(f'Missing file: {path}')
    with path.open(newline='', encoding='utf-8-sig') as f:
        rdr = csv.DictReader(f)
        missing = set(required) - set(rdr.fieldnames or [])
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}; found {rdr.fieldnames}')
        return list(rdr)


def write_csv(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def load_fasta(path, role):
    ids, current, seq = {}, None, []
    def add():
        if current is None:
            return
        if current in ids:
            raise ValueError(f'Duplicate FASTA id: {current}')
        string = ''.join(seq).upper()
        digest = hashlib.sha256(string.encode()).hexdigest()
        if current != f'{role}_{digest}':
            raise ValueError(f'FASTA sequence ID/hash mismatch: {current}')
        ids[current] = len(string)
    with path.open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                add()
                current = line[1:].split()[0]
                seq = []
            elif current is None:
                raise ValueError(f'Sequence before FASTA header: {path}')
            else:
                seq.append(line)
        add()
    return ids


def read_clusters(path, valid_ids):
    membership = {}
    clusters = defaultdict(list)
    errors = Counter()
    examples = defaultdict(list)
    if not path.is_file():
        raise FileNotFoundError(f'MMseqs cluster file missing: {path}')
    with path.open(newline='', encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            cells = line.rstrip('\r\n').split('\t')
            if len(cells) != 2:
                errors['BAD_TSV_COLUMNS'] += 1
                if len(examples['BAD_TSV_COLUMNS']) < 3: examples['BAD_TSV_COLUMNS'].append(line_no)
                continue
            rep, member = cells
            if rep not in valid_ids:
                errors['UNKNOWN_REPRESENTATIVE'] += 1
                if len(examples['UNKNOWN_REPRESENTATIVE']) < 3: examples['UNKNOWN_REPRESENTATIVE'].append(rep)
            if member not in valid_ids:
                errors['UNKNOWN_MEMBER'] += 1
                if len(examples['UNKNOWN_MEMBER']) < 3: examples['UNKNOWN_MEMBER'].append(member)
            if member in membership:
                errors['DUPLICATE_MEMBER'] += 1
                if len(examples['DUPLICATE_MEMBER']) < 3: examples['DUPLICATE_MEMBER'].append(member)
                continue
            membership[member] = rep
            clusters[rep].append(member)
    missing = set(valid_ids) - set(membership)
    if missing:
        errors['MISSING_MEMBERS'] = len(missing)
        examples['MISSING_MEMBERS'] = sorted(missing)[:3]
    no_self = [rep for rep, members in clusters.items() if rep not in members]
    if no_self:
        errors['REP_NOT_LISTED_AS_MEMBER'] = len(no_self)
        examples['REP_NOT_LISTED_AS_MEMBER'] = no_self[:3]
    return membership, clusters, dict(errors), dict(examples)


def compare_nested(fine, coarse):
    groups = defaultdict(set)
    for member, fine_cluster in fine.items():
        if member in coarse:
            groups[fine_cluster].add(coarse[member])
    violating = {k: len(v) for k, v in groups.items() if len(v) > 1}
    return {'fine_clusters_examined': len(groups),
            'fine_clusters_split_across_coarser': len(violating),
            'examples': [{'fine_cluster': k, 'coarse_cluster_count': v}
                         for k, v in list(sorted(violating.items()))[:10]]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--fasta-dir', type=Path)
    p.add_argument('--cluster-dir', type=Path)
    p.add_argument('--output-dir', type=Path)
    a = p.parse_args()
    root = a.root.resolve()
    fasta_dir = (a.fasta_dir or root / 'reports/combined/step10b2a').resolve()
    cluster_dir = (a.cluster_dir or root / 'reports/combined/step10b2b').resolve()
    out = (a.output_dir or root / 'reports/combined/step10b2c').resolve()
    out.mkdir(parents=True, exist_ok=True)

    fasta = {role: load_fasta(fasta_dir / name, role) for role, name in ROLES.items()}
    mapping = load_csv(fasta_dir / 'sequence_source_mapping.csv',
                       ['source_dataset', 'source_record_id', 'chain_role', 'sequence_id', 'in_fasta'])
    pairs = load_csv(fasta_dir / 'pair_sequence_links.csv',
                     ['source_dataset','record_id','instance','pdb_id','nb_sequence_id','ag_sequence_id','pair_status'])
    issues = Counter()
    issue_examples = defaultdict(list)
    def issue(code, example):
        issues[code] += 1
        if len(issue_examples[code]) < 5:
            issue_examples[code].append(example)

    provenance = defaultdict(lambda: {'datasets': set(), 'source_records': set(), 'occurrences': 0})
    mapping_without_sequence = 0
    for row in mapping:
        sid = row['sequence_id'].strip()
        role = row['chain_role'].strip()
        if not sid:
            mapping_without_sequence += 1
            continue
        if role not in ROLES or sid not in fasta[role]:
            issue('MAPPING_SEQUENCE_NOT_IN_FASTA', f'{role}:{sid}')
            continue
        if row['in_fasta'].strip().lower() not in ('true', '1', 'yes'):
            issue('MAPPING_IN_FASTA_FLAG_CONTRADICTION', sid)
        pr = provenance[(role, sid)]
        pr['datasets'].add(row['source_dataset'])
        pr['source_records'].add((row['source_dataset'], row['source_record_id']))
        pr['occurrences'] += 1
    for role, ids in fasta.items():
        for sid in ids:
            if (role,sid) not in provenance:
                issue('FASTA_ID_WITHOUT_SOURCE', sid)

    membership_all = {}
    cluster_rows = []
    member_rows = []
    summary = {'generated_utc': datetime.now(timezone.utc).isoformat(),
               'inputs': {'fasta_dir':str(fasta_dir), 'cluster_dir':str(cluster_dir)},
               'fasta_sequence_counts': {r:len(s) for r,s in fasta.items()},
               'mapping_rows':len(mapping), 'mapping_rows_without_sequence_id':mapping_without_sequence,
               'pair_rows':len(pairs), 'cluster_metrics':{}, 'nesting_qc':{},
               'issues':{}, 'issue_examples':{},
               'notes':['Cluster groups are algorithm-dependent; group membership does not imply every pair has identity >= threshold.',
                        'Cross-dataset cluster means at least one member sequence occurs in each dataset.',
                        'No biological duplicate verdict, split, filtering, modification or contact labels.']}
    for role in ROLES:
        for threshold in LEVELS:
            kind = role.lower()
            stem = 'nb' if role == 'NB' else 'ag'
            m, clusters, errs, examples = read_clusters(cluster_dir / f'{stem}_{threshold}_cluster.tsv', fasta[role])
            membership_all[(role, threshold)] = m
            for code, count in errs.items():
                issues[f'{role}_{threshold}_{code}'] += count
                issue_examples[f'{role}_{threshold}_{code}'].extend(examples.get(code,[])[:5])
            sizes = sorted((len(members) for members in clusters.values()), reverse=True)
            n_singletons = sum(s == 1 for s in sizes)
            mixed_clusters = 0
            mixed_seq_members = 0
            mixed_source_occurrences = 0
            for rep, members in clusters.items():
                datasets = set()
                occurrences = 0
                for sid in members:
                    pr = provenance.get((role, sid))
                    if pr:
                        datasets |= pr['datasets']
                        occurrences += pr['occurrences']
                mixed = len(datasets) > 1
                if mixed:
                    mixed_clusters += 1
                    mixed_seq_members += len(members)
                    mixed_source_occurrences += occurrences
                cluster_rows.append({'role':role, 'threshold':threshold, 'cluster_id':rep,
                                     'member_count':len(members), 'source_occurrences':occurrences,
                                     'source_datasets':';'.join(sorted(datasets)),
                                     'cross_dataset_cluster':str(mixed),
                                     'representative_length':fasta[role].get(rep,'')})
                for sid in members:
                    pr = provenance.get((role, sid), {'datasets':set(), 'occurrences':0,'source_records':set()})
                    member_rows.append({'role':role, 'threshold':threshold, 'cluster_id':rep,
                                        'sequence_id':sid,'sequence_length':fasta[role].get(sid,''),
                                        'source_datasets':';'.join(sorted(pr['datasets'])),
                                        'source_occurrences':pr['occurrences'],
                                        'distinct_source_record_count':len(pr['source_records'])})
            summary['cluster_metrics'][f'{role}_{threshold}'] = {
                'cluster_count':len(clusters),'member_count':len(m),
                'fasta_count':len(fasta[role]),'singleton_clusters':n_singletons,
                'largest_cluster':max(sizes, default=0),
                'top_10_cluster_sizes':sizes[:10],
                'clusters_with_both_datasets':mixed_clusters,
                'unique_sequences_in_cross_dataset_clusters':mixed_seq_members,
                'source_occurrences_in_cross_dataset_clusters':mixed_source_occurrences,
                'input_integrity_errors':errs}
    for role in ROLES:
        for fine_t, coarse_t in ((95,90),(90,70),(95,70)):
            summary['nesting_qc'][f'{role}_{fine_t}_to_{coarse_t}'] = compare_nested(
                membership_all[(role,fine_t)], membership_all[(role,coarse_t)])

    source_rows = []
    for row in mapping:
        role = row['chain_role'].strip()
        sid = row['sequence_id'].strip()
        rec = dict(row)
        for threshold in LEVELS:
            rec[f'cluster_{threshold}'] = membership_all.get((role,threshold),{}).get(sid,'')
            if sid and not rec[f'cluster_{threshold}']:
                issue('SOURCE_MAPPING_MISSING_CLUSTER', f'{role}:{sid}:{threshold}')
        source_rows.append(rec)

    pair_rows = []
    unique_pair_both = {t:set() for t in LEVELS}
    for row in pairs:
        rec = dict(row)
        for t in LEVELS:
            nb_c = membership_all[('NB',t)].get(row['nb_sequence_id'].strip(),'')
            ag_c = membership_all[('AG',t)].get(row['ag_sequence_id'].strip(),'')
            rec[f'nb_cluster_{t}'] = nb_c
            rec[f'ag_cluster_{t}'] = ag_c
            rec[f'pair_cluster_{t}'] = f'{nb_c}|{ag_c}' if nb_c and ag_c else ''
            if nb_c and ag_c:
                unique_pair_both[t].add((nb_c,ag_c))
            for role, sid, cid in [('NB',row['nb_sequence_id'],nb_c),('AG',row['ag_sequence_id'],ag_c)]:
                if sid and not cid:
                    issue('PAIR_SEQUENCE_MISSING_CLUSTER', f"{row['source_dataset']}:{row['record_id']}:{role}:{t}")
        pair_rows.append(rec)

    summary['pair_cluster_combinations'] = {str(t):len(v) for t,v in unique_pair_both.items()}
    summary['complete_pair_rows'] = sum(bool(r['nb_sequence_id'] and r['ag_sequence_id']) for r in pairs)
    summary['incomplete_pair_rows'] = len(pairs)-summary['complete_pair_rows']
    summary['issues'] = dict(issues)
    summary['issue_examples'] = dict(issue_examples)
    write_csv(out / '10b2c_cluster_inventory.csv',
              ['role','threshold','cluster_id','member_count','source_occurrences','source_datasets',
               'cross_dataset_cluster','representative_length'],cluster_rows)
    write_csv(out / '10b2c_sequence_cluster_membership.csv',
              ['role','threshold','cluster_id','sequence_id','sequence_length',
               'source_datasets','source_occurrences','distinct_source_record_count'],member_rows)
    write_csv(out / '10b2c_source_sequence_clusters.csv',
              list(mapping[0].keys()) + [f'cluster_{t}' for t in LEVELS] if mapping else [f'cluster_{t}' for t in LEVELS],
              source_rows)
    write_csv(out / '10b2c_pair_cluster_links.csv',
              list(pairs[0].keys()) + [v for t in LEVELS for v in (f'nb_cluster_{t}',f'ag_cluster_{t}',f'pair_cluster_{t}')]
              if pairs else [], pair_rows)
    (out / '10b2c_cluster_qc_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print('SAVED', out)
    if issues:
        print('WARNING: QC issues detected. Do not proceed without review.')

if __name__ == '__main__':
    main()
