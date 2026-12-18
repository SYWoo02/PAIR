#!/usr/bin/env python3
"""PAIR-3D Step 10-B-2-A: create deterministic, provenance-preserving NB/AG FASTA.

Inputs: Step 9-C SAbDab2 manifests and DeepNano integrated QC CSV.
No sequence correction, merging of biological complexes, filtering of source rows,
or contact-label generation. FASTA holds *unique nonempty valid A-Z sequences*;
source mapping retains every source sequence occurrence, including unavailable ones.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

AA20 = set('ACDEFGHIKLMNPQRSTVWY')
SEQ_RE = re.compile(r'^[A-Z]+$')


def normalize_sequence(value):
    return re.sub(r'\s+', '', str(value or '')).upper()


def sha256(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest() if value else ''



# PAIR-3D: transparent CSV / CSV.GZ input support.
def _pair3d_resolve_input(path):
    from pathlib import Path
    path = Path(path)
    if path.is_file():
        return path
    gz = Path(str(path) + ".gz")
    if gz.is_file():
        return gz
    raise FileNotFoundError(path)


def _pair3d_exists(path):
    from pathlib import Path
    path = Path(path)
    return path.is_file() or Path(str(path) + ".gz").is_file()


def _pair3d_open_csv(path, *args, **kwargs):
    import gzip

    path = _pair3d_resolve_input(path)
    mode = args[0] if args else kwargs.pop("mode", "r")
    rest = args[1:] if args else ()

    if path.suffix == ".gz":
        if "b" not in mode and "t" not in mode:
            mode += "t"
        return gzip.open(path, mode, *rest, **kwargs)

    return path.open(mode, *rest, **kwargs)



def read_table(path, required):
    if not _pair3d_exists(path):
        raise FileNotFoundError(f'Missing required input: {path}')
    stream = _pair3d_open_csv(path, 'r', encoding='utf-8-sig', newline='')
    reader = csv.DictReader(stream)
    missing = set(required) - set(reader.fieldnames or ())
    if missing:
        stream.close()
        raise ValueError(f'{path}: missing required columns {sorted(missing)}; got {reader.fieldnames}')
    return stream, reader


def make_writer(path, fields):
    stream = path.open('w', encoding='utf-8', newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    return stream, writer


def write_fasta(path, seq_by_sha, prefix, line_width=80):
    with path.open('w', encoding='utf-8') as out:
        for digest in sorted(seq_by_sha):
            seq = seq_by_sha[digest]
            out.write(f'>{prefix}_{digest}\n')
            for i in range(0, len(seq), line_width):
                out.write(seq[i:i + line_width] + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--deepnano-table', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    src = root / 'reports/sabdab2/multimodal_qc/step9c'
    dn_path = args.deepnano_table or root / 'processed/deepnano/deepnano_integrated_qc.csv'
    output = args.output_dir or root / 'reports/combined/step10b2a'
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    nb_data, ag_data = {}, {}
    occurrence_counts, source_counts = Counter(), Counter()
    issues = Counter()
    issue_examples = defaultdict(list)
    source_hashes = {'NB': defaultdict(set), 'AG': defaultdict(set)}

    def flag(code, example):
        issues[code] += 1
        if len(issue_examples[code]) < 5:
            issue_examples[code].append(example)

    mapping_fields = ['source_dataset', 'source_record_type', 'source_record_id', 'instance',
                      'pdb_id', 'chain_role', 'chain_label', 'sequence_id', 'sequence_sha256',
                      'sequence_length', 'sequence_status', 'noncanonical_residue_count',
                      'in_fasta']
    link_fields = ['source_dataset', 'record_id', 'instance', 'pdb_id', 'nb_label_chain',
                   'ag_label_chain', 'nb_sequence_id', 'ag_sequence_id',
                   'nb_sequence_status', 'ag_sequence_status', 'pair_status']
    mapping_stream, mapping = make_writer(output / 'sequence_source_mapping.csv', mapping_fields)
    links_stream, links = make_writer(output / 'pair_sequence_links.csv', link_fields)

    def register(source, record_type, record_id, instance, pdb_id, role, chain_label, raw_seq):
        seq = normalize_sequence(raw_seq)
        dataset = nb_data if role == 'NB' else ag_data
        digest = sha256(seq)
        valid = bool(seq and SEQ_RE.fullmatch(seq))
        identifier = (f'{role}_{digest}' if valid else '')
        if not seq:
            state = 'MISSING_SEQUENCE'
        elif not valid:
            state = 'INVALID_CHARACTERS'
            flag(f'{role}_INVALID_CHARACTERS', f'{source}:{record_id}')
        elif set(seq) <= AA20:
            state = 'CANONICAL'
        else:
            state = 'NONCANONICAL_REVIEW'
        if valid:
            if digest in dataset and dataset[digest] != seq:
                raise ValueError(f'SHA-256 collision: {digest}')
            dataset[digest] = seq
            source_hashes[role][source].add(digest)
        mapping.writerow({'source_dataset': source, 'source_record_type': record_type,
                         'source_record_id': record_id, 'instance': instance, 'pdb_id': pdb_id,
                         'chain_role': role, 'chain_label': chain_label,
                         'sequence_id': identifier, 'sequence_sha256': digest,
                         'sequence_length': len(seq), 'sequence_status': state,
                         'noncanonical_residue_count': sum(c not in AA20 for c in seq),
                         'in_fasta': str(valid)})
        occurrence_counts[f'{source}_{role}'] += 1
        occurrence_counts[f'{source}_{role}_{state}'] += 1
        return identifier, state

    # Read SAbDab2 Nanobody sequences from Step 9-C residue rows.
    # Do not assume file ordering; validate uniqueness/continuity of sequence indices.
    nb_pos = defaultdict(dict)
    h, reader = read_table(src / '09c_nai_nanobody_residues.csv',
                           ['instance', 'vh_sequence_index', 'vh_amino_acid'])
    with h:
        for row in reader:
            instance = row['instance'].strip()
            try:
                pos = int(row['vh_sequence_index'])
            except ValueError:
                raise ValueError(f'Invalid VH index for instance {instance}')
            if pos < 1 or pos in nb_pos[instance]:
                raise ValueError(f'Duplicate/nonpositive VH index for instance {instance}: {pos}')
            nb_pos[instance][pos] = normalize_sequence(row['vh_amino_acid'])

    nb_sequences = {}
    for iid, residues in nb_pos.items():
        if sorted(residues) != list(range(1, len(residues) + 1)):
            raise ValueError(f'Noncontiguous Nanobody VH indices: {iid}')
        nb_sequences[iid] = ''.join(residues[i] for i in range(1, len(residues) + 1))
    del nb_pos

    # Complex manifest is the authoritative instance inventory.
    h, reader = read_table(src / '09c_nai_complex_manifest.csv', ['instance', 'pdb_id'])
    complex_rows = {}
    with h:
        for row in reader:
            iid = row['instance'].strip()
            if iid in complex_rows:
                raise ValueError(f'Duplicate SAbDab2 instance: {iid}')
            complex_rows[iid] = row
    if set(nb_sequences) != set(complex_rows):
        raise ValueError(f'Nanobody/complex instance mismatch: residues_only={len(set(nb_sequences)-set(complex_rows))}, complex_only={len(set(complex_rows)-set(nb_sequences))}')

    # The pair manifest can contain multiple partner pairs per instance.
    h, reader = read_table(src / '09c_nai_pair_manifest.csv',
                           ['instance', 'pdb_id', 'nb_label_chain', 'ag_label_chain'])
    pair_rows = []
    with h:
        for row in reader:
            pair_rows.append(row)
            if row['instance'].strip() not in complex_rows:
                flag('PAIR_ORPHAN_INSTANCE', row['instance'])
    nb_chain_by_instance = defaultdict(set)
    for row in pair_rows:
        if row['nb_label_chain'].strip():
            nb_chain_by_instance[row['instance'].strip()].add(row['nb_label_chain'].strip())

    nb_ids = {}
    with mapping_stream, links_stream:
        for iid in sorted(complex_rows):
            chains = sorted(nb_chain_by_instance[iid])
            label = ';'.join(chains)  # documentation only; one VH sequence per instance
            if len(chains) > 1:
                flag('NB_MULTIPLE_LABEL_CHAINS', iid)
            nb_ids[iid] = register('SAbDab2', 'instance', iid, iid,
                                   complex_rows[iid]['pdb_id'], 'NB', label,
                                   nb_sequences.get(iid, ''))
            source_counts['sabdab2_instances'] += 1

        ag_ids = {}
        h, reader = read_table(src / '09c_nai_antigen_chain_manifest.csv',
                               ['instance', 'pdb_id', 'ag_label_chain', 'sequence'])
        with h:
            for row in reader:
                iid, chain = row['instance'].strip(), row['ag_label_chain'].strip()
                key = (iid, chain)
                if key in ag_ids:
                    raise ValueError(f'Duplicate SAbDab2 antigen chain: {key}')
                if iid not in complex_rows:
                    flag('AG_ORPHAN_INSTANCE', f'{iid}|{chain}')
                elif complex_rows[iid]['pdb_id'] != row['pdb_id']:
                    flag('AG_PDB_MISMATCH', f'{iid}|{chain}')
                ag_ids[key] = register('SAbDab2', 'instance_antigen_chain',
                                       f'{iid}|{chain}', iid, row['pdb_id'], 'AG', chain,
                                       row['sequence'])
                source_counts['sabdab2_ag_chains'] += 1

        for row in pair_rows:
            iid = row['instance'].strip()
            ag_chain = row['ag_label_chain'].strip()
            nb_id, nb_state = nb_ids.get(iid, ('', 'MISSING_INSTANCE'))
            ag_id, ag_state = ag_ids.get((iid, ag_chain), ('', 'MISSING_CHAIN'))
            state = 'COMPLETE' if nb_id and ag_id else 'INCOMPLETE'
            if state == 'INCOMPLETE':
                source_counts['sabdab2_incomplete_pairs'] += 1
            links.writerow({'source_dataset': 'SAbDab2',
                            'record_id': f"{iid}|{row['nb_label_chain']}|{ag_chain}",
                            'instance': iid, 'pdb_id': row['pdb_id'],
                            'nb_label_chain': row['nb_label_chain'], 'ag_label_chain': ag_chain,
                            'nb_sequence_id': nb_id, 'ag_sequence_id': ag_id,
                            'nb_sequence_status': nb_state, 'ag_sequence_status': ag_state,
                            'pair_status': state})
            source_counts['sabdab2_pairs'] += 1

        # Explicit DeepNano schema established by Step 10-A inventory.
        h, reader = read_table(dn_path,
                               ['sample_id', 'pdb_id', 'seq_nanobody', 'seq_antigen'])
        seen_dn = set()
        with h:
            for rownum, row in enumerate(reader, 1):
                sid = row['sample_id'].strip()
                if not sid:
                    flag('DEEP_NANO_EMPTY_SAMPLE_ID', str(rownum))
                    sid = f'__row_{rownum}'
                if sid in seen_dn:
                    flag('DEEP_NANO_DUPLICATE_SAMPLE_ID', sid)
                    # keep row separately; distinguish occurrences in mapping
                    rid = f'{sid}|row_{rownum}'
                else:
                    rid = sid
                seen_dn.add(sid)
                nb_id, nb_state = register('DeepNano', 'sample', rid, '', row['pdb_id'],
                                           'NB', row.get('nanobody_chain_auth', ''),
                                           row['seq_nanobody'])
                ag_id, ag_state = register('DeepNano', 'sample', rid, '', row['pdb_id'],
                                           'AG', row.get('antigen_chain_auth', ''),
                                           row['seq_antigen'])
                state = 'COMPLETE' if nb_id and ag_id else 'INCOMPLETE'
                links.writerow({'source_dataset': 'DeepNano', 'record_id': rid,
                                'instance': '', 'pdb_id': row['pdb_id'],
                                'nb_label_chain': row.get('nanobody_chain_auth', ''),
                                'ag_label_chain': row.get('antigen_chain_auth', ''),
                                'nb_sequence_id': nb_id, 'ag_sequence_id': ag_id,
                                'nb_sequence_status': nb_state, 'ag_sequence_status': ag_state,
                                'pair_status': state})
                source_counts['deepnano_samples'] += 1
                if state == 'INCOMPLETE':
                    source_counts['deepnano_incomplete_pairs'] += 1

    write_fasta(output / 'nanobody_all_unique.fasta', nb_data, 'NB')
    write_fasta(output / 'antigen_all_unique.fasta', ag_data, 'AG')
    counts = {'unique_nb_sequences': len(nb_data), 'unique_ag_sequences': len(ag_data),
              'shared_exact_nb_sequences': len(source_hashes['NB']['DeepNano'] & source_hashes['NB']['SAbDab2']),
              'shared_exact_ag_sequences': len(source_hashes['AG']['DeepNano'] & source_hashes['AG']['SAbDab2']),
              'deepnano_unique_nb_sequences': len(source_hashes['NB']['DeepNano']),
              'deepnano_unique_ag_sequences': len(source_hashes['AG']['DeepNano']),
              'sabdab2_unique_nb_sequences': len(source_hashes['NB']['SAbDab2']),
              'sabdab2_unique_ag_sequences': len(source_hashes['AG']['SAbDab2']),
              **dict(source_counts)}
    expectations = {'unique_nb_sequences': 1652, 'unique_ag_sequences': 1944,
                    'sabdab2_instances': 3391, 'sabdab2_ag_chains': 4725,
                    'sabdab2_pairs': 4635, 'deepnano_samples': 1184,
                    'shared_exact_nb_sequences': 203, 'shared_exact_ag_sequences': 66,
                    'sabdab2_incomplete_pairs': 77}
    expectation_mismatches = {k: {'actual': counts.get(k, 0), 'expected': expected}
                              for k, expected in expectations.items()
                              if counts.get(k, 0) != expected}
    summary = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'input_deepnano': str(dn_path), 'output_dir': str(output),
        'counts': counts,
        'source_sequence_occurrences': dict(occurrence_counts),
        'expected_counts_from_step10a': expectations,
        'expectation_mismatches': expectation_mismatches,
        'issues': dict(issues), 'issue_examples': dict(issue_examples),
        'notes': [
            'FASTA contains one record per unique nonempty A-Z sequence; original X/noncanonical characters preserved.',
            'Only uppercase and whitespace removal are applied; no substitution, truncation, or sequence alignment.',
            'The FASTA sequence IDs are deterministic full SHA-256 keys; source mapping retains all occurrences.',
            'Pair link file retains all SAbDab2 and DeepNano pairs, including incomplete partner-chain references.',
            'Fasta preparation is NOT homology clustering, model eligibility filtering, or biological duplicate adjudication.',
            'No contact/paratope/epitope labels generated.'
        ]
    }
    (output / 'fasta_preparation_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('SAVED', output)
    if expectation_mismatches:
        print('WARNING: observed totals differ from Step 10-A expectations; inspect summary.')


if __name__ == '__main__':
    main()
