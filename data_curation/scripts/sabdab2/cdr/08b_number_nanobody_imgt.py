#!/usr/bin/env python3
"""PAIR-3D Step 8-B: IMGT numbering for canonical unique VH sequences.

Input is the Step 8-A unique VH CSV. No structural/contact labels are made.
Requires ANARCII (tested against documented v2.x API; validate on target env).
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

CANONICAL = set('ACDEFGHIKLMNPQRSTVWY')
SEQ_COLS = ['vh_sequence', 'sequence', 'vh_seq', 'reconstructed_sequence', 'amino_acid_sequence', 'canonical_sequence']
HASH_COLS = ['sequence_sha256', 'vh_sha256', 'sha256', 'sequence_hash', 'vh_sequence_hash']


def colname(fields, alternatives):
    lookup = {f.lower(): f for f in fields}
    for a in alternatives:
        if a in lookup:
            return lookup[a]
    return None


def write_csv(path, fields, rows):
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def region(n):
    if n <= 26: return 'FR1'
    if n <= 38: return 'CDR1'
    if n <= 55: return 'FR2'
    if n <= 65: return 'CDR2'
    if n <= 104: return 'FR3'
    if n <= 117: return 'CDR3'
    return 'FR4'


def align_numbering(sequence, result):
    """Strictly map each non-gap ANARCII residue to 1-based VH sequence index.

    Does not assume query_end convention; requires an exact substring match.
    If the same numbered string matches multiple candidate offsets, records review.
    """
    entries = result.get('numbering') or []
    numbered = []
    for item in entries:
        (num, insertion), aa = item
        if aa == '-':
            continue
        numbered.append((int(num), str(insertion).strip(), str(aa)))
    segment = ''.join(x[2] for x in numbered)
    if not segment:
        return None, 'NO_NUMBERED_RESIDUES'
    try:
        qs = int(result['query_start'])
        qe = int(result['query_end'])
    except (ValueError, KeyError, TypeError):
        return None, 'QUERY_BOUNDS_MISSING'
    # Candidate starts reflect differing inclusive/exclusive conventions.
    starts = [qs, qs + 1]
    matches = [s for s in starts if 0 <= s <= len(sequence) and sequence[s:s + len(segment)] == segment]
    matches = sorted(set(matches))
    if not matches:
        return None, 'NUMBERING_SEQUENCE_MISMATCH'
    if len(matches) != 1:
        return None, 'AMBIGUOUS_QUERY_OFFSET'
    start = matches[0]
    # The endpoint must be reasonably consistent with a reported query_end.
    if qe not in (start + len(segment) - 1, start + len(segment), start + len(segment) + 1):
        return None, 'QUERY_END_MISMATCH'
    seen = set()
    mapped = []
    for offset, (num, ins, aa) in enumerate(numbered):
        key = (num, ins)
        if key in seen:
            return None, 'DUPLICATE_IMGT_POSITION'
        seen.add(key)
        mapped.append((start + offset + 1, num, ins, aa))
    return mapped, ''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--input', type=Path, default=None)
    parser.add_argument('--limit', type=int, default=0, help='0 means all')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    input_path = args.input or args.root / 'reports/sabdab2/cdr_qc/step8a/08a_unique_vh_sequences.csv'
    out = args.root / 'reports/sabdab2/cdr_qc/step8b'
    out.mkdir(parents=True, exist_ok=True)
    with open(input_path, newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        seq_col = colname(fields, SEQ_COLS)
        hash_col = colname(fields, HASH_COLS)
        if not seq_col:
            raise SystemExit(f'Cannot locate sequence column. Observed columns: {fields}. Pass a CSV with one of {SEQ_COLS}.')
        source_rows = list(reader)
    unique = {}
    invalid = []
    for line, item in enumerate(source_rows, 2):
        seq = (item.get(seq_col) or '').strip().upper()
        sha = hashlib.sha256(seq.encode()).hexdigest()
        if not seq or any(c not in CANONICAL for c in seq):
            invalid.append({'sequence_sha256':sha, 'status':'SKIPPED_NONCANONICAL', 'detail':f'input line {line}', 'length':len(seq)})
            continue
        if hash_col and len((item.get(hash_col) or '').strip()) == 64 and (item.get(hash_col) or '').strip().lower() != sha:
            invalid.append({'sequence_sha256':sha, 'status':'INPUT_HASH_MISMATCH', 'detail':f'input line {line}', 'length':len(seq)})
            continue
        unique.setdefault(seq, sha)
    items = list(unique.items())
    if args.limit:
        items = items[:args.limit]
    print('INPUT_ROWS', len(source_rows), 'CANONICAL_UNIQUE', len(unique), 'PROCESSING', len(items), flush=True)
    from anarcii import Anarcii
    import anarcii
    model = Anarcii(seq_type='antibody', mode='accuracy', batch_size=args.batch_size, cpu=args.cpu, verbose=False)
    outputs = []
    residues = []
    for first in range(0, len(items), args.batch_size):
        chunk = items[first:first+args.batch_size]
        batch = [s for s, _ in chunk]
        results = model.number(batch)
        if len(results) != len(batch):
            raise RuntimeError(f'ANARCII return count mismatch at batch {first}: {len(results)} vs {len(batch)}')
        # The documented list-input results are named 'Sequence 1', ... .
        # Use insertion order, but validate the sequence against numbering below.
        values = list(results.values())
        for (seq, sha), result in zip(chunk, values):
            chain = str(result.get('chain_type') or '')
            status, detail = 'NUMBERED_H', ''
            mapped = None
            if result.get('error'):
                status, detail = 'NUMBERING_ERROR', str(result['error'])
            elif chain != 'H':
                status, detail = 'NON_HEAVY_DOMAIN_REVIEW', f'chain_type={chain}'
            else:
                mapped, issue = align_numbering(seq, result)
                if issue:
                    status, detail = 'ALIGNMENT_REVIEW', issue
            output = {
                'sequence_sha256':sha, 'vh_length':len(seq), 'chain_type':chain,
                'numbering_status':status, 'review_reason':detail,
                'score':result.get('score', ''), 'query_start':result.get('query_start', ''),
                'query_end':result.get('query_end', ''), 'numbered_residue_count':len(mapped or []),
                'model_scheme':result.get('scheme',''),
            }
            outputs.append(output)
            if mapped:
                for seq_idx, num, ins, aa in mapped:
                    residues.append({'sequence_sha256':sha, 'vh_sequence_index':seq_idx,
                                     'vh_amino_acid':aa, 'imgt_number':num, 'imgt_insertion_code':ins,
                                     'imgt_position':f'{num}{ins}', 'region':region(num)})
        print(f'PROCESSED {min(first+len(chunk),len(items))}/{len(items)}', flush=True)
    result_fields = ['sequence_sha256','vh_length','chain_type','numbering_status','review_reason','score','query_start','query_end','numbered_residue_count','model_scheme']
    residue_fields = ['sequence_sha256','vh_sequence_index','vh_amino_acid','imgt_number','imgt_insertion_code','imgt_position','region']
    write_csv(out/'08b_unique_vh_imgt_numbering.csv', result_fields, outputs + invalid)
    write_csv(out/'08b_imgt_residue_annotations.csv', residue_fields, residues)
    write_csv(out/'08b_numbering_review.csv', result_fields, [x for x in outputs+invalid if x.get('numbering_status',x.get('status'))!='NUMBERED_H'])
    counts = Counter(x.get('numbering_status',x.get('status')) for x in outputs+invalid)
    summary = {'source':str(input_path), 'input_unique_rows':len(source_rows),
               'canonical_unique_sequences':len(unique), 'processed_sequences':len(items),
               'status_counts':dict(counts), 'numbered_residue_rows':len(residues),
               'anarcii_version':getattr(anarcii,'__version__','unknown'),
               'numbering_scheme':'IMGT', 'region_definition':'FR1:1-26 CDR1:27-38 FR2:39-55 CDR2:56-65 FR3:66-104 CDR3:105-117 FR4:118+',
               'notes':['Only heavy chain results with verified sequence alignment are accepted',
                        'Non-canonical sequences not substituted',
                        'No instance-to-structure mapping or contact labels created']}
    with open(out/'08b_numbering_summary.json','w',encoding='utf-8') as handle:
        json.dump(summary,handle,indent=2,ensure_ascii=False)
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print('SAVED',out)

if __name__ == '__main__':
    main()
