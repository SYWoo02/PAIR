#!/usr/bin/env python3
"""PAIR-3D Step 10-A: lossless DeepNano/SAbDab2 inventory and exact-overlap audit.

Without --deepnano-table: inventory the DeepNano directory and produce SAbDab2
baseline + a CSV header report. Do NOT guess the meanings of DeepNano columns.
With --deepnano-table + explicit column mappings: compare normalized exact sequences,
PDB IDs, and NB-AG sequence pairs; never discard or mutate source records.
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
FASTA_EXT = {'.fa', '.faa', '.fasta', '.fas', '.fna'}
TABLE_EXT = {'.csv', '.tsv'}


def norm(s):
    return str(s or '').strip()


def seq(s):
    return re.sub(r'\s+', '', norm(s)).upper()


def sh(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest() if s else ''


def pdb_id(s):
    s = norm(s).lower()
    return s if re.fullmatch(r'[a-z0-9]{4}', s) else ''


def is_canonical(s):
    return bool(s) and set(s) <= AA20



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



def read_table(p):
    h = _pair3d_open_csv(p, 'r', encoding='utf-8-sig', newline='')
    d = '\t' if p.suffix.lower() == '.tsv' else ','
    return h, csv.DictReader(h, delimiter=d)


def required_table(p, fields):
    if not _pair3d_exists(p):
        raise FileNotFoundError(p)
    h, r = read_table(p)
    missing = set(fields) - set(r.fieldnames or [])
    if missing:
        h.close()
        raise ValueError(f'{p}: required columns missing: {sorted(missing)}. Available: {r.fieldnames}')
    return h, r


def write_rows(p, fields, rows):
    with p.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def inspect_deepnano(folder, outfile, max_files):
    records = []
    if not folder.is_dir():
        write_rows(outfile, ['path','extension','size_bytes','columns_or_description','status'], [])
        return {'dir_exists': False, 'files_scanned': 0, 'candidate_tables': 0}
    files_seen = 0
    table_count = 0
    for p in sorted(folder.rglob('*')):
        if not _pair3d_exists(p):
            continue
        if files_seen >= max_files:
            break
        files_seen += 1
        ext = p.suffix.lower()
        if ext not in TABLE_EXT | FASTA_EXT | {'.json', '.jsonl', '.pdb', '.cif', '.gz'}:
            continue
        desc = ''
        status = 'NOT_PARSED'
        if ext in TABLE_EXT:
            table_count += 1
            try:
                with p.open('r', encoding='utf-8-sig', newline='') as h:
                    delimiter = '\t' if ext == '.tsv' else ','
                    desc = ' | '.join(next(csv.reader(h, delimiter=delimiter), []))
                status = 'HEADER_ONLY'
            except Exception as e:
                status = f'HEADER_READ_FAILED:{type(e).__name__}'
        elif ext in FASTA_EXT:
            status = 'FASTA_NOT_ASSIGNED_ROLE'
        records.append({'path':str(p),'extension':ext,'size_bytes':p.stat().st_size,
                        'columns_or_description':desc[:3000],'status':status})
    write_rows(outfile, ['path','extension','size_bytes','columns_or_description','status'], records)
    return {'dir_exists':True,'files_scanned':files_seen,'reported_candidate_files':len(records),
            'candidate_tables':table_count,'max_files_limit':max_files}


def load_sabdab2(root, out):
    base = root/'reports/sabdab2/multimodal_qc/step9c'
    pairs = base/'09c_nai_pair_manifest.csv'
    agpath = base/'09c_nai_antigen_chain_manifest.csv'
    nbpath = base/'09c_nai_nanobody_residues.csv'
    cpath = base/'09c_nai_complex_manifest.csv'
    # AG chain records, one per (instance, label chain).
    ag = {}
    ah, ar = required_table(agpath, ['instance','ag_label_chain','sequence','pdb_id'])
    with ah:
        for r in ar:
            key = (norm(r['instance']),norm(r['ag_label_chain']))
            if key in ag: raise ValueError(f'Duplicate antigen chain key: {key}')
            ag[key] = seq(r['sequence'])
    # NB residue streaming; avoid assuming rows are sorted.
    nb_positions = defaultdict(dict)
    nh, nr = required_table(nbpath, ['instance','vh_sequence_index','vh_amino_acid'])
    with nh:
        for r in nr:
            iid = norm(r['instance'])
            ix = int(r['vh_sequence_index'])
            if ix in nb_positions[iid]:
                raise ValueError(f'Duplicate nanobody position: {iid} {ix}')
            nb_positions[iid][ix] = seq(r['vh_amino_acid'])
    nb = {}
    bad_indexes = []
    for iid, positions in nb_positions.items():
        keys = sorted(positions)
        if keys != list(range(1,len(keys)+1)):
            bad_indexes.append(iid)
            continue
        nb[iid] = ''.join(positions[k] for k in keys)
    if bad_indexes:
        raise ValueError(f'Non-contiguous NB sequence indexes; examples: {bad_indexes[:5]}')
    del nb_positions
    inst = {}
    ih, ir = required_table(cpath,['instance','pdb_id'])
    with ih:
        for r in ir:
            iid = norm(r['instance'])
            if iid in inst: raise ValueError(f'Duplicate instance {iid}')
            inst[iid] = pdb_id(r['pdb_id'])
    # All pair rows retained; a missing AG label chain cannot yield a pair-sequence hash.
    h, rows = required_table(pairs, ['instance','pdb_id','nb_label_chain','ag_label_chain'])
    records=[]; seen=set()
    with h:
        for i,r in enumerate(rows,1):
            iid=norm(r['instance']); acl=norm(r['ag_label_chain']); ncl=norm(r['nb_label_chain'])
            pair_key=(iid,ncl,acl)
            if pair_key in seen:raise ValueError(f'Duplicate pair {pair_key}')
            seen.add(pair_key)
            ns=nb.get(iid,''); gs=ag.get((iid,acl),'') if acl else ''
            records.append({'source':'SAbDab2','record_id':f'{iid}|{ncl}|{acl}',
                'pdb_id':inst.get(iid,'') or pdb_id(r['pdb_id']),
                'nb_sequence_sha256':sh(ns), 'ag_sequence_sha256':sh(gs),
                'pair_sequence_sha256':sh(ns+'|'+gs) if ns and gs else '',
                'nb_sequence_available':str(bool(ns)), 'ag_sequence_available':str(bool(gs)),
                'nb_canonical':str(is_canonical(ns)), 'ag_canonical':str(is_canonical(gs)),
                'record_status':'PAIR_SEQUENCES_AVAILABLE' if ns and gs else 'INCOMPLETE_PAIR_KEYS',
                'nb_sequence_length':len(ns), 'ag_sequence_length':len(gs)})
    unique_nb={sh(s) for s in nb.values() if s}
    unique_ag={sh(s) for s in ag.values() if s}
    unique_pair={r['pair_sequence_sha256'] for r in records if r['pair_sequence_sha256']}
    summary={'instance_count':len(inst),'pair_rows':len(records),'ag_chain_rows':len(ag),
       'unique_nb_sequences':len(unique_nb),'unique_ag_sequences':len(unique_ag),
       'unique_pair_sequences':len(unique_pair),
       'pair_rows_missing_sequence':sum(r['record_status']!='PAIR_SEQUENCES_AVAILABLE' for r in records),
       'noncanonical_nb_instances':sum(not is_canonical(s) for s in nb.values()),
       'noncanonical_ag_chains':sum(not is_canonical(s) for s in ag.values()),
       'unique_pdb_ids':len({v for v in inst.values() if v})}
    return records,summary


def load_deepnano(path, cols):
    used={'record_id':cols['id'],'pdb_id':cols['pdb'],'nb_sequence':cols['nb'],'ag_sequence':cols['ag']}
    required=[v for v in used.values() if v]
    if not cols['nb'] and not cols['ag'] and not cols['pdb']:
        raise ValueError('Specify at least one of --dn-nb-col, --dn-ag-col, --dn-pdb-col')
    h, rows = required_table(path,required)
    output=[]; seen=set(); issues=Counter()
    with h:
        for i,r in enumerate(rows,1):
            rid=norm(r[cols['id']]) if cols['id'] else f'row_{i}'
            if not rid:rid=f'row_{i}';issues['EMPTY_RECORD_ID']+=1
            if rid in seen:issues['DUPLICATE_RECORD_ID']+=1
            seen.add(rid)
            nbseq=seq(r[cols['nb']]) if cols['nb'] else ''
            agseq=seq(r[cols['ag']]) if cols['ag'] else ''
            pid=pdb_id(r[cols['pdb']]) if cols['pdb'] else ''
            rawpid=norm(r[cols['pdb']]) if cols['pdb'] else ''
            if rawpid and not pid:issues['INVALID_PDB_ID']+=1
            for role,s in [('NB',nbseq),('AG',agseq)]:
                if s and not re.fullmatch(r'[A-Z]+',s):issues[f'{role}_SUSPICIOUS_SEQUENCE_CHARACTERS']+=1
            output.append({'source':'DeepNano','record_id':rid,'pdb_id':pid,
                'nb_sequence_sha256':sh(nbseq),'ag_sequence_sha256':sh(agseq),
                'pair_sequence_sha256':sh(nbseq+'|'+agseq) if nbseq and agseq else '',
                'nb_sequence_available':str(bool(nbseq)), 'ag_sequence_available':str(bool(agseq)),
                'nb_canonical':str(is_canonical(nbseq)), 'ag_canonical':str(is_canonical(agseq)),
                'record_status':'PAIR_SEQUENCES_AVAILABLE' if nbseq and agseq else 'PARTIAL_INPUT',
                'nb_sequence_length':len(nbseq), 'ag_sequence_length':len(agseq)})
    return output, dict(issues)


def compare(sab,dn,out):
    keys=['pdb_id','nb_sequence_sha256','ag_sequence_sha256','pair_sequence_sha256']
    sab_ids={key:{r[key] for r in sab if r[key]} for key in keys}
    deep_ids={key:{r[key] for r in dn if r[key]} for key in keys}
    matched={k:sab_ids[k]&deep_ids[k] for k in keys}
    rows=[];counts=Counter()
    for r in dn:
        flags={k:bool(r[k] and r[k] in sab_ids[k]) for k in keys}
        for k,val in flags.items():
            if val:counts[k+'_matched_deepnano_rows']+=1
        rows.append({'record_id':r['record_id'],'pdb_id':r['pdb_id'],
            **{k+'_exact_match':str(flags[k]) for k in keys},
            'nb_sha256':r['nb_sequence_sha256'],'ag_sha256':r['ag_sequence_sha256'],
            'pair_sha256':r['pair_sequence_sha256']})
    write_rows(out/'10a_deepnano_overlap_flags.csv', ['record_id','pdb_id',
        *[k+'_exact_match' for k in keys],'nb_sha256','ag_sha256','pair_sha256'],rows)
    return {'unique_exact_overlaps':{k:len(v) for k,v in matched.items()},
            'deepnano_rows_with_exact_overlap':dict(counts),
            'unique_keys_sabdab2':{k:len(v) for k,v in sab_ids.items()},
            'unique_keys_deepnano':{k:len(v) for k,v in deep_ids.items()}}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--deepnano-dir',type=Path)
    ap.add_argument('--deepnano-table',type=Path)
    ap.add_argument('--dn-id-col',default='')
    ap.add_argument('--dn-pdb-col',default='')
    ap.add_argument('--dn-nb-col',default='')
    ap.add_argument('--dn-ag-col',default='')
    ap.add_argument('--max-files',type=int,default=15000)
    ap.add_argument('--output-dir',type=Path)
    args=ap.parse_args()
    out=args.output_dir or args.root/'reports/combined/step10a'
    out.mkdir(parents=True,exist_ok=True)
    scan=inspect_deepnano(args.deepnano_dir or args.root/'processed/deepnano',
          out/'10a_deepnano_file_inventory.csv',args.max_files)
    sab,stats=load_sabdab2(args.root,out)
    fields=['source','record_id','pdb_id','nb_sequence_sha256','ag_sequence_sha256',
            'pair_sequence_sha256','nb_sequence_available','ag_sequence_available',
            'nb_canonical','ag_canonical','record_status','nb_sequence_length','ag_sequence_length']
    write_rows(out/'10a_sabdab2_pair_baseline.csv',fields,sab)
    summary={'generated_utc':datetime.now(timezone.utc).isoformat(),
             'mode':'EXACT_OVERLAP' if args.deepnano_table else 'INVENTORY_ONLY',
             'deepnano_file_inventory':scan, 'sabdab2_baseline':stats,
             'comparison_policy':{'sequence_normalization':'uppercase + remove whitespace only',
                 'pdb_id':'exact four-character PDB ID (lowercase)',
                 'pair':'ordered (NB sequence, AG polymer construct sequence)',
                 'excluded_from_exact_matching':'absent sequence/chain values, no inferred missing partners',
                 'important':'identity overlap != biological interaction duplicate or homology; no filtering'},
             'notes':['SAbDab2 antigen full polymer construct (not necessarily native full length)',
                      'Multi-antigen complexes are represented by individual pair rows',
                      'No CD-HIT/MMseqs2, no split, no label generation']}
    if args.deepnano_table:
        deep,read_issues=load_deepnano(args.deepnano_table,{'id':args.dn_id_col,
            'pdb':args.dn_pdb_col,'nb':args.dn_nb_col,'ag':args.dn_ag_col})
        write_rows(out/'10a_deepnano_normalized_records.csv',fields,deep)
        summary['deepnano_input']={'table':str(args.deepnano_table),'row_count':len(deep),
                   'explicit_columns':{'id':args.dn_id_col,'pdb':args.dn_pdb_col,
                        'nb':args.dn_nb_col,'ag':args.dn_ag_col},'input_warnings':read_issues}
        summary['exact_overlap']=compare(sab,deep,out)
    else:
        summary['next_action']='Review 10a_deepnano_file_inventory.csv, then rerun with --deepnano-table and explicit --dn-*-col mappings.'
    target=out/'10a_inventory_exact_overlap_summary.json'
    target.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False));print('SAVED',out)

if __name__=='__main__':main()
