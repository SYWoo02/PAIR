#!/usr/bin/env python3
"""PAIR-3D Step 9-B-2: non-destructive antigen exception review.

Uses Step 9-B chain/residue/review outputs and Step 9-A chain inventory,
plus the Step 7-D partner manifest. No mmCIF parsing or external packages.

Classifications are conservative: metadata-based categories are *candidates*,
not biochemical validation; never rewrite monomers or mark ESM-C ready.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def val(x):
    return (x or '').strip()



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



def read_csv(path, needed):
    if not _pair3d_exists(path):
        raise FileNotFoundError(path)
    f = _pair3d_open_csv(path, encoding='utf-8-sig', newline='')
    reader = csv.DictReader(f)
    missing = set(needed) - set(reader.fieldnames or [])
    if missing:
        f.close()
        raise ValueError(f'{path}: missing columns: {sorted(missing)}')
    return f, reader


def is_true(s):
    return val(s).lower() in ('1', 'true', 'yes', 'y')


def to_int(s):
    try:
        return int(val(s))
    except (ValueError, TypeError):
        return 0


def flag_interpretation(mon, status):
    # Conservative metadata-only evidence; not a chemical-component lookup.
    mon = val(mon).upper()
    if status == 'MISSING_MONOMER' or not mon:
        return 'MISSING_MONOMER'
    if mon in ('UNK', 'UNX', 'XAA'):
        return 'UNKNOWN_RESIDUE'
    return 'NONCANONICAL_IDENTITY_REVIEW'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--output-dir', type=Path, default=None)
    ap.add_argument('--progress-every', type=int, default=500000)
    args = ap.parse_args()
    root = args.root
    src = root / 'reports/sabdab2/multimodal_qc/step9b'
    out = args.output_dir or root / 'reports/sabdab2/multimodal_qc/step9b2'
    out.mkdir(parents=True, exist_ok=True)
    path_chain = src/'09b_antigen_chain_sequences.csv'
    path_res = src/'09b_antigen_residue_alignment.csv'
    path_review = src/'09b_antigen_sequence_review.csv'
    path_inv = root/'reports/sabdab2/multimodal_qc/step9a/09a_antigen_chain_inventory.csv'
    path_partner = root/'reports/sabdab2/partner_assembly_qc/step7d/07d_partner_qc_pair_manifest.csv'

    chain_fields = ['instance','pdb_id','ag_label_chain','entity_id','sequence_length',
                    'sequence_sha256','source_structure_path','noncanonical_residue_count',
                    'mapped_residue_count','unobserved_residue_count','observed_heavy_residue_count',
                    'mapping_row_count','qc_status','issues','in_partner_pair_manifest']
    chains = {}
    f, rows = read_csv(path_chain, chain_fields)
    with f:
        for r in rows:
            key = (val(r['instance']), val(r['ag_label_chain']))
            if key in chains:
                raise ValueError(f'Duplicate Step 9-B instance–chain key {key}')
            chains[key] = r

    # Read 9-B review reason as primary source of issue flags.
    reason = defaultdict(set)
    f, rows = read_csv(path_review, ['instance','ag_label_chain','issue'])
    with f:
        for r in rows:
            reason[(val(r['instance']),val(r['ag_label_chain']))].add(val(r['issue']))

    # Supplement with issue strings recorded in chain report.
    for k, r in chains.items():
        reason[k].update(x for x in val(r['issues']).split(';') if x)

    inv = {}
    f, rows = read_csv(path_inv, ['instance','ag_label_chain','in_partner_pair_manifest'])
    with f:
        for r in rows:
            k=(val(r['instance']),val(r['ag_label_chain']))
            if k in inv: raise ValueError(f'Duplicate Step 9-A inventory key {k}')
            inv[k]=r

    partner_status = defaultdict(set)
    partner_rows = Counter()
    f, rows = read_csv(path_partner, ['instance','ag_label_chain','partner_qc_status'])
    with f:
        for r in rows:
            k=(val(r['instance']),val(r['ag_label_chain']))
            if not k[1]: continue
            partner_rows[k] += 1
            partner_status[k].add(val(r['partner_qc_status']))

    # Select by issue flag and independently by count: avoid precedence-based misses.
    noncanon_keys = {k for k,r in chains.items() if to_int(r['noncanonical_residue_count']) > 0 or 'NONCANONICAL_POLYMER_RESIDUES' in reason[k]}
    no_mapped_keys = {k for k,r in chains.items() if 'NO_MAPPED_ANTIGEN_RESIDUE' in reason[k] or to_int(r['mapped_residue_count']) == 0}
    selected = noncanon_keys | no_mapped_keys
    res_fields=['instance','ag_label_chain','entity_id','sequence_index','polymer_mon_id',
                'polymer_aa','polymer_aa_status','observed_heavy_atom','mapping_row_count',
                'mapping_statuses','sequence_mapping_status']
    noncanon_details=[]
    per_chain_noncanon=Counter()
    mon_counts=Counter()
    kind_counts=Counter()
    observed_noncanon=Counter()
    res_counts=Counter()
    res_observed=Counter()
    res_mapped=Counter()
    status_counts=Counter()
    f, rows = read_csv(path_res, res_fields)
    with f:
        for ix,r in enumerate(rows,1):
            if args.progress_every and ix % args.progress_every==0:
                print(f'SCANNED {ix} ANTIGEN RESIDUE ROWS',flush=True)
            k=(val(r['instance']),val(r['ag_label_chain']))
            if k not in selected: continue
            res_counts[k] += 1
            if is_true(r['observed_heavy_atom']): res_observed[k]+=1
            if 'MAPPED' in val(r['mapping_statuses']).split(';'): res_mapped[k]+=1
            if k not in noncanon_keys: continue
            status=val(r['polymer_aa_status'])
            if status=='CANONICAL': continue
            mon=val(r['polymer_mon_id']).upper()
            interpretation=flag_interpretation(mon,status)
            per_chain_noncanon[k] += 1
            mon_counts[mon or '(MISSING)'] += 1
            kind_counts[interpretation] += 1
            observed_noncanon['OBSERVED' if is_true(r['observed_heavy_atom']) else 'UNOBSERVED'] += 1
            status_counts[status] += 1
            noncanon_details.append({
                'instance':k[0], 'pdb_id':val(chains[k]['pdb_id']), 'ag_label_chain':k[1],
                'entity_id':val(r['entity_id']), 'sequence_index':val(r['sequence_index']),
                'polymer_mon_id':mon, 'polymer_aa':val(r['polymer_aa']),
                'polymer_aa_status':status,'metadata_class':interpretation,
                'observed_heavy_atom':val(r['observed_heavy_atom']),
                'mapping_row_count':val(r['mapping_row_count']),
                'mapping_statuses':val(r['mapping_statuses']),
                'sequence_mapping_status':val(r['sequence_mapping_status']),
                'in_partner_pair_manifest':str(k in partner_status),
                'partner_qc_statuses':';'.join(sorted(partner_status.get(k, ()))),
                'interpretation_note':'Metadata-only review; no automatic residue conversion'
            })

    errors=[]
    for k in noncanon_keys:
        expected=to_int(chains[k]['noncanonical_residue_count'])
        if per_chain_noncanon[k]!=expected:
            errors.append({'instance':k[0],'chain':k[1],'problem':'NONCANONICAL_ROW_COUNT_MISMATCH',
                           'expected':expected,'observed':per_chain_noncanon[k]})
    for k in selected:
        if res_counts[k]!=to_int(chains[k]['sequence_length']):
            errors.append({'instance':k[0],'chain':k[1],'problem':'POLYMER_LENGTH_MISMATCH',
                           'expected':to_int(chains[k]['sequence_length']),'observed':res_counts[k]})
        if res_mapped[k]!=to_int(chains[k]['mapped_residue_count']):
            errors.append({'instance':k[0],'chain':k[1],'problem':'MAPPED_COUNT_MISMATCH',
                           'expected':to_int(chains[k]['mapped_residue_count']),'observed':res_mapped[k]})

    noncanon_file=out/'09b2_noncanonical_residue_audit.csv'
    nc_cols=['instance','pdb_id','ag_label_chain','entity_id','sequence_index',
             'polymer_mon_id','polymer_aa','polymer_aa_status','metadata_class',
             'observed_heavy_atom','mapping_row_count','mapping_statuses','sequence_mapping_status',
             'in_partner_pair_manifest','partner_qc_statuses','interpretation_note']
    with noncanon_file.open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=nc_cols);w.writeheader();w.writerows(noncanon_details)

    no_file=out/'09b2_no_mapped_chain_audit.csv'
    no_cols=['instance','pdb_id','ag_label_chain','entity_id','sequence_length',
             'mapped_residue_count','unobserved_residue_count','observed_heavy_residue_count',
             'observed_count_from_residue_file','mapping_row_count','noncanonical_residue_count',
             'qc_status','step9b_issues','in_partner_pair_manifest','partner_pair_rows',
             'partner_qc_statuses','noncanonical_overlap','classification','source_structure_path']
    no_data=[]
    for k in sorted(no_mapped_keys):
        r=chains[k]
        if res_observed[k]>0:
            classification='REVIEW_MAPPING_WITH_OBSERVED_ATOMS'
        elif to_int(r['mapping_row_count'])==0:
            classification='NO_MAPPING_ROWS_STRUCTURE_UNAVAILABLE'
        elif to_int(r['unobserved_residue_count'])>0:
            classification='UNOBSERVED_ONLY_STRUCTURE_UNAVAILABLE'
        else:
            classification='REVIEW_NO_MAPPED_RESIDUES'
        no_data.append(dict(instance=k[0],pdb_id=r['pdb_id'],ag_label_chain=k[1],entity_id=r['entity_id'],
            sequence_length=r['sequence_length'],mapped_residue_count=r['mapped_residue_count'],
            unobserved_residue_count=r['unobserved_residue_count'],observed_heavy_residue_count=r['observed_heavy_residue_count'],
            observed_count_from_residue_file=res_observed[k],mapping_row_count=r['mapping_row_count'],
            noncanonical_residue_count=r['noncanonical_residue_count'],qc_status=r['qc_status'],
            step9b_issues=';'.join(sorted(reason[k])),in_partner_pair_manifest=str(k in partner_status),
            partner_pair_rows=partner_rows[k],partner_qc_statuses=';'.join(sorted(partner_status.get(k, ()))),
            noncanonical_overlap=str(k in noncanon_keys),classification=classification,
            source_structure_path=r['source_structure_path']))
    with no_file.open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=no_cols);w.writeheader();w.writerows(no_data)

    review_file=out/'09b2_exception_review.csv'
    rev_cols=['instance','pdb_id','ag_label_chain','sequence_length','noncanonical_count',
              'mapped_count','observed_heavy_count','in_partner_pair_manifest','partner_qc_statuses',
              'step9b_qc_status','exception_reasons','qc_decision','decision_rationale','source_structure_path']
    review=[]; decisions=Counter()
    for k in sorted(selected):
        r=chains[k]; issues=[]
        if k in noncanon_keys: issues.append('NONCANONICAL_POLYMER_RESIDUES')
        if k in no_mapped_keys: issues.append('NO_MAPPED_ANTIGEN_RESIDUE')
        if k in no_mapped_keys:
            decision='STRUCTURE_UNAVAILABLE_OR_REVIEW'
            why='No mapped antigen residues; inspect observed atom and partner status before structure-based use'
        elif k in noncanon_keys:
            decision='PASS_WITH_FLAG_FOR_CURATED_ALIGNMENT'
            why='Sequence–structure indices retained; modified/unknown monomers require explicit encoder input policy'
        decisions[decision]+=1
        review.append(dict(instance=k[0],pdb_id=r['pdb_id'],ag_label_chain=k[1],
            sequence_length=r['sequence_length'],noncanonical_count=r['noncanonical_residue_count'],
            mapped_count=r['mapped_residue_count'],observed_heavy_count=r['observed_heavy_residue_count'],
            in_partner_pair_manifest=str(k in partner_status),partner_qc_statuses=';'.join(sorted(partner_status.get(k, ()))),
            step9b_qc_status=r['qc_status'],exception_reasons=';'.join(issues),qc_decision=decision,
            decision_rationale=why,source_structure_path=r['source_structure_path']))
    with review_file.open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rev_cols);w.writeheader();w.writerows(review)

    summary={
        'generated_utc':datetime.now(timezone.utc).isoformat(),
        'inputs':{'chain':str(path_chain),'residue':str(path_res),'step9b_review':str(path_review),
                  'step9a_inventory':str(path_inv),'partner':str(path_partner)},
        'chain_rows':len(chains),
        'noncanonical_chain_count':len(noncanon_keys),
        'noncanonical_residue_rows':len(noncanon_details),
        'noncanonical_monomer_counts':dict(sorted(mon_counts.items(),key=lambda kv:(-kv[1],kv[0]))),
        'noncanonical_metadata_class_counts':dict(kind_counts),
        'noncanonical_polymer_status_counts':dict(status_counts),
        'noncanonical_observed_counts':dict(observed_noncanon),
        'noncanonical_partner_chain_count':sum(k in partner_status for k in noncanon_keys),
        'no_mapped_chain_count':len(no_mapped_keys),
        'no_mapped_partner_chain_count':sum(k in partner_status for k in no_mapped_keys),
        'noncanonical_no_mapped_overlap_count':len(noncanon_keys & no_mapped_keys),
        'no_mapped_class_counts':dict(Counter(r['classification'] for r in no_data)),
        'exception_union_chain_count':len(selected),
        'decisions':dict(decisions),
        'integrity_errors':errors,
        'outputs':[str(noncanon_file),str(no_file),str(review_file)],
        'notes':['No source files modified; no residue conversion, labels, filtering or embeddings.',
                 'No-mapped and noncanonical are overlapping flags; not mutually exclusive QC classes.',
                 'Noncanonical monomer category is a metadata-only triage; biochemical parent residue is NOT inferred.',
                 'PASS_WITH_FLAG_FOR_CURATED_ALIGNMENT does NOT imply direct ESM-C compatibility.',
                 'Sequence observed status uses Step 9-B atom-site audit, not assembly-operator reconstruction.']
    }
    summary_file=out/'09b2_exception_summary.json'
    summary_file.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('inputs','outputs')},indent=2,ensure_ascii=False))
    print('SAVED',summary_file)
    if errors: raise SystemExit(f'INTEGRITY_ERRORS={len(errors)}; see {summary_file}')

if __name__=='__main__':
    main()
