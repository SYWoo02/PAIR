import os,csv,gzip,json,hashlib,tempfile,shutil,math
from pathlib import Path
from collections import Counter,defaultdict
from itertools import groupby,zip_longest
from contextlib import ExitStack
from datetime import datetime,timezone
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from io import StringIO
ROOT=Path(os.environ['ROOT']); V3=Path(os.environ['V3']); CHEM=Path(os.environ['CHEM']); CORE=Path(os.environ['FULL_CORE']); REG=V3/'outputs/00_input_registry'
OUT=CHEM/'01d_03b_full_auxiliary'
csv.field_size_limit(100*1024*1024)
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with (gzip.open if str(p).endswith('.gz') else open)(p,'rt',encoding='utf-8',newline='') as f: yield from csv.DictReader(f)
def section(s,a,b): return s[s.index(a):s.index(b,s.index(a)+len(a))]
def run(s,ctx): exec(compile(s,'<pilot-derived>','exec'),ctx)
paths=[V3/'scripts'/n for n in ['01d_02b_03b_atom_observation_registry.py','01d_02b_03c_02_author_mapping_registry.py','01d_02b_04b_evidence_chain_registry.py']]
pins=['6c4042c9247b60f8c98e147cb804be67a6d6f4a080a0f179907c3b1c9a9f7255','cd395d438ba102108e773f87478e675eb99c17e70a2590216ba9c12ac3ac4e1a','a357d4b09b545f60f90d1b0317f150ff28f9f08a53bede2db22e060e9a7e5233']
for p,h in zip(paths,pins): require(sha(p)==h,f'PILOT_HASH {p}')
a,m,e=[p.read_text() for p in paths]
summary_path=CORE/'construction_summary.json'; require(sha(summary_path)=='e681d93f57b0f03fddd4cd367cf7c040ebc4145907b32f83f86b6225d4a79ae1','CORE_SUMMARY_HASH')
core=json.loads(summary_path.read_text()); inputs={str(summary_path.relative_to(ROOT)):sha(summary_path)}
for name,h in core['input_files'].items(): require(sha(ROOT/name)==h,name); inputs[name]=h
for name,h in core['output_files'].items():
    p=CORE/name; require(sha(p)==h,name); inputs[str(p.relative_to(ROOT))]=h
for p,h in zip(paths,pins): inputs[str(p.relative_to(ROOT))]=h
structures={r['pdb_id']:r for r in read(REG/'00f_structure_registry.csv')}; require(len(structures)==1930,'STRUCTURES')
inputs[str((REG/'00f_structure_registry.csv').relative_to(ROOT))]=sha(REG/'00f_structure_registry.csv')
require(not OUT.exists(),'OUTPUT_EXISTS')
mod_reference_path = CHEM / '01b_modification_evidence.csv'
mod_inventory_path = CHEM / '01b_structure_component_manifest.csv'

expected_mods = defaultdict(Counter)

for r in read(mod_reference_path):
    key = (
        r['label_asym_id'],
        r['label_seq_id'],
        r['raw_component_id'],
        r['mmcif_parent_component'],
    )
    expected_mods[r['pdb_id']][key] += 1

expected_mod_counts = {
    pdb: sum(records.values())
    for pdb, records in expected_mods.items()
}

require(
    sum(expected_mod_counts.values()) == 437,
    'PROTEIN_MOD_REFERENCE_COUNT'
)

require(
    len(expected_mod_counts) == 83,
    'PROTEIN_MOD_REFERENCE_PDB_COUNT'
)

mod_inventory_rows = list(read(mod_inventory_path))

require(
    len(mod_inventory_rows) == 1930
    and {r['pdb_id'] for r in mod_inventory_rows}
        == set(structures),
    'MOD_INVENTORY_STRUCTURE_COVERAGE'
)

require(
    set(expected_mods).issubset(structures),
    'MOD_REFERENCE_UNKNOWN_PDB'
)

for r in mod_inventory_rows:
    require(
        int(r['modification_annotation_rows'])
        == expected_mod_counts.get(r['pdb_id'], 0),
        'MOD_REFERENCE_INVENTORY_MISMATCH: '
        + r['pdb_id']
    )

for ref_path in (mod_reference_path, mod_inventory_path):
    inputs[str(ref_path.relative_to(ROOT))] = sha(ref_path)

mod_scope_totals = Counter()
mod_scope_by_pdb = {}

print('PROTEIN_MOD_REFERENCE_PASS: 437 / 83 PDB')
NULL={'','.','?'}
BACKBONE=('N','CA','C','O')
CATEGORIES={'_pdbx_struct_mod_residue':'MODIFICATION_ANNOTATION','_struct_conn':'STRUCTURAL_CONNECTION','_struct_ref':'REFERENCE_SEQUENCE','_struct_ref_seq':'REFERENCE_ALIGNMENT','_struct_ref_seq_dif':'REFERENCE_DISCREPANCY','_chem_comp':'LOCAL_COMPONENT_DEFINITION'}
SOURCE_CATEGORIES=['_entity_src_gen','_entity_src_nat','_pdbx_entity_src_syn']
def classify(s,a):
    if not s and not a:return 'BOTH_AUTHOR_UNAVAILABLE'
    if not s:return 'SCHEME_AUTHOR_UNAVAILABLE'
    if not a:return 'ATOM_AUTHOR_UNAVAILABLE'
    if len(s)!=1 or len(a)!=1:return 'MULTIPLE_MAPPING_KEYS'
    x,y=next(iter(s)),next(iter(a))
    if x==y:return 'EXACT_AGREEMENT'
    diff=[i for i in range(3) if x[i]!=y[i]]
    if diff==[2] and x[2] in NULL and y[2] in NULL:return 'NULL_INSERTION_TOKEN_DIFFERENCE_ONLY'
    return 'MULTIPLE_FIELD_DIFFERENCES' if len(diff)>1 else ['CHAIN_ID_DIFFERENCE','RESIDUE_NUMBER_DIFFERENCE','INSERTION_CODE_DIFFERENCE'][diff[0]]
def pk(r):return tuple(r[k] for k in ('pdb_id','label_asym_id','label_seq_id'))
def rk(r):return pk(r)+(r['raw_component_id'],)
# Reuse the pilot's exact row constructors; no pilot top-level execution.
obs_helpers=section(a,'def require(', '# ==========================================\n# 1.')
obs_loop=section(a,'    expected_positions = {','    del cif, raw, groups')
map_helpers=section(m,'def jd(', '# ==========================================\n# 1.')
map_add=section(m,'def add_mapping(', '\nfor key in sorted(chemicals):')
map_loop=section(m,'for key in sorted(chemicals):','\nrequire(\n    source_counts["SCHEME_PDB"]')
map_summary=section(m,'scheme_collision_positions = {','\nrequire(\n    len(position_summary)')
ev_helpers=section(e,'def require(', 'require(not OUT.exists()')
ev_link=section(e,'def add_link(', '# ==========================================\n# 4.')
ev_loop=section(e,'    tables = {','    del cif')
import textwrap
obs_loop=textwrap.dedent(obs_loop); ev_loop=textwrap.dedent(ev_loop)
for src in (obs_helpers,obs_loop,map_helpers,map_add,map_loop,map_summary,ev_helpers,ev_link,ev_loop):compile(src,'<pilot-derived>','exec')
# Core files must be grouped in the same PDB order; fail rather than silently drop rows.
stage=Path(tempfile.mkdtemp(prefix='.01d_03b_',dir=CHEM)); totals=Counter(); counts=Counter(); cats=Counter(); classes=Counter(); statuses=Counter(); seen=set(); writers={}; hashes={}; expected_stream={}
try:
 with ExitStack() as stack:
    def emit(name,rows):
        for row in rows:
            require(row['training_eligible']=='FALSE','TRAINING_APPROVAL')
            if name not in writers:
                f=stack.enter_context((gzip.open if name.endswith('.gz') else open)(stage/name,'wt',encoding='utf-8',newline=''))
                w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();writers[name]=w;expected_stream[name]=hashlib.sha256()
            w=writers[name];require(set(row)==set(w.fieldnames),'SCHEMA')
            w.writerow(row);counts[name]+=1
            expected_stream[name].update(json.dumps([str(row[k]) for k in w.fieldnames],ensure_ascii=False).encode()+b'\n')
    for pair in zip_longest(groupby(read(CORE/'position_aligned_sequence_registry.csv.gz'),lambda r:r['pdb_id']),groupby(read(CORE/'raw_chemical_registry.csv.gz'),lambda r:r['pdb_id'])):
        require(all(x is not None for x in pair),'CORE_GROUP_COUNT');(pdb,pr),(pdb2,cr)=pair;require(pdb==pdb2 and pdb not in seen,'CORE_GROUP_ORDER');seen.add(pdb)
        pr=list(pr);cr=list(cr);positions={pk(r):r for r in pr};chemicals={rk(r):r for r in cr};require(len(positions)==len(pr) and len(chemicals)==len(cr),'CORE_DUPLICATE')
        entry=structures[pdb];path=ROOT/entry['selected_structure_path'];digest=entry['content_sha256'];require(digest==core['structure_content_sha256'][pdb],'STRUCTURE_MANIFEST')
        with path.open('rb') as f: compressed=f.read(2)==b'\x1f\x8b'
        with (gzip.open if compressed else open)(path,'rb') as f:raw=f.read()
        require(hashlib.sha256(raw).hexdigest()==digest,'STRUCTURE_HASH');cif=MMCIF2Dict(StringIO(raw.decode()));del raw
        ctx=dict(globals(),**locals());ctx.update({k:[] for k in ['observation_rows','structure_summaries']});ctx.update({k:set() for k in ['used_group_keys','used_source_rows','observed_component_keys','observed_position_keys']});ctx.update({k:Counter() for k in ['global_totals','component_atom_counts','position_atom_counts']})
        run(obs_helpers,ctx);run(obs_loop,ctx);obs=ctx['observation_rows'];local=ctx['global_totals'];totals.update(local)
        # Source mapping reconstruction from same parsed mmCIF.
        scheme_records=defaultdict(list);atom_records=defaultdict(Counter);atom_refs=defaultdict(list);atom_ids=defaultdict(list)
        for i,r in enumerate(ctx['category_rows'](cif,'_pdbx_poly_seq_scheme'),1):
            key=(pdb,r['asym_id'],r['seq_id'],r['mon_id'])
            if key in chemicals:scheme_records[key].append({'source_row':r,'source_row_index':i})
        require(set(scheme_records)==set(chemicals),'SCHEME_COVERAGE')
        for i,r in enumerate(ctx['category_rows'](cif,'_atom_site'),1):
            if (pdb,i) not in ctx['used_source_rows']:continue
            key=(pdb,r['label_asym_id'],r['label_seq_id'],r['label_comp_id']);ak=tuple(r[k] for k in ('auth_asym_id','auth_seq_id','pdbx_PDB_ins_code','auth_comp_id'));atom_records[key][ak]+=1;atom_refs[key,ak].append(i);atom_ids[key,ak].append(r['id'])
        ctx.update(dict(scheme_records=scheme_records,atom_records=atom_records,atom_refs=atom_refs,atom_ids=atom_ids,structure_hashes={pdb:digest},mapping_rows=[],mapping_keys=set(),source_counts=Counter(),source_evidence_counts=Counter(),component_status_counts=defaultdict(Counter),mapping_by_position=defaultdict(list)))
        run(map_helpers,ctx);run(map_add,ctx);run(map_loop,ctx)
        mapping=ctx['mapping_rows']; require(ctx['source_evidence_counts']['ATOM_AUTHOR']==local['numbered_atom_rows'],'MAPPING_ATOMS')
        require(len({r['mapping_record_id'] for r in mapping})==len(mapping),'MAPPING_ID')
        idx={s:defaultdict(set) for s in ['SCHEME_PDB','SCHEME_AUTHOR','ATOM_AUTHOR']};rev={s:defaultdict(set) for s in idx}
        for r in mapping:
            if r['mapping_available']=='TRUE':
                s=r['mapping_source'];k=pk(r);v=tuple(r[f] for f in ['source_chain_id','source_residue_number','source_insertion_code']);idx[s][k].add(v);rev[s][v].add(k)
        ctx.update(scheme_author=idx['SCHEME_AUTHOR'],scheme_pdb=idx['SCHEME_PDB'],atom_author=idx['ATOM_AUTHOR'],scheme_collisions={k:v for k,v in rev['SCHEME_AUTHOR'].items() if len(v)>1},atom_collisions={k:v for k,v in rev['ATOM_AUTHOR'].items() if len(v)>1},classify=classify)
        run(map_summary,ctx);classes.update(ctx['classification_counts'])
        # Evidence and chain construction uses original pilot functions.
        ctx.update(chain_positions=defaultdict(list),chain_components=defaultdict(list),chain_author_ids=defaultdict(lambda:defaultdict(set)),component_index=defaultdict(set),author_index=defaultdict(set),evidence_rows=[],link_rows=[],chain_rows=[],difference_rows=[],category_counts=Counter(),link_status_counts=Counter(),chain_totals=Counter(),link_ids=set())
        for k,r in positions.items():ctx['chain_positions'][k[:2]].append(r)
        for k,r in chemicals.items():ctx['chain_components'][k[:2]].append(r);ctx['component_index'][pdb,k[3]].add(k)
        for r in mapping:
            s=r['mapping_source'];ch=r['source_chain_id'];k=rk(r)
            if ch not in NULL:ctx['chain_author_ids'][k[:2]][s].add(ch)
            if r['mapping_available']=='TRUE':ctx['author_index'][pdb,s,ch,r['source_residue_number'],r['source_insertion_code']].add(k)
        ctx["components"] = chemicals
        run(ev_helpers,ctx);run(ev_link,ctx);run(ev_loop,ctx)
        evidence=ctx['evidence_rows'];links=ctx['link_rows'];ids={r['evidence_id'] for r in evidence};require(len(ids)==len(evidence) and ids=={r['evidence_id'] for r in links},'EVIDENCE_COVERAGE')
        for r in links:
            require(r['pdb_id']==pdb,'LINK_PDB')
            if r['link_status']=='EXACT_LABEL_COMPONENT':require(rk(r) in chemicals,'LINK_COMPONENT')
            for k in json.loads(r['candidate_keys_json']):require(tuple(k) in chemicals,'LINK_CANDIDATE')
        # Modification annotation scope and content audit.

        source_mods = ctx['category'](
            cif, '_pdbx_struct_mod_residue'
        )

        protein_chains = {
            key[1] for key in positions
        }

        actual_protein_mods = Counter()

        for row in source_mods:

            if row['label_asym_id'] in protein_chains:

                key = (
                    row['label_asym_id'],
                    row['label_seq_id'],
                    row['label_comp_id'],
                    row['parent_comp_id'],
                )

                actual_protein_mods[key] += 1

        expected_local_mods = expected_mods.get(
            pdb, Counter()
        )

        require(
            actual_protein_mods == expected_local_mods,
            f'PROTEIN_MOD_CONTENT_MISMATCH: {pdb}'
        )

        mod_evidence = [
            r for r in evidence
            if r['source_category']
                == '_pdbx_struct_mod_residue'
        ]

        require(
            len(mod_evidence) == len(source_mods),
            f'RAW_MOD_EVIDENCE_COUNT_MISMATCH: {pdb}'
        )

        expected_raw_mods = {
            i: row
            for i, row in enumerate(source_mods, 1)
        }

        actual_raw_mods = {}

        for r in mod_evidence:

            index = int(r['source_row_index'])

            require(
                int(r['source_row_index_base']) == 1,
                f'MOD_ROW_INDEX_BASE: {pdb}'
            )

            require(
                r['pdb_id'] == pdb
                and r['structure_content_sha256'] == digest,
                f'MOD_EVIDENCE_PROVENANCE: {pdb}:{index}'
            )

            require(
                index not in actual_raw_mods,
                f'DUPLICATE_MOD_SOURCE_ROW: {pdb}:{index}'
            )

            actual_raw_mods[index] = json.loads(
                r['payload_json']
            )

        require(
            actual_raw_mods == expected_raw_mods,
            f'RAW_MOD_CONTENT_MISMATCH: {pdb}'
        )

        raw_count = len(source_mods)

        require(
            ctx['category_counts']['_pdbx_struct_mod_residue']
            == raw_count,
            f'RAW_MOD_CATEGORY_COUNT_MISMATCH: {pdb}'
        )

        protein_count = sum(
            actual_protein_mods.values()
        )

        other_count = raw_count - protein_count

        require(
            other_count >= 0,
            f'MOD_SCOPE_INVALID: {pdb}'
        )

        mod_scope_totals.update({
            'raw_modification_rows': raw_count,
            'protein_modification_rows': protein_count,
            'other_scope_modification_rows': other_count,
            'protein_modification_pdbs':
                int(protein_count > 0),
            'raw_modification_pdbs':
                int(raw_count > 0),
            'other_scope_modification_pdbs':
                int(other_count > 0),
        })

        if raw_count:

            mod_scope_by_pdb[pdb] = {
                'raw': raw_count,
                'protein': protein_count,
                'other_scope': other_count,
            }

        if other_count:

            print(
                'MODIFICATION_OTHER_SCOPE',
                pdb,
                'RAW:', raw_count,
                'PROTEIN:', protein_count,
                'OTHER:', other_count,
                flush=True
            )
        cats.update(ctx['category_counts']);statuses.update(ctx['link_status_counts']);totals.update({'chains':ctx['chain_totals']['chains'],'positions':len(pr),'components':len(cr),'x_positions':ctx['chain_totals']['x_positions']})
        for name,rows in [('atom_observation_registry.csv.gz',obs),('author_mapping_registry.csv.gz',mapping),('position_mapping_summary.csv.gz',ctx['position_summary']),('chemical_evidence_registry.csv.gz',evidence),('chemical_evidence_link_registry.csv.gz',links),('polymer_chain_registry.csv.gz',ctx['chain_rows']),('sequence_difference_registry.csv.gz',ctx['difference_rows']),('structure_observation_summary.csv',ctx['structure_summaries'])]:emit(name,rows)
        print('PROCESSED',len(seen),'/1930',pdb,flush=True)
        del ctx,cif,obs,mapping,evidence,links
 require(seen==set(structures),'STRUCTURE_COVERAGE')
 for k,v in {'structures':1930,'chains':9756,'positions':2857330,'components':2857331,'observed_positions':2344109,'observed_components':2344110,'numbered_atom_rows':20213403,'unnumbered_protein_atom_rows':0,'x_positions':2794}.items():require(totals[k]==v,f'TOTAL {k}: {totals[k]} != {v}')
 require(
     mod_scope_totals['protein_modification_rows'] == 437,
     'GLOBAL_PROTEIN_MODIFICATION_COUNT'
 )

 require(
     mod_scope_totals['protein_modification_pdbs'] == 83,
     'GLOBAL_PROTEIN_MODIFICATION_PDB_COUNT'
 )

 require(
     cats['_pdbx_struct_mod_residue']
     == mod_scope_totals['raw_modification_rows'],
     'GLOBAL_RAW_MODIFICATION_COUNT'
 )

 require(
     mod_scope_totals['raw_modification_rows']
     == mod_scope_totals['protein_modification_rows']
     + mod_scope_totals['other_scope_modification_rows'],
     'GLOBAL_MODIFICATION_SCOPE_CONSERVATION'
 )

 print('===== MODIFICATION SCOPE AUDIT =====')

 print(json.dumps(
     dict(mod_scope_totals),
     indent=2,
     sort_keys=True
 ))

 print('PROTEIN_MODIFICATION_CONTENT_PASS')
 print('RAW_MODIFICATION_CONTENT_PASS')
 print('MODIFICATION_SCOPE_CONSERVATION_PASS')
 require(len(writers)==8,'OUTPUT_COUNT')
 for name,w in writers.items():
    h=hashlib.sha256();n=0
    for r in read(stage/name):
        require(r['training_eligible']=='FALSE','SERIALIZED_APPROVAL');h.update(json.dumps([r[k] for k in w.fieldnames],ensure_ascii=False).encode()+b'\n');n+=1
    require(n==counts[name] and h.digest()==expected_stream[name].digest(),'SERIALIZED_CONTENT '+name);hashes[name]=sha(stage/name)
 summary=dict(construction_version='V3-01D-3B',generated_utc=datetime.now(timezone.utc).isoformat(),input_files=inputs,construction_script_sha256=sha(Path(__file__)),structure_content_sha256=core['structure_content_sha256'],output_files=hashes,output_row_counts=dict(counts),totals=dict(totals),chemical_evidence_category_counts=dict(cats),position_mapping_classification_counts=dict(classes),evidence_link_status_counts=dict(statuses),serialized_output_validation_pass=True,full_auxiliary_registry_construction_complete=True,independent_full_registry_validation_complete=False,residue_normalization_complete=False,coordinate_validation_complete=False,new_training_approvals=0)
 summary.update({
     'modification_scope_totals':
         dict(mod_scope_totals),
     'modification_scope_by_pdb':
         mod_scope_by_pdb,
     'protein_modification_content_pass': True,
     'raw_modification_content_pass': True,
     'modification_scope_conservation_pass': True,
 })
 (stage/'construction_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');require(not OUT.exists(),'OUTPUT_EXISTS');stage.rename(OUT)
 print(json.dumps({k:v for k,v in summary.items() if k not in ('structure_content_sha256','input_files')},indent=2));print('SUMMARY_SHA256',sha(OUT/'construction_summary.json'));print('FULL_AUXILIARY_CONSTRUCTION_PASS')
except BaseException:
 if stage.exists():shutil.rmtree(stage)
 raise
