"""Candidate independent registry validator; no QC or training approval."""
SOURCE_PINS = {'01d_02b_02c_independent_core_validation.py': '6ae6210b208a170477c00cab7d8a28cbe0337bf57680dc1e259783b9670b73c4', '01d_02b_03d_02_independent_observation_validation.py': '8e178bdebc81c1f91f94536a1ccc99fbc2261ef63d46e26376eee5d630375896', '01d_02b_03d_03_04_independent_mapping_validation.py': '362ceab460b3e142f8033f30d43cea0e806a6d58e6c00130d0e47b31526436ab', '01d_02c_integrated_pilot_validation.py': '77f2d1407ce1532f37855771beb1469c67bb0f135c439b2bcfb950b4e22feeee'}

import os, csv, gzip, json, hashlib, argparse, math
from pathlib import Path
from collections import Counter, defaultdict
from itertools import groupby
from io import StringIO
from datetime import datetime, timezone
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

def require(ok, msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf-8',newline='') as f:
        r=csv.DictReader(f)
        require(r.fieldnames and len(set(r.fieldnames))==len(r.fieldnames),f'HEADER {p}')
        for row in r:
            require(None not in row and None not in row.values(),f'ROW {p}')
            yield row

def index(rows, fields):
    d={}
    for r in rows:
        k=tuple(r[f] for f in fields)
        require(k not in d,f'DUPLICATE {k}')
        d[k]=r
    return d

def classify(s,a):
    null={'','.','?'}
    if not s and not a:return 'BOTH_AUTHOR_UNAVAILABLE'
    if not s:return 'SCHEME_AUTHOR_UNAVAILABLE'
    if not a:return 'ATOM_AUTHOR_UNAVAILABLE'
    if len(s)!=1 or len(a)!=1:return 'MULTIPLE_MAPPING_KEYS'
    x,y=next(iter(s)),next(iter(a))
    if x==y:return 'EXACT_AGREEMENT'
    diff=[i for i in range(3) if x[i]!=y[i]]
    if diff==[2] and x[2] in null and y[2] in null:return 'NULL_INSERTION_TOKEN_DIFFERENCE_ONLY'
    return 'MULTIPLE_FIELD_DIFFERENCES' if len(diff)>1 else ['CHAIN_ID_DIFFERENCE','RESIDUE_NUMBER_DIFFERENCE','INSERTION_CODE_DIFFERENCE'][diff[0]]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--full',action='store_true');args=parser.parse_args()
    ROOT,V3,REG,CHEM,CORE,AUX=[Path(os.environ[k]) for k in ['ROOT','V3','REG','CHEM','FULL_CORE','FULL_AUX']]
    csv.field_size_limit(100*1024*1024)
    verified={}
    def verify(p,h):
        require(sha(p)==h,f'HASH {p}');verified[str(p)]=h
    for n,h in SOURCE_PINS.items():verify(V3/'scripts'/n,h)
    summaries=[]
    for directory,h in [(CORE,'e681d93f57b0f03fddd4cd367cf7c040ebc4145907b32f83f86b6225d4a79ae1'),(AUX,'68452dfbbe0dab1662dc528dbe07be89670779c534ca0656736915c5837b070d')]:
        p=directory/'construction_summary.json';verify(p,h);s=json.loads(p.read_text());summaries.append(s)
        require(s['new_training_approvals']==0,'APPROVAL')
        for n,h in s['input_files'].items():verify(ROOT/n,h)
        for n,h in s['output_files'].items():verify(directory/n,h)
    core,aux=summaries
    if args.full:
        pilot_path=CHEM/'01d_03c_independent_validation/pilot_candidate_v2.json'
        gate=json.loads(pilot_path.read_text())
        require(gate['script_sha256']==sha(Path(__file__)) and gate['validated_count']==15 and gate['new_training_approvals']==0,'PILOT_GATE')
    freeze=CHEM/'01c_03_policy_freeze.json';verify(freeze,'0cf1773e868f62cb4e0a9b396b31e69ece8f4aa2cf76856083a1a5cc4fdeb3fd')
    for n,h in json.loads(freeze.read_text())['output_files'].items():verify(ROOT/n,h)
    freeze_digest=sha(freeze)
    all_residue=set(); all_exception=set()
    structures=index(read(REG/'00f_structure_registry.csv'),['pdb_id']);inventory=index(read(CHEM/'01b_structure_component_manifest.csv'),['pdb_id'])
    require(len(structures)==1930,'STRUCTURE_COUNT')
    pilot_summary=json.loads((CHEM/'01d_02b_02b_core_pilot/construction_summary.json').read_text())
    selected=set(pilot_summary['pilot_structures'])|{'5f9a','5f9d'}
    require(len(selected)==15 and selected <= {k[0] for k in structures},'PILOT_SCOPE')
    specs={
      'positions':(CORE,'position_aligned_sequence_registry.csv.gz'), 'components':(CORE,'raw_chemical_registry.csv.gz'), 'structure_summary':(CORE,'structure_construction_summary.csv'),
      'observations':(AUX,'atom_observation_registry.csv.gz'),'mappings':(AUX,'author_mapping_registry.csv.gz'),'mapping_summary':(AUX,'position_mapping_summary.csv.gz'),'evidence':(AUX,'chemical_evidence_registry.csv.gz'),'links':(AUX,'chemical_evidence_link_registry.csv.gz'),'chains':(AUX,'polymer_chain_registry.csv.gz'),'differences':(AUX,'sequence_difference_registry.csv.gz'),'observation_summary':(AUX,'structure_observation_summary.csv')}
    # Stream all tables in their original shared structure order; sparse differences allowed.
    streams={k:iter(groupby(read(d/n),lambda r:r['pdb_id'])) for k,(d,n) in specs.items()}
    heads={k:next(v,None) for k,v in streams.items()};seen=set();counts=Counter();validated=[];unresolved=[];aggregate=Counter()
    P=['pdb_id','label_asym_id','label_seq_id'];C=P+['raw_component_id'];O=C+['model_id','altloc_id'];M=C+['mapping_source','source_chain_id','source_residue_number','source_insertion_code','source_component_id']
    while heads['positions'] is not None:
        pdb=heads['positions'][0];require(pdb not in seen and (pdb,) in structures,f'PDB_ORDER {pdb}');seen.add(pdb);data={}
        for k in specs:
            head=heads[k]
            if head is not None and head[0]==pdb:
                data[k]=list(head[1]);heads[k]=next(streams[k],None)
            else:
                require(k in {'differences','observations','evidence','links'},f'GROUP_MISSING {pdb} {k}');data[k]=[]
            counts[k]+=len(data[k]);require(all(r['training_eligible']=='FALSE' for r in data[k]),f'APPROVAL {pdb} {k}')
        if not args.full and pdb not in selected:continue
        entry=structures[(pdb,)];digest=entry['content_sha256'];require(all(s['structure_content_sha256'][pdb]==digest for s in summaries),'STRUCTURE_PIN')
        path=ROOT/entry['selected_structure_path']
        with path.open('rb') as f:compressed=f.read(2)==b'\x1f\x8b'
        with (gzip.open if compressed else open)(path,'rb') as f:raw=f.read()
        require(hashlib.sha256(raw).hexdigest()==digest,f'STRUCTURE_HASH {pdb}');cif=MMCIF2Dict(StringIO(raw.decode()));del raw
        pos=index(data['positions'],P);comp=index(data['components'],C);obs=index(data['observations'],O);maps=index(data['mappings'],M)
        local_core, used_residue, used_exception = validate_core(ROOT, CHEM, inventory, index(data['structure_summary'], ['pdb_id']), pos, comp, core, freeze_digest, cif, [pdb])
        aggregate.update(local_core)
        all_residue.update(used_residue); all_exception.update(used_exception)
        obs_totals = validate_obs(ROOT, {pdb: entry}, core, pos, comp, obs, cif, [pdb])
        sr = data['observation_summary']; require(len(sr)==1, 'OBS_SUMMARY_COUNT')
        for k,v in obs_totals.items():
            if k in sr[0]: require(int(sr[0][k])==v, f'OBS_SUMMARY {pdb} {k}')
        validate_map(ROOT, {pdb: entry}, {'core':core,'aux':aux}, pos, comp, obs, maps, index(data['mapping_summary'], P), cif, [pdb])
        validate_evid(ROOT, {(pdb,):entry}, aux, pos, comp, data['observations'], data['mappings'], index(data['mapping_summary'], P), index(data['evidence'], ['evidence_id']), index(data['links'], ['link_id']), index(data['chains'], P[:2]), index(data['differences'], P[:2]), cif, [pdb], unresolved)
        require(all(r['chemical_identity_verified']=='FALSE' for r in data['evidence']),'CHEMICAL_APPROVAL')
        require(all(r['biological_identity_adjudicated']=='FALSE' for k in ['links','differences'] for r in data[k]),'IDENTITY_APPROVAL')
        validated.append(pdb);print('STRUCTURE_VALIDATED',len(validated),pdb,flush=True)
    require(all(v is None for v in heads.values()),'TRAILING_GROUPS');require(seen=={k[0] for k in structures},'STRUCTURE_COVERAGE')
    expected=[2857330,2857331,1930,2349556,8058772,2857330,167284,194604,9756,72,1930]
    require(list(counts[k] for k in specs)==expected,f'ROW_COUNTS {counts}')
    require(set(validated)==(seen if args.full else selected),'VALIDATION_SCOPE')
    if args.full:
        require(len(all_residue)==608 and len(all_exception)==1,'POLICY_COVERAGE')
        for k,v in core['totals'].items():require(aggregate[k]==v,f'CORE_TOTAL {k}')
    result=dict(script_sha256=sha(Path(__file__)),validated_count=len(validated),validation_version='V3-01D-3C',mode='full' if args.full else 'pilot',validated_structures=validated,registry_row_counts=dict(counts),verified_input_files=verified,unresolved_endpoint_semantics=unresolved,independent_full_registry_validation_complete=False,new_training_approvals=0,limitations=['Unresolved endpoint semantics not independently reconstructed','Observation summary only overlapping counter fields checked','Pilot-derived field coverage; same Biopython parser'])
    out=CHEM/'01d_03c_independent_validation'/('full_candidate_v2.json' if args.full else 'pilot_candidate_v2.json');out.parent.mkdir(exist_ok=True)
    with out.open('x') as f:json.dump(result,f,indent=2)
    print('CANDIDATE_VALIDATION_FINISHED',len(validated),'UNRESOLVED_ENDPOINTS',len(unresolved),flush=True)
    print('NOT_A_FREEZE_APPROVAL',flush=True)

def validate_core(ROOT, CHEM, inventory, structure_summary, positions, chemicals, construction, freeze_hash, shared_cif, pilot):
    checks = Counter()
    ALPHABET = set("ACDEFGHIKLMNPQRSTVWYX")
    def require(condition, message):
        if not condition:
            raise RuntimeError(message)


    def equal(actual, expected, category, key=""):
        require(
            actual == expected,
            f"{category}: {key}\n"
            f"EXPECTED: {expected}\n"
            f"ACTUAL:   {actual}"
        )
        checks[category] += 1


    def sha256(path):
        h = hashlib.sha256()

        with Path(path).open("rb") as f:
            for block in iter(
                lambda: f.read(1024 * 1024), b""
            ):
                h.update(block)

        return h.hexdigest()


    def read_json(path):
        with Path(path).open(encoding="utf-8") as f:
            return json.load(f)


    def read_csv(path):
        path = Path(path)

        opener = gzip.open if path.suffix == ".gz" else open

        with opener(
            path, "rt", encoding="utf-8", newline=""
        ) as f:

            reader = csv.DictReader(f)

            require(
                reader.fieldnames is not None,
                f"MISSING_HEADER: {path}"
            )

            require(
                len(reader.fieldnames)
                == len(set(reader.fieldnames)),
                f"DUPLICATE_HEADER: {path}"
            )

            rows = list(reader)

            for row in rows:
                require(
                    None not in row
                    and all(v is not None for v in row.values()),
                    f"MALFORMED_CSV_ROW: {path}"
                )

            return rows


    def index_rows(rows, fields):
        result = {}

        for row in rows:

            key = tuple(row[f] for f in fields)

            require(
                key not in result,
                f"DUPLICATE_KEY: {key}"
            )

            result[key] = row

        return result


    def flag(value):
        return "TRUE" if value else "FALSE"


    def verify_hash(path, expected):
        equal(
            sha256(path),
            expected,
            "FILE_HASH",
            str(path)
        )


    POSITION_KEY = [
        "pdb_id",
        "label_asym_id",
        "label_seq_id",
    ]

    COMPONENT_KEY = POSITION_KEY + [
        "raw_component_id"
    ]


    component = index_rows(
        read_csv(
            CHEM / "01c_03_component_normalization_policy.csv"
        ),
        ["raw_component_id"]
    )

    residue = index_rows(
        read_csv(
            CHEM / "01c_03_residue_specific_policy.csv"
        ),
        COMPONENT_KEY
    )

    exception = index_rows(
        read_csv(
            CHEM / "01c_03_position_exception_policy.csv"
        ),
        POSITION_KEY
    )

    representation = read_json(
        CHEM / "01c_03_representation_policy.json"
    )

    version = representation["policy_version"]

    equal(len(component), 83, "COMPONENT_POLICY_COUNT")
    equal(len(residue), 608, "RESIDUE_POLICY_COUNT")
    equal(len(exception), 1, "POSITION_POLICY_COUNT")

    for table in (component, residue, exception):

        for key, row in table.items():

            equal(
                row["policy_status"],
                "FROZEN",
                "POLICY_STATUS",
                key
            )

            equal(
                row["policy_version"],
                version,
                "POLICY_VERSION",
                key
            )

            equal(
                row["sequence_projection_rule_frozen"],
                "TRUE",
                "POLICY_FROZEN_FLAG",
                key
            )

            equal(
                row["training_eligible"],
                "FALSE",
                "POLICY_TRAINING_FLAG",
                key
            )

    print("DIRECT_POLICY_LOADING_PASS")


    def rows(cif, category, fields):

        columns = [
            cif[f"{category}.{field}"]
            for field in fields
        ]

        require(
            len({len(c) for c in columns}) == 1,
            f"INVALID_CATEGORY_LENGTH: {category}"
        )

        return zip(*columns)


    def load_original_structure(pdb):

        entry = structures[(pdb,)]

        path = Path(entry["selected_structure_path"])

        if not path.is_absolute():
            path = ROOT / path

        with path.open("rb") as f:
            compressed = f.read(2) == b"\x1f\x8b"

        opener = gzip.open if compressed else open

        with opener(path, "rb") as f:
            raw = f.read()

        digest = hashlib.sha256(raw).hexdigest()

        equal(
            digest,
            entry["content_sha256"],
            "STRUCTURE_CONTENT_HASH",
            pdb
        )

        equal(
            digest,
            construction["structure_content_sha256"][pdb],
            "CONSTRUCTION_STRUCTURE_HASH",
            pdb
        )

        from io import StringIO

        return MMCIF2Dict(
            StringIO(raw.decode("utf-8"))
        )


    def independent_extract(pdb, cif):

        protein_entities = {
            entity
            for entity, kind in rows(
                cif, "_entity_poly",
                ["entity_id", "type"]
            )
            if kind.strip().lower() == "polypeptide(l)"
        }

        chain_entity = {}

        for chain, entity in rows(
            cif, "_struct_asym",
            ["id", "entity_id"]
        ):

            if entity in protein_entities:

                require(
                    chain not in chain_entity,
                    f"DUPLICATE_CHAIN: {pdb}:{chain}"
                )

                chain_entity[chain] = entity

        entity_keys = set()

        for entity, pos, comp in rows(
            cif, "_entity_poly_seq",
            ["entity_id", "num", "mon_id"]
        ):

            if entity not in protein_entities:
                continue

            key = (entity, pos, comp)

            require(
                key not in entity_keys,
                f"DUPLICATE_ENTITY_COMPONENT: {pdb}:{key}"
            )

            entity_keys.add(key)

        scheme_keys = set()

        for chain, entity, pos, comp in rows(
            cif, "_pdbx_poly_seq_scheme",
            ["asym_id", "entity_id", "seq_id", "mon_id"]
        ):

            if (
                chain not in chain_entity
                and entity not in protein_entities
            ):
                continue

            equal(
                chain_entity.get(chain),
                entity,
                "SCHEME_ENTITY_MAPPING",
                (pdb, chain, pos)
            )

            key = (pdb, chain, pos, comp)

            require(
                key not in scheme_keys,
                f"DUPLICATE_SCHEME_COMPONENT: {key}"
            )

            scheme_keys.add(key)

        # Independently expand entity sequences
        # into expected chain-level component keys.
        entity_by_id = defaultdict(set)

        for entity, pos, comp in entity_keys:
            entity_by_id[entity].add((pos, comp))

        expected_scheme = {
            (pdb, chain, pos, comp)
            for chain, entity in chain_entity.items()
            for pos, comp in entity_by_id[entity]
        }

        equal(
            scheme_keys,
            expected_scheme,
            "ENTITY_CHAIN_EXACT_KEYS",
            pdb
        )

        children = defaultdict(set)

        for rk in scheme_keys:

            pos = rk[2]

            require(
                pos.isascii()
                and pos.isdigit()
                and int(pos) > 0,
                f"INVALID_POLYMER_POSITION: {rk}"
            )

            children[rk[:3]].add(rk[3])

        atom_counts = Counter()
        unnumbered = 0

        for chain, pos, comp in rows(
            cif, "_atom_site",
            [
                "label_asym_id",
                "label_seq_id",
                "label_comp_id",
            ]
        ):

            if chain not in chain_entity:
                continue

            if not (
                pos.isascii()
                and pos.isdigit()
                and int(pos) > 0
            ):

                unnumbered += 1
                continue

            atom_counts[(pdb, chain, pos, comp)] += 1

        require(
            set(atom_counts).issubset(scheme_keys),
            f"UNMATCHED_ATOM_COMPONENT: {pdb}"
        )

        equal(
            unnumbered,
            0,
            "UNNUMBERED_ATOM_ROWS",
            pdb
        )

        return (
            chain_entity,
            children,
            scheme_keys,
            atom_counts,
        )


    # ==========================================
    # 5. Independent projection calculation
    # ==========================================

    def expected_projection(pk, components, entity):

        component_aa = {}

        for comp in components:

            rk = pk + (comp,)

            require(
                (comp,) in component,
                f"UNKNOWN_COMPONENT: {rk}"
            )

            base = component[(comp,)]
            local = residue.get(rk)

            if local is not None:

                if local["entity_id"] not in {"", ".", "?"}:

                    equal(
                        local["entity_id"],
                        entity,
                        "RESIDUE_ENTITY_MAPPING",
                        rk
                    )

                aa = local["residue_position_aligned_aa"]

            else:

                aa = base["position_aligned_aa"]

            require(
                len(aa) == 1 and aa in ALPHABET,
                f"INVALID_COMPONENT_PROJECTION: {rk}"
            )

            component_aa[comp] = aa

        if pk in exception:

            rule = exception[pk]

            equal(
                set(rule["raw_component_alternatives"].split("|")),
                components,
                "EXCEPTION_ALTERNATIVES",
                pk
            )

            aa = rule["position_aligned_aa"]
            source = "POSITION_EXCEPTION"

        else:

            require(
                len(components) == 1,
                f"UNREGISTERED_ALTERNATIVES: {pk}"
            )

            comp = next(iter(components))

            aa = component_aa[comp]

            source = (
                "RESIDUE_SPECIFIC"
                if pk + (comp,) in residue
                else "COMPONENT_DEFAULT"
            )

        require(
            len(aa) == 1 and aa in ALPHABET,
            f"INVALID_POSITION_PROJECTION: {pk}"
        )

        return aa, source, component_aa


    actual_children = defaultdict(set)
    for key in chemicals:
        actual_children[key[:3]].add(key[3])

    totals = Counter()
    aa_counts = Counter()
    source_counts = Counter()
    raw_counts = Counter()
    x_classes = Counter()
    x_observation = Counter()

    used_residue = set()
    used_exception = set()

    expected_position_keys = set()
    expected_component_keys = set()

    print("\n===== INDEPENDENT STRUCTURE VALIDATION =====")

    for pdb in pilot:

        cif = shared_cif

        chain_entity, children, scheme_keys, atom_counts = (
            independent_extract(pdb, cif)
        )

        actual_pk = {
            pk for pk in positions
            if pk[0] == pdb
        }

        actual_rk = {
            rk for rk in chemicals
            if rk[0] == pdb
        }

        equal(
            actual_pk,
            set(children),
            "EXACT_POSITION_KEYS",
            pdb
        )

        equal(
            actual_rk,
            scheme_keys,
            "EXACT_COMPONENT_KEYS",
            pdb
        )

        expected_position_keys.update(children)
        expected_component_keys.update(scheme_keys)

        chain_positions = defaultdict(list)

        for pk in children:
            chain_positions[pk[1]].append(pk)

        sequence_indices = {}

        for chain, keys in chain_positions.items():

            ordered = sorted(
                keys,
                key=lambda key: int(key[2])
            )

            require(
                len({int(k[2]) for k in keys}) == len(keys),
                f"AMBIGUOUS_POSITION_ORDER: {pdb}:{chain}"
            )

            for i, pk in enumerate(ordered, 1):
                sequence_indices[pk] = str(i)

        local_counts = Counter()
        local_residue = set()
        local_exception = set()

        for pk, comps in children.items():

            p = positions[pk]
            entity = chain_entity[pk[1]]

            aa, source, component_aa = expected_projection(
                pk, comps, entity
            )

            n_atoms = sum(
                atom_counts[pk + (comp,)]
                for comp in comps
            )

            expected_position = {
                "entity_id": entity,
                "sequence_index": sequence_indices[pk],
                "position_aligned_aa": aa,
                "projection_source": source,
                "raw_component_alternatives":
                    "|".join(sorted(comps)),
                "component_alternative_count": str(len(comps)),
                "numbered_atom_site_present": flag(n_atoms > 0),
                "numbered_atom_row_count": str(n_atoms),
                "policy_version": version,
                "policy_freeze_sha256": freeze_hash,
                "biological_precursor_verified": "FALSE",
                "coordinate_validation_status": "PENDING",
                "graph_node_eligibility_status":
                    "PENDING_STRUCTURAL_QC",
                "training_eligible": "FALSE",
            }

            for field, expected in expected_position.items():

                equal(
                    p[field],
                    expected,
                    "POSITION_FIELD_" + field,
                    pk
                )

            equal(
                actual_children[pk],
                comps,
                "POSITION_CHILD_COMPONENTS",
                pk
            )

            local_counts["positions"] += 1
            local_counts["observed_positions"] += int(n_atoms > 0)
            local_counts["absent_positions"] += int(n_atoms == 0)
            local_counts["numbered_atom_rows"] += n_atoms

            local_counts["multi_component_positions"] += int(
                len(comps) > 1
            )

            aa_counts[aa] += 1
            source_counts[source] += 1

            if aa == "X":

                local_counts["x_positions"] += 1

                x_observation[
                    "ATOM_SITE_PRESENT"
                    if n_atoms > 0
                    else "ATOM_SITE_ABSENT"
                ] += 1

                if pk in exception:

                    x_classes[
                        exception[pk]["position_exception_class"]
                    ] += 1

                else:

                    comp = next(iter(comps))
                    base = component[(comp,)]
                    local = residue.get(pk + (comp,))

                    cls = (
                        local["residue_normalization_class"]
                        if local is not None
                        else base["normalization_class"]
                    )

                    x_classes[cls] += 1

            if pk in exception:
                local_exception.add(pk)

            # ----------------------------------
            # Validate every chemical child
            # ----------------------------------

            for comp in comps:

                rk = pk + (comp,)

                r = chemicals[rk]
                base = component[(comp,)]
                local = residue.get(rk)
                local_fields = local or {}

                if local is not None:
                    local_residue.add(rk)

                cls = (
                    local["residue_normalization_class"]
                    if local is not None
                    else base["normalization_class"]
                )

                parent = (
                    local["parent_aa_candidate"]
                    if local is not None
                    else base["parent_aa_candidate"]
                )

                count = atom_counts[rk]

                expected_chemical = {
                    "entity_id": entity,
                    "sequence_index": sequence_indices[pk],

                    "component_projection_aa":
                        component_aa[comp],

                    "position_aligned_aa": aa,

                    "component_projection_source":
                        "RESIDUE_SPECIFIC"
                        if local is not None
                        else "COMPONENT_DEFAULT",

                    "normalization_class": cls,
                    "parent_aa_candidate": parent,

                    "chemical_subtype":
                        local_fields.get("chemical_subtype", ""),

                    "chemical_subtype_status":
                        local_fields.get(
                            "chemical_subtype_status",
                            "NOT_ASSIGNED"
                        ),

                    "residue_policy_decision":
                        local_fields.get(
                            "residue_policy_decision", ""
                        ),

                    "residue_policy_source":
                        local_fields.get("policy_source", ""),

                    "residue_parent_evidence_status":
                        local_fields.get("parent_evidence_status", ""),

                    "requires_context_review":
                        local_fields.get(
                            "requires_context_review",
                            base["requires_context_review"]
                        ),

                    "component_atom_site_present": flag(count > 0),
                    "component_atom_row_count": str(count),
                    "position_exception_applied": flag(pk in exception),

                    "policy_version": version,
                    "policy_freeze_sha256": freeze_hash,
                    "biological_precursor_verified": "FALSE",
                    "atom_bond_topology_verified": "FALSE",
                    "backbone_geometry_verified": "FALSE",
                    "coordinate_validation_status": "PENDING",
                    "training_eligible": "FALSE",
                }

                for field in [
                    "ccd_component_type",
                    "ccd_parent_raw",
                    "ccd_parent_tokens",
                    "ccd_one_letter_code_raw",
                    "identity_status",
                    "backbone_status",
                    "stereochemistry_status",
                    "parent_evidence_source",
                ]:

                    expected_chemical[field] = base[field]

                for field, expected in expected_chemical.items():

                    equal(
                        r[field],
                        expected,
                        "CHEMICAL_FIELD_" + field,
                        rk
                    )

                raw_counts[comp] += 1

                local_counts["components"] += 1
                local_counts["observed_components"] += int(count > 0)
                local_counts["absent_components"] += int(count == 0)

        # --------------------------------------
        # Compare structure-level summaries
        # --------------------------------------

        inv = inventory[(pdb,)]
        ss = structure_summary[(pdb,)]

        for field, inventory_field in [
            ("positions", "chain_polymer_positions"),
            ("components", "chain_component_entries"),
            ("observed_positions", "atom_site_positions"),
            ("observed_components", "atom_site_component_entries"),
            ("multi_component_positions", "chain_multi_component_positions"),
        ]:

            equal(
                local_counts[field],
                int(inv[inventory_field]),
                "INVENTORY_CONSERVATION_" + field,
                pdb
            )

        for field in [
            "positions",
            "components",
            "observed_positions",
            "absent_positions",
            "observed_components",
            "absent_components",
            "x_positions",
        ]:

            equal(
                local_counts[field],
                int(ss[field]),
                "STRUCTURE_SUMMARY_" + field,
                pdb
            )

        equal(
            len(chain_entity),
            int(ss["protein_chains"]),
            "STRUCTURE_CHAIN_COUNT",
            pdb
        )

        equal(
            len(local_residue),
            int(ss["residue_policies_used"]),
            "STRUCTURE_RESIDUE_POLICY_COUNT",
            pdb
        )

        equal(
            len(local_exception),
            int(ss["position_exceptions_used"]),
            "STRUCTURE_EXCEPTION_COUNT",
            pdb
        )

        equal(
            ss["structure_content_sha256"],
            construction["structure_content_sha256"][pdb],
            "STRUCTURE_SUMMARY_CONTENT_HASH",
            pdb
        )

        equal(
            ss["construction_status"],
            "PASS",
            "STRUCTURE_SUMMARY_STATUS",
            pdb
        )

        equal(
            ss["training_eligible"],
            "FALSE",
            "STRUCTURE_SUMMARY_TRAINING",
            pdb
        )

        used_residue.update(local_residue)
        used_exception.update(local_exception)

        totals.update(local_counts)
        totals["structures"] += 1
        totals["protein_chains"] += len(chain_entity)

        print(
            pdb,
            "| POSITIONS:", local_counts["positions"],
            "| COMPONENTS:", local_counts["components"],
            "| X:", local_counts["x_positions"],
            "| STATUS: PASS"
        )

        del cif



    return totals, used_residue, used_exception


def validate_obs(ROOT, structures, core_summary, positions, components, observations, shared_cif, pilot):
    def require(condition, message):
        if not condition:
            raise RuntimeError(message)


    def sha256(path):
        h = hashlib.sha256()
        with Path(path).open("rb") as f:
            for block in iter(lambda: f.read(1048576), b""):
                h.update(block)
        return h.hexdigest()


    def verify(path, expected):
        require(
            sha256(path) == expected,
            f"HASH_MISMATCH: {path}"
        )


    def read_csv(path):
        opener = gzip.open if str(path).endswith(".gz") else open

        with opener(
            path, "rt", encoding="utf-8", newline=""
        ) as f:
            return list(csv.DictReader(f))


    def read_json(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))


    def pos_key(row):
        return tuple(row[k] for k in (
            "pdb_id", "label_asym_id", "label_seq_id"
        ))


    def comp_key(row):
        return pos_key(row) + (row["raw_component_id"],)


    def obs_key(row):
        return comp_key(row) + (
            row["model_id"], row["altloc_id"]
        )


    def index_unique(rows, key_fn):
        result = {}

        for row in rows:
            key = key_fn(row)

            require(
                key not in result,
                f"DUPLICATE_KEY: {key}"
            )

            result[key] = row

        return result


    def check(actual, expected, key, field):
        require(
            actual == expected,
            f"VALUE_MISMATCH: {key} | {field} | "
            f"ACTUAL={actual!r} | EXPECTED={expected!r}"
        )


    def finite_number(value):
        try:
            number = float(value)
        except (ValueError, TypeError):
            return None

        return number if math.isfinite(number) else None


    def tf(value):
        return "TRUE" if value else "FALSE"


    def category(cif, prefix, fields):
        columns = {}

        for field in fields:
            name = prefix + "." + field

            require(
                name in cif,
                f"MISSING_MMCIF_COLUMN: {name}"
            )

            columns[field] = cif[name]

        lengths = {len(v) for v in columns.values()}

        require(
            len(lengths) == 1,
            f"INCONSISTENT_CATEGORY_LENGTH: {prefix}"
        )

        for i in range(next(iter(lengths))):
            yield i + 1, {
                field: values[i]
                for field, values in columns.items()
            }


    ATOM_FIELDS = [
        "id",
        "label_entity_id",
        "label_asym_id",
        "label_seq_id",
        "label_comp_id",
        "label_atom_id",
        "label_alt_id",
        "pdbx_PDB_model_num",
        "occupancy",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
    ]

    BACKBONE = ("N", "CA", "C", "O")

    totals = Counter()
    seen_groups = set()
    seen_components = set()
    seen_positions = set()

    print("\n===== INDEPENDENT SOURCE VALIDATION =====")


    # ==========================================
    # 4. Reconstruct source observation groups
    # ==========================================

    for pdb in pilot:

        structure = structures[pdb]

        path = Path(structure["selected_structure_path"])

        if not path.is_absolute():
            path = ROOT / path

        expected_hash = structure["content_sha256"]

        check(
            expected_hash,
            core_summary["structure_content_sha256"][pdb],
            pdb,
            "structure_content_sha256"
        )

        cif = shared_cif

        protein_entities = {
            row["entity_id"]
            for _, row in category(
                cif, "_entity_poly", ["entity_id", "type"]
            )
            if row["type"].lower() == "polypeptide(l)"
        }

        protein_chains = {
            row["id"]: row["entity_id"]
            for _, row in category(
                cif, "_struct_asym", ["id", "entity_id"]
            )
            if row["entity_id"] in protein_entities
        }

        groups = defaultdict(list)
        source_indices = set()

        for index, atom in category(
            cif, "_atom_site", ATOM_FIELDS
        ):

            chain = atom["label_asym_id"]

            if chain not in protein_chains:
                continue

            pos = atom["label_seq_id"]

            if not (
                pos.isascii()
                and pos.isdigit()
                and int(pos) > 0
            ):
                totals["unnumbered_protein_atom_rows"] += 1
                continue

            pk = (pdb, chain, pos)
            ck = pk + (atom["label_comp_id"],)

            require(pk in positions, f"UNKNOWN_POSITION: {pk}")
            require(ck in components, f"UNKNOWN_COMPONENT: {ck}")

            check(
                atom["label_entity_id"],
                protein_chains[chain],
                ck,
                "source_entity_id"
            )

            key = ck + (
                atom["pdbx_PDB_model_num"],
                atom["label_alt_id"],
            )

            groups[key].append((index, atom))
            source_indices.add(index)

        saved_groups = {
            key: row
            for key, row in observations.items()
            if key[0] == pdb
        }

        check(
            set(saved_groups),
            set(groups),
            pdb,
            "observation_group_keys"
        )

        referenced_indices = set()

        pdb_component_counts = Counter()
        pdb_position_counts = Counter()


        # ======================================
        # 5. Validate each serialized group
        # ======================================

        for key, entries in groups.items():

            row = saved_groups[key]

            indices = [i for i, _ in entries]
            atoms = [atom for _, atom in entries]

            ids = [atom["id"] for atom in atoms]

            names = [
                atom["label_atom_id"]
                for atom in atoms
            ]

            occupancy = [
                atom["occupancy"]
                for atom in atoms
            ]

            check(
                int(row["atom_site_row_count"]),
                len(atoms),
                key,
                "atom_site_row_count"
            )

            for field, expected in (
                ("atom_site_row_indices", indices),
                ("atom_site_ids", ids),
                ("atom_names", names),
                ("occupancy_values", occupancy),
            ):
                check(
                    json.loads(row[field]),
                    expected,
                    key,
                    field
                )

            require(
                not referenced_indices.intersection(indices),
                f"DUPLICATE_ATOM_REFERENCE: {key}"
            )

            referenced_indices.update(indices)

            counts = Counter()

            for atom in atoms:

                xyz = [
                    finite_number(atom[field])
                    for field in ("Cartn_x", "Cartn_y", "Cartn_z")
                ]

                if all(value is not None for value in xyz):
                    counts["finite_coordinate_row_count"] += 1
                else:
                    counts["nonfinite_coordinate_row_count"] += 1

                occ = finite_number(atom["occupancy"])

                if occ is None:
                    counts["invalid_occupancy_row_count"] += 1

                elif occ < 0 or occ > 1:
                    counts["out_of_range_occupancy_row_count"] += 1

                elif occ == 0:
                    counts["zero_occupancy_row_count"] += 1

                elif occ == 1:
                    counts["unit_occupancy_row_count"] += 1

                else:
                    counts["partial_occupancy_row_count"] += 1

            numeric_fields = [
                "finite_coordinate_row_count",
                "nonfinite_coordinate_row_count",
                "zero_occupancy_row_count",
                "partial_occupancy_row_count",
                "unit_occupancy_row_count",
                "invalid_occupancy_row_count",
                "out_of_range_occupancy_row_count",
            ]

            for field in numeric_fields:

                check(
                    int(row[field]),
                    counts[field],
                    key,
                    field
                )

                totals[field] += counts[field]

            check(
                json.loads(row["backbone_atom_names_present"]),
                [name for name in BACKBONE if name in names],
                key,
                "backbone_atom_names_present"
            )

            check(
                json.loads(row["backbone_atom_names_missing"]),
                [name for name in BACKBONE if name not in names],
                key,
                "backbone_atom_names_missing"
            )

            check(
                row["duplicate_atom_names_present"],
                tf(len(names) != len(set(names))),
                key,
                "duplicate_atom_names_present"
            )

            expected_metadata = {
                "entity_id": protein_chains[key[1]],
                "structure_content_sha256": expected_hash,
                "source_category": "_atom_site",
                "source_row_index_base": "1",
                "coordinate_validation_status":
                    "PENDING_STRUCTURAL_QC",
                "backbone_geometry_verified": "FALSE",
                "conformer_selection_status": "NOT_SELECTED",
                "graph_node_eligibility_status":
                    "PENDING_STRUCTURAL_QC",
                "training_eligible": "FALSE",
            }

            for field, expected in expected_metadata.items():
                check(row[field], expected, key, field)

            pdb_component_counts[key[:4]] += len(atoms)
            pdb_position_counts[key[:3]] += len(atoms)

            seen_groups.add(key)
            seen_components.add(key[:4])
            seen_positions.add(key[:3])

        check(
            referenced_indices,
            source_indices,
            pdb,
            "complete_atom_reference_coverage"
        )


        # ======================================
        # 6. Core registry consistency
        # ======================================

        for key, row in positions.items():

            if key[0] != pdb:
                continue

            n = pdb_position_counts[key]

            check(
                int(row["numbered_atom_row_count"]),
                n, key, "numbered_atom_row_count"
            )

            check(
                row["numbered_atom_site_present"],
                tf(n > 0), key, "numbered_atom_site_present"
            )

            check(
                row["training_eligible"],
                "FALSE", key, "training_eligible"
            )

        for key, row in components.items():

            if key[0] != pdb:
                continue

            n = pdb_component_counts[key]

            check(
                int(row["component_atom_row_count"]),
                n, key, "component_atom_row_count"
            )

            check(
                row["component_atom_site_present"],
                tf(n > 0), key, "component_atom_site_present"
            )

            check(
                row["training_eligible"],
                "FALSE", key, "training_eligible"
            )

        totals["structures"] += 1
        totals["observation_groups"] += len(groups)
        totals["atom_rows"] += len(source_indices)

        print(
            pdb,
            "| GROUPS:", len(groups),
            "| COMPONENTS:", len(pdb_component_counts),
            "| POSITIONS:", len(pdb_position_counts),
            "| ATOM_ROWS:", len(source_indices),
            "| STATUS: PASS"
        )



    require(seen_groups == set(observations), "OBS_COVERAGE")
    return totals


def validate_map(ROOT, structures, summaries, positions, components, observations, mappings, position_mapping, shared_cif, pilot):
    NULL = {"", ".", "?"}
    SOURCES = ("SCHEME_PDB", "SCHEME_AUTHOR", "ATOM_AUTHOR")
    def require(condition, message):
        if not condition:
            raise RuntimeError(message)


    def check(actual, expected, context):
        require(
            actual == expected,
            f"MISMATCH: {context} | "
            f"ACTUAL={str(actual)[:500]} | "
            f"EXPECTED={str(expected)[:500]}"
        )


    def sha256(path):
        h = hashlib.sha256()

        with Path(path).open("rb") as f:
            for block in iter(lambda: f.read(1048576), b""):
                h.update(block)

        return h.hexdigest()


    def read_json(path):
        return json.loads(Path(path).read_text())


    def read_csv(path):
        opener = gzip.open if str(path).endswith(".gz") else open

        with opener(
            path, "rt", encoding="utf-8", newline=""
        ) as f:

            reader = csv.DictReader(f)
            fields = reader.fieldnames

            require(
                fields and len(fields) == len(set(fields)),
                f"INVALID_HEADER: {path}"
            )

            rows = list(reader)

        require(
            all(
                None not in r
                and all(v is not None for v in r.values())
                for r in rows
            ),
            f"MALFORMED_CSV: {path}"
        )

        return rows


    def jd(value):
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )


    def tf(value):
        return "TRUE" if value else "FALSE"


    def pk(row):
        return (
            row["pdb_id"],
            row["label_asym_id"],
            row["label_seq_id"],
        )


    def ck(row):
        return pk(row) + (row["raw_component_id"],)


    def mk(row):
        return ck(row) + (
            row["mapping_source"],
            row["source_chain_id"],
            row["source_residue_number"],
            row["source_insertion_code"],
            row["source_component_id"],
        )


    def unique_index(rows, key_fn):
        result = {}

        for row in rows:
            key = key_fn(row)

            require(
                key not in result,
                f"DUPLICATE_KEY: {key}"
            )

            result[key] = row

        return result


    def category(cif, prefix, fields):
        columns = {}

        for field in fields:
            name = prefix + "." + field

            require(
                name in cif,
                f"MISSING_SOURCE_COLUMN: {name}"
            )

            columns[field] = cif[name]

        lengths = {len(v) for v in columns.values()}

        require(
            len(lengths) == 1,
            f"CATEGORY_LENGTH_MISMATCH: {prefix}"
        )

        for i in range(next(iter(lengths))):
            yield i + 1, {
                field: values[i]
                for field, values in columns.items()
            }


    def load_cif(path, expected_hash):
        with path.open("rb") as f:
            compressed = f.read(2) == b"\x1f\x8b"

        opener = gzip.open if compressed else open

        with opener(path, "rb") as f:
            raw = f.read()

        check(
            hashlib.sha256(raw).hexdigest(),
            expected_hash,
            path
        )

        return MMCIF2Dict(
            StringIO(raw.decode("utf-8"))
        )





    SCHEME_FIELDS = [
        "asym_id",
        "entity_id",
        "seq_id",
        "mon_id",
        "pdb_strand_id",
        "pdb_seq_num",
        "auth_seq_num",
        "pdb_mon_id",
        "auth_mon_id",
        "pdb_ins_code",
    ]

    ATOM_FIELDS = [
        "id",
        "label_entity_id",
        "label_asym_id",
        "label_seq_id",
        "label_comp_id",
        "auth_asym_id",
        "auth_seq_id",
        "auth_comp_id",
        "pdbx_PDB_ins_code",
        "pdbx_PDB_model_num",
        "label_alt_id",
    ]

    expected_mappings = defaultdict(list)
    expected_observation_refs = defaultdict(list)

    source_counts = Counter()
    source_component_keys = set()

    print("\n===== INDEPENDENT MAPPING RECONSTRUCTION =====")

    for pdb in pilot:

        structure = structures[pdb]

        path = Path(structure["selected_structure_path"])

        if not path.is_absolute():
            path = ROOT / path

        digest = structure["content_sha256"]

        for summary in summaries.values():
            check(
                summary["structure_content_sha256"][pdb],
                digest,
                (pdb, "structure_provenance")
            )

        cif = shared_cif

        protein_entities = {
            row["entity_id"]
            for _, row in category(
                cif, "_entity_poly", ["entity_id", "type"]
            )
            if row["type"].lower() == "polypeptide(l)"
        }

        protein_chains = {
            row["id"]: row["entity_id"]
            for _, row in category(
                cif, "_struct_asym", ["id", "entity_id"]
            )
            if row["entity_id"] in protein_entities
        }

        local = Counter()

        for index, row in category(
            cif, "_pdbx_poly_seq_scheme", SCHEME_FIELDS
        ):

            chain = row["asym_id"]

            if chain not in protein_chains:
                continue

            key = (
                pdb, chain,
                row["seq_id"], row["mon_id"]
            )

            require(key in components, f"UNKNOWN_SCHEME_COMPONENT: {key}")

            check(
                row["entity_id"],
                components[key]["entity_id"],
                (key, "scheme_entity")
            )

            source_component_keys.add(key)

            for source, number, component in (
                ("SCHEME_PDB", "pdb_seq_num", "pdb_mon_id"),
                ("SCHEME_AUTHOR", "auth_seq_num", "auth_mon_id"),
            ):

                mapping_key = key + (
                    source,
                    row["pdb_strand_id"],
                    row[number],
                    row["pdb_ins_code"],
                    row[component],
                )

                expected_mappings[mapping_key].append(
                    (index, None)
                )

                local[source] += 1

        for index, row in category(
            cif, "_atom_site", ATOM_FIELDS
        ):

            chain = row["label_asym_id"]

            if chain not in protein_chains:
                continue

            pos = row["label_seq_id"]

            if not (
                pos.isascii()
                and pos.isdigit()
                and int(pos) > 0
            ):
                local["UNNUMBERED"] += 1
                continue

            key = (
                pdb, chain, pos,
                row["label_comp_id"]
            )

            require(key in components, f"UNKNOWN_ATOM_COMPONENT: {key}")

            check(
                row["label_entity_id"],
                components[key]["entity_id"],
                (key, "atom_entity")
            )

            mapping_key = key + (
                "ATOM_AUTHOR",
                row["auth_asym_id"],
                row["auth_seq_id"],
                row["pdbx_PDB_ins_code"],
                row["auth_comp_id"],
            )

            expected_mappings[mapping_key].append(
                (index, row["id"])
            )

            observation_key = key + (
                row["pdbx_PDB_model_num"],
                row["label_alt_id"],
            )

            expected_observation_refs[observation_key].append(
                (index, row["id"])
            )

            local["ATOM_AUTHOR"] += 1

        source_counts.update(local)

        print(pdb, "|", dict(local), "| PASS")

        del cif


    check(
        source_component_keys,
        set(components),
        "complete_scheme_component_coverage"
    )

    check(
        set(expected_mappings),
        set(mappings),
        "complete_mapping_key_coverage"
    )

    mapping_counts = Counter()
    literal_counts = defaultdict(Counter)

    position_keys_by_source = {
        source: defaultdict(set)
        for source in SOURCES
    }

    reverse_keys = {
        source: defaultdict(set)
        for source in SOURCES
    }

    mapping_rows_by_position = defaultdict(list)

    mapping_atom_refs = defaultdict(set)

    differences = []

    for key, refs in expected_mappings.items():

        row = mappings[key]

        pdb, chain, pos, raw_comp = key[:4]
        source, auth_chain, number, ins, comp = key[4:]

        refs = sorted(refs)

        indices = [i for i, _ in refs]

        ids = (
            [atom_id for _, atom_id in refs]
            if source == "ATOM_AUTHOR"
            else []
        )

        available = (
            auth_chain not in NULL
            and number not in NULL
        )

        if comp in NULL:
            status = "SOURCE_COMPONENT_UNAVAILABLE"
        elif comp == raw_comp:
            status = "EXACT_COMPONENT_LITERAL"
        else:
            status = "COMPONENT_LITERAL_DIFFERENCE"

        expected_fields = {
            "mapping_record_id":
                hashlib.sha256(jd(key).encode()).hexdigest(),

            "entity_id":
                components[key[:4]]["entity_id"],

            "mapping_available": tf(available),

            "component_literal_status": status,

            "source_category":
                "_atom_site"
                if source == "ATOM_AUTHOR"
                else "_pdbx_poly_seq_scheme",

            "source_row_count": str(len(refs)),
            "source_row_index_base": "1",

            "structure_content_sha256":
                structures[pdb]["content_sha256"],

            "mapping_adjudicated": "FALSE",
            "training_eligible": "FALSE",
        }

        for field, expected in expected_fields.items():
            check(row[field], expected, (key, field))

        check(
            json.loads(row["source_row_indices_json"]),
            indices,
            (key, "source_indices")
        )

        check(
            json.loads(row["original_atom_site_ids_json"]),
            ids,
            (key, "source_atom_ids")
        )

        mapping_counts[source] += 1
        literal_counts[source][status] += 1

        position_key = key[:3]

        mapping_rows_by_position[position_key].append(row)

        if available:

            author_position = (
                auth_chain, number, ins
            )

            position_keys_by_source[source][position_key].add(
                author_position
            )

            reverse_keys[source][
                (pdb,) + author_position
            ].add(position_key)

        if source == "ATOM_AUTHOR":

            ref_set = set(refs)

            require(
                not mapping_atom_refs[pdb].intersection(ref_set),
                f"DUPLICATE_MAPPING_ATOM_REFERENCE: {key}"
            )

            mapping_atom_refs[pdb].update(ref_set)

        if status == "COMPONENT_LITERAL_DIFFERENCE":
            differences.append(row)


    collisions = {}

    for source in SOURCES:

        collisions[source] = {
            key: values
            for key, values in reverse_keys[source].items()
            if len(values) > 1
        }

    collision_positions = {
        source: {
            pos
            for values in collisions[source].values()
            for pos in values
        }
        for source in SOURCES
    }

    def normalized_null_keys(keys):
        return {
            (
                chain, number,
                "" if ins in NULL else ins
            )
            for chain, number, ins in keys
        }


    def semantic_class(scheme, atom):

        if not scheme and not atom:
            return "BOTH_UNAVAILABLE"

        if not scheme:
            return "SCHEME_UNAVAILABLE"

        if not atom:
            return "ATOM_UNAVAILABLE"

        if scheme == atom:
            return "EXACT"

        if normalized_null_keys(scheme) == normalized_null_keys(atom):
            return "NULL_TOKEN_ONLY"

        return "SUBSTANTIVE_DIFFERENCE"


    semantic_counts = Counter()
    stored_class_counts = Counter()

    semantic_to_stored = defaultdict(set)
    stored_to_semantic = defaultdict(set)

    availability_counts = defaultdict(Counter)

    for key, row in position_mapping.items():

        check(
            row["entity_id"],
            positions[key]["entity_id"],
            (key, "entity_id")
        )

        source_sets = {
            source: position_keys_by_source[source].get(key, set())
            for source in SOURCES
        }

        local_counts = Counter(
            r["mapping_source"]
            for r in mapping_rows_by_position[key]
        )

        for source in SOURCES:

            prefix = source.lower()

            values = source_sets[source]

            check(
                row[prefix + "_available"],
                tf(bool(values)),
                (key, source, "availability")
            )

            check(
                {
                    tuple(v)
                    for v in json.loads(row[prefix + "_keys_json"])
                },
                values,
                (key, source, "author_keys")
            )

            check(
                int(row[prefix + "_mapping_rows"]),
                local_counts[source],
                (key, source, "mapping_rows")
            )

            availability_counts[source][
                "AVAILABLE" if values else "UNAVAILABLE"
            ] += 1

        semantic = semantic_class(
            source_sets["SCHEME_AUTHOR"],
            source_sets["ATOM_AUTHOR"]
        )

        stored = row["scheme_atom_mapping_classification"]
        check(stored, classify(source_sets["SCHEME_AUTHOR"], source_sets["ATOM_AUTHOR"]), (key, "classification"))

        semantic_counts[semantic] += 1
        stored_class_counts[stored] += 1

        semantic_to_stored[semantic].add(stored)
        stored_to_semantic[stored].add(semantic)

        for source in ("SCHEME_AUTHOR", "ATOM_AUTHOR"):

            check(
                row[source.lower() + "_reverse_collision"],
                tf(key in collision_positions[source]),
                (key, source, "collision_flag")
            )

        expected_differences = [
            {
                "raw_component_id": r["raw_component_id"],
                "mapping_source": r["mapping_source"],
                "source_component_id": r["source_component_id"],
            }
            for r in mapping_rows_by_position[key]
            if r["component_literal_status"]
            == "COMPONENT_LITERAL_DIFFERENCE"
        ]

        check(
            int(row["component_literal_difference_count"]),
            len(expected_differences),
            (key, "component_difference_count")
        )

        check(
            Counter(
                jd(v) for v in json.loads(
                    row["component_literal_differences_json"]
                )
            ),
            Counter(jd(v) for v in expected_differences),
            (key, "component_difference_records")
        )

        for field in (
            "author_identifier_imputed",
            "author_mapping_adjudicated",
            "training_eligible",
        ):
            check(row[field], "FALSE", (key, field))


    check(
        set(expected_observation_refs),
        set(observations),
        "observation_group_coverage"
    )

    observation_atom_refs = defaultdict(set)
    component_atom_counts = Counter()
    position_atom_counts = Counter()

    for key, refs in expected_observation_refs.items():

        row = observations[key]

        refs = sorted(refs)

        indices = [i for i, _ in refs]
        ids = [atom_id for _, atom_id in refs]

        check(
            json.loads(row["atom_site_row_indices"]),
            indices,
            (key, "observation_indices")
        )

        check(
            json.loads(row["atom_site_ids"]),
            ids,
            (key, "observation_ids")
        )

        check(
            int(row["atom_site_row_count"]),
            len(refs),
            (key, "observation_count")
        )

        require(
            not observation_atom_refs[key[0]].intersection(refs),
            f"DUPLICATE_OBSERVATION_REFERENCE: {key}"
        )

        observation_atom_refs[key[0]].update(refs)

        component_atom_counts[key[:4]] += len(refs)
        position_atom_counts[key[:3]] += len(refs)


    check(
        dict(observation_atom_refs),
        dict(mapping_atom_refs),
        "observation_mapping_exact_reference_coverage"
    )

    for key, row in components.items():

        count = component_atom_counts[key]

        check(
            int(row["component_atom_row_count"]),
            count,
            (key, "component_atom_count")
        )

        check(
            row["component_atom_site_present"],
            tf(count > 0),
            (key, "component_presence")
        )

    for key, row in positions.items():

        count = position_atom_counts[key]

        check(
            int(row["numbered_atom_row_count"]),
            count,
            (key, "position_atom_count")
        )

        check(
            row["numbered_atom_site_present"],
            tf(count > 0),
            (key, "position_presence")
        )


    return stored_class_counts


def validate_evid(ROOT, structures, summary, positions, components, observations, mappings, mapping_summary, evidence, links, chains, differences, shared_cif, pilot, unresolved):
    NULL = {"", ".", "?"}
    AA20 = set("ACDEFGHIKLMNPQRSTVWY")
    CANONICAL = set(
        "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE "
        "LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
    )

    csv.field_size_limit(100 * 1024 * 1024)


    def check(condition, message):
        if not condition:
            raise RuntimeError(message)


    def sha(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1048576), b""):
                h.update(block)
        return h.hexdigest()


    def sid(value):
        return hashlib.sha256(
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()


    def read(path):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            check(
                len(reader.fieldnames) == len(set(reader.fieldnames)),
                f"DUPLICATE_HEADER: {path}"
            )
            return list(reader)


    def index(rows, fields):
        result = {}
        for row in rows:
            key = tuple(row[f] for f in fields)
            check(key not in result, f"DUPLICATE_KEY: {key}")
            result[key] = row
        return result


    def category(cif, name):
        cols = {
            k[len(name)+1:]: v
            for k, v in cif.items()
            if k.startswith(name + ".")
        }

        if not cols:
            return []

        check(
            len({len(v) for v in cols.values()}) == 1,
            f"CATEGORY_LENGTH_ERROR: {name}"
        )

        return [
            dict(zip(cols, values))
            for values in zip(*cols.values())
        ]


    def load_structure(row):
        path = ROOT / row["selected_structure_path"]

        with path.open("rb") as f:
            compressed = f.read(2) == b"\x1f\x8b"

        opener = gzip.open if compressed else open

        with opener(path, "rb") as f:
            raw = f.read()

        check(
            hashlib.sha256(raw).hexdigest()
            == row["content_sha256"],
            f"STRUCTURE_HASH_ERROR: {path}"
        )

        return MMCIF2Dict(StringIO(raw.decode("utf-8")))


    PKEY = ["pdb_id", "label_asym_id", "label_seq_id"]
    CKEY = PKEY + ["raw_component_id"]
    CHKEY = PKEY[:2]

    position_components = defaultdict(list)
    chain_positions = defaultdict(list)
    chain_components = defaultdict(list)
    observed_components = set()
    observed_positions = set()
    author_ids = defaultdict(lambda: defaultdict(set))
    links_by_evidence = defaultdict(list)

    for key, row in positions.items():
        chain_positions[key[:2]].append(row)

    for key, row in components.items():
        check(key[:3] in positions, f"ORPHAN_COMPONENT: {key}")

        check(
            row["entity_id"] == positions[key[:3]]["entity_id"],
            f"COMPONENT_ENTITY_ERROR: {key}"
        )

        position_components[key[:3]].append(row)
        chain_components[key[:2]].append(row)

    for row in observations:
        key = tuple(row[f] for f in CKEY)

        check(key in components, f"ORPHAN_OBSERVATION: {key}")

        observed_components.add(key)
        observed_positions.add(key[:3])

    for row in mappings:
        key = tuple(row[f] for f in CKEY)

        check(key in components, f"ORPHAN_MAPPING: {key}")

        if row["source_chain_id"] not in NULL:
            author_ids[key[:2]][row["mapping_source"]].add(
                row["source_chain_id"]
            )

    for key, row in positions.items():
        actual = sorted(
            r["raw_component_id"]
            for r in position_components[key]
        )

        check(
            actual == sorted(row["raw_component_alternatives"].split("|")),
            f"COMPONENT_ALTERNATIVE_ERROR: {key}"
        )

        check(
            len(actual) == int(row["component_alternative_count"]),
            f"COMPONENT_COUNT_ERROR: {key}"
        )

        check(
            (key in observed_positions)
            == (row["numbered_atom_site_present"] == "TRUE"),
            f"POSITION_OBSERVATION_ERROR: {key}"
        )

    for key, row in components.items():
        check(
            (key in observed_components)
            == (row["component_atom_site_present"] == "TRUE"),
            f"COMPONENT_OBSERVATION_ERROR: {key}"
        )

    check(set(mapping_summary) == set(positions), "MAPPING_POSITION_KEYS")
    check(set(chains) == set(chain_positions), "CHAIN_POSITION_KEYS")

    for row in links.values():
        eid = row["evidence_id"]

        check((eid,) in evidence, f"ORPHAN_EVIDENCE_LINK: {eid}")

        check(
            row["pdb_id"] == evidence[(eid,)]["pdb_id"],
            f"CROSS_PDB_LINK: {eid}"
        )

        links_by_evidence[eid].append(row)

        for candidate in json.loads(row["candidate_keys_json"]):
            check(tuple(candidate) in components, "INVALID_CANDIDATE")

    check(
        set(links_by_evidence) == {k[0] for k in evidence},
        "EVIDENCE_LINK_COVERAGE_ERROR"
    )

    print("CROSS_REGISTRY_CONSISTENCY_PASS")


    # ==========================================
    # 4. Independent mmCIF source validation
    # ==========================================

    categories = {
        "_pdbx_struct_mod_residue": "MODIFICATION_ANNOTATION",
        "_struct_conn": "STRUCTURAL_CONNECTION",
        "_struct_ref": "REFERENCE_SEQUENCE",
        "_struct_ref_seq": "REFERENCE_ALIGNMENT",
        "_struct_ref_seq_dif": "REFERENCE_DISCREPANCY",
        "_chem_comp": "LOCAL_COMPONENT_DEFINITION",
    }

    seen_evidence = set()
    seen_links = set()
    seen_chains = set()
    seen_differences = set()

    totals = Counter()
    category_counts = Counter()
    status_counts = Counter()
    mismatch_positions = []

    expected_mismatches = {
        ("6o24", "A", "1", "Q", "X"),
        ("5ivn", "B", "1", "P", "X"),
        ("8xiq", "F", "2", "F", "X"),
        ("8xiq", "F", "4", "K", "X"),
        ("7a5v", "A", "334", "T", "X"),
    }


    def validate_link(
        link, role, target, status,
        entity="", chain="", pos="", comp="",
        candidates=None
    ):
        candidates = candidates or []

        expected = {
            "evidence_role": role,
            "target_type": target,
            "link_status": status,
            "entity_id": entity,
            "label_asym_id": chain,
            "label_seq_id": pos,
            "raw_component_id": comp,
        }

        for field, value in expected.items():
            check(
                link[field] == value,
                f"LINK_FIELD_ERROR: {link['link_id']}:{field}"
            )

        check(
            json.loads(link["candidate_keys_json"])
            == candidates,
            f"CANDIDATE_MISMATCH: {link['link_id']}"
        )

        expected_id = sid([
            link["evidence_id"], role, target, status,
            entity, chain, pos, comp, candidates
        ])

        check(link["link_id"] == expected_id, "LINK_ID_ERROR")
        check(expected_id not in seen_links, "DUPLICATE_LINK_USE")

        seen_links.add(expected_id)
        status_counts[status] += 1


    for pdb in pilot:

        structure = structures[(pdb,)]
        digest = structure["content_sha256"]

        check(
            digest == summary["structure_content_sha256"][pdb],
            f"STRUCTURE_PROVENANCE_ERROR: {pdb}"
        )

        cif = shared_cif

        entity_rows = {
            r["id"]: r
            for r in category(cif, "_entity")
        }

        poly_rows = {
            r["entity_id"]: r
            for r in category(cif, "_entity_poly")
            if r["type"].lower() == "polypeptide(l)"
        }

        asym_rows = {
            r["id"]: r
            for r in category(cif, "_struct_asym")
        }

        protein_chains = {
            chain: r["entity_id"]
            for chain, r in asym_rows.items()
            if r["entity_id"] in poly_rows
        }

        tables = {
            name: category(cif, name)
            for name in categories
        }

        refs = {
            r["id"]: r for r in tables["_struct_ref"]
        }

        aligns = {
            r["align_id"]: r for r in tables["_struct_ref_seq"]
        }

        local = Counter()

        # --------------------------------------
        # 4A. Source evidence and linkage
        # --------------------------------------

        for name, rows in tables.items():

            for i, raw in enumerate(rows, 1):

                eid = sid([pdb, digest, name, i])

                check((eid,) in evidence, f"MISSING_EVIDENCE: {eid}")

                row = evidence[(eid,)]

                check(
                    json.loads(row["payload_json"]) == raw,
                    f"EVIDENCE_PAYLOAD_ERROR: {eid}"
                )

                check(
                    row["source_category"] == name
                    and row["source_row_index"] == str(i)
                    and row["source_row_index_base"] == "1"
                    and row["structure_content_sha256"] == digest
                    and row["evidence_type"] == categories[name],
                    f"EVIDENCE_METADATA_ERROR: {eid}"
                )

                seen_evidence.add(eid)
                category_counts[name] += 1
                local["evidence"] += 1

                actual_links = {
                    r["evidence_role"]: r
                    for r in links_by_evidence[eid]
                }

                check(
                    len(actual_links) == len(links_by_evidence[eid]),
                    f"DUPLICATE_EVIDENCE_ROLE: {eid}"
                )

                endpoints = []

                if name == "_pdbx_struct_mod_residue":
                    endpoints.append((
                        "MODIFIED_RESIDUE",
                        raw.get("label_asym_id", ""),
                        raw.get("label_seq_id", ""),
                        raw.get("label_comp_id", "")
                    ))

                elif name == "_struct_conn":

                    for n in (1, 2, 3):

                        prefix = (
                            f"pdbx_ptnr{n}_"
                            if n == 3 else f"ptnr{n}_"
                        )

                        fields = [
                            raw.get(prefix + f, "")
                            for f in (
                                "label_asym_id",
                                "label_seq_id",
                                "label_comp_id",
                                "auth_asym_id",
                                "auth_seq_id",
                                "label_atom_id",
                            )
                        ]

                        if n == 3 and all(v in NULL for v in fields):
                            continue

                        endpoints.append((
                            f"CONNECTION_PARTNER_{n}",
                            *fields[:3]
                        ))

                if endpoints:

                    check(
                        set(actual_links)
                        == {e[0] for e in endpoints},
                        f"ENDPOINT_ROLE_ERROR: {eid}"
                    )

                    for role, chain, pos, comp in endpoints:

                        key = (pdb, chain, pos, comp)

                        if key in components:

                            validate_link(
                                actual_links[role], role,
                                "POLYMER_COMPONENT",
                                "EXACT_LABEL_COMPONENT",
                                components[key]["entity_id"],
                                chain, pos, comp
                            )

                        elif (
                            chain in asym_rows
                            and asym_rows[chain]["entity_id"]
                            not in poly_rows
                        ):

                            validate_link(
                                actual_links[role], role,
                                "NON_PROTEIN_ASYM",
                                "NON_PROTEIN_ENDPOINT_PRESERVED",
                                asym_rows[chain]["entity_id"],
                                chain, pos, comp
                            )

                        else:
                            link = actual_links[role]
                            # Preserve unresolved cases, but do not certify their semantics.
                            check(link["evidence_role"] == role, "UNRESOLVED_ROLE")
                            seen_links.add(link["link_id"])
                            status_counts[link["link_status"]] += 1
                            unresolved.append((pdb, eid, role, key))

                elif name == "_chem_comp":

                    comp = raw["id"]

                    present = any(
                        k[0] == pdb and k[3] == comp
                        for k in components
                    )

                    validate_link(
                        actual_links["COMPONENT_DEFINITION"],
                        "COMPONENT_DEFINITION",
                        "STRUCTURE_COMPONENT",
                        (
                            "POLYMER_COMPONENT_TYPE_PRESENT"
                            if present
                            else "NO_POLYMER_COMPONENT_MATCH"
                        ),
                        comp=comp
                    )

                elif name == "_struct_ref":

                    entity = raw["entity_id"]
                    check(entity in entity_rows, "REFERENCE_ENTITY_ERROR")

                    validate_link(
                        actual_links["REFERENCE_ENTITY"],
                        "REFERENCE_ENTITY",
                        "ENTITY",
                        "EXACT_ENTITY_ID",
                        entity=entity
                    )

                elif name == "_struct_ref_seq":

                    entity = refs[raw["ref_id"]]["entity_id"]

                    validate_link(
                        actual_links["ALIGNMENT_ENTITY"],
                        "ALIGNMENT_ENTITY",
                        "ENTITY",
                        "REFERENCE_ENTITY_LINK",
                        entity=entity
                    )

                elif name == "_struct_ref_seq_dif":

                    alignment = aligns[raw["align_id"]]
                    entity = refs[alignment["ref_id"]]["entity_id"]

                    candidates = sorted([
                        [pdb, chain, raw["seq_num"], raw["mon_id"]]
                        for chain, ent in protein_chains.items()
                        if ent == entity
                        and (
                            pdb, chain, raw["seq_num"], raw["mon_id"]
                        ) in components
                    ])

                    validate_link(
                        actual_links["REFERENCE_DISCREPANCY"],
                        "REFERENCE_DISCREPANCY",
                        "REFERENCE_ANNOTATION",
                        (
                            "REFERENCE_POSITION_CANDIDATES"
                            if candidates
                            else "REFERENCE_POSITION_UNRESOLVED"
                        ),
                        entity=entity,
                        comp=raw["mon_id"],
                        candidates=candidates
                    )

                local["links"] += len(actual_links)

        # --------------------------------------
        # 4B. Chain sequence and metadata
        # --------------------------------------

        source_categories = [
            "_entity_src_gen",
            "_entity_src_nat",
            "_pdbx_entity_src_syn",
        ]

        for chain, entity in protein_chains.items():

            key = (pdb, chain)
            row = chains[key]

            pp = sorted(
                chain_positions[key],
                key=lambda r: int(r["sequence_index"])
            )

            cc = chain_components[key]

            check(
                [int(r["sequence_index"]) for r in pp]
                == list(range(1, len(pp) + 1)),
                f"SEQUENCE_INDEX_ERROR: {key}"
            )

            seq = "".join(r["position_aligned_aa"] for r in pp)

            check(set(seq) <= AA20 | {"X"}, f"ALPHABET_ERROR: {key}")

            poly = poly_rows[entity]
            raw = poly["pdbx_seq_one_letter_code"]
            can_raw = poly["pdbx_seq_one_letter_code_can"]
            can = "".join(can_raw.split())

            observed = sum(
                tuple(r[f] for f in PKEY) in observed_positions
                for r in pp
            )

            noncanonical = [
                r["raw_component_id"]
                for r in cc
                if r["raw_component_id"] not in CANONICAL
            ]

            expected = {
                "entity_id": entity,
                "polymer_type": poly["type"],
                "entity_description": entity_rows[entity].get(
                    "pdbx_description", ""
                ),
                "deposited_raw_sequence": raw,
                "deposited_canonical_sequence_raw": can_raw,
                "deposited_canonical_sequence": can,
                "position_aligned_sequence": seq,
                "position_aligned_sequence_sha256":
                    hashlib.sha256(seq.encode("utf-8")).hexdigest(),
                "position_count": str(len(pp)),
                "raw_component_count": str(len(cc)),
                "observed_position_count": str(observed),
                "absent_position_count": str(len(pp)-observed),
                "atom_site_presence_fraction":
                    f"{observed/len(pp):.8f}",
                "x_position_count": str(seq.count("X")),
                "noncanonical_component_count": str(len(noncanonical)),
                "multi_component_position_count": str(sum(
                    int(r["component_alternative_count"]) > 1
                    for r in pp
                )),
                "deposited_canonical_length": str(len(can)),
                "deposited_canonical_exact_match":
                    "TRUE" if can == seq else "FALSE",
                "structure_content_sha256": digest,
                "chain_role": "UNASSIGNED",
                "chain_resolution_status": "PENDING",
                "domain_validation_status": "PENDING",
                "structural_qc_status": "PENDING",
                "biological_precursor_verified": "FALSE",
            }

            for field, value in expected.items():
                check(
                    row[field] == value,
                    f"CHAIN_FIELD_ERROR: {key}:{field}"
                )

            check(
                {r["policy_freeze_sha256"] for r in pp}
                == {row["policy_freeze_sha256"]},
                f"CHAIN_POLICY_ERROR: {key}"
            )

            expected_json = {
                "entity_metadata_json": entity_rows[entity],
                "polymer_metadata_json": poly,
                "asym_metadata_json": asym_rows[chain],
                "noncanonical_components_json":
                    sorted(set(noncanonical)),
                "source_author_chain_ids_json": {
                    source: sorted(author_ids[key].get(source, set()))
                    for source in (
                        "SCHEME_PDB", "SCHEME_AUTHOR", "ATOM_AUTHOR"
                    )
                },
                "source_metadata_json": [
                    {
                        "category": name,
                        "source_row_index": i,
                        "payload": source,
                    }
                    for name in source_categories
                    for i, source in enumerate(category(cif, name), 1)
                    if source.get("entity_id") == entity
                ]
            }

            for field, value in expected_json.items():
                check(
                    json.loads(row[field]) == value,
                    f"CHAIN_METADATA_ERROR: {key}:{field}"
                )

            seen_chains.add(key)

            totals["chains"] += 1
            totals["positions"] += len(pp)
            totals["components"] += len(cc)
            totals["observed_positions"] += observed
            totals["absent_positions"] += len(pp)-observed
            totals["x_positions"] += seq.count("X")

            if len(can) != len(seq):
                drow = differences[key]
                check(drow["comparison_status"] == "LENGTH_DIFFERENCE_UNALIGNED" and drow["difference_count"] == "" and json.loads(drow["differences_json"]) == [] and drow["deposited_canonical_sequence"] == can and drow["position_aligned_sequence"] == seq and drow["entity_id"] == entity and drow["sequence_rewritten"] == "FALSE", f"LENGTH_DIFFERENCE_ERROR: {key}")
                seen_differences.add(key)
                continue

            totals["canonical_length_match"] += 1

            if can == seq:
                totals["canonical_exact_match"] += 1
                check(key not in differences, "UNEXPECTED_DIFFERENCE_ROW")

            else:

                totals["canonical_sequence_difference"] += 1
                drow = differences[key]

                expected_diff = []

                for i, (a, b) in enumerate(zip(can, seq)):

                    if a == b:
                        continue

                    p = pp[i]

                    expected_diff.append({
                        "sequence_index": i + 1,
                        "label_seq_id": p["label_seq_id"],
                        "deposited_aa": a,
                        "position_aligned_aa": b,
                        "raw_component_alternatives":
                            p["raw_component_alternatives"],
                        "projection_source": p["projection_source"],
                        "projection_reason": p["projection_reason"],
                    })

                    mismatch_positions.append((
                        pdb, chain, p["label_seq_id"], a, b
                    ))

                check(
                    json.loads(drow["differences_json"])
                    == expected_diff,
                    f"SEQUENCE_DIFFERENCE_ERROR: {key}"
                )

                check(
                    int(drow["difference_count"]) == len(expected_diff)
                    and drow["deposited_canonical_sequence"] == can
                    and drow["position_aligned_sequence"] == seq
                    and drow["entity_id"] == entity
                    and drow["comparison_status"]
                    == "EQUAL_LENGTH_POSITION_COMPARISON"
                    and drow["sequence_rewritten"] == "FALSE",
                    f"DIFFERENCE_METADATA_ERROR: {key}"
                )

                seen_differences.add(key)

            local["chains"] += 1

        print(
            pdb,
            "| CHAINS:", local["chains"],
            "| EVIDENCE:", local["evidence"],
            "| LINKS:", local["links"],
            "| PASS"
        )


    # ==========================================
    # 5. Global conservation and safety gates
    # ==========================================

    check(
        seen_evidence == {k[0] for k in evidence},
        "EVIDENCE_CONSERVATION_ERROR"
    )

    check(
        seen_links == {k[0] for k in links},
        "LINK_CONSERVATION_ERROR"
    )

    check(seen_chains == set(chains), "CHAIN_CONSERVATION_ERROR")
    check(seen_differences == set(differences), "DIFFERENCE_CONSERVATION")


    return totals, category_counts, status_counts


if __name__=='__main__':
    main()
