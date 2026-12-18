#!/usr/bin/env python3
"""QC-R3M-2: 9AXW antigen-token namespace audit.

Reads the original mmCIF and previous triage output.
Never selects a partner or approves epitope labels.
"""

import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parents[3]
QC = ROOT / "experiments/02_nai_qc_revalidation"
COORD = QC / "outputs/coordinate_qc"
MAP = QC / "outputs/mapping_qc"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def clean(x):
    s = str(x or "").strip()
    return "" if s in ("?", ".") else s


def col(cif, key, n=None):
    x = cif.get(key, [])
    if not isinstance(x, list):
        x = [x]
    if n is not None and not x:
        return [""] * n
    if n is not None and len(x) != n:
        raise ValueError("Bad column length: " + key)
    return x


def save(path, records):
    if not records:
        raise ValueError("No records to save")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


triage = [
    r for r in read(MAP / "10_9axw_antigen_mapping_triage.csv")
    if r["pdb_id"].lower() == "9axw"
]

assert len(triage) == 8, len(triage)

sources = [
    r for r in read(
        COORD / "02_priority_structure_coordinate_qc.csv"
    )
    if r["dataset"] == "SAbDab2"
    and r["pdb_id"].lower() == "9axw"
]

assert len(sources) == 1, len(sources)
path = Path(sources[0]["structure_path"])

with path.open("rb") as f:
    compressed = f.read(2) == b"\x1f\x8b"

if compressed:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        cif = MMCIF2Dict(f)
else:
    cif = MMCIF2Dict(str(path))

# Entity definitions.
entity_ids = col(cif, "_entity.id")
entity_types = col(
    cif, "_entity.type", len(entity_ids)
)
entity_type = dict(zip(entity_ids, entity_types))

poly_ids = col(cif, "_entity_poly.entity_id")
poly_types = col(
    cif, "_entity_poly.type", len(poly_ids)
)
poly_type = dict(zip(poly_ids, poly_types))

# Label chain to entity relationship.
asym_ids = col(cif, "_struct_asym.id")
asym_entities = col(
    cif, "_struct_asym.entity_id", len(asym_ids)
)
label_entity = dict(zip(asym_ids, asym_entities))

# Include every atom-site chain, even if not a protein.
labels = col(cif, "_atom_site.label_asym_id")
n = len(labels)
auths = col(cif, "_atom_site.auth_asym_id", n)
seqids = col(cif, "_atom_site.label_seq_id", n)
models = col(cif, "_atom_site.pdbx_PDB_model_num", n)
elements = col(cif, "_atom_site.type_symbol", n)

first_model = next(
    (clean(m) for m in models if clean(m)), "1"
)

chain_auth = defaultdict(set)
heavy_counts = Counter()
polymer_heavy_counts = Counter()

for i in range(n):
    if models and clean(models[i]) != first_model:
        continue

    label = clean(labels[i])
    auth = clean(auths[i])
    element = clean(elements[i]).upper()

    if not label:
        continue

    chain_auth[label].add(auth)

    if element in ("H", "D"):
        continue

    heavy_counts[label] += 1

    try:
        int(clean(seqids[i]))
        polymer_heavy_counts[label] += 1
    except (TypeError, ValueError):
        pass

all_labels = set(label_entity) | set(chain_auth)

# Polymer sequence scheme namespace.
scheme_ids = col(cif, "_pdbx_poly_seq_scheme.asym_id")
scheme_strands = col(
    cif, "_pdbx_poly_seq_scheme.pdb_strand_id",
    len(scheme_ids)
)

scheme_lookup = defaultdict(set)
for label, strand in zip(scheme_ids, scheme_strands):
    if clean(strand):
        scheme_lookup[clean(strand)].add(clean(label))


tokens = sorted({
    t
    for r in triage
    for t in re.split(r"[|,;\s]+", r["antigen_tokens"])
    if t
})

output = []

for token in tokens:
    label_hits = sorted(
        label for label in all_labels if label == token
    )

    auth_hits = sorted(
        label for label, authset in chain_auth.items()
        if token in authset
    )

    scheme_hits = sorted(scheme_lookup.get(token, set()))

    all_hits = sorted(
        set(label_hits + auth_hits + scheme_hits)
    )

    for label in all_hits or [""]:
        eid = label_entity.get(label, "")
        output.append({
            "token": token,
            "candidate_label_chain": label,
            "candidate_auth_chains_json": json.dumps(
                sorted(chain_auth.get(label, set()))
            ),
            "entity_id": eid,
            "entity_type": entity_type.get(eid, ""),
            "entity_poly_type": poly_type.get(eid, ""),
            "heavy_atom_count": heavy_counts[label],
            "polymer_heavy_atom_count":
                polymer_heavy_counts[label],
            "label_match": str(
                label in label_hits
            ).upper(),
            "auth_match": str(
                label in auth_hits
            ).upper(),
            "scheme_match": str(
                label in scheme_hits
            ).upper(),
            "token_found": str(
                bool(all_hits)
            ).upper(),
            "partner_identity_approved": "FALSE",
            "epitope_labels_approved": "FALSE",
        })

out = MAP / "11_9axw_antigen_namespace_audit.csv"
save(out, output)

print("===== QC-R3M-2 9AXW =====")
print("Structure:", path)
print("Observed atom-site labels:", len(chain_auth))
print("Token values:", tokens)

print("\nTOKEN NAMESPACE EVIDENCE:")

for token in tokens:
    subset = [
        r for r in output if r["token"] == token
    ]
    print("\nTOKEN", token)
    for r in subset:
        print(
            "label:", r["candidate_label_chain"] or "-",
            "auth:", r["candidate_auth_chains_json"],
            "entity:", r["entity_id"] or "-",
            "entity_type:", r["entity_type"] or "-",
            "poly_type:", r["entity_poly_type"] or "-",
            "polymer_atoms:",
            r["polymer_heavy_atom_count"],
            "label_match:", r["label_match"],
            "auth_match:", r["auth_match"],
            "scheme_match:", r["scheme_match"],
        )

print("\nSAVED:", out)
