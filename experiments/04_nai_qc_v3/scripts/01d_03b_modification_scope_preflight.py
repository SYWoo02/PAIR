import os
import csv
import gzip
import json
import hashlib
import textwrap

from pathlib import Path
from collections import Counter, defaultdict
from io import StringIO
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(os.environ["ROOT"])
V3 = Path(os.environ["V3"])
CHEM = Path(os.environ["CHEM"])
SCRIPT = Path(os.environ["SCRIPT"])

REG = V3 / "outputs/00_input_registry"

PILOT = [
    "10nd", "2p42", "3rjq",
    "5ivn", "4laj", "7a5v",
    "8xiq", "9bt8", "9zzo",
]

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)

require(
    sha(SCRIPT) ==
    "764daf577ed6011ea0120c865c726c0c334b37768afdeb9df1e071f94c7b1d06",
    "PATCHED_SCRIPT_HASH"
)

print("PATCHED_SCRIPT_HASH_PASS")

source = SCRIPT.read_text(encoding="utf-8")

# Load the actual category parser from the evidence pilot.

pilot_path = (
    V3 / "scripts/01d_02b_04b_evidence_chain_registry.py"
)

pilot_source = pilot_path.read_text(encoding="utf-8")

start = pilot_source.index("def category(cif, prefix):")
end = pilot_source.index("def load_cif(", start)

exec(
    compile(
        pilot_source[start:end],
        "<category-parser>",
        "exec"
    ),
    globals()
)

# Extract the actual patched audit block.

start = source.index(
    "        # Modification annotation scope and content audit."
)

end = source.index(
    "        cats.update(ctx['category_counts']);",
    start
)

audit_block = textwrap.dedent(source[start:end])

audit_code = compile(
    audit_block,
    "<modification-scope-audit>",
    "exec"
)

print("AUDIT_BLOCK_COMPILATION_PASS")

structures = {
    r["pdb_id"]: r
    for r in read(REG / "00f_structure_registry.csv")
}

expected_mods = defaultdict(Counter)

for r in read(CHEM / "01b_modification_evidence.csv"):
    key = (
        r["label_asym_id"],
        r["label_seq_id"],
        r["raw_component_id"],
        r["mmcif_parent_component"],
    )

    expected_mods[r["pdb_id"]][key] += 1

require(
    sum(sum(c.values()) for c in expected_mods.values()) == 437,
    "REFERENCE_COUNT"
)

require(len(expected_mods) == 83, "REFERENCE_PDB_COUNT")

mod_scope_totals = Counter()
mod_scope_by_pdb = {}

print("MODIFICATION_REFERENCE_PASS")

for pdb in PILOT:

    entry = structures[pdb]
    path = ROOT / entry["selected_structure_path"]
    digest = entry["content_sha256"]

    with path.open("rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"

    opener = gzip.open if compressed else open

    with opener(path, "rb") as f:
        raw = f.read()

    require(
        hashlib.sha256(raw).hexdigest() == digest,
        f"STRUCTURE_HASH: {pdb}"
    )

    cif = MMCIF2Dict(StringIO(raw.decode("utf-8")))

    protein_entities = {
        r["entity_id"]
        for r in category(cif, "_entity_poly")
        if r["type"].lower() == "polypeptide(l)"
    }

    protein_chains = {
        r["id"]
        for r in category(cif, "_struct_asym")
        if r["entity_id"] in protein_entities
    }

    positions = {
        (pdb, r["asym_id"], r["seq_id"]): None
        for r in category(cif, "_pdbx_poly_seq_scheme")
        if r["asym_id"] in protein_chains
    }

    source_mods = category(
        cif, "_pdbx_struct_mod_residue"
    )

    # Construct test evidence using the verified schema.
    # These are runtime test fixtures, not published records.

    evidence = [
        {
            "pdb_id": pdb,
            "source_category": "_pdbx_struct_mod_residue",
            "source_row_index": i,
            "source_row_index_base": 1,
            "structure_content_sha256": digest,
            "payload_json": json.dumps(row),
        }
        for i, row in enumerate(source_mods, 1)
    ]

    ctx = {
        "category": category,
        "category_counts": Counter({
            "_pdbx_struct_mod_residue": len(source_mods)
        }),
    }

    exec(audit_code, globals())

    result = mod_scope_by_pdb.get(
        pdb,
        {"raw": 0, "protein": 0, "other_scope": 0}
    )

    print(
        pdb,
        "| RAW:", result["raw"],
        "| PROTEIN:", result["protein"],
        "| OTHER:", result["other_scope"],
        "| STATUS: PASS",
        flush=True
    )

    del cif, raw

print("\n===== PREFLIGHT TOTALS =====")
print(json.dumps(dict(mod_scope_totals), indent=2))

print("PREFLIGHT_STRUCTURES:", len(PILOT))
print("NEW_TRAINING_APPROVALS: 0")
print("MODIFICATION_SCOPE_RUNTIME_PREFLIGHT_PASS")
