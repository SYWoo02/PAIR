import csv
import json
from pathlib import Path
from difflib import SequenceMatcher

from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1
from pymol import cmd

ROOT = Path.cwd()
SOURCE = ROOT / "raw/deepnano/DeepNano/data/Sabdab/all_binding_site_data_5A.csv"
STRUCTURES = ROOT / "raw/deepnano/pdb"
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

TARGETS = {
    ("3g9a", "B", "A"),
    ("2xv6", "D", "C"),
    ("4x7c", "D", "B"),
    ("7a5v", "O", "A"),
    ("6knm", "A", "B"),
}

def labels(s):
    return {int(x.strip()) for x in s.split(",") if x.strip()}

def get_residues(chain):
    return [
        r for r in chain
        if r.id[0] == " " and "CA" in r
    ]

def get_sequence(residues):
    return "".join(
        seq1(r.resname, custom_map={"MSE": "M"})
        for r in residues
    )

def residue_id(r):
    return f"{r.id[1]}{r.id[2].strip()}"

def make_mapping(csv_seq, cif_seq):
    """
    Return mapping: CSV sequence index -> CIF sequence index.
    Unmapped CSV positions remain None.
    """
    if csv_seq == cif_seq:
        return list(range(len(csv_seq))), "EXACT"

    # Check whether the two sequences differ only
    # by a circular shift.
    if len(csv_seq) == len(cif_seq):
        offset = (cif_seq + cif_seq).find(csv_seq)
        if offset >= 0:
            return [
                (offset + i) % len(cif_seq)
                for i in range(len(csv_seq))
            ], f"CIRCULAR_SHIFT({offset})"

    mapping = [None] * len(csv_seq)
    matcher = SequenceMatcher(
        None, csv_seq, cif_seq, autojunk=False
    )

    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            mapping[block.a + k] = block.b + k

    # Recover uniquely occurring moved blocks.
    # Do not guess placements for ambiguous repeats.
    missing = [i for i, j in enumerate(mapping) if j is None]
    groups = []
    for i in missing:
        if not groups or i != groups[-1][-1] + 1:
            groups.append([i])
        else:
            groups[-1].append(i)

    used = {j for j in mapping if j is not None}

    for group in groups:
        start, stop = group[0], group[-1] + 1
        fragment = csv_seq[start:stop]

        if len(fragment) < 3:
            continue

        candidates = []
        pos = cif_seq.find(fragment)

        while pos >= 0:
            positions = range(pos, pos + len(fragment))
            if not any(j in used for j in positions):
                candidates.append(pos)
            pos = cif_seq.find(fragment, pos + 1)

        if len(candidates) == 1:
            pos = candidates[0]
            for k, i in enumerate(group):
                mapping[i] = pos + k
                used.add(pos + k)

    # Allow a single substitution at the same position
    # only when length and surrounding mapping agree.
    if len(csv_seq) == len(cif_seq):
        for i, j in enumerate(mapping):
            if j is not None:
                continue
            left_ok = i == 0 or mapping[i-1] == i-1
            right_ok = (
                i == len(mapping)-1
                or mapping[i+1] == i+1
            )
            if left_ok and right_ok and i not in used:
                mapping[i] = i
                used.add(i)

    return mapping, "ALIGNMENT"

def validate_mapping(csv_seq, cif_seq, mapping):
    used = [j for j in mapping if j is not None]
    if len(used) != len(set(used)):
        raise ValueError("Non-unique residue mapping")

    for j in used:
        if j < 0 or j >= len(cif_seq):
            raise ValueError("Out-of-range CIF index")

    aligned = [
        (i, j) for i, j in enumerate(mapping)
        if j is not None
    ]
    substitutions = [
        (i, j, csv_seq[i], cif_seq[j])
        for i, j in aligned
        if csv_seq[i] != cif_seq[j]
    ]

    return {
        "mapped": len(aligned),
        "total": len(csv_seq),
        "unmapped_csv": [
            i for i, j in enumerate(mapping) if j is None
        ],
        "substitutions": substitutions,
    }

with SOURCE.open(newline="") as f:
    records = [
        r for r in csv.DictReader(f)
        if (
            r["pdb"].lower(),
            r["nanobody_chain"],
            r["antigen_chain"]
        ) in TARGETS
    ]

parser = MMCIFParser(QUIET=True, auth_chains=True)
results = []
mapping_records = []

for row in records:
    pdb = row["pdb"].lower()
    nb = row["nanobody_chain"]
    ag = row["antigen_chain"]

    print(f"\n{'='*60}", flush=True)
    print(f"PDB {pdb} | {nb}-{ag}", flush=True)

    path = STRUCTURES / f"{pdb}.cif"
    model = parser.get_structure(pdb, str(path))[0]

    cmd.delete("all")
    cmd.load(str(path), "complex")
    cmd.remove("solvent")
    cmd.remove("hetatm")

    pair_ok = True

    for role, src, dst, seq_field, site_field in [
        ("PARATOPE", nb, ag, "seq_nanobody", "binding_site_nanobody"),
        ("EPITOPE", ag, nb, "seq_antigen", "binding_site_antigen"),
    ]:
        residues = get_residues(model[src])
        cif_seq = get_sequence(residues)
        csv_seq = row[seq_field]

        mapping, kind = make_mapping(csv_seq, cif_seq)
        info = validate_mapping(csv_seq, cif_seq, mapping)

        rids = [residue_id(r) for r in residues]

        expression = (
            f"byres ((complex and chain {src}) "
            f"within 5 of (complex and chain {dst}))"
        )
        cmd.select("contact", expression)

        selected = set()
        cmd.iterate(
            f"contact and complex and chain {src}",
            "selected.add(resi)",
            space={"selected": selected}
        )

        unknown = selected - set(rids)

        predicted = {
            i for i, rid in enumerate(rids)
            if rid in selected
        }

        csv_sites = labels(row[site_field])
        missing_sites = sorted(
            i for i in csv_sites if mapping[i] is None
        )
        mapped_sites = {
            mapping[i] for i in csv_sites
            if mapping[i] is not None
        }

        union = mapped_sites | predicted
        jaccard = (
            len(mapped_sites & predicted) / len(union)
            if union else 1.0
        )

        # Strict validation: no unknown selected residues,
        # no missing CSV positives, and exact contact match.
        passed = (
            not missing_sites
            and not unknown
            and mapped_sites == predicted
            and not info["unmapped_csv"]
            and len(info["substitutions"]) <= 1
        )

        pair_ok &= passed

        print(f"\n  {role}: {kind}", flush=True)
        print(
            f"  Mapping: {info['mapped']}/{info['total']}",
            flush=True
        )
        print(
            f"  Substitutions: {info['substitutions']}",
            flush=True
        )
        print(
            f"  Unmapped CSV indices: {info['unmapped_csv'][:20]}",
            flush=True
        )
        print(
            f"  Contact Jaccard: {jaccard:.6f}",
            flush=True
        )
        print(
            f"  CSV only: {sorted(mapped_sites-predicted)[:20]}",
            flush=True
        )
        print(
            f"  PyMOL only: {sorted(predicted-mapped_sites)[:20]}",
            flush=True
        )
        print(
            f"  Status: {'PASS' if passed else 'REVIEW'}",
            flush=True
        )

        result = {
            "pdb": pdb,
            "nanobody_chain": nb,
            "antigen_chain": ag,
            "role": role,
            "mapping_type": kind,
            "mapped_count": info["mapped"],
            "csv_length": info["total"],
            "substitutions": str(info["substitutions"]),
            "unmapped_csv": str(info["unmapped_csv"]),
            "unmapped_positive": str(missing_sites),
            "unknown_pymol_residues": str(sorted(unknown)),
            "jaccard": round(jaccard, 6),
            "status": "PASS" if passed else "REVIEW",
        }
        results.append(result)

        mapping_records.append({
            "pdb": pdb,
            "nanobody_chain": nb,
            "antigen_chain": ag,
            "role": role,
            "csv_to_cif": mapping,
            "cif_residue_ids": rids,
        })

    print(
        f"\nPAIR FINAL: {'PASS' if pair_ok else 'REVIEW'}",
        flush=True
    )

report = OUT / "deepnano_five_recovery_audit.csv"

with report.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

mapping_path = OUT / "deepnano_five_index_mapping.json"
mapping_path.write_text(
    json.dumps(mapping_records, indent=2)
)

print("\n=== FINAL SUMMARY ===", flush=True)
print("Report:", report, flush=True)
print("Mapping:", mapping_path, flush=True)

cmd.delete("all")
cmd.quit()
