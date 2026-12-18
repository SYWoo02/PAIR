import csv
from pathlib import Path
from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1
from pymol import cmd

ROOT = Path.cwd()
SOURCE = ROOT / "raw/deepnano/DeepNano/data/Sabdab/all_binding_site_data_5A.csv"
STRUCTURES = ROOT / "raw/deepnano/pdb"

TARGETS = {"6ibl", "6yz7", "7o3b"}

def parse_labels(text):
    return {int(x) for x in text.split(",") if x.strip()}

def get_residues(chain):
    return [r for r in chain if r.id[0] == " " and "CA" in r]

def get_sequence(residues):
    return "".join(
        seq1(r.resname, custom_map={"MSE": "M"})
        for r in residues
    )

def residue_id(residue):
    number = residue.id[1]
    insertion = residue.id[2].strip()
    return f"{number}{insertion}"

def calculate_mapping(csv_seq, cif_seq):
    if csv_seq == cif_seq:
        return list(range(len(csv_seq))), "EXACT"

    if len(csv_seq) == len(cif_seq):
        offset = (cif_seq + cif_seq).find(csv_seq)
        if offset >= 0:
            mapping = [
                (offset + i) % len(cif_seq)
                for i in range(len(csv_seq))
            ]
            assert all(
                csv_seq[i] == cif_seq[mapping[i]]
                for i in range(len(csv_seq))
            )
            return mapping, f"CIRCULAR_SHIFT({offset})"

    raise ValueError("Sequence mapping unresolved")

with SOURCE.open(newline="") as f:
    rows = [
        r for r in csv.DictReader(f)
        if r["pdb"].lower() in TARGETS
    ]

parser = MMCIFParser(QUIET=True, auth_chains=True)

for pdb in sorted(TARGETS):
    print(f"[START] Processing PDB: {pdb}", flush=True)

    path = STRUCTURES / f"{pdb}.cif"
    model = parser.get_structure(pdb, str(path))[0]

    cmd.delete("all")

    print(f"[LOAD] Loading {pdb}.cif", flush=True)
    cmd.load(str(path), "complex")
    print(f"[LOAD] Completed {pdb}", flush=True)

    cmd.remove("solvent")
    cmd.remove("hetatm")

    print("\n" + "=" * 65)
    print("PDB:", pdb)

    for row in [r for r in rows if r["pdb"].lower() == pdb]:
        nb = row["nanobody_chain"]
        ag = row["antigen_chain"]

        if pdb == "6yz7":
            nb, ag = "DDD", "AAA"

        print(f"\nPAIR: {nb}-{ag}")
        all_match = True

        for role, src, dst, field in [
            ("PARATOPE", nb, ag, "binding_site_nanobody"),
            ("EPITOPE", ag, nb, "binding_site_antigen")
        ]:
            residues = get_residues(model[src])
            cif_seq = get_sequence(residues)

            csv_seq = row[
                "seq_nanobody" if role == "PARATOPE"
                else "seq_antigen"
            ]

            mapping, mapping_type = calculate_mapping(
                csv_seq, cif_seq
            )

            residue_ids = [residue_id(r) for r in residues]

            print(
                f"[CONTACT] {pdb} {src}-{dst} {role}",
                flush=True
            )

            cmd.select(
                "contact",
                f"byres ((complex and chain {src}) "
                f"within 5 of (complex and chain {dst}))"
            )

            selected = set()
            cmd.iterate(
                f"contact and complex and chain {src}",
                "selected.add(resi)",
                space={"selected": selected}
            )

            unmapped = selected - set(residue_ids)
            if unmapped:
                raise ValueError(
                    f"Selected residues missing from index: {unmapped}"
                )

            predicted_cif = {
                i for i, rid in enumerate(residue_ids)
                if rid in selected
            }

            csv_labels = parse_labels(row[field])
            mapped_csv = {mapping[i] for i in csv_labels}

            csv_only = sorted(mapped_csv - predicted_cif)
            pymol_only = sorted(predicted_cif - mapped_csv)

            union = mapped_csv | predicted_cif
            jaccard = (
                len(mapped_csv & predicted_cif) / len(union)
                if union else 1.0
            )

            matched = mapped_csv == predicted_cif
            all_match &= matched

            print(f"  {role}: {mapping_type}")
            print(
                f"    CSV={len(mapped_csv)}, "
                f"PyMOL={len(predicted_cif)}, "
                f"Jaccard={jaccard:.4f}"
            )
            print("    CSV only:", csv_only)
            print("    PyMOL only:", pymol_only)

        print("  FINAL:", "PASS" if all_match else "REVIEW")

cmd.delete("all")
cmd.quit()
