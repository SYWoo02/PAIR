import csv
from collections import Counter
from pathlib import Path

from Bio.PDB import MMCIFParser
from pymol import cmd

ROOT = Path.cwd()
SOURCE = ROOT / "raw/deepnano/DeepNano/data/Sabdab/all_binding_site_data_5A.csv"
AUDIT = ROOT / "reports/deepnano_contact_audit_allatom.csv"
STRUCTURES = ROOT / "raw/deepnano/pdb"
OUTPUT = ROOT / "reports/deepnano_pymol_remaining_audit.csv"

def key(r):
    return (
        r["pdb"].lower(),
        r["nanobody_chain"],
        r["antigen_chain"]
    )

def parse_labels(text):
    return {int(x.strip()) for x in text.split(",") if x.strip()}

def residue_id(residue):
    # PDB resSeq + insertion code
    number = residue.id[1]
    insertion = residue.id[2].strip()
    return f"{number}{insertion}"

def get_residues(chain):
    return [
        r for r in chain
        if r.id[0] == " " and "CA" in r
    ]

def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 1.0

with SOURCE.open(newline="") as f:
    source_rows = {key(r): r for r in csv.DictReader(f)}

with AUDIT.open(newline="") as f:
    targets = [
        r for r in csv.DictReader(f)
        if r["status"] == "CONTACT_MISMATCH"
    ]

parser = MMCIFParser(QUIET=True, auth_chains=True)

results = []
current_pdb = None
model = None

for idx, record in enumerate(targets, 1):
    pdb, nb, ag = key(record)
    source = source_rows[(pdb, nb, ag)]

    output = {
        "pdb": pdb,
        "nanobody_chain": nb,
        "antigen_chain": ag,
        "status": "",
        "para_jaccard": "",
        "epi_jaccard": "",
        "para_csv_only": "",
        "para_pymol_only": "",
        "epi_csv_only": "",
        "epi_pymol_only": "",
        "error": "",
    }

    try:
        if current_pdb != pdb:
            cmd.delete("all")
            path = STRUCTURES / f"{pdb}.cif"
            cmd.load(str(path), "complex")
            cmd.remove("solvent")
            cmd.remove("hetatm")

            structure = parser.get_structure(pdb, str(path))
            model = structure[0]
            current_pdb = pdb

        comparisons = []

        for role, src, dst, field in [
            ("para", nb, ag, "binding_site_nanobody"),
            ("epi", ag, nb, "binding_site_antigen")
        ]:
            residues = get_residues(model[src])
            residue_keys = [residue_id(r) for r in residues]

            if len(residue_keys) != len(set(residue_keys)):
                raise ValueError(
                    f"Duplicate residue IDs in chain {src}"
                )

            # 원본 DeepNano의 PyMOL 선택 방식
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

            # 기존 Biopython audit과 동일한 잔기 순서
            predicted = {
                i for i, resi in enumerate(residue_keys)
                if resi in selected
            }

            unmapped = selected - set(residue_keys)
            if unmapped:
                raise ValueError(
                    f"Unmapped PyMOL residues ({src}): "
                    f"{sorted(unmapped)}"
                )

            truth = parse_labels(source[field])

            csv_only = sorted(truth - predicted)
            pymol_only = sorted(predicted - truth)
            score = jaccard(truth, predicted)

            output[f"{role}_jaccard"] = round(score, 6)
            output[f"{role}_csv_only"] = ",".join(map(str, csv_only))
            output[f"{role}_pymol_only"] = ",".join(map(str, pymol_only))

            comparisons.append(truth == predicted)

        output["status"] = (
            "PASS" if all(comparisons) else "CONTACT_MISMATCH"
        )

    except Exception as e:
        output["status"] = "ERROR"
        output["error"] = str(e)
        current_pdb = None
        model = None

    results.append(output)

    print(
        f"[{idx}/{len(targets)}] "
        f"{pdb} {nb}-{ag}: {output['status']} "
        f"Para={output['para_jaccard']} "
        f"Epi={output['epi_jaccard']}",
        flush=True
    )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

print("\n=== PYMOL AUDIT SUMMARY ===")
for status, count in Counter(r["status"] for r in results).items():
    print(f"{status}: {count}")

print("Total:", len(results))
print("Saved:", OUTPUT)

cmd.delete("all")
cmd.quit()
