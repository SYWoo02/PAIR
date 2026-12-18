import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "raw/deepnano/DeepNano/data/Sabdab/all_binding_site_data_5A.csv"
STRUCTURES = ROOT / "raw/deepnano/pdb"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

CUTOFF = 5.0

def residues_from_chain(chain):
    return [
        r for r in chain
        if r.id[0] == " " and "CA" in r
    ]

def residue_sequence(residues):
    return "".join(
        seq1(r.resname, custom_map={"MSE": "M"})
        for r in residues
    )

def parse_labels(s):
    return {int(v.strip()) for v in s.split(",") if v.strip()}

def get_atoms_and_owners(residues):
    coords, owners = [], []

    for i, residue in enumerate(residues):
        for atom in residue.get_atoms():
            if atom.element.upper() in {"H", "D"}:
                continue

            coord = atom.coord
            if np.isfinite(coord).all():
                coords.append(coord)
                owners.append(i)

    if not coords:
        raise ValueError("No valid heavy atoms")

    return np.asarray(coords, dtype=np.float32), owners

def calculate_contacts(nb_res, ag_res):
    nb_xyz, nb_owner = get_atoms_and_owners(nb_res)
    ag_xyz, ag_owner = get_atoms_and_owners(ag_res)

    tree_nb = cKDTree(nb_xyz)
    tree_ag = cKDTree(ag_xyz)

    # cKDTree는 cutoff 이하의 원자 쌍을 반환한다.
    neighbors = tree_nb.query_ball_tree(tree_ag, r=CUTOFF)

    residue_pairs = set()

    for atom_i, atom_js in enumerate(neighbors):
        for atom_j in atom_js:
            # 기존 8bb7 검증 코드와 동일하게 < 5 Å 사용
            if np.sum((nb_xyz[atom_i] - ag_xyz[atom_j]) ** 2) < CUTOFF ** 2:
                residue_pairs.add((nb_owner[atom_i], ag_owner[atom_j]))

    para = {i for i, j in residue_pairs}
    epi = {j for i, j in residue_pairs}

    return residue_pairs, para, epi

def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 1.0

with SOURCE.open(newline="") as f:
    records = list(csv.DictReader(f))

parser = MMCIFParser(QUIET=True, auth_chains=True)
cache_pdb = None
cache_model = None

results = []

for idx, row in enumerate(records, 1):
    pdb = row["pdb"].lower()
    nb_id = row["nanobody_chain"]
    ag_id = row["antigen_chain"]

    result = {
        "pdb": pdb,
        "nanobody_chain": nb_id,
        "antigen_chain": ag_id,
        "status": "",
        "nb_seq_match": "",
        "ag_seq_match": "",
        "para_jaccard": "",
        "epi_jaccard": "",
        "contact_pairs": "",
        "nb_length": len(row["seq_nanobody"]),
        "ag_length": len(row["seq_antigen"]),
        "csv_para_count": "",
        "calc_para_count": "",
        "csv_epi_count": "",
        "calc_epi_count": "",
        "error": "",
    }

    try:
        path = STRUCTURES / f"{pdb}.cif"

        if not path.exists():
            result["status"] = "MISSING_STRUCTURE"
            raise FileNotFoundError(str(path))

        # 같은 PDB에 여러 chain pairs가 있으면 파싱은 한 번만 수행
        if cache_pdb != pdb:
            structure = parser.get_structure(pdb, str(path))
            cache_model = next(structure.get_models())
            cache_pdb = pdb

        model = cache_model

        if nb_id not in model or ag_id not in model:
            result["status"] = "CHAIN_NOT_FOUND"
            raise ValueError("One or both chains not found")

        nb_res = residues_from_chain(model[nb_id])
        ag_res = residues_from_chain(model[ag_id])

        nb_seq = residue_sequence(nb_res)
        ag_seq = residue_sequence(ag_res)

        nb_match = nb_seq == row["seq_nanobody"]
        ag_match = ag_seq == row["seq_antigen"]

        result["nb_seq_match"] = nb_match
        result["ag_seq_match"] = ag_match

        # 서열 인덱스가 다르면 Contact Label의 직접 비교는 불가능
        if not (nb_match and ag_match):
            result["status"] = "SEQUENCE_MISMATCH"
        else:
            pairs, para, epi = calculate_contacts(nb_res, ag_res)

            csv_para = parse_labels(row["binding_site_nanobody"])
            csv_epi = parse_labels(row["binding_site_antigen"])

            jp = jaccard(para, csv_para)
            je = jaccard(epi, csv_epi)

            result.update({
                "para_jaccard": round(jp, 6),
                "epi_jaccard": round(je, 6),
                "contact_pairs": len(pairs),
                "csv_para_count": len(csv_para),
                "calc_para_count": len(para),
                "csv_epi_count": len(csv_epi),
                "calc_epi_count": len(epi),
            })

            result["status"] = (
                "PASS"
                if math.isclose(jp, 1.0) and math.isclose(je, 1.0)
                else "CONTACT_MISMATCH"
            )

    except Exception as exc:
        if not result["status"]:
            result["status"] = "STRUCTURE_ERROR"
        result["error"] = str(exc)[:500]

        # 파싱 실패 시 이전 구조가 다음 레코드에 재사용되지 않도록 함
        if result["status"] == "STRUCTURE_ERROR":
            cache_pdb = None
            cache_model = None

    results.append(result)

    if idx % 25 == 0 or idx == len(records):
        print(f"[{idx}/{len(records)}] {dict(Counter(r['status'] for r in results))}", flush=True)

out = REPORTS / "deepnano_contact_audit.csv"

with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

print("\n=== FINAL AUDIT SUMMARY ===")
for status, count in Counter(r["status"] for r in results).most_common():
    print(f"{status}: {count}")

print("Total:", len(results))
print("Report:", out)
