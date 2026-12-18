import argparse
import json
from collections import Counter
from pathlib import Path

def candidates(root):
    home = Path.home()
    return [
        root / "raw/external/ppiref",
        root / "raw/ppiref",
        root.parent / "PPIRef/ppiref/data/ppiref",
        root.parent / "PPIRef",
        home / "PPIRef/ppiref/data/ppiref",
        home / "PPIRef",
    ]

def locate_ppi_dir(base):
    for p in (base, base / "ppi_6A",
              base / "ppiref/data/ppiref/ppi_6A"):
        if p.is_dir():
            # Detect an actual collection of interface PDBs.
            try:
                if next(p.rglob("*.pdb"), None) is not None:
                    return p
            except OSError:
                pass
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppi-dir", type=Path, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / "reports/ppiref_inventory.json"

    if args.ppi_dir is not None:
        bases = [args.ppi_dir.expanduser()]
    else:
        bases = candidates(root)

    ppi_dir = None
    for base in bases:
        ppi_dir = locate_ppi_dir(base)
        if ppi_dir is not None:
            break

    if ppi_dir is None:
        print("[ERROR] Could not locate PPIRef interface PDBs.")
        print("Provide the directory using --ppi-dir.")
        for base in bases:
            print("  checked:", base)
        raise SystemExit(1)

    print("[FOUND]", ppi_dir, flush=True)

    pdb_paths = sorted(ppi_dir.rglob("*.pdb"))
    total = len(pdb_paths)
    sizes = Counter()
    ppi_ids = Counter()

    for path in pdb_paths:
        sizes["total_bytes"] += path.stat().st_size
        if path.stat().st_size == 0:
            sizes["empty_files"] += 1
        ppi_ids[path.stem] += 1

    # Official split definitions can be located in the
    # installed or cloned PPIRef source directory.
    split_dirs = [
        ppi_dir.parent.parent.parent / "splits",
        ppi_dir.parent / "splits",
        root / "raw/external/ppiref/ppiref/data/splits",
        root.parent / "PPIRef/ppiref/data/splits",
        Path.home() / "PPIRef/ppiref/data/splits",
    ]

    split_files = {}
    for d in split_dirs:
        if d.is_dir():
            for f in d.glob("*.json"):
                split_files[str(f.resolve())] = f.name

    examples = []
    for path in pdb_paths[:3]:
        header = []
        with path.open(errors="replace") as f:
            for line in f:
                if line.startswith((
                    "REMARK", "HEADER", "TITLE",
                    "EXPDTA"
                )):
                    header.append(line.rstrip())
                if len(header) >= 12:
                    break

        examples.append({
            "file": str(path),
            "header_lines": header,
        })

    report = {
        "ppi_directory": str(ppi_dir.resolve()),
        "pdb_file_count": total,
        "unique_file_stems": len(ppi_ids),
        "duplicate_file_stems": sum(
            n > 1 for n in ppi_ids.values()
        ),
        "empty_files": sizes["empty_files"],
        "total_size_gb": round(
            sizes["total_bytes"] / (1024 ** 3), 3
        ),
        "official_split_files": sorted(split_files),
        "example_files": examples,
    }

    out.write_text(json.dumps(report, indent=2))

    print("\n=== PPIREF INVENTORY ===")
    for k, v in report.items():
        if k != "example_files":
            print(f"{k}: {v}")

    print("\n=== PDB HEADER EXAMPLES ===")
    for sample in examples:
        print("\nFILE:", sample["file"])
        for line in sample["header_lines"]:
            print(line)

    print("\nSaved:", out)

if __name__ == "__main__":
    main()
