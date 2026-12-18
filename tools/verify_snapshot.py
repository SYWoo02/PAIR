"""Verify the seven published files without loading the research pipeline."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data_curation" / "outputs"


def main():
    hashes = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))["output_hashes"]
    if len(hashes) != 7:
        raise SystemExit("Expected seven entries in output_hashes")
    failed = []
    for name, expected in hashes.items():
        path = (ROOT / name).resolve()
        if ROOT not in path.parents or not path.is_file():
            failed.append(f"Missing or invalid path: {name}")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            failed.append(f"SHA-256 mismatch: {name}")
    if failed:
        raise SystemExit("\n".join(failed))
    print("OK: 7 files match summary.json")


if __name__ == "__main__":
    main()
