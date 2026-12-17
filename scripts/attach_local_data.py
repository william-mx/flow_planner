"""Attach private experiment dependencies by symlink, without copying them into Git."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def attach_local_data(roots, check_hash=False):
    inventory = json.loads((ROOT / "artifacts/local_only.json").read_text())
    attached, missing = [], []
    for item in inventory["artifacts"]:
        source = next((root / item["source_path"] for root in roots if (root / item["source_path"]).is_file()), None)
        if source is None:
            missing.append(item["path"])
            continue
        if source.stat().st_size != item["bytes"]:
            raise ValueError(f"Size mismatch: {source}")
        if check_hash and hashlib.sha256(source.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"SHA256 mismatch: {source}")
        destination = ROOT / item["path"]
        if destination.is_symlink() and destination.resolve() == source.resolve():
            attached.append(item["path"])
            continue
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(source.resolve())
        attached.append(item["path"])
    return attached, missing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path, help="Directories with the original experiment-relative data paths")
    parser.add_argument("--check-hash", action="store_true", help="Verify full SHA256, in addition to file size")
    args = parser.parse_args()
    attached, missing = attach_local_data([root.expanduser().resolve() for root in args.roots], args.check_hash)
    print(f"Attached {len(attached)} local dependencies; {len(missing)} unavailable.")
    for path in missing:
        print(f"Missing: {path}")
