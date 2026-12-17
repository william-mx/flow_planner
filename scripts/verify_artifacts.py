"""Verify byte-preserved imports and the portable model bundle; no datasets needed."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify_artifacts():
    records = json.loads((ROOT / "artifacts/import_manifest.json").read_text())["artifacts"]
    records += json.loads((ROOT / "models/current/provenance.json").read_text())["artifacts"]
    failures = []
    for item in records:
        path = ROOT / item["path"]
        if not path.is_file():
            failures.append(f"Missing: {item['path']}")
        elif path.stat().st_size != item["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            failures.append(f"Hash/size mismatch: {item['path']} (run git lfs pull if this is an LFS pointer)")
    if failures:
        raise AssertionError("\n".join(failures))
    print(f"Verified {len(records)} published artifacts against SHA256 and size.")


if __name__ == "__main__":
    verify_artifacts()
