"""Prove the preview runs from an isolated archive extraction, without the repo."""
import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path
import zipfile
import nbformat
from nbclient import NotebookClient

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('--kernel', required=True)
    args = parser.parse_args()
    archive = args.archive.resolve()
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='mxcarkit_lesson_check_') as temporary:
        with zipfile.ZipFile(archive) as z: z.extractall(temporary)
        root = Path(temporary) / archive.stem
        inventory = json.loads((root / 'bundle_manifest.json').read_text())
        for name, info in inventory.items():
            path = root / name
            assert path.stat().st_size == info['bytes']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == info['sha256'], name
        source = next(p for p in root.glob('*.ipynb') if not p.name.startswith('executed_'))
        notebook = nbformat.read(source, as_version=4)
        NotebookClient(notebook, timeout=600, kernel_name=args.kernel,
                       resources={'metadata': {'path': str(root)}}).execute()
    receipt = dict(passed=True, isolated_extraction=True, content_hashes_checked=len(inventory),
                   kernel=args.kernel, elapsed_seconds=time.perf_counter()-start,
                   archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                   notebook=source.name)
    (archive.parent / 'bundle_check.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2), flush=True)
