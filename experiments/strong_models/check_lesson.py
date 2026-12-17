"""Execute a teaching notebook in a new kernel, including optional branches."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import nbformat
from nbclient import NotebookClient

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('notebook', type=Path)
    parser.add_argument('--kernel', default='generative_vision')
    parser.add_argument('--mode', choices=['preview', 'training', 'live'], default='preview')
    args = parser.parse_args()
    source = args.notebook.resolve()
    notebook = nbformat.read(source, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type != 'code':
            continue
        if args.mode == 'training':
            cell.source = cell.source.replace('TRAIN_HEADS=False', 'TRAIN_HEADS=True').replace('UPDATES=8000', 'UPDATES=1000')
        if args.mode == 'live':
            cell.source = cell.source.replace('RUN_MODEL=False', 'RUN_MODEL=True')
    start = time.perf_counter()
    NotebookClient(notebook, timeout=600, kernel_name=args.kernel,
                   resources={'metadata': {'path': str(source.parent)}}).execute()
    destination = source.parent / f'executed_{args.mode}.ipynb'
    nbformat.write(notebook, destination)
    receipt = dict(passed=True, mode=args.mode, kernel=args.kernel,
                   elapsed_seconds=time.perf_counter()-start,
                   source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   executed_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    (source.parent / f'check_{args.mode}.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2), flush=True)
