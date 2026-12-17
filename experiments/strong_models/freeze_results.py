"""Pin the new evidence and verify that the original frozen experiment survived."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): digest.update(chunk)
    return digest.hexdigest()


def inventory(root, extra):
    files = {}
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.is_symlink() or '__pycache__' in path.parts:
            continue
        if path.name == 'run_manifest.json' or path.suffix not in {'.py', '.json', '.md', '.png', '.npz', '.keras', '.pt', '.ipynb', '.csv'}:
            continue
        files[str(path.relative_to(root))] = dict(bytes=path.stat().st_size, sha256=sha(path))
    manifest = dict(scope='Independent strong_models iteration; original experiments remain historical evidence.',
                    files=files, **extra)
    (root / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(root.name, root.parent.name, len(files), 'files pinned', flush=True)


if __name__ == '__main__':
    original = json.loads((ROOT.parent / 'run_manifest.json').read_text())
    for name, info in original['files'].items():
        assert sha(ROOT.parent / name) == info['sha256'], name
    lineage = json.loads((ROOT.parent / 'results/real/lineage.json').read_text())
    assert sha(ROOT.parent / 'results/real/parent/encoder.keras') == lineage['parent_encoder_sha256']
    selected = json.loads((ROOT / 'rectified/selected_before_test.json').read_text())
    # This remote full-file hash was also recomputed directly after all training.
    assert selected['data_sha256'] == 'f89fcd888dd006315da3326cb375fe435bb2baf906e7abce9d869691264aa51b'
    inventory(ROOT, dict(original_frozen_files_verified=len(original['files']),
                         parent_initialization_lineage=lineage,
                         selected_data_sha256=selected['data_sha256'],
                         selected_data_remote_path='/home/konoha/training/generative_trajectory_planning/strong_models/rectified.npz',
                         original_test_and_additional_drives_status='Revisited exploratory evidence, not untouched confirmation.'))
    vision = ROOT.parent.parent / 'generative_vision/strong_models'
    snapshot = json.loads((vision / 'future_trial/source_snapshot.json').read_text())
    for name, digest in snapshot.items():
        assert sha(vision.parent / name) == digest, name
        assert sha(vision / 'future_trial' / name) == digest, name
    inventory(vision, dict(original_future_sources_verified=snapshot,
                           pretrained_weights='Pinned in weights.json; only newly trained adapters are stored locally.',
                           evaluation_status='Repeatedly inspected same-track pilot; frozen YOLO training provenance unresolved.'))
