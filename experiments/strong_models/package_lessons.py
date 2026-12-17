"""Build small standalone Colab archives with a byte-level content inventory."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(root, name):
    source = root / 'student_demo'
    files = []
    for path in sorted(source.rglob('*')):
        if not path.is_file() or path.name == 'bundle_manifest.json':
            continue
        if path.name.startswith('executed_') and path.name != 'executed_preview.ipynb':
            continue
        if path.is_symlink() or path.name.endswith('.pt'):
            raise ValueError(f'Unintended pretrained weight/link: {path}')
        files.append(path)
    manifest = {str(p.relative_to(source)): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in files}
    inventory = source / 'bundle_manifest.json'
    inventory.write_text(json.dumps(manifest, indent=2))
    archive = root / (name+'.zip')
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for path in files+[inventory]:
            z.write(path, str(Path(name) / path.relative_to(source)))
    receipt = dict(archive=archive.name, bytes=archive.stat().st_size, sha256=sha(archive),
                   content_files=len(files), top_level_directory=name)
    (root / 'package_receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    package(ROOT, 'structured_trajectory_teaching')
    package(ROOT.parent.parent / 'generative_vision/strong_models', 'pretrained_road_completion_teaching')
