"""Check real source route flags, camera joins, split isolation and frozen parents."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/home/william/backups/ava-audit-20261214/vayro-all-bc-trajectory-v1')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''): digest.update(chunk)
    return digest.hexdigest()


if __name__ == '__main__':
    data = np.load(ROOT/'cp25.npz')
    preparation = json.loads((ROOT/'preparation.json').read_text())
    protocol = json.loads((ROOT/'protocol.json').read_text())
    assert sha(ROOT/'protocol.json') == preparation['protocol_sha256']
    assert sha(ROOT/'cp25.npz') == preparation['data_sha256']
    counts = {}
    for split, names in protocol['cp25_groups'].items():
        mask = data['split'] == split
        assert set(data['recording'][mask]) == set(names)
        assert not set(names) & set(data['recording'][~mask])
        assert not set(data['source_image_sha256'][mask]) & set(data['source_image_sha256'][~mask])
        counts[split] = dict(recordings=len(names), images=int(mask.sum()))
    assert len(set(zip(data['recording'].tolist(), data['frames'].tolist()))) == len(data['images'])
    for item in preparation['records']:
        name = item['recording']
        source = SOURCE/f'results/{name}.npz'
        assert sha(source) == item['source_pose_sha256']
        labels = np.load(source)
        rows = np.flatnonzero(data['recording'] == name)
        index = {int(frame): i for i, frame in enumerate(labels['frames'])}
        np.testing.assert_array_equal(labels['global_training_candidate'], False)
        for row in rows:
            i = index[int(data['frames'][row])]
            end = index[int(data['future_end_frame'][row])]
            assert not labels['route_is_fork'][i:end+1].any()
            assert not labels['branch_provisional'][i:end+1].any()
            assert not labels['kinematic_suspect'][i:end+1].any()
            assert labels['coarse_position_supported'][i]
            assert np.linalg.norm(np.diff(labels['poses'][i:end+1, :2], axis=0), axis=-1).sum() >= 3.-1e-8
            assert abs(int(data['timestamps_ns'][row])-int(labels['timestamps_ns'][i])) <= 2000
    # Independently reviewed inside-fork frames are positive exclusion controls.
    fork_frames = set(data['frames'][data['recording'] == 'bc_fork'].tolist())
    assert not fork_frames & {216, 552, 860, 1272}
    # Both layout versions have the same outer route; no branch is appended to it.
    a = np.load(SOURCE/'inputs/cp25-map.npz')['center']
    b = np.load(SOURCE/'inputs/cp25_fork_v2-map.npz')['center']
    np.testing.assert_array_equal(a, b)
    frozen = json.loads((ROOT.parent/'run_manifest.json').read_text())['files']
    for relative, info in frozen.items():
        assert sha(ROOT.parent/relative) == info['sha256'], relative
    original = json.loads((ROOT.parent.parent/'run_manifest.json').read_text())['files']
    for relative, info in original.items():
        assert sha(ROOT.parent.parent/relative) == info['sha256'], relative
    report = dict(split_counts=counts, recording_splits_disjoint=True, raw_image_hash_splits_disjoint=True,
                  native_camera_joins_unique=True, all_retained_actual_3m_futures_without_fork_or_provisional_flags=True,
                  known_reviewed_inside_fork_frames_excluded=True, original_CP25_labels_unchanged=True,
                  original_global_training_candidate_still_false=True, CP25_main_route_same_with_visible_fork=True,
                  frozen_previous_strong_experiment_files_unchanged=len(frozen),
                  frozen_original_trajectory_experiment_files_unchanged=len(original))
    (ROOT/'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
