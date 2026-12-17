"""Reuse the verified continuous camera replay; choose planning views about 2 m apart."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parents[1]
SOURCE = Path('/home/william/backups/ava-audit-20261214/vayro-all-bc-trajectory-v1')


if __name__ == '__main__':
    original = ROOT.parent/'flow_drive/replay.npz'
    replay = np.load(original)
    dataset = np.load(EXPERIMENT/'cp25.npz')
    rows = np.flatnonzero(dataset['recording'] == 'bc_left_vol_I')
    lookup = {int(frame): i for i, frame in enumerate(replay['frames'])}
    eligible = np.array([lookup[int(frame)] for frame in dataset['frames'][rows] if int(frame) in lookup])
    arc = replay['arc_m']
    anchors = [0]
    for _ in range(6):
        candidates = eligible[(arc[eligible] > arc[anchors[-1]]+1.9) & (arc[eligible] < arc[anchors[-1]]+2.1)]
        anchors.append(int(candidates[np.argmin(abs(arc[candidates]-arc[anchors[-1]]-2.))]))
    end = int(np.argmin(abs(arc-arc[anchors[-1]]-2.)))
    selected = np.array([rows[np.flatnonzero(dataset['frames'][rows] == replay['frames'][i])[0]] for i in anchors])
    for i, row in zip(anchors, selected):
        assert hashlib.sha256(replay['images'][i].tobytes()).hexdigest() == str(dataset['source_image_sha256'][row])

    # Map geometry is for the requested idealised presentation overlay, never a network input.
    map_path = SOURCE/'inputs/cp25-map.npz'
    center = np.load(map_path)['center']
    center = center[np.r_[True, np.linalg.norm(np.diff(center, axis=0), axis=-1) > 1e-8]]
    center = np.vstack([center, center[:1]])
    vectors = np.diff(center, axis=0)
    lengths = np.linalg.norm(vectors, axis=-1)
    map_arc = np.r_[0., np.cumsum(lengths)]
    poses = replay['poses'][:end+1]
    fractions = np.clip(np.sum((poses[:, None, :2]-center[:-1])*vectors, axis=-1)/lengths**2, 0, 1)
    projected = center[:-1]+fractions[..., None]*vectors
    nearest = np.argmin(np.sum((projected-poses[:, None, :2])**2, axis=-1), axis=-1)
    distances = np.linalg.norm(projected[np.arange(len(poses)), nearest]-poses[:, :2], axis=-1)
    coordinate = map_arc[nearest]+fractions[np.arange(len(poses)), nearest]*lengths[nearest]
    coordinate = np.unwrap(coordinate/map_arc[-1]*2*np.pi)*map_arc[-1]/(2*np.pi)
    direction = int(np.sign(np.median(np.diff(coordinate))))
    assert direction != 0
    np.savez_compressed(ROOT/'replay.npz', images=replay['images'][:end+1], poses=poses,
                        frames=replay['frames'][:end+1], timestamps_ns=replay['timestamps_ns'][:end+1],
                        arc_m=arc[:end+1], plan_indices=anchors, plan_images=dataset['images'][selected],
                        homography=replay['homography'], cp25_rows=selected,
                        map_center=center, map_arc=map_arc, map_coordinate=coordinate, map_direction=direction)
    report = dict(recording='bc_left_vol_I', split='CP25 held-out test recording',
                  native_planning_frames=replay['frames'][anchors].tolist(),
                  native_start_frame=int(replay['frames'][0]), native_end_frame=int(replay['frames'][end]),
                  segment_distances_m=np.diff(arc[np.r_[anchors, end]]).tolist(), horizon_m=3.,
                  anchor_selection='Same continuous clip as the earlier animation; retained images nearest each next 2 m, within 0.1 m. No model-error selection.',
                  camera='Actual recorded images, retimed by recorded arc to 1 m/s; paused during the slowed generation illustration.',
                  display='Map-centred, vehicle-aligned illustration. This corrects raw model predictions; it is not an accuracy demonstration or closed-loop drive.',
                  map_direction=direction, map_pose_offset_max_m=float(distances.max()),
                  map_progress_min_step_m=float((direction*np.diff(coordinate)).min()),
                  source_replay_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                  source_map_sha256=hashlib.sha256(map_path.read_bytes()).hexdigest(),
                  reference_slide_sha256=hashlib.sha256(Path('/home/william/Downloads/How generative models predict driving trajectories (1).png').read_bytes()).hexdigest())
    (ROOT/'replay.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
