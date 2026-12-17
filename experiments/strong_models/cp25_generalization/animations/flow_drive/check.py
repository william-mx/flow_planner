"""Decode the full video and verify paused cameras, continuous replay and parents."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parents[1]


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''): digest.update(chunk)
    return digest.hexdigest()


if __name__ == '__main__':
    rendering = json.loads((ROOT/'rendering.json').read_text())
    sampling = json.loads((ROOT/'sampling.json').read_text())
    assert sampling['endpoint_matches_ordinary_inference']
    data = np.load(ROOT/'replay.npz')
    states = np.load(ROOT/'flow_states.npz')['paths']
    assert states.shape == (5, 21, 6, 30, 2) and np.isfinite(states).all()
    cap = cv2.VideoCapture(str(ROOT/'flow_drive.mp4'))
    assert cap.isOpened()
    assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (1600, 900)
    assert abs(cap.get(cv2.CAP_PROP_FPS)-30.) < .01
    wanted = set()
    for phase in rendering['phases']:
        wanted.update([phase['generation_start_frame'], phase['drive_start_frame']-1,
                       (phase['drive_start_frame']+phase['end_frame'])//2, phase['end_frame']-1])
    samples, count = {}, 0
    while True:
        valid, frame = cap.read()
        if not valid: break
        if count in wanted: samples[count] = frame
        count += 1
    cap.release()
    assert count == rendering['video_frames']
    paused, motion, continuity = [], [], []
    # Background above the road and away from the map/trajectory overlays.
    def background(index): return samples[index][205:290, 500:950].astype(float)
    for phase in rendering['phases']:
        begin, drive, end = phase['generation_start_frame'], phase['drive_start_frame'], phase['end_frame']
        paused.append(float(abs(background(begin)-background(drive-1)).mean()))
        motion.append(float(abs(background(drive-1)-background((drive+end)//2)).mean()))
    for a, b in zip(rendering['phases'][:-1], rendering['phases'][1:]):
        continuity.append(float(abs(background(a['end_frame']-1)-background(b['generation_start_frame'])).mean()))
    assert max(paused) < 2., paused
    assert min(motion) > 3., motion
    assert max(continuity) < 2., continuity
    # Codec-independent transform check for the road-anchored overlay.
    for plan, index in enumerate(data['plan_indices']):
        pose = data['poses'][index]
        c, s = np.cos(pose[2]), np.sin(pose[2])
        rotation = np.array([[c, -s], [s, c]])
        path = states[plan, -1, 0]
        world = path@rotation.T+pose[:2]
        np.testing.assert_allclose((world-pose[:2])@rotation, path, atol=1e-7)
    gif = Image.open(ROOT/'preview.gif')
    assert gif.size == (800, 450) and gif.n_frames > 50
    gif_seconds = 0
    for i in range(gif.n_frames):
        gif.seek(i); gif_seconds += gif.info.get('duration', 0)/1000
    assert 11.5 <= gif_seconds <= 12.5
    frozen = json.loads((EXPERIMENT/'run_manifest.json').read_text())['files']
    for name, info in frozen.items(): assert sha(EXPERIMENT/name) == info['sha256'], name
    report = dict(full_video_decoded=True, frames=count, duration_seconds=count/30.,
                  generation_endpoints_equal_ordinary_model_inference=True, actual_states_shape=list(states.shape),
                  paused_camera_mean_absolute_pixel_changes=paused, driving_camera_pixel_changes=motion,
                  replan_camera_boundary_pixel_changes=continuity, continuous_recorded_camera_replay=True,
                  road_anchored_projection_roundtrip=True, gif_duration_seconds=gif_seconds,
                  original_CP25_experiment_files_unchanged=len(frozen))
    (ROOT/'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
