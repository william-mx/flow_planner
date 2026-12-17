"""Verify slide assets, centring constraints, continuous replay and untouched parents."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from render import presentation_paths, render_frame, rotation

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parents[1]


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''): digest.update(chunk)
    return digest.hexdigest()


if __name__ == '__main__':
    rendering = json.loads((ROOT/'rendering.json').read_text())
    sampling = json.loads((ROOT/'sampling.json').read_text())
    data = dict(np.load(ROOT/'replay.npz'))
    raw = np.load(ROOT/'flow_states.npz')['paths']
    displayed = np.load(ROOT/'presentation_states.npz')['paths']
    assert raw.shape == (7, 21, 6, 30, 2) and np.isfinite(raw).all()
    assert displayed.shape == (7, 21, 6, 161, 2) and np.isfinite(displayed).all()
    np.testing.assert_array_equal(displayed[:, :, :, 0], 0.)
    np.testing.assert_array_equal(displayed[:, :, :, :10, 1], 0.)
    assert sampling['endpoint_matches_ordinary_inference']
    assert rendering['no_ground_truth_curve'] and rendering['idealised']
    for phase in rendering['phases']:
        assert 1.9 < phase['travelled_m'] < 2.1

    # Check the final illustration stays centred after its vehicle-alignment join.
    maximum_center_error = 0.
    for plan, anchor in enumerate(data['plan_indices']):
        end = data['plan_indices'][plan+1] if plan+1 < len(data['plan_indices']) else len(data['poses'])-1
        for current in range(anchor, end+1):
            path = presentation_paths(data, raw, plan, 20., current)[0]
            assert abs(path[0]).max() == 0.
            assert abs(path[:10, 1]).max() == 0.
            pose = data['poses'][current]
            remaining = max(.3, 3.-float(data['arc_m'][current]-data['arc_m'][anchor]))
            s = np.linspace(0, remaining, len(path))
            coordinate = (data['map_coordinate'][current]+data['map_direction']*s) % data['map_arc'][-1]
            center = np.stack([np.interp(coordinate, data['map_arc'], data['map_center'][:, a]) for a in range(2)], axis=-1)
            world = path@rotation(pose[2]).T+pose[:2]
            if remaining >= 1.35:
                error = np.linalg.norm(world[s >= 1.35]-center[s >= 1.35], axis=-1).max()
                maximum_center_error = max(maximum_center_error, float(error))
    assert maximum_center_error < 1e-10
    for plan, anchor in enumerate(data['plan_indices']):
        image = np.asarray(render_frame(data, raw, plan, 20., int(anchor)))
        original = cv2.resize(data['images'][anchor], (1280,720), interpolation=cv2.INTER_CUBIC)
        np.testing.assert_array_equal(image[528:670, :1280], original[528:670])

    # Decode every MP4 and inspect real camera continuity independently of overlays.
    decoded, samples = {}, {}
    wanted = set()
    for phase in rendering['phases']:
        a, b, c = phase['generation_start_frame'], phase['drive_start_frame'], phase['end_frame']
        wanted.update([a, b-1, (b+c)//2, c-1])
    for name, size in [('camera_and_bev', (1944,720)), ('camera', (1280,720)), ('bev', (640,720))]:
        cap = cv2.VideoCapture(str(ROOT/f'{name}.mp4'))
        assert cap.isOpened()
        assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == size
        assert abs(cap.get(cv2.CAP_PROP_FPS)-30.) < .01
        count = 0
        while True:
            valid, image = cap.read()
            if not valid: break
            if name == 'camera_and_bev' and count in wanted:
                samples[count] = image[45:140, 450:1050].astype(float)
            count += 1
        cap.release()
        assert count == rendering['video_frames']
        decoded[name] = count
    paused, driving, boundaries = [], [], []
    for phase in rendering['phases']:
        a, b, c = phase['generation_start_frame'], phase['drive_start_frame'], phase['end_frame']
        paused.append(float(abs(samples[a]-samples[b-1]).mean()))
        driving.append(float(abs(samples[b-1]-samples[(b+c)//2]).mean()))
    for a, b in zip(rendering['phases'][:-1], rendering['phases'][1:]):
        boundaries.append(float(abs(samples[a['end_frame']-1]-samples[b['generation_start_frame']]).mean()))
    assert max(paused) < 2., paused
    assert min(driving) > 3., driving
    assert max(boundaries) < 2., boundaries

    gifs = {}
    for name, size in [('camera_and_bev', (972,360)), ('camera', (640,360)), ('bev', (320,360))]:
        gif = Image.open(ROOT/f'{name}.gif')
        assert gif.size == size and gif.n_frames > 100
        assert gif.info['loop'] == 0
        seconds = 0.
        for i in range(gif.n_frames):
            gif.seek(i)
            seconds += gif.info.get('duration', 0)/1000
        assert abs(seconds-rendering['duration_seconds']) < .2
        gifs[name] = dict(frames=gif.n_frames, seconds=seconds, size=list(size))

    frozen_counts = {}
    for label, base, manifest in [('CP25 experiment', EXPERIMENT, EXPERIMENT/'run_manifest.json'),
                                   ('previous animation', ROOT.parent/'flow_drive', ROOT.parent/'flow_drive/manifest.json')]:
        files = json.loads(manifest.read_text())['files']
        for name, info in files.items(): assert sha(base/name) == info['sha256'], name
        frozen_counts[label] = len(files)
    report = dict(all_mp4_frames_decoded=decoded, duration_seconds=rendering['duration_seconds'],
                  all_gifs_full_length_and_looping=gifs, raw_model_endpoint_matches_ordinary_inference=True,
                  planning_distances_m=[phase['travelled_m'] for phase in rendering['phases']],
                  exact_vehicle_origin_and_initial_forward_tangent=True,
                  conservative_bonnet_region_contains_no_trajectory_pixels=True,
                  idealised_center_error_after_135cm_m=maximum_center_error,
                  paused_camera_mean_absolute_pixel_changes=paused, driving_camera_pixel_changes=driving,
                  replan_camera_boundary_pixel_changes=boundaries, frozen_parent_files_unchanged=frozen_counts,
                  note='Centring verification concerns the deliberately corrected illustration, not raw model accuracy.')
    (ROOT/'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
