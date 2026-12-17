"""Check real camera cadence, complete frame order, panel sync and frozen parent."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent/'slide_2m'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''): digest.update(chunk)
    return digest.hexdigest()


if __name__ == '__main__':
    data = dict(np.load(PARENT/'replay.npz'))
    report = json.loads((ROOT/'rendering.json').read_text())
    timeline = np.load(ROOT/'camera_timeline.npz')['source_indices']
    assert len(timeline) == report['video_frames']
    assert np.isin(np.diff(timeline), [0,1]).all()
    transitions = timeline[np.r_[True, np.diff(timeline) != 0]]
    np.testing.assert_array_equal(transitions, np.arange(len(data['images'])))
    for phase in report['phases']:
        a,b = phase['drive_start_frame'],phase['end_frame']
        expected = np.repeat(np.arange(phase['source_start_index'],phase['source_end_index']),2)
        np.testing.assert_array_equal(timeline[a:b],expected)
        assert 1.9 < phase['travelled_m'] < 2.1
        assert abs(phase['recorded_drive_seconds']-phase['displayed_drive_seconds']) < .01
    assert abs(report['drive_timing_difference_seconds']) < 1/30

    decoded, errors = {}, []
    for name,size,fps,frames in [('camera_and_bev',(1944,720),30,len(timeline)),
                                ('camera',(1280,720),30,len(timeline)), ('bev',(640,720),30,len(timeline)),
                                ('original_camera_15fps',(640,360),15,len(data['images']))]:
        cap = cv2.VideoCapture(str(ROOT/f'{name}.mp4'))
        assert cap.isOpened()
        assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == size
        assert abs(cap.get(cv2.CAP_PROP_FPS)-fps) < .01
        count = 0
        while True:
            ok,image = cap.read()
            if not ok: break
            if name == 'camera_and_bev' and count % 2 == 0:
                original = cv2.resize(data['images'][timeline[count]],(1280,720),interpolation=cv2.INTER_CUBIC)
                expected = original[45:140,450:1050,::-1].astype(float)
                errors.append(float(abs(image[45:140,450:1050].astype(float)-expected).mean()))
            count += 1
        cap.release()
        assert count == frames
        decoded[name] = count
    assert max(errors) < 4., max(errors)
    gifs = {}
    for name,size in [('camera',(640,360)),('bev',(320,360)),('camera_and_bev',(972,360))]:
        gif = Image.open(ROOT/f'{name}.gif')
        assert gif.size == size and gif.info['loop'] == 0
        seconds = 0.
        for i in range(gif.n_frames):
            gif.seek(i)
            seconds += gif.info.get('duration',0)/1000
        assert abs(seconds-report['duration_seconds']) < .1
        gifs[name] = dict(frames=gif.n_frames,seconds=seconds)
    frozen = json.loads((PARENT/'manifest.json').read_text())['files']
    for name,info in frozen.items(): assert sha(PARENT/name) == info['sha256'],name
    result = dict(all_video_frames_decoded=decoded,all_gifs_full_length=gifs,
        source_frames_seen_in_exact_order=len(transitions),source_frame_id_gaps=0,
        uniform_two_output_frames_per_native_driving_frame=True,skipped_camera_frames=0,
        source_image_unique_count=len({hashlib.sha256(im.tobytes()).hexdigest() for im in data['images']}),
        decoded_camera_max_mean_pixel_error_from_expected_source=max(errors),
        nominal_15hz_vs_recorded_total_time_difference_seconds=report['drive_timing_difference_seconds'],
        original_slide_files_unchanged=len(frozen),
        planning='Spatial 3 m lookahead, replanning at approximately 2 m. RGB follows native camera cadence, with variable recorded vehicle speed.')
    (ROOT/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
