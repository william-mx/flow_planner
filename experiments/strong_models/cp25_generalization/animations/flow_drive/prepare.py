"""Select a continuous recorded drive with eligible planning views about3m apart."""
import hashlib
import json
from pathlib import Path
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parents[1]
SOURCE = Path('/home/william/backups/ava-audit-20261214/vayro-all-bc-trajectory-v1')


if __name__ == '__main__':
    name = 'bc_left_vol_I'
    data = np.load(EXPERIMENT/'cp25.npz')
    labels = np.load(SOURCE/f'results/{name}.npz')
    pose = labels['poses']
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pose[:, :2], axis=0), axis=-1))]
    lookup = {int(frame): i for i, frame in enumerate(labels['frames'])}
    rows = np.flatnonzero(data['recording'] == name)
    eligible = np.array([lookup[int(frame)] for frame in data['frames'][rows]])
    # First valid five-view sequence; no model error is used to choose frames.
    for first in eligible:
        anchors = [int(first)]
        for _ in range(4):
            candidates = eligible[(arc[eligible] > arc[anchors[-1]]+2.9) & (arc[eligible] < arc[anchors[-1]]+3.1)]
            if not len(candidates): break
            anchors.append(int(candidates[np.argmin(abs(arc[candidates]-arc[anchors[-1]]-3.))]))
        if len(anchors) == 5 and arc[anchors[-1]]+3 < arc[-1]: break
    assert len(anchors) == 5
    end = int(np.searchsorted(arc, arc[anchors[-1]]+3.))
    first = anchors[0]
    assert not labels['route_is_fork'][first:end+1].any()
    assert not labels['branch_provisional'][first:end+1].any()
    wanted = {int(labels['frames'][i]): i for i in range(first, end+1)}
    anchor_rows = np.array([rows[np.flatnonzero(data['frames'][rows] == labels['frames'][i])[0]] for i in anchors])
    bags = json.loads((SOURCE/'labels-by-bag.json').read_text())
    bag = Path(next(b['raw_bag'] for b in bags if b['canonical_recording'] == name))
    images, source_rows, join_errors = [], [], []
    with bag.open('rb') as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for frame, (_, _, _, image) in enumerate(reader.iter_decoded_messages(topics=['/camera/camera/color/image_raw'])):
            if frame not in wanted: continue
            i = wanted[frame]
            stamp = int(image.header.stamp.sec)*10**9+int(image.header.stamp.nanosec)
            join_errors.append(abs(stamp-int(labels['timestamps_ns'][i])))
            assert join_errors[-1] <= 2000
            rgb = np.frombuffer(image.data, np.uint8).reshape(image.height, image.step)[:, :image.width*3].reshape(image.height, image.width, 3)
            if image.encoding == 'bgr8': rgb = rgb[..., ::-1]
            else: assert image.encoding == 'rgb8'
            if i in anchors:
                row = anchor_rows[anchors.index(i)]
                assert hashlib.sha256(rgb.tobytes()).hexdigest() == str(data['source_image_sha256'][row])
            images.append(rgb.copy())
            source_rows.append(i)
    assert source_rows == list(range(first, end+1))
    np.savez_compressed(ROOT/'replay.npz', images=images, poses=pose[first:end+1], frames=labels['frames'][first:end+1],
                        timestamps_ns=labels['timestamps_ns'][first:end+1], arc_m=arc[first:end+1]-arc[first],
                        plan_indices=np.array(anchors)-first, plan_images=data['images'][anchor_rows],
                        targets=data['targets'][anchor_rows], homography=labels['homography'], cp25_rows=anchor_rows)
    metadata = dict(recording=name, split='CP25 trajectory test recording', native_frames=[int(labels['frames'][i]) for i in anchors],
                    replay_start_frame=int(labels['frames'][first]), replay_end_frame=int(labels['frames'][end]),
                    segment_distances_m=np.diff(arc[np.r_[anchors, end]]).tolist(), max_camera_join_error_ns=max(join_errors),
                    selection='Illustrative previously evaluated recording; first five retained planning views with spacing3m+-0.1m. No per-frame model-error selection.',
                    motion='Actual recorded camera/pose replay, retimed by recorded path arc to assumed1m/s; not closed-loop driving or a counterfactual camera simulation.',
                    visibility='Fork-free main-route replay. Known static calibration and approximate offline poses supply overlays only.',
                    source_pose_sha256=hashlib.sha256((SOURCE/f'results/{name}.npz').read_bytes()).hexdigest(),
                    source_preparation_sha256=hashlib.sha256((EXPERIMENT/'preparation.json').read_bytes()).hexdigest(),
                    original_weights_and_experiments_unchanged=True)
    (ROOT/'replay.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2), flush=True)
