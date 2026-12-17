"""Prepare CP25 main-loop samples, including visible forks but no branch driving."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/home/william/backups/ava-audit-20261214/vayro-all-bc-trajectory-v1')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''): digest.update(chunk)
    return digest.hexdigest()


def main_route_samples(labels, center):
    poses = labels['poses']
    delta = np.diff(center, axis=0)
    length = np.linalg.norm(delta, axis=-1)
    arc = np.r_[0., np.cumsum(length)]
    offset = poses[:, None, :2]-center[None, :-1]
    fraction = np.clip(np.sum(offset*delta, axis=-1)/length**2, 0, 1)
    error = np.linalg.norm(offset-fraction[..., None]*delta, axis=-1)
    near = error.argmin(1)
    distance = error[np.arange(len(poses)), near]
    cosine = np.sum(delta[near]*np.c_[np.cos(poses[:, 2]), np.sin(poses[:, 2])], axis=-1)/length[near]
    start = arc[near]+fraction[np.arange(len(poses)), near]*length[near]
    direction = np.where(cosine > 0, 1, -1)
    actual_arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=-1))]
    ends = np.searchsorted(actual_arc, actual_arc+3.)
    begins = np.searchsorted(actual_arc, actual_arc-.5)
    current = labels['coarse_position_supported'] & (distance < .30) & (abs(cosine) > .90)
    current &= labels['frames'] % 3 == 0
    branch = labels['route_is_fork'] | labels['branch_provisional']
    horizon_ok = np.zeros(len(poses), bool)
    branch_in_window = np.zeros(len(poses), bool)
    for i, end in enumerate(ends):
        stop = min(end+1, len(poses))
        branch_in_window[i] = branch[begins[i]:stop].any()
        if end >= len(poses): continue
        horizon = slice(i, end+1)
        elapsed = (labels['timestamps_ns'][end]-labels['timestamps_ns'][i])/1e9
        gaps = np.diff(labels['timestamps_ns'][horizon])/1e9
        horizon_ok[i] = (not branch_in_window[i] and not labels['kinematic_suspect'][horizon].any()
                        and np.all(distance[horizon] < .30) and np.all(cosine[horizon]*direction[i] > .90)
                        and labels['coarse_position_supported'][horizon].mean() >= .80
                        and elapsed <= 12 and np.all((gaps > 0) & (gaps <= .5)))
    keep = current & horizon_ok
    targets = []
    for i in np.flatnonzero(keep):
        s = (start[i]+direction[i]*np.arange(1, 31)*.1) % arc[-1]
        world = np.stack([np.interp(s, arc, center[:, a]) for a in range(2)], axis=-1)
        c, si = np.cos(poses[i, 2]), np.sin(poses[i, 2])
        targets.append((world-poses[i, :2])@np.array([[c, -si], [si, c]]))
    return dict(keep=keep, current=current, horizon_ok=horizon_ok, branch_in_window=branch_in_window,
                targets=np.asarray(targets, np.float32), distance=distance, direction=direction, ends=ends)


if __name__ == '__main__':
    protocol = json.loads((ROOT/'protocol.json').read_text())
    assignments = json.loads((SOURCE/'map_assignments.json').read_text())
    bags = {b['canonical_recording']: b for b in json.loads((SOURCE/'labels-by-bag.json').read_text()) if '/cp25/' in b['raw_bag']}
    original_hashes = {h['path']: h for h in json.loads((SOURCE/'raw-source-hashes.json').read_text())}
    center = np.load(SOURCE/'inputs/cp25-map.npz')['center']
    center = center[np.r_[True, np.linalg.norm(np.diff(center, axis=0), axis=-1) > 1e-10]]
    center = np.vstack([center, center[:1]])  # Close the original1.2mm endpoint gap explicitly.
    reference = np.asarray(json.loads((ROOT.parent/'rectification.json').read_text())['reference_homography'])
    values = {k: [] for k in ['images', 'previews', 'targets', 'recording', 'split', 'frames', 'timestamps_ns', 'poses', 'homography', 'direction', 'map_id', 'source_image_sha256', 'future_end_frame']}
    report = []
    (ROOT/'exclusions').mkdir(exist_ok=True)
    for split, names in protocol['cp25_groups'].items():
        for name in names:
            path = SOURCE/f'results/{name}.npz'
            labels = np.load(path)
            assert str(labels['map_id']) in ['cp25', 'cp25_fork_v2']
            selection = main_route_samples(labels, center)
            wanted = {int(labels['frames'][i]): (i, target) for i, target in zip(np.flatnonzero(selection['keep']), selection['targets'])}
            bag = Path(bags[name]['raw_bag'])
            assert bag.stat().st_size == original_hashes[str(bag)]['bytes']
            assert sha(bag) == original_hashes[str(bag)]['sha256']
            h = labels['homography']
            canonical_to_source = np.diag([.5, .5, 1.])@np.linalg.inv(h)@reference
            validity = cv2.warpPerspective(np.ones((180, 320), np.uint8), canonical_to_source, (640, 360), flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)[173:260]
            count, max_join_error = 0, 0
            with bag.open('rb') as stream:
                reader = make_reader(stream, decoder_factories=[DecoderFactory()])
                for frame, (_, _, _, image) in enumerate(reader.iter_decoded_messages(topics=['/camera/camera/color/image_raw'])):
                    if frame not in wanted: continue
                    i, target = wanted[frame]
                    stamp = int(image.header.stamp.sec)*10**9+int(image.header.stamp.nanosec)
                    join_error = abs(stamp-int(labels['timestamps_ns'][i]))
                    assert join_error <= 2000, (name, frame, join_error)
                    max_join_error = max(max_join_error, join_error)
                    raw = np.frombuffer(image.data, np.uint8).reshape(image.height, image.step)[:, :image.width*3].reshape(image.height, image.width, 3)
                    if image.encoding == 'bgr8': raw = raw[..., ::-1]
                    else: assert image.encoding == 'rgb8'
                    preview = np.asarray(Image.fromarray(raw).resize((320, 180)))
                    canonical = cv2.warpPerspective(preview, canonical_to_source, (640, 360), flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
                    cropped = np.asarray(Image.fromarray(canonical).crop((0, 173, 640, 260)).convert('L').resize((200, 66), Image.Resampling.BILINEAR))[..., None]
                    row = dict(images=cropped, previews=preview, targets=target, recording=name, split=split, frames=frame,
                               timestamps_ns=stamp, poses=labels['poses'][i], homography=h, direction=selection['direction'][i],
                               map_id=str(labels['map_id']), source_image_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                               future_end_frame=int(labels['frames'][selection['ends'][i]]))
                    for k, v in row.items(): values[k].append(v)
                    count += 1
            assert count == len(wanted), (name, count, len(wanted))
            np.savez_compressed(ROOT/f'exclusions/{name}.npz', frames=labels['frames'], **{k: selection[k] for k in ['keep', 'current', 'horizon_ok', 'branch_in_window', 'ends']})
            receipt = dict(recording=name, split=split, rows=len(labels['frames']), current_candidates=int(selection['current'].sum()), accepted=count,
                           fork_present=assignments[name]['fork_present'], source_fork_rows=int(labels['route_is_fork'].sum()),
                           branch_rows_with_leadin=int(selection['branch_in_window'].sum()), source_pose_sha256=sha(path),
                           bag=str(bag), bag_sha256=original_hashes[str(bag)]['sha256'], max_camera_join_error_ns=max_join_error,
                           canonical_crop_source_coverage=float(validity.mean()), assignment_evidence=assignments[name])
            report.append(receipt)
            print(json.dumps(receipt), flush=True)
    data = {k: np.asarray(v) for k, v in values.items()}
    for split in protocol['cp25_groups']:
        selected = data['split'] == split
        assert not set(data['source_image_sha256'][selected]) & set(data['source_image_sha256'][~selected])
    assert len(set(zip(data['recording'].tolist(), data['frames'].tolist()))) == len(data['images'])
    np.savez_compressed(ROOT/'cp25.npz', **data)
    (ROOT/'preparation.json').write_text(json.dumps(dict(records=report, protocol_sha256=sha(ROOT/'protocol.json'),
        cp25_map_sha256=sha(SOURCE/'inputs/cp25-map.npz'), source_label_assignments_sha256=sha(SOURCE/'map_assignments.json'),
        reference_calibration_sha256=sha(ROOT.parent/'rectification.json'), split_image_hashes_disjoint=True,
        original_label_eligibility_unchanged=True, data_sha256=sha(ROOT/'cp25.npz')), indent=2))
    print('Saved', len(data['images']), 'CP25 samples', flush=True)
