"""Read existing MXcarkit bags/poses/maps; write ONLY this experiment's derivatives.

MCAP readers are preparation-only dependencies. Colab training uses the saved NPZ.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

from data import DISTANCE_M, vehicle_coordinates


def prepare_real(source, bags, out):
    out.mkdir(parents=True, exist_ok=True)
    groups = {"train": ["bc_left_cp26_1", "bc_right_cp26_1", "bc_left_cp26_5", "bc_right_cp26_5"],
              "val": ["bc_left_cp26_2", "bc_right_cp26_2"], "test": ["bc_left_cp26_3", "bc_right_cp26_3"]}
    map_path = source / "inputs/cp26-map.npz"
    all_center = np.load(map_path)["center"]
    # Source center contains disconnected routes. Only the established closed OUTER loop is used.
    end = int(np.flatnonzero(np.linalg.norm(np.diff(all_center, axis=0), axis=1) > .05)[0]+1)
    assert end == 2375
    center = all_center[:end]
    center = center[np.r_[True, np.linalg.norm(np.diff(center, axis=0), axis=1)>1e-10]]
    assert np.linalg.norm(center[0]-center[-1]) < 1e-8
    delta = np.diff(center, axis=0)
    length = np.linalg.norm(delta, axis=1)
    arc = np.r_[0., np.cumsum(length)]
    products = {k: [] for k in ["images", "previews", "targets", "recording", "split", "frames", "timestamps_ns", "poses", "homography", "center_offset_m", "direction"]}
    reports = []
    for split, names in groups.items():
        for name in names:
            path = source / f"results/{name}.npz"
            z = np.load(path)
            poses = z["poses"]
            offset = poses[:, None, :2]-center[None, :-1]
            fraction = np.clip(np.sum(offset*delta, axis=-1)/length**2, 0, 1)
            error = np.linalg.norm(offset-fraction[..., None]*delta, axis=-1)
            nearest = error.argmin(axis=1)
            distances = error[np.arange(len(poses)), nearest]
            heading = np.sum(delta[nearest]*np.c_[np.cos(poses[:, 2]), np.sin(poses[:, 2])], axis=-1)/length[nearest]
            direction = np.where(heading>0, 1, -1)
            start = arc[nearest]+fraction[np.arange(len(poses)), nearest]*length[nearest]
            # Existing engineering screens are copied, not promoted to certified training eligibility.
            keep = z["coarse_position_supported"] & (distances<.30) & (abs(heading)>.90)
            # Keep every third native frame (~5 Hz); all members of a recording retain its split.
            keep &= z["frames"] % 3 == 0
            wanted = {int(z["frames"][i]): i for i in np.flatnonzero(keep)}
            accepted = []
            receipt_errors, stamp_errors = [], []
            bag_path = bags / f"{name}.mcap"
            with bag_path.open("rb") as stream:
                reader = make_reader(stream, decoder_factories=[DecoderFactory()])
                topic = "/camera/camera/color/image_raw"
                for frame, (_, channel, message, image) in enumerate(reader.iter_decoded_messages(topics=[topic])):
                    if frame not in wanted:
                        continue
                    row = wanted[frame]
                    stamp = int(image.header.stamp.sec)*10**9+int(image.header.stamp.nanosec)
                    stamp_error = abs(stamp-int(z["timestamps_ns"][row]))
                    receipt_error = abs(message.log_time-int(round(z["receipts"][row]*1e9)))
                    # Historical products preserve float-quantized nanoseconds. Never join by nearest row.
                    assert stamp_error <= 2000 and receipt_error <= 10000, (name, frame, stamp_error, receipt_error)
                    raw = np.frombuffer(image.data, np.uint8).reshape(image.height, image.step)[:, :image.width*3].reshape(image.height, image.width, 3)
                    assert image.encoding in ["rgb8", "bgr8"]
                    if image.encoding == "bgr8":
                        raw = raw[..., ::-1]
                    rgb = Image.fromarray(raw)
                    # Exactly the same input is used for both architectures; no flips or target mixing.
                    crop = rgb.crop((0, 160, 640, 270)).convert("L").resize((200, 66), Image.Resampling.BILINEAR)
                    target_arc = (start[row]+direction[row]*DISTANCE_M) % arc[-1]
                    world = np.stack([np.interp(target_arc, arc, center[:, a]) for a in range(2)], axis=-1)
                    local = vehicle_coordinates(world, poses[row]).astype(np.float32)
                    values = dict(images=np.asarray(crop)[..., None], previews=np.asarray(rgb.resize((320, 180))), targets=local,
                        recording=name, split=split, frames=frame, timestamps_ns=z["timestamps_ns"][row], poses=poses[row],
                        homography=z["homography"], center_offset_m=distances[row], direction=direction[row])
                    for key, value in values.items():
                        products[key].append(value)
                    accepted.append(row)
                    receipt_errors.append(receipt_error)
                    stamp_errors.append(stamp_error)
            assert len(accepted) == len(wanted)
            reports.append(dict(recording=name, split=split, accepted=len(accepted), source_pose_rows=len(poses),
                pose_file=str(path), pose_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bag=str(bag_path),
                bag_sha256=hashlib.sha256(bag_path.read_bytes()).hexdigest(),
                max_receipt_join_error_ns=max(receipt_errors), max_acquisition_join_error_ns=max(stamp_errors)))
            print(reports[-1], flush=True)
    products = {key: np.asarray(value) for key, value in products.items()}
    assert not (set(products["recording"][products["split"]=="train"]) & set(products["recording"][products["split"]!="train"]))
    np.savez_compressed(out / "real.npz", **products)
    report = dict(recordings=reports, groups=groups, map_file=str(map_path), map_sha256=hashlib.sha256(map_path.read_bytes()).hexdigest(),
        map_route_rows=[0, end], closed_loop_length_m=float(arc[-1]), distance_m=DISTANCE_M.tolist(), assumed_speed_m_s=1.,
        coordinates="Approximate rear axle, x forward/y left. Nearest point on fixed closed outer centreline; preserve actual pose offset.",
        sampling="0.1..3.0 metres measured along the map polyline, wrapping the established closed loop. Reverse arc direction when heading is opposite.",
        eligibility="Experimental derivative only. Existing coarse_position_supported screen, center distance <0.30 m, absolute heading cosine >0.90, native frame%3==0. Original global_training_candidate is unchanged and remains false.",
        navigation="No synchronized navigation command found in these CP26 sources; omitted. Recording name and target geometry are NEVER model inputs.",
        limitations="Offline pseudo-labels with unverified absolute pose/map/calibration accuracy. Recording split prevents frame leakage, but the same physical layout is shared across splits. Not generalization to an unseen map. No metric obstacle truth.",
        image_preprocessing="RGB native640x360 -> crop x0:640,y160:270 -> grayscale -> bilinear200x66 -> /255. No augmentation in this initial matched pilot.")
    (out / "real_manifest.json").write_text(json.dumps(report, indent=2))
    # Six deterministic examples across all recordings: image overlay AND vehicle-frame ground target.
    rows = np.linspace(0, len(products["images"])-1, 6).astype(int)
    fig, axes = plt.subplots(6, 2, figsize=(12, 19), constrained_layout=True)
    for axes_row, row in zip(axes, rows):
        target = products["targets"][row]
        homogeneous = np.c_[target, np.ones(30)] @ np.linalg.inv(products["homography"][row]).T
        uv = homogeneous[:, :2]/homogeneous[:, 2:]
        valid = (target[:, 0]>.3) & (uv[:, 0]>=0) & (uv[:, 0]<640) & (uv[:, 1]>=160) & (uv[:, 1]<270)
        axes_row[0].imshow(products["previews"][row])
        for segment in np.split(np.flatnonzero(valid), np.flatnonzero(np.diff(np.flatnonzero(valid))>1)+1):
            axes_row[0].plot(uv[segment, 0]/2, uv[segment, 1]/2, "o-", color="lime", ms=3, lw=2)
        axes_row[0].axhline(80, color="yellow", ls=":")
        axes_row[0].axhline(135, color="yellow", ls=":")
        axes_row[0].set_title(f"{products['recording'][row]} / {products['split'][row]} / frame {products['frames'][row]}")
        axes_row[0].axis("off")
        axes_row[1].plot(target[:, 0], target[:, 1], "o-", ms=3, color="forestgreen")
        axes_row[1].plot(0, 0, "ko")
        axes_row[1].set(xlim=(-1, 3.2), ylim=(-3, 3), xlabel="forward [m]", ylabel="left [m]", title="30 waypoints / 3 m arc horizon")
        axes_row[1].set_aspect("equal")
        axes_row[1].grid(alpha=.25)
    fig.suptitle("Prepared camera/centreline pairs. Overlay is geometric and does not model object occlusion.")
    fig.savefig(out / "prepared_pairs.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("/home/william/backups/ava-audit-20261214/vayro-all-bc-trajectory-v1"))
    parser.add_argument("--bags", type=Path, default=Path("/tmp/vayro-bag-audit/recordings/cp26"))
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "datasets")
    args = parser.parse_args()
    prepare_real(args.source, args.bags, args.out)
