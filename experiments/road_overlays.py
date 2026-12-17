"""Project saved held-out predictions onto their exact native camera images.

No inference, filtering, smoothing, or prediction selection by error is performed.
Only new visualizations are written; the measured run and teaching archive stay intact.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

ROOT = Path(__file__).resolve().parent


def project_path(ax, path, homography, color, linewidth=2, alpha=1., dashed=False):
    # Linear subdivision preserves the raw path; it only locates image clipping boundaries.
    index = np.linspace(0, 29, 30*12)
    points = np.stack([np.interp(index, np.arange(30), path[:, a]) for a in range(2)], axis=1)
    projected = np.c_[points, np.ones(len(points))] @ np.linalg.inv(homography).T
    uv = projected[:, :2]/projected[:, 2:]
    valid = np.isfinite(uv).all(axis=1) & (points[:, 0]>.35)
    # Conservative floor window excludes the horizon, hood and image edges.
    valid &= (uv[:, 0]>=10) & (uv[:, 0]<630) & (uv[:, 1]>=173) & (uv[:, 1]<258)
    indices = np.flatnonzero(valid)
    for run in np.split(indices, np.flatnonzero(np.diff(indices)>1)+1):
        if len(run)<2:
            continue
        if alpha==1.:
            ax.plot(uv[run, 0], uv[run, 1], color="black", linewidth=linewidth+1.6, alpha=.7)
        ax.plot(uv[run, 0], uv[run, 1], color=color, linewidth=linewidth, alpha=alpha, linestyle="--" if dashed else "-")
    return int(valid.sum())


def road_overlays():
    data = np.load(ROOT / "datasets/real.npz")
    predictions_path = ROOT / "results/real/predictions.npz"
    predictions = np.load(predictions_path)
    rows = predictions["rows"]
    targets, names = data["targets"][rows], data["recording"][rows]
    frames, homographies = data["frames"], data["homography"]
    # Fixed geometric categories, median candidate in time. No selection using prediction error.
    categories = [
        ("Left curve", (targets[:, -1, 1]>1.4) & (names=="bc_left_cp26_3")),
        ("Straight", (abs(targets[:, -1, 1])<.15) & (targets[:, -1, 0]>2.85)),
        ("Right curve", (targets[:, -1, 1]<-1.4) & (names=="bc_right_cp26_3")),
    ]
    chosen = [(label, np.flatnonzero(mask)[np.count_nonzero(mask)//2]) for label, mask in categories]
    images, source_info = {}, []
    manifest = json.loads((ROOT / "datasets/real_manifest.json").read_text())
    records = {r["recording"]:r for r in manifest["recordings"]}
    for name in sorted(set(names[scene] for _, scene in chosen)):
        wanted = {int(frames[rows[scene]]):int(rows[scene]) for _, scene in chosen if names[scene]==name}
        bag = Path(records[name]["bag"])
        with bag.open("rb") as stream:
            reader = make_reader(stream, decoder_factories=[DecoderFactory()])
            for frame, (_, _, _, image) in enumerate(reader.iter_decoded_messages(topics=["/camera/camera/color/image_raw"])):
                if frame not in wanted:
                    continue
                row = wanted[frame]
                stamp = int(image.header.stamp.sec)*10**9+int(image.header.stamp.nanosec)
                assert abs(stamp-int(data["timestamps_ns"][row])) <= 2000
                raw = np.frombuffer(image.data, np.uint8).reshape(image.height, image.step)[:, :image.width*3].reshape(image.height, image.width, 3)
                assert image.encoding in ["rgb8", "bgr8"]
                images[(name, frame)] = raw.copy() if image.encoding=="rgb8" else raw[..., ::-1].copy()
        source_info.append(dict(recording=str(name), bag=str(bag), sha256=records[name]["bag_sha256"]))
    fig, axes = plt.subplots(3, 2, figsize=(15, 8), constrained_layout=True)
    evidence = []
    for axes_row, (label, scene) in zip(axes, chosen):
        row = rows[scene]
        name, frame = names[scene], int(frames[row])
        regression = predictions["frozen_regression"][scene]
        flow = predictions["frozen_flow_20_steps"][scene, :8]
        for column, ax in enumerate(axes_row):
            ax.imshow(images[(name, frame)])
            if column==0:
                project_path(ax, regression[0], homographies[row], "#00d9ff", linewidth=2.2)
            else:
                for path in flow:
                    project_path(ax, path, homographies[row], "#ff9927", linewidth=1.5, alpha=.72)
            project_path(ax, targets[scene], homographies[row], "#62ff4b", linewidth=2., dashed=True)
            ax.set(xlim=(0,640), ylim=(283,135))
            ax.axis("off")
            model = "PilotNet regression" if column==0 else "PilotNet + flow: 8 fixed seeds, 20 steps"
            ax.set_title(f"{label} | {name}, frame {frame}\n{model}", fontsize=10)
        evidence.append(dict(category=label, recording=str(name), frame=frame, prediction_index=int(scene), data_row=int(row),
            regression_ADE_m=float(np.linalg.norm(regression-targets[scene], axis=-1).mean()),
            shown_flow_mean_ADE_m=float(np.linalg.norm(flow-targets[scene], axis=-1).mean())))
    legend = [Line2D([0],[0],color="#62bb35",lw=3,ls="--",label="Map centreline reference"),
              Line2D([0],[0],color="#00b8dc",lw=3,label="Regression prediction"),
              Line2D([0],[0],color="#ff9927",lw=3,label="Flow predictions")]
    fig.legend(handles=legend, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5,1.04))
    fig.supxlabel("Held-out road images | Visible floor portion of the 3 m paths | Approximate calibration; overlays do not model occlusion", fontsize=10)
    out = ROOT / "results/real"
    fig.savefig(out / "road_overlays.png", dpi=160, bbox_inches="tight")
    fig.savefig(out / "road_overlays.pdf", bbox_inches="tight")
    plt.close(fig)
    receipt = dict(predictions_sha256=hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
        selection="Median candidate in three reference-geometry categories, independent of prediction errors.",
        models=["frozen_regression", "frozen_flow_20_steps"], flow_seed_indices=list(range(8)),
        projection="Inverse per-image flat-ground homography. Raw paths, linearly subdivided then clipped to floor ROI. No brightness mask or smoothing.",
        sources=source_info, examples=evidence)
    (out / "road_overlays.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    road_overlays()
