"""Held-out evaluation. All generated paths are measured RAW, without smoothing."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from data import collision_flags
from models import euler_sample

STEPS = [1, 2, 5, 10, 20]


def path_metrics(prediction, truth):
    """prediction [N,K,30,2], truth [N,M,30,2]; distances in metres.

    Synthetic M=2: distance to closest known valid alternative.
    Real M=1: distance to the single selected map-centreline target.
    """
    distance = np.linalg.norm(prediction[:, :, None] - truth[:, None], axis=-1)
    ade = distance.mean(axis=-1).min(axis=-1)
    fde = distance[..., -1].min(axis=-1)
    # 10 cm / 1 m/s = 0.1 seconds between waypoints.
    acceleration = np.diff(prediction, n=2, axis=-2) / .1**2
    segment_length = np.linalg.norm(np.diff(prediction, axis=-2), axis=-1)
    return dict(mean_ADE_m=float(ade.mean()), minADE_K_m=float(ade.min(axis=1).mean()), mean_FDE_m=float(fde.mean()),
        acceleration_RMS_m_s2=float(np.sqrt((acceleration**2).sum(axis=-1).mean())),
        spacing_MAE_m=float(abs(segment_length-.1).mean()),
        diversity_m=float(np.linalg.norm(prediction[:, ::2] - prediction[:, 1::2], axis=-1).mean()) if prediction.shape[1] > 1 else 0.)


def measure_latency(head, condition, steps=None, encoder=None, samples=1):
    """Warm batch-one GPU inference, host synchronization included; I/O excluded."""
    condition = tf.constant(condition[:1], tf.float32)

    @tf.function
    def infer(c):
        if encoder is not None:
            c = encoder(c, training=False)
        if steps is None:
            return head(c, training=False)
        c = tf.repeat(c, samples, axis=0)
        noise = tf.random.stateless_normal((samples, 60), [13, 51])
        return euler_sample(head, c, noise, steps)[0]

    for _ in range(10):
        infer(condition).numpy()
    milliseconds = []
    for _ in range(100):
        start = time.perf_counter()
        infer(condition).numpy()
        milliseconds.append((time.perf_counter()-start)*1000)
    return dict(median_ms=float(np.median(milliseconds)), p95_ms=float(np.percentile(milliseconds, 95)),
        samples=samples, iterations=100, ten_Hz_compute_budget=bool(np.percentile(milliseconds, 95)<100))


def draw_paths(ax, paths, obstacle=None, truth=None, title=""):
    if truth is not None:
        for path in truth:
            ax.plot(path[:, 0], path[:, 1], "--", color="0.45", lw=2, alpha=.65)
    for i, path in enumerate(paths):
        color = "#1676bd" if path[len(path)//2, 1] >= 0 else "#db8a13"
        ax.plot(path[:, 0], path[:, 1], color=color, alpha=.5, lw=1.2)
    if obstacle is not None:
        ax.add_patch(plt.Circle(obstacle[:2], obstacle[2]+.1, color="crimson", alpha=.13))
        ax.add_patch(plt.Circle(obstacle[:2], obstacle[2], color="crimson", alpha=.8))
    ax.plot(0, 0, "ko", ms=5)
    ax.set(xlim=(-.15, 3.2), ylim=(-1.05, 1.05), xlabel="forward [m]", ylabel="left [m]", title=title)
    ax.set_aspect("equal")
    ax.grid(alpha=.2)


def evaluate(root, experiment):
    root = Path(root)
    out = root / "results" / experiment
    data = np.load(root / f"datasets/{experiment}.npz")
    norm = np.load(out / "normalization.npz")
    mean, scale = norm["mean"], norm["scale"]
    test = data["split"] == "test"
    synthetic = experiment == "synthetic"
    # Fixed evaluation cap chosen without looking at outcomes. 32 independent noise samples per scene.
    test_rows = np.flatnonzero(test)
    rows = test_rows[np.linspace(0, len(test_rows)-1, min(200, len(test_rows))).astype(int)]
    truth = data["targets"][rows]
    if not synthetic:
        truth = truth[:, None]
    c = data["condition"][rows] if synthetic else data["images"][rows].astype(np.float32)/255.
    noise = np.random.default_rng(2026).normal(size=(len(rows)*32, 60)).astype(np.float32)
    comparisons = [("regression", False), ("flow", True)] if synthetic else [
        ("parent", False), ("frozen_regression", False), ("frozen_flow", True), ("joint_regression", False), ("joint_flow", True)]
    report, predictions = {}, {}
    for name, flow in comparisons:
        head = tf.keras.models.load_model(out / name / "head.keras")
        encoder = None
        if not synthetic:
            encoder_path = out / (name if name in ["parent", "joint_regression", "joint_flow"] else "parent") / "encoder.keras"
            encoder = tf.keras.models.load_model(encoder_path)
        features = c if encoder is None else np.concatenate([encoder(c[i:i+128], training=False).numpy() for i in range(0, len(c), 128)])
        settings = STEPS if flow else [None]
        for steps in settings:
            key = name if steps is None else f"{name}_{steps}_steps"
            if flow:
                condition = np.repeat(features, 32, axis=0)
                generated = euler_sample(head, condition, noise, steps)[0].numpy()
                paths = (generated*scale+mean).reshape(len(rows), 32, 30, 2)
            else:
                generated = head(features, training=False).numpy()
                paths = (generated*scale+mean).reshape(len(rows), 1, 30, 2)
            metrics = path_metrics(paths, truth)
            if synthetic:
                obstacle = data["obstacles"][rows]
                metrics["collision_rate"] = float(collision_flags(paths, obstacle).mean())
                nearest_x = np.argmin(abs(paths[..., 0]-obstacle[:, None, None, 0]), axis=-1)
                lateral = np.take_along_axis(paths[..., 1], nearest_x[..., None], axis=-1)[..., 0]-obstacle[:, None, 1]
                metrics["left_fraction"] = float((lateral>0).mean())
                safe = ~collision_flags(paths, obstacle)
                metrics["both_safe_modes_covered_K"] = float(((safe & (lateral>0)).any(axis=1) & (safe & (lateral<0)).any(axis=1)).mean())
            else:
                metrics["collision_rate"] = None  # Image boxes are not metric obstacle footprints.
            metrics["latency_one_sample"] = measure_latency(head, c, steps, encoder)
            if flow:
                metrics["latency_32_samples"] = measure_latency(head, c, steps, encoder, samples=32)
            metrics["K"] = paths.shape[1]
            report[key] = metrics
            predictions[key] = paths
            print(key, json.dumps(metrics), flush=True)
        if name == ("flow" if synthetic else "joint_flow"):
            cc = np.repeat(features[:1], 12, axis=0)
            _, history = euler_sample(head, cc, noise[:12], 20)
            history = (history.numpy()*scale+mean).reshape(21, 12, 30, 2)
            np.savez_compressed(out / "progression.npz", history=history, test_row=rows[0])
    report["evaluation"] = dict(scenes=len(rows), seed=2026, samples_per_flow_scene=32, raw_paths=True,
        smoothing="None", latency="RTX 4090, batch-one observation, warmed tf.function, RNG and encoder included, .numpy synchronization; excludes camera I/O, decode, resize and control.",
        real_error_interpretation="Distance to the single map-centreline pseudo-label, not evidence that other trajectories are invalid.",
        synthetic_collision="Continuous line-segment intersection with obstacle disc inflated by 0.10 m toy vehicle radius.")
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(out / "predictions.npz", rows=rows, **predictions)
    fig, axes = plt.subplots(1, 5, figsize=(18, 4), constrained_layout=True)
    for ax, step in zip(axes, [0, 1, 5, 10, 20]):
        draw_paths(ax, history[step], data["obstacles"][rows[0]] if synthetic else None, truth[0], f"Flow time {step/20:g} ({step}/20)")
        if step == 0:
            ax.set(ylim=(-2, 2), xlim=(-1, 4))
    fig.savefig(out / "progression.png", dpi=160)
    plt.close(fig)
    if synthetic:
        fig, axes = plt.subplots(3, 4, figsize=(16, 10), constrained_layout=True)
        for row, scene in enumerate([0, len(rows)//2, len(rows)-1]):
            for col, key in enumerate(["regression", "flow_1_steps", "flow_5_steps", "flow_20_steps"]):
                draw_paths(axes[row, col], predictions[key][scene], data["obstacles"][rows[scene]], truth[scene], key.replace("_", " "))
        fig.suptitle("Identical obstacle observation, two valid targets: MSE versus conditional flow matching")
        fig.savefig(out / "comparison.png", dpi=170)
        plt.close(fig)
    else:
        fig, axes = plt.subplots(4, 3, figsize=(14, 14), constrained_layout=True)
        # Examples span both held-out recordings and a range of target curvature.
        selection = np.linspace(0, len(rows)-1, 4).astype(int)
        for i, scene in enumerate(selection):
            raw = data["previews"][rows[scene]]
            axes[i, 0].imshow(raw)
            axes[i, 0].set_title(f"{data['recording'][rows[scene]]} frame {data['frames'][rows[scene]]}")
            axes[i, 0].axis("off")
            draw_paths(axes[i, 1], predictions["joint_regression"][scene], truth=truth[scene], title="PilotNet MSE")
            draw_paths(axes[i, 2], predictions["joint_flow_20_steps"][scene], truth=truth[scene], title="PilotNet + flow: 32 seeds, 20 steps")
            for ax in axes[i, 1:]:
                ax.set(xlim=(-1, 3.2), ylim=(-3, 3))
        fig.savefig(out / "comparison.png", dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for name, _ in comparisons:
        h = json.loads((out / name / "history.json").read_text())
        ax = axes[int("flow" in name)]
        ax.plot([a["step"] for a in h], [a["val_loss"] for a in h], label=name)
    for ax, title in zip(axes, ["Trajectory MSE (normalized coordinates)", "Velocity MSE (normalized coordinates)"]):
        ax.set(title=title, xlabel="Training updates", ylabel="Validation loss", yscale="log")
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(out / "training_curves.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for name, flow in comparisons:
        if not flow:
            continue
        entries = [report[f"{name}_{s}_steps"] for s in STEPS]
        for ax, field in zip(axes, ["mean_ADE_m", "acceleration_RMS_m_s2", "latency_one_sample"]):
            values = [e[field] if field != "latency_one_sample" else e[field]["p95_ms"] for e in entries]
            ax.plot(STEPS, values, "o-", label=name)
    for ax, title in zip(axes, ["Mean ADE [m]", "Acceleration RMS [m/s²]", "p95 inference [ms]"]):
        ax.set(xlabel="Euler steps", title=title, xticks=STEPS)
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(out / "step_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["synthetic", "real"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    evaluate(args.root, args.experiment)
