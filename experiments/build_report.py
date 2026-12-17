"""Draw saved held-out predictions and export measured tables, without rerunning inference."""
import csv
import io
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def draw(ax, paths, truth, title, obstacle=None):
    for path in truth:
        ax.plot(path[:, 0], path[:, 1], "--", color=".4", lw=2)
    for path in paths:
        color = "#1676bd" if path[15, 1]>=0 else "#db8a13"
        ax.plot(path[:, 0], path[:, 1], color=color, alpha=.5, lw=1.3)
    if obstacle is not None:
        ax.add_patch(plt.Circle(obstacle[:2], obstacle[2]+.1, color="crimson", alpha=.13))
        ax.add_patch(plt.Circle(obstacle[:2], obstacle[2], color="crimson", alpha=.8))
    ax.plot(0, 0, "ko", ms=5)
    ax.set(title=title, xlabel="forward [m]", ylabel="left [m]", aspect="equal")
    ax.grid(alpha=.2)


def build_report():
    out = ROOT / "results"
    synthetic = np.load(ROOT / "datasets/synthetic.npz")
    sp = np.load(out / "synthetic/predictions.npz")
    row = sp["rows"][0]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, key, title in zip(axes, ["regression", "flow_1_steps", "flow_20_steps"],
            ["MSE: averages through obstacle", "Flow: 1 step", "Flow: 20 steps / 32 seeds"]):
        draw(ax, sp[key][0], synthetic["targets"][row], title, synthetic["obstacles"][row])
        ax.set(xlim=(-.1,3.2), ylim=(-.85,.85))
    fig.savefig(out / "teaching_example.png", dpi=160)
    plt.close(fig)
    data = np.load(ROOT / "datasets/real.npz")
    rp = np.load(out / "real/predictions.npz")
    fig, axes = plt.subplots(4, 5, figsize=(20, 14), constrained_layout=True)
    for r, scene in enumerate(np.linspace(0, len(rp["rows"])-1, 4).astype(int)):
        row = rp["rows"][scene]
        axes[r,0].imshow(data["previews"][row])
        axes[r,0].set_title(f"{data['recording'][row]}\nframe {data['frames'][row]}")
        axes[r,0].axis("off")
        for ax, key, title in zip(axes[r,1:], ["frozen_regression", "frozen_flow_20_steps", "joint_regression", "joint_flow_20_steps"],
                ["Frozen: MSE", "Frozen: flow / 32 seeds", "Joint: MSE", "Joint: flow / 32 seeds"]):
            draw(ax, rp[key][scene], data["targets"][row:row+1], title)
            ax.set(xlim=(-1,3.2), ylim=(-3,3))
    fig.suptitle("Held-out recordings: grey dashed line = selected centreline pseudo-label. Flow uses 20 Euler steps.")
    fig.savefig(out / "real/frozen_and_joint.png", dpi=140)
    plt.close(fig)
    # Animate the SAME random trajectories, rather than drawing new noise in each frame.
    history = np.load(out / "synthetic/progression.npz")["history"]
    scene = int(np.load(out / "synthetic/progression.npz")["test_row"])
    frames = []
    for step, paths in enumerate(history):
        fig, ax = plt.subplots(figsize=(7,4), constrained_layout=True)
        draw(ax, paths, synthetic["targets"][scene], f"Flow time {step/20:.2f} | {step}/20 Euler updates", synthetic["obstacles"][scene])
        ax.set(xlim=(-1,4), ylim=(-1.5,1.5))
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=100)
        buffer.seek(0)
        frames.append(Image.open(buffer).convert("RGB"))
        plt.close(fig)
    frames[0].save(out / "synthetic/generation.gif", save_all=True, append_images=frames[1:], duration=[500]+[130]*19+[1700], loop=0)
    fields = ["experiment", "model", "K", "mean_ADE_m", "minADE_K_m", "mean_FDE_m", "acceleration_RMS_m_s2", "spacing_MAE_m", "diversity_m", "collision_rate", "p95_one_sample_ms", "training_seconds"]
    with (out / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for experiment in ["synthetic", "real"]:
            report = json.loads((out / experiment / "metrics.json").read_text())
            for name, metrics in report.items():
                if name == "evaluation":
                    continue
                model_name = name.rsplit("_",2)[0] if name.endswith("_steps") else name
                training = json.loads((out / experiment / model_name / "training.json").read_text())
                row = {field:metrics[field] for field in fields[2:10]}
                writer.writerow(dict(experiment=experiment, model=name, **row,
                    p95_one_sample_ms=metrics["latency_one_sample"]["p95_ms"], training_seconds=training["training_seconds"]))
    print("Wrote teaching figure, frozen/joint comparison, generation GIF and metrics.csv")


if __name__ == "__main__":
    build_report()
