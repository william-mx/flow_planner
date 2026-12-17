"""Explicit GradientTape training; run synthetic first, then real-camera experiments."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf

from data import synthetic_dataset
from models import flow_head, pilotnet_encoder, regression_head


def train_head(head, condition, targets, val_condition, val_targets, out, iterations, flow=False, encoder=None, learning_rate=1e-3, seed=41):
    """The only difference in the two losses is construction of a flow sample.

    With an encoder, condition holds images and gradients update BOTH networks.
    Otherwise it holds cached features (or synthetic obstacle coordinates).
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(seed)
    rng = tf.random.Generator.from_seed(seed)
    condition, targets = tf.constant(condition), tf.constant(targets)
    val_condition, val_targets = tf.constant(val_condition), tf.constant(val_targets)
    # Fixed validation corruption makes checkpoint selection comparable over time.
    val_noise = tf.random.stateless_normal(tf.shape(val_targets), [8, seed])
    val_t = tf.random.stateless_uniform((len(val_targets), 1), [9, seed])
    schedule = tf.keras.optimizers.schedules.CosineDecay(learning_rate, iterations, alpha=.15)
    optimizer = tf.keras.optimizers.Adam(schedule, clipnorm=5.)
    variables = head.trainable_variables + ([] if encoder is None else encoder.trainable_variables)

    @tf.function
    def update():
        indices = rng.uniform((128,), maxval=len(targets), dtype=tf.int32)
        x1 = tf.gather(targets, indices)
        c = tf.gather(condition, indices)
        with tf.GradientTape() as tape:
            if encoder is not None:
                c = encoder(c, training=True)
            if flow:
                x0 = rng.normal(tf.shape(x1))
                t = rng.uniform((tf.shape(x1)[0], 1))
                xt = (1 - t) * x0 + t * x1
                target_velocity = x1 - x0
                predicted_velocity = head([c, xt, t], training=True)
                loss = tf.reduce_mean(tf.square(predicted_velocity - target_velocity))
            else:
                predicted_trajectory = head(c, training=True)
                loss = tf.reduce_mean(tf.square(predicted_trajectory - x1))
        gradients = tape.gradient(loss, variables)
        optimizer.apply_gradients(zip(gradients, variables))
        return loss

    @tf.function
    def validate(c, x1, x0, t):
        if encoder is not None:
            c = encoder(c, training=False)
        if flow:
            prediction = head([c, (1 - t) * x0 + t * x1, t], training=False)
            return tf.reduce_mean(tf.square(prediction - (x1 - x0)), axis=1)
        return tf.reduce_mean(tf.square(head(c, training=False) - x1), axis=1)

    history, best = [], np.inf
    start = time.perf_counter()
    running = []
    for step in range(1, iterations + 1):
        running.append(float(update()))
        if step == 1 or step % 250 == 0 or step == iterations:
            losses = []
            for first in range(0, len(val_targets), 128):
                sl = slice(first, first + 128)
                losses.extend(validate(val_condition[sl], val_targets[sl], val_noise[sl], val_t[sl]).numpy())
            val_loss = float(np.mean(losses))
            row = dict(step=step, train_loss=float(np.mean(running)), val_loss=val_loss, elapsed_s=time.perf_counter()-start)
            history.append(row)
            running = []
            if val_loss < best:
                best = val_loss
                head.save(out / "head.keras")
                if encoder is not None:
                    encoder.save(out / "encoder.keras")
            print(out.name, json.dumps(row), flush=True)
            (out / "history.json").write_text(json.dumps(history, indent=2))
    head = tf.keras.models.load_model(out / "head.keras")
    if encoder is not None:
        encoder = tf.keras.models.load_model(out / "encoder.keras")
    (out / "training.json").write_text(json.dumps(dict(iterations=iterations, best_val_loss=best, training_seconds=time.perf_counter()-start,
        seed=seed, batch_size=128, initial_learning_rate=learning_rate, flow=flow, joint_encoder=encoder is not None,
        parameters=head.count_params(), encoder_parameters=0 if encoder is None else encoder.count_params()), indent=2))
    return head, encoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["synthetic", "real"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root
    (root / "datasets").mkdir(exist_ok=True)
    tf.keras.utils.set_random_seed(41)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    if args.experiment == "synthetic":
        data = synthetic_dataset()
        np.savez_compressed(root / "datasets/synthetic.npz", **data)
        train, val = data["split"] == "train", data["split"] == "val"
        c = np.repeat(data["condition"], 2, axis=0)
        paths = data["targets"].reshape(-1, 60)
        mean = paths[np.repeat(train, 2)].mean(axis=0)
        scale = np.float32(.5)
        target = (paths - mean) / scale
        tr, va = np.repeat(train, 2), np.repeat(val, 2)
        out = root / "results/synthetic"
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "normalization.npz", mean=mean, scale=scale)
        train_head(regression_head(3), c[tr], target[tr], c[va], target[va], out / "regression", 2500)
        train_head(flow_head(3), c[tr], target[tr], c[va], target[va], out / "flow", 12000, flow=True)
    else:
        data = np.load(root / "datasets/real.npz")
        train, val = data["split"] == "train", data["split"] == "val"
        images = data["images"].astype(np.float32) / 255.
        paths = data["targets"].reshape(-1, 60)
        mean = paths[train].mean(axis=0)
        scale = np.float32(.5)
        targets = (paths - mean) / scale
        out = root / "results/real"
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "normalization.npz", mean=mean, scale=scale)
        encoder = pilotnet_encoder()
        # No compatible saved PilotNet checkpoint was found. This is a NEW train-only warm-up.
        parent_head, encoder = train_head(regression_head(10), images[train], targets[train], images[val], targets[val],
            out / "parent", 3000, encoder=encoder, learning_rate=5e-4)
        parent_hash = hashlib.sha256((out / "parent/encoder.keras").read_bytes()).hexdigest()
        lineage = dict(parent_encoder_sha256=parent_hash, purpose="New PilotNet centreline warm-up; not a recovered steering checkpoint",
            training_recordings=sorted(set(data["recording"][train].tolist())), validation_recordings=sorted(set(data["recording"][val].tolist())),
            held_out_test_recordings=sorted(set(data["recording"][data["split"]=="test"].tolist())),
            data_sha256=hashlib.sha256((root / "datasets/real.npz").read_bytes()).hexdigest(),
            validation_use="Checkpoint selection only; no gradient updates. Test not used during training.", navigation="Unavailable: no inferred command from future route.")
        (out / "lineage.json").write_text(json.dumps(lineage, indent=2))
        features = np.concatenate([encoder(images[i:i+128], training=False).numpy() for i in range(0, len(images), 128)])
        # Both frozen comparisons use exactly the same parent features and no dropout augmentation.
        base, _ = train_head(regression_head(10), features[train], targets[train], features[val], targets[val], out / "frozen_regression", 2500)
        flow, _ = train_head(flow_head(10), features[train], targets[train], features[val], targets[val], out / "frozen_flow", 10000, flow=True)
        for name, head, is_flow in [("joint_regression", base, False), ("joint_flow", flow, True)]:
            # Reload the SAME parent before each fine-tune; never transfer from the other comparison.
            encoder = tf.keras.models.load_model(out / "parent/encoder.keras")
            train_head(head, images[train], targets[train], images[val], targets[val], out / name,
                2500 if not is_flow else 4000, flow=is_flow, encoder=encoder, learning_rate=1e-4)
    (root / "results/environment.json").write_text(json.dumps(dict(tensorflow=tf.__version__, gpu=[d.name for d in tf.config.list_physical_devices("GPU")]), indent=2))


if __name__ == "__main__":
    main()
