"""Camera -> image features -> explicit flow integration -> 30 XY waypoints.

Input must already have the training camera calibration and crop applied.
The model predicts distance along the road, not speed or physical time.
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models/current"


def load_bundle(folder=DEFAULT_MODEL):
    """Load once, then reuse the returned models for successive camera images."""
    folder = Path(folder)
    with np.load(folder / "feature_normalization.npz") as normalization:
        feature_stats = {key: normalization[key] for key in normalization.files}
    with np.load(folder / "trajectory_basis.npz") as decoder:
        path_stats = {key: decoder[key] for key in decoder.files}
    return (tf.keras.models.load_model(folder / "encoder.keras", compile=False),
            tf.keras.models.load_model(folder / "head.keras", compile=False), feature_stats, path_stats)


def predict_trajectories(bundle, images, samples=8, steps=20, seed=42):
    """images: [batch,66,200,1] float32 in [0,1]; output: [batch,samples,30,2]."""
    if samples < 1 or steps < 1:
        raise ValueError("samples and steps must be positive")
    encoder, head, feature_stats, decoder = bundle
    images = tf.convert_to_tensor(images, tf.float32)
    tf.debugging.assert_shapes([(images, (None, 66, 200, 1))])
    batch = int(tf.shape(images)[0])

    # Encode each image once; every random sample shares its image features.
    features = (encoder(images, training=False) - feature_stats["mean"]) / feature_stats["scale"]
    condition = tf.repeat(features, samples, axis=0)
    dim = len(decoder["scale"])
    noise = np.random.default_rng(seed).standard_normal((batch * samples, dim)).astype(np.float32)
    state = tf.constant(noise)
    history = [state]

    # Flow time goes from zero to one; it is NOT driving time in seconds.
    for step in range(steps):
        time = tf.fill((batch * samples, 1), tf.cast(step / steps, tf.float32))
        velocity = head([condition, state, time], training=False)
        state = state + velocity / steps
        history.append(state)

    # A fixed linear PCA decoder maps every flow state to vehicle-relative XY.
    states = tf.stack(history).numpy()
    paths = (states * decoder["scale"]) @ decoder["basis"] + decoder["mean"]
    progression = paths.reshape(steps + 1, batch, samples, 30, 2)
    return progression[-1], progression


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Already calibrated 200x66 grayscale PNG")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions.npz"))
    args = parser.parse_args()
    with Image.open(args.image) as image:
        if image.size != (200, 66) or image.mode != "L":
            raise ValueError("Expected a calibrated 200x66 grayscale image. See models/current/README.md.")
        images = np.asarray(image, np.float32)[None, ..., None] / 255.
    paths, progression = predict_trajectories(load_bundle(args.model), images, args.samples, args.steps, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, paths=paths, progression=progression)
    print(f"Saved {paths.shape[1]} trajectories and {len(progression)} flow states to {args.output}")


if __name__ == "__main__":
    main()
