"""Dataset-free tests for geometry, explicit integration and the published model."""
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/strong_models"))
from data import collision_flags, resample_path, synthetic_dataset, vehicle_coordinates
from models import euler_sample
from run import build_head, generate
from examples.predict import load_bundle, predict_trajectories

ABLATION = ROOT / "experiments/strong_models/cp25_generalization/representation_ablation"


class GeometryTests(unittest.TestCase):
    def test_vehicle_coordinates_and_yaw(self):
        # A vehicle facing north: north is forward, west is left.
        pose = np.array([4., 7., np.pi / 2])
        world = np.array([[4., 8.], [3., 7.], [4., 7.]])
        np.testing.assert_allclose(vehicle_coordinates(world, pose), [[1., 0.], [0., 1.], [0., 0.]], atol=1e-12)

    def test_arc_resampling_handles_duplicates_and_turns(self):
        path = resample_path([[0., 0.], [0., 0.], [1.5, 0.], [1.5, 2.]])
        self.assertEqual(path.shape, (30, 2))
        np.testing.assert_allclose(path[14], [1.5, 0.], atol=1e-12)
        np.testing.assert_allclose(path[-1], [1.5, 1.5], atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(np.diff(np.vstack([[0., 0.], path]), axis=0), axis=1), .1)

    def test_short_horizon_is_rejected(self):
        with self.assertRaises(AssertionError):
            resample_path([[0., 0.], [2., 0.]])

    def test_collision_checks_segments_not_only_waypoints(self):
        # The obstacle lies between two collision-free endpoints.
        paths = np.array([[[[1., 0.], [2., 0.]]]])
        self.assertTrue(collision_flags(paths, np.array([[.5, 0., .05]]))[0, 0])
        self.assertFalse(collision_flags(paths, np.array([[.5, 1., .05]]))[0, 0])

    def test_synthetic_alternatives_clear_obstacle_but_mean_collides(self):
        data = synthetic_dataset(scenes=128, seed=12)
        self.assertFalse(collision_flags(data["targets"], data["obstacles"]).any())
        self.assertTrue(collision_flags(data["targets"].mean(axis=1, keepdims=True), data["obstacles"]).all())
        self.assertEqual(set(data["split"]), {"train", "val", "test"})
        self.assertEqual(len(np.unique(data["scene_id"])), 128)
        self.assertEqual(data["condition"].shape, (128, 3))


class FlowTests(unittest.TestCase):
    def test_euler_integrates_constant_velocity_over_unit_time(self):
        def constant_velocity(inputs, training=False):
            return tf.ones_like(inputs[1]) * 2.
        noise = np.ones((3, 60), np.float32)
        for steps in [1, 2, 5, 10, 20]:
            final, history = euler_sample(constant_velocity, np.zeros((3, 4)), noise, steps)
            np.testing.assert_allclose(final, 3., atol=3e-6)
            self.assertEqual(tuple(history.shape), (steps + 1, 3, 60))
            np.testing.assert_array_equal(history[0], noise)

    def test_all_requested_flow_dimensions(self):
        for dim in [60, 16, 8, 4]:
            model = build_head(64, dim, "flow")
            result = model([tf.zeros((2, 64)), tf.zeros((2, dim)), tf.zeros((2, 1))])
            self.assertEqual(tuple(result.shape), (2, dim))
            self.assertEqual([layer.units for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)], [128, 128, 128, dim])

    def test_decoder_nesting_and_direct_xy_identity(self):
        with np.load(ROOT / "models/current/trajectory_basis.npz") as original:
            for dim in [60, 16, 8, 4]:
                with np.load(ABLATION / f"flow_{dim}/decoder.npz") as decoder:
                    np.testing.assert_allclose(decoder["basis"] @ decoder["basis"].T, np.eye(dim), atol=1e-5)
                    if dim == 60:
                        np.testing.assert_array_equal(decoder["basis"], np.eye(60))
                    else:
                        np.testing.assert_array_equal(decoder["basis"][:min(dim, 8)], original["basis"][:min(dim, 8)])

    def test_recording_split_and_validation_selection(self):
        protocol = json.loads((ABLATION / "protocol.json").read_text())
        splits = protocol["recording_splits"]
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            self.assertFalse(set(splits[a]) & set(splits[b]))
        selection = json.loads((ABLATION / "selection_before_evaluation.json").read_text())
        for name, row in selection.items():
            dim, seed = name.split("_")[1], name.split("_")[-1]
            history = json.loads((ABLATION / f"flow_{dim}/runs/seed_{seed}/history.json").read_text())
            self.assertEqual(min(check["mean_ADE_m"] for check in history), row["config"]["validation_mean_ADE_m"])


class PackagedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_bundle()

    def test_model_bundle_integrity(self):
        manifest = json.loads((ROOT / "models/current/provenance.json").read_text())
        for item in manifest["artifacts"]:
            self.assertEqual(hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest(), item["sha256"])

    def test_portable_example_matches_original_sampler(self):
        # Artificial pixels test numerical parity, not road-prediction quality.
        images = np.random.default_rng(7).uniform(size=(2, 66, 200, 1)).astype(np.float32)
        paths, progression = predict_trajectories(self.bundle, images, samples=3, steps=5, seed=12)
        encoder, head, stats, decoder = self.bundle
        features = (encoder(images, training=False) - stats["mean"]) / stats["scale"]
        condition = tf.repeat(features, 3, axis=0)
        noise = np.random.default_rng(12).standard_normal((6, 8)).astype(np.float32)
        latent = generate(head, condition, tf.constant(noise), "flow", steps=5).numpy()
        expected = ((latent * decoder["scale"]) @ decoder["basis"] + decoder["mean"]).reshape(2, 3, 30, 2)
        np.testing.assert_allclose(paths, expected, atol=1e-6)
        self.assertEqual(progression.shape, (6, 2, 3, 30, 2))
        self.assertTrue(np.isfinite(progression).all())

    def test_seeds_are_reproducible_and_change_samples(self):
        images = np.zeros((1, 66, 200, 1), np.float32)
        first, _ = predict_trajectories(self.bundle, images, samples=2, steps=5, seed=12)
        repeated, _ = predict_trajectories(self.bundle, images, samples=2, steps=5, seed=12)
        changed, _ = predict_trajectories(self.bundle, images, samples=2, steps=5, seed=13)
        np.testing.assert_array_equal(first, repeated)
        self.assertGreater(float(np.max(np.abs(first - changed))), 1e-6)


if __name__ == "__main__":
    unittest.main()
