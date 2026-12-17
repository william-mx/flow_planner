"""Scientific invariants: coordinates, spatial sampling, grouping and collision geometry."""
from pathlib import Path
import json
import numpy as np
from data import collision_flags, resample_path, synthetic_dataset, vehicle_coordinates

root = Path(__file__).resolve().parent
# Facing map +y: one metre forward in map y, one metre left in map -x.
pose = np.array([4., 7., np.pi/2])
np.testing.assert_allclose(vehicle_coordinates(np.array([[4., 8.], [3., 7.]]), pose), [[1., 0.], [0., 1.]], atol=1e-12)
straight = resample_path(np.array([[0., 0.], [2., 0.], [2., 0.], [4., 0.]]))
np.testing.assert_allclose(straight[:, 0], np.arange(1, 31)*.1)
np.testing.assert_allclose(np.linalg.norm(np.diff(np.r_[[[0., 0.]], straight], axis=0), axis=1), .1)
data = synthetic_dataset()
assert not collision_flags(data["targets"], data["obstacles"]).any(), "Known valid left/right demonstrations must be collision-free."
assert collision_flags(data["targets"].mean(axis=1, keepdims=True), data["obstacles"]).all()
# A coarse segment crosses the obstacle even when neither endpoint is inside it.
assert collision_flags(np.array([[[[2., 0.]]]]), np.array([[1., 0., .1]])).item()
assert all(len(set(data["scene_id"][data["split"]==s]) & set(data["scene_id"][data["split"]!=s]))==0 for s in ["train", "val", "test"])
report = dict(vehicle_frame_rotation=True, distance_sampling=True, zero_length_segments_removed=True,
              synthetic_truth_collision_free=True, averaged_truth_collides=True, continuous_segment_collision=True, synthetic_groups_disjoint=True)
if (root / "datasets/real.npz").exists():
    real = np.load(root / "datasets/real.npz")
    assert real["targets"].shape[1:] == (30, 2)
    assert np.isfinite(real["targets"]).all()
    for split in ["train", "val", "test"]:
        assert not set(real["recording"][real["split"]==split]) & set(real["recording"][real["split"]!=split])
    assert len(set(zip(real["recording"].tolist(), real["frames"].tolist()))) == len(real["frames"])
    # Arc sampling is exact on the source polyline; Euclidean chord length can be slightly shorter in curves.
    chord = np.linalg.norm(np.diff(real["targets"], axis=1), axis=-1)
    assert chord.max()<.10001 and chord.min()>.095
    report.update(real_recordings_disjoint=True, real_native_joins_unique=True, real_targets_finite=True,
                  real_adjacent_chord_min_max_m=[float(chord.min()), float(chord.max())])
(root / "verification.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
