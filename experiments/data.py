"""Metric path operations and a genuinely ambiguous left/right teaching dataset."""
import numpy as np

DISTANCE_M = np.arange(1, 31, dtype=np.float64) * .1


def resample_path(points, distance=DISTANCE_M):
    """Sample by cumulative arc length, not by x or by recorded time."""
    points = np.asarray(points, np.float64)
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-10]]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    assert arc[-1] >= distance[-1], "A complete 3 m horizon is required."
    return np.stack([np.interp(distance, arc, points[:, axis]) for axis in range(2)], axis=-1)


def vehicle_coordinates(world_points, pose):
    """Rear axle reference; x forward, y left, yaw positive counterclockwise."""
    delta = world_points - pose[:2]
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return delta @ np.array([[c, -s], [s, c]])


def synthetic_dataset(scenes=1600, seed=12):
    """Both labels have EXACTLY the same condition. Split by scene, never by label."""
    rng = np.random.default_rng(seed)
    obstacles = np.stack([rng.uniform(1.25, 1.55, scenes), rng.uniform(-.06, .06, scenes), rng.uniform(.16, .23, scenes)], axis=1)
    targets = []
    for forward, left, radius in obstacles:
        x = np.linspace(0, 3.8, 1600)
        # A smooth bump starts at the vehicle and clears the inflated obstacle on either side.
        envelope = np.exp(-((x - forward) / .70) ** 4)
        envelope *= 1 - np.exp(-(x / .18) ** 2)
        pair = []
        for side in [-1, 1]:
            y = (left + side * (radius + .28)) * envelope
            pair.append(resample_path(np.stack([x, y], axis=1)))
        targets.append(pair)
    targets = np.asarray(targets, np.float32)
    condition = (obstacles / [3., .5, .3]).astype(np.float32)
    order = rng.permutation(scenes)
    split = np.full(scenes, "test", dtype="U5")
    split[order[:int(.75 * scenes)]] = "train"
    split[order[int(.75 * scenes):int(.875 * scenes)]] = "val"
    return dict(condition=condition, targets=targets, obstacles=obstacles.astype(np.float32), split=split, scene_id=np.arange(scenes))


def collision_flags(paths, obstacles, vehicle_radius=.10):
    """Continuous segment/disc collision, inflated by a 10 cm vehicle radius.

    paths: [scene,sample,30,2], obstacles: [scene,3] = forward,left,radius.
    The rear-axle origin is included in the first segment. This is a toy circular footprint.
    """
    origin = np.zeros((*paths.shape[:-2], 1, 2))
    path = np.concatenate([origin, paths], axis=-2)
    start, delta = path[..., :-1, :], np.diff(path, axis=-2)
    offset = obstacles[:, None, None, :2] - start
    fraction = np.clip(np.sum(offset * delta, axis=-1) / np.maximum(np.sum(delta ** 2, axis=-1), 1e-12), 0, 1)
    closest = start + fraction[..., None] * delta
    distance = np.linalg.norm(closest - obstacles[:, None, None, :2], axis=-1)
    return (distance < obstacles[:, None, 2:3] + vehicle_radius).any(axis=-1)
