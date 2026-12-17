"""Measure the trajectory effect of ARM preprocessing and crop-only warping."""
import json
import cv2
import numpy as np
from benchmark_orin import ROOT, Predictor, preprocess

cv2.setNumThreads(1)
model = Predictor(ROOT/'flow_20.fp16.engine')
camera = np.load(ROOT/'camera_frames.npz')
transform = camera['transform']
crop_transform = transform@np.array([[1.,0.,0.],[0.,1.,173.],[0.,0.,1.]])
rng = np.random.default_rng(2028)
errors = {'platform': [], 'crop_only': []}
for raw, reference in zip(camera['raw'], camera['preprocessed']):
    full = preprocess(raw, transform)
    cropped = preprocess(raw, crop_transform, crop_only=True)
    reference = reference[None].astype(np.float32)/255.
    for _ in range(4):
        noise = rng.standard_normal((1,8), dtype=np.float32)
        original_path = model.predict(full, noise)
        for label, image in [('platform', reference), ('crop_only', cropped)]:
            errors[label].append(np.linalg.norm(model.predict(image, noise)-original_path, axis=-1))
result = {'images': 64, 'seeds_per_image': 4, 'steps': 20, 'precision': 'fp16'}
for label, values in errors.items():
    values = np.asarray(values)
    result[label] = {'mean_waypoint_difference_m': float(values.mean()),
                     'max_waypoint_difference_m': float(values.max())}
(ROOT/'preprocessing_path_check.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
