"""Export frozen Keras weights and reference predictions; no training."""
import hashlib
import json
from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parents[1]
MODEL = EXPERIMENT / 'mixed_cp26_cp25'

if __name__ == '__main__':
    tf.config.set_visible_devices([], 'GPU')
    encoder = tf.keras.models.load_model(MODEL / 'encoder.keras')
    head = tf.keras.models.load_model(MODEL / 'runs/learnedcrop_flow/head.keras')
    arrays, architecture = {}, {}
    for prefix, model in [('encoder', encoder), ('head', head)]:
        architecture[prefix] = []
        for layer in model.layers:
            if not layer.weights:
                continue
            name = f'{prefix}_{len(architecture[prefix])}'
            arrays[name + '_w'], arrays[name + '_b'] = layer.get_weights()
            architecture[prefix].append(dict(name=name, type=type(layer).__name__, config=layer.get_config()))
    norm = np.load(MODEL / 'features_learnedcrop.npz')
    basis = np.load(MODEL / 'trajectory_basis.npz')
    arrays.update(feature_mean=norm['mean'], feature_scale=norm['scale'],
                  basis=basis['basis'], path_mean=basis['mean'], path_scale=basis['scale'])
    np.savez(ROOT / 'weights.npz', **arrays)
    (ROOT / 'architecture.json').write_text(json.dumps(architecture, indent=2))
    data = np.load(EXPERIMENT / 'cp25.npz')
    test = np.flatnonzero(data['split'] == 'test')
    rows = test[np.linspace(0, len(test)-1, 64).astype(int)]
    images = data['images'][rows].astype(np.float32)/255.
    noise = np.random.default_rng(2026).normal(size=(64, 8)).astype(np.float32)
    features = (encoder(images, training=False)-norm['mean'])/norm['scale']
    reference = dict(images=images, noise=noise, dataset_rows=rows)
    for steps in [1, 2, 5, 10, 20]:
        state = tf.constant(noise)
        for i in range(steps):
            t = tf.fill((len(images), 1), i/steps)
            state = state + head([features, state, t], training=False)/steps
        reference[f'paths_{steps}'] = tf.reshape((state*basis['scale'])@basis['basis']+basis['mean'], (-1, 30, 2)).numpy()
    np.savez(ROOT / 'reference.npz', **reference)
    files = ['encoder.keras', 'runs/learnedcrop_flow/head.keras', 'trajectory_basis.npz', 'features_learnedcrop.npz']
    provenance = dict(tensorflow=tf.__version__, source={f:hashlib.sha256((MODEL/f).read_bytes()).hexdigest() for f in files},
                      scope='Exact raw mixed CP26/CP25 predictor; no presentation centering or map correction.')
    (ROOT / 'source.json').write_text(json.dumps(provenance, indent=2))
    print('Saved weights and 64 held-out TensorFlow reference predictions for each step count.')
