"""Save the actual20 Euler states of the trained conditional flow, with fixed seeds."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parents[1]
sys.path.insert(0, str(EXPERIMENT.parent))
from run import generate


if __name__ == '__main__':
    for gpu in tf.config.list_physical_devices('GPU'): tf.config.experimental.set_memory_growth(gpu, True)
    data = np.load(ROOT/'planning_images.npz')
    model_root = EXPERIMENT/'mixed_cp26_cp25'
    encoder = tf.keras.models.load_model(model_root/'encoder.keras')
    head_path = model_root/'runs/learnedcrop_flow/head.keras'
    head = tf.keras.models.load_model(head_path)
    selected = json.loads((EXPERIMENT/'evaluation_selection.json').read_text())['mixed_cp26_cp25']['flow']
    assert hashlib.sha256(head_path.read_bytes()).hexdigest() == selected
    feature_norm = np.load(model_root/'features_learnedcrop.npz')
    basis = np.load(model_root/'trajectory_basis.npz')
    features = encoder(data['plan_images'].astype(np.float32)/255., training=False).numpy()
    features = (features-feature_norm['mean'])/feature_norm['scale']
    condition = tf.constant(np.repeat(features, 6, axis=0))
    initial = tf.constant(np.random.default_rng(2026).normal(size=(len(condition), 8)).astype(np.float32))
    state = initial
    latent = [state.numpy()]
    for step in range(20):
        t = tf.fill((len(condition), 1), tf.cast(step/20, tf.float32))
        velocity = head([condition, state, t], training=False)
        state = state+velocity/20
        latent.append(state.numpy())
    # Check that animation endpoints equal ordinary inference with the same noise.
    ordinary = generate(head, condition, initial, 'flow', 20).numpy()
    np.testing.assert_allclose(state.numpy(), ordinary, atol=1e-6)
    latent = np.stack(latent)
    paths = ((latent*basis['scale'])@basis['basis']+basis['mean']).reshape(21, len(features), 6, 30, 2)
    paths = np.swapaxes(paths, 0, 1)
    np.savez_compressed(ROOT/'flow_states.npz', paths=paths, latent=np.swapaxes(latent.reshape(21, len(features), 6, 8), 0, 1))
    report = dict(head_sha256=selected, encoder_sha256=hashlib.sha256((model_root/'encoder.keras').read_bytes()).hexdigest(),
                  basis_sha256=hashlib.sha256((model_root/'trajectory_basis.npz').read_bytes()).hexdigest(),
                  generator='Conditional velocity flow matching,20 explicit Euler steps,8D PCA coefficients ->30 waypoints.',
                  seed=2026, samples_per_view=6, highlighted_sample=0, endpoint_matches_ordinary_inference=True,
                  network_inputs='Calibrated grayscale camera image,Gaussian coefficient noise,flow time. No target,pose or map inputs.',
                  display='These are untouched model states. The slide renderer separately applies the requested map-centred, vehicle-aligned illustration correction.',
                  model_weights_fixed=True, training_performed=False)
    (ROOT/'sampling.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
