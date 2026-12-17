"""Frozen transfer versus matched continued CP26 and mixed CP26/CP25 training."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT))
from run import fit_head, generate, path_metrics


def load_data():
    original = np.load(PARENT/'student_demo/data.npz')
    cp25 = np.load(ROOT/'cp25.npz')
    keys = ['images', 'targets', 'recording', 'split', 'frames']
    data = {k: np.concatenate([original[k], cp25[k]]) for k in keys}
    data['family'] = np.r_[np.repeat('cp26', len(original['images'])), np.repeat('cp25', len(cp25['images']))]
    return data


def train_condition(data, condition):
    tf.keras.utils.set_random_seed(61)
    out = ROOT/condition
    out.mkdir(exist_ok=True)
    split = data['split'].astype('<U6')
    if condition == 'continued_cp26':
        split[(split == 'train') & (data['family'] == 'cp25')] = 'unused'
    tr, va = split == 'train', split == 'val'
    norm = np.load(PARENT/'rectified/trajectory_basis.npz')
    mean, basis, scale = norm['mean'], norm['basis'], norm['scale']
    z = ((data['targets'].reshape(-1, 60)-mean)@basis.T/scale).astype(np.float32)
    images = data['images'].astype(np.float32)/255.
    parent = PARENT/'rectified/encoder_crop/teacher.keras'
    teacher = tf.keras.models.load_model(parent)
    encoder = Model(teacher.input, teacher.layers[-2].output)
    original_encoder = tf.keras.models.load_model(PARENT/'rectified/encoder_crop/encoder.keras')
    for a, b in zip(encoder.get_weights(), original_encoder.get_weights()): np.testing.assert_array_equal(a, b)
    teacher.trainable = True
    optimizer = tf.keras.optimizers.AdamW(tf.keras.optimizers.schedules.CosineDecay(3e-4, 10000, alpha=.03), weight_decay=1e-4, clipnorm=5.)
    xtrain, ytrain = tf.constant(images[tr]), tf.constant(z[tr])
    xval = tf.constant(images[va])
    rng = tf.random.Generator.from_seed(61)

    @tf.function
    def update():
        rows = rng.uniform((64,), maxval=len(xtrain), dtype=tf.int32)
        x = tf.gather(xtrain, rows)
        x = tf.clip_by_value(x*rng.uniform((64, 1, 1, 1), .85, 1.15)+rng.uniform((64, 1, 1, 1), -.04, .04), 0., 1.)
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square((teacher(x, training=True)-tf.gather(ytrain, rows))*scale))
        optimizer.apply_gradients(zip(tape.gradient(loss, teacher.trainable_variables), teacher.trainable_variables))
        return loss

    best, history = np.inf, []
    start = time.perf_counter()
    for step in range(10001):
        loss = None if step == 0 else float(update())
        if step % 250: continue
        prediction = np.concatenate([teacher(xval[i:i+128], training=False).numpy() for i in range(0, len(xval), 128)])
        decoded = ((prediction*scale)@basis+mean).reshape(-1, 30, 2)
        error = np.linalg.norm(decoded-data['targets'][va], axis=-1).mean(-1)
        ade = float(error.mean())
        row = dict(step=step, loss=loss, val_ADE_m=ade, seconds=time.perf_counter()-start,
                   val_by_family={f: float(error[data['family'][va] == f].mean()) for f in ['cp25', 'cp26']})
        history.append(row)
        if ade < best:
            best = ade
            teacher.save(out/'teacher.keras')
            encoder.save(out/'encoder.keras')
        print(condition, json.dumps(row), flush=True)
    (out/'encoder_history.json').write_text(json.dumps(history, indent=2))
    encoder = tf.keras.models.load_model(out/'encoder.keras')
    features = np.concatenate([encoder(images[i:i+128], training=False).numpy() for i in range(0, len(images), 128)])
    fmean, fscale = features[tr].mean(0), np.maximum(features[tr].std(0), .05)
    features = (features-fmean)/fscale
    np.savez_compressed(out/'features_learnedcrop.npz', features=features, mean=fmean, scale=fscale)
    shutil.copy2(PARENT/'rectified/trajectory_basis.npz', out/'trajectory_basis.npz')
    config = dict(condition=condition, encoder_updates=10000, head_updates=20000, encoder_seed=61, head_seed=51,
                  parent_teacher_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
                  parent_encoder_sha256=hashlib.sha256((PARENT/'rectified/encoder_crop/encoder.keras').read_bytes()).hexdigest(),
                  training_recordings=sorted(set(data['recording'][tr])), validation_recordings=sorted(set(data['recording'][va])),
                  best_encoder_validation_ADE_m=best, encoder_seconds=time.perf_counter()-start,
                  selection='Identical pooled CP26+CP25 validation set in both conditions; no test selection.')
    (out/'encoder_config.json').write_text(json.dumps(config, indent=2))
    for method in ['regression', 'flow']:
        fit_head(features, z, data['targets'], split, basis, mean, scale, 'learnedcrop_'+method,
                 method, seed=51, iterations=20000, output_root=out)


def evaluate_conditions(data):
    # Do not evaluate test before BOTH fixed training conditions are finished.
    for condition in ['continued_cp26', 'mixed_cp26_cp25']:
        for method in ['regression', 'flow']:
            assert (ROOT/condition/f'runs/learnedcrop_{method}/config.json').exists()
    selection = {}
    for condition in ['frozen_cp26', 'continued_cp26', 'mixed_cp26_cp25']:
        root = PARENT/'rectified' if condition == 'frozen_cp26' else ROOT/condition
        selection[condition] = {method: hashlib.sha256((root/f'runs/learnedcrop_{method}/head.keras').read_bytes()).hexdigest() for method in ['regression', 'flow']}
    (ROOT/'evaluation_selection.json').write_text(json.dumps(selection, indent=2))
    norm = np.load(PARENT/'rectified/trajectory_basis.npz')
    mean, basis, scale = norm['mean'], norm['basis'], norm['scale']
    report, predictions = {}, {}
    for condition in ['frozen_cp26', 'continued_cp26', 'mixed_cp26_cp25']:
        if condition == 'frozen_cp26':
            root = PARENT/'rectified'
            encoder = tf.keras.models.load_model(root/'encoder_crop/encoder.keras')
            f = np.load(root/'features_learnedcrop.npz')
            images = data['images'].astype(np.float32)/255.
            features = np.concatenate([encoder(images[i:i+128], training=False).numpy() for i in range(0, len(images), 128)])
            features = (features-f['mean'])/f['scale']
        else:
            root = ROOT/condition
            features = np.load(root/'features_learnedcrop.npz')['features']
        report[condition] = {}
        for group, mask in [('cp25_test', (data['family'] == 'cp25') & (data['split'] == 'test')),
                            ('cp26_test', (data['family'] == 'cp26') & (data['split'] == 'test')),
                            ('cp26_additional', (data['family'] == 'cp26') & (data['split'] == 'fresh'))]:
            rows = np.flatnonzero(mask)
            predictions[group+'_rows'] = rows
            c = tf.constant(np.repeat(features[rows], 32, axis=0))
            noise = tf.constant(np.random.default_rng(2026).normal(size=(len(c), 8)).astype(np.float32))
            results = {}
            for method in ['regression', 'flow']:
                head = tf.keras.models.load_model(root/f'runs/learnedcrop_{method}/head.keras')
                for steps in ([1] if method == 'regression' else [1, 2, 5, 10, 20]):
                    code = generate(head, c, noise, method, steps).numpy()
                    paths = ((code*scale)@basis+mean).reshape(len(rows), 32, 30, 2)
                    if method == 'regression': paths = paths[:, :1]
                    error = np.linalg.norm(paths-data['targets'][rows, None], axis=-1)
                    metrics = path_metrics(paths, data['targets'][rows, None])
                    metrics.update(scenes=len(rows), K=paths.shape[1], ADE_first_1m_m=float(error[..., :10].mean()),
                                   ADE_p95_over_scenes_m=float(np.percentile(error.mean((1, 2)), 95)),
                                   error_by_distance_m=error.mean((0, 1)).tolist(),
                                   by_recording={name: dict(scenes=int((data['recording'][rows] == name).sum()), mean_ADE_m=float(error[data['recording'][rows] == name].mean())) for name in sorted(set(data['recording'][rows]))})
                    metrics['macro_ADE_over_recordings_m'] = float(np.mean([m['mean_ADE_m'] for m in metrics['by_recording'].values()]))
                    key = method+(f'_{steps}_steps' if method == 'flow' else '')
                    results[key] = metrics
                    predictions[f'{condition}_{group}_{key}'] = paths
                    print(condition, group, key, metrics['mean_ADE_m'], flush=True)
            report[condition][group] = results
    (ROOT/'metrics.json').write_text(json.dumps(report, indent=2))
    np.savez_compressed(ROOT/'predictions.npz', **predictions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['train', 'evaluate'])
    args = parser.parse_args()
    for gpu in tf.config.list_physical_devices('GPU'): tf.config.experimental.set_memory_growth(gpu, True)
    data = load_data()
    if args.stage == 'train':
        for condition in ['continued_cp26', 'mixed_cp26_cp25']: train_condition(data, condition)
    else:
        evaluate_conditions(data)
