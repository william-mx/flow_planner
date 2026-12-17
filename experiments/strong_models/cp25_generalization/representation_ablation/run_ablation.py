"""Matched representation comparison; reuse the existing encoder and head trainer."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
CP = ROOT.parent
STRONG = CP.parent
PARENT = CP/'mixed_cp26_cp25'
sys.path.insert(0, str(STRONG))
sys.path.insert(0, str(CP))
from run import fit_head, generate, path_metrics
from run_experiment import load_data

DIMS = [60, 16, 8, 4]
SEEDS = [51, 73, 97]
STEPS = [1, 2, 5, 10, 20]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(data):
    # Keep the existing Flow-8 decoder exactly: CP26 training recordings only.
    paths = data['targets'].reshape(-1, 60)
    fit = (data['split']=='train') & (data['family']=='cp26')
    saved = np.load(PARENT/'trajectory_basis.npz')
    mean = paths[fit].mean(0)
    np.testing.assert_array_equal(mean, saved['mean'])
    _, singular, vectors = np.linalg.svd(paths[fit]-mean, full_matrices=False)
    signs = np.sign((vectors[:8]*saved['basis']).sum(1))
    vectors[:8] *= signs[:, None]
    np.testing.assert_allclose(vectors[:8], saved['basis'], atol=1e-5)
    vectors[:8] = saved['basis']
    records = {split: sorted(set(data['recording'][data['split']==split])) for split in ['train','val','test','fresh']}
    for a, first in records.items():
        for b, second in records.items():
            if a!=b: assert not set(first)&set(second), (a,b)
    joins = list(zip(data['recording'].tolist(), data['frames'].tolist()))
    assert len(joins)==len(set(joins))
    sources = [STRONG/'student_demo/data.npz', CP/'cp25.npz', PARENT/'encoder.keras',
               PARENT/'features_learnedcrop.npz', PARENT/'trajectory_basis.npz',
               PARENT/'runs/learnedcrop_flow/head.keras', STRONG/'run.py', STRONG.parent/'evaluate.py']
    protocol = dict(dimensions=DIMS, training_seeds=SEEDS, frozen_encoder=True, hidden=[128,128,128],
        max_updates=20000, batch_size=128, optimizer='Adam, cosine 1e-3 to 5e-5, clipnorm 5',
        early_stopping='8 stale validation checks, every 1000 updates; minimum generated validation ADE',
        validation_samples=8, validation_steps=20, evaluation_samples=32, evaluation_steps=STEPS,
        primary_steps=20, representation_fit='Original CP26 training rows only, preserving exact current Flow-8 basis/scale',
        flow60='Direct centered XY coordinates, coordinate std floor 0.01 m; identity decoder, no PCA',
        pca_scale_floor=0.05, recording_splits=records,
        split_counts={s:int((data['split']==s).sum()) for s in records},
        source_hashes={str(p.relative_to(STRONG.parent)):sha(p) for p in sources},
        scope='Previously inspected test recordings: exploratory matched comparison, no unseen-map claim.',
        inherited_encoder='Encoder learned via an 8D regression teacher; frozen across all arms. This isolates output-head representation conditional on that encoder.',
        randomization='Same training seed list and trainer; dimension changes RNG consumption and initial layer shapes, so minibatches are not identical between dimensions.',
        evaluation_noise='One 60D Gaussian array per group, shared prefixes across dimensions; fixed independently of training seed.',
        postprocessing='None: no smoothing, centering, map snapping, collision rejection, or sample selection.',
        code_sha256=sha(Path(__file__)))
    (ROOT/'protocol.json').write_text(json.dumps(protocol, indent=2))
    ceilings = {}
    for dim in DIMS:
        out = ROOT/f'flow_{dim}'
        out.mkdir(exist_ok=True)
        basis = np.eye(60, dtype=np.float32) if dim==60 else vectors[:dim]
        coefficients = (paths-mean)@basis.T
        scale = np.maximum(coefficients[fit].std(0), .01 if dim==60 else .05).astype(np.float32)
        if dim!=60: scale[:min(dim,8)] = saved['scale'][:min(dim,8)]
        np.savez(out/'decoder.npz', mean=mean, basis=basis, scale=scale)
        decoded = (coefficients@basis+mean).reshape(-1,30,2)
        ceilings[str(dim)] = {s:path_metrics(decoded[data['split']==s,None], data['targets'][data['split']==s,None]) for s in ['train','val']}
        if dim!=60: ceilings[str(dim)]['train_explained_variance'] = float((singular[:dim]**2).sum()/(singular**2).sum())
    (ROOT/'reconstruction_before_training.json').write_text(json.dumps(ceilings, indent=2))
    print('Prepared train-only representations and pinned protocol', flush=True)


def train(data):
    features = np.load(PARENT/'features_learnedcrop.npz')['features']
    assert len(features)==len(data['targets'])
    for dim in DIMS:
        out = ROOT/f'flow_{dim}'
        norm = np.load(out/'decoder.npz')
        z = ((data['targets'].reshape(-1,60)-norm['mean'])@norm['basis'].T/norm['scale']).astype(np.float32)
        for seed in SEEDS:
            if (out/f'runs/seed_{seed}/config.json').exists(): continue
            fit_head(features, z, data['targets'], data['split'], norm['basis'], norm['mean'], norm['scale'],
                     f'seed_{seed}', 'flow', seed=seed, iterations=20000, output_root=out)


def metrics(paths, truth, recordings):
    result = path_metrics(paths, truth[:,None])
    error = np.linalg.norm(paths-truth[:,None], axis=-1)
    second = np.diff(paths, n=2, axis=-2)
    result.update(ADE_first_1m_m=float(error[...,:10].mean()), ADE_p95_scenes_m=float(np.percentile(error.mean((1,2)),95)),
                  second_difference_RMS_m=float(np.sqrt((second**2).sum(-1).mean())),
                  spatial_second_derivative_RMS_per_m=float(np.sqrt((second**2).sum(-1).mean())/.1**2),
                  error_by_distance_m=error.mean((0,1)).tolist(),
                  by_recording={name:dict(scenes=int((recordings==name).sum()),mean_ADE_m=float(error[recordings==name].mean())) for name in sorted(set(recordings))})
    result['macro_ADE_recordings_m'] = float(np.mean([m['mean_ADE_m'] for m in result['by_recording'].values()]))
    # The inherited helper assumes a driving speed; use explicitly spatial smoothness here.
    result.pop('acceleration_RMS_m_s2')
    return result


def evaluate(data):
    selection = {}
    for dim in DIMS:
        for seed in SEEDS:
            directory = ROOT/f'flow_{dim}/runs/seed_{seed}'
            cfg = json.loads((directory/'config.json').read_text())
            selection[f'flow_{dim}_seed_{seed}'] = dict(head_sha256=sha(directory/'head.keras'), config=cfg)
    (ROOT/'selection_before_evaluation.json').write_text(json.dumps(selection, indent=2))
    features = np.load(PARENT/'features_learnedcrop.npz')['features']
    groups = {name:np.flatnonzero(mask) for name, mask in [
        ('cp25_test', (data['family']=='cp25') & (data['split']=='test')),
        ('cp26_test', (data['family']=='cp26') & (data['split']=='test')),
        ('cp26_additional', data['split']=='fresh')]}
    report, predictions, reconstruction = {}, {}, {}
    for dim in DIMS:
        norm = np.load(ROOT/f'flow_{dim}/decoder.npz')
        basis, mean, scale = norm['basis'], norm['mean'], norm['scale']
        report[str(dim)], reconstruction[str(dim)] = {}, {}
        for group, rows in groups.items():
            true_code = (data['targets'][rows].reshape(-1,60)-mean)@basis.T
            reconstructed = (true_code@basis+mean).reshape(-1,1,30,2)
            reconstruction[str(dim)][group] = metrics(reconstructed, data['targets'][rows], data['recording'][rows])
        for seed in SEEDS:
            head = tf.keras.models.load_model(ROOT/f'flow_{dim}/runs/seed_{seed}/head.keras')
            results = {}
            for group, rows in groups.items():
                conditions = np.repeat(features[rows],32,axis=0)
                noise = np.random.default_rng(2026).normal(size=(len(conditions),60)).astype(np.float32)[:,:dim]
                results[group] = {}
                for steps in STEPS:
                    @tf.function
                    def infer(c, z):
                        code = generate(head, c, z, 'flow', steps)
                        return (code*scale)@basis+mean
                    # Explicit batches keep GPU memory independent of evaluation-set size.
                    decoded = np.concatenate([infer(conditions[i:i+4096],noise[i:i+4096]).numpy() for i in range(0,len(conditions),4096)])
                    paths = decoded.reshape(len(rows),32,30,2)
                    results[group][str(steps)] = metrics(paths, data['targets'][rows], data['recording'][rows])
                    if steps==20:
                        predictions[f'flow_{dim}_seed_{seed}_{group}'] = paths
                        predictions[group+'_rows'] = rows
                print(dim, seed, group, 'ADE', results[group]['20']['mean_ADE_m'], flush=True)
            report[str(dim)][str(seed)] = results
            (ROOT/'metrics.json').write_text(json.dumps(report,indent=2))
    (ROOT/'reconstruction_test.json').write_text(json.dumps(reconstruction,indent=2))
    np.savez_compressed(ROOT/'predictions.npz', **predictions)
    # Recommend a representation using validation only, averaged over the three seeds.
    val = {str(d):float(np.mean([selection[f'flow_{d}_seed_{s}']['config']['validation_mean_ADE_m'] for s in SEEDS])) for d in DIMS}
    (ROOT/'recommendation.json').write_text(json.dumps(dict(validation_ADE_by_dimension=val,
        lowest_validation_ADE_dimension=min(val,key=val.get), selection='Mean best-checkpoint validation ADE over three training seeds'),indent=2))


def benchmark(data):
    encoder = tf.keras.models.load_model(PARENT/'encoder.keras')
    feature_norm = np.load(PARENT/'features_learnedcrop.npz')
    image = tf.constant(data['images'][:1].astype(np.float32)/255.)
    results = {}
    for dim in DIMS:
        head = tf.keras.models.load_model(ROOT/f'flow_{dim}/runs/seed_51/head.keras')
        norm = np.load(ROOT/f'flow_{dim}/decoder.npz')
        results[str(dim)] = {}
        for steps in STEPS:
            @tf.function
            def infer(image, noise):
                c = (encoder(image,training=False)-feature_norm['mean'])/feature_norm['scale']
                code = generate(head,c,noise,'flow',steps)
                return tf.reshape((code*norm['scale'])@norm['basis']+norm['mean'],(1,30,2))
            rng = np.random.default_rng(2026)
            timings = []
            for i in range(550):
                start = time.perf_counter()
                prediction = infer(image,rng.standard_normal((1,dim),dtype=np.float32)).numpy()
                if i>=50: timings.append((time.perf_counter()-start)*1000)
            assert np.isfinite(prediction).all()
            results[str(dim)][str(steps)] = dict(median_ms=float(np.median(timings)),p95_ms=float(np.percentile(timings,95)), n=len(timings),
                head_parameters=head.count_params(),encoder_parameters=encoder.count_params())
            np.save(ROOT/f'latency_flow_{dim}_steps_{steps}.npy',timings)
    (ROOT/'latency_4090.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare','train','evaluate','benchmark'])
    args = parser.parse_args()
    for gpu in tf.config.list_physical_devices('GPU'): tf.config.experimental.set_memory_growth(gpu,True)
    data = load_data()
    {'prepare':prepare,'train':train,'evaluate':evaluate,'benchmark':benchmark}[args.stage](data)
