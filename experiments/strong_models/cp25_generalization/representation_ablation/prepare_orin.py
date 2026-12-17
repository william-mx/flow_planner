"""Export seed-51 weights and 64 TensorFlow references for each representation."""
import json
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import tensorflow as tf
from run_ablation import ROOT, CP, PARENT, DIMS, sha

tf.config.set_visible_devices([], 'GPU')
encoder = tf.keras.models.load_model(PARENT/'encoder.keras')
features = np.load(PARENT/'features_learnedcrop.npz')
reference = np.load(CP/'performance/orin_mxck0031/reference.npz')
images = reference['images']
condition = (encoder(images,training=False)-features['mean'])/features['scale']
offset = len(np.load(CP.parent/'student_demo/data.npz')['images'])
cached = features['features'][offset+reference['dataset_rows']]
cache_difference = float(np.max(np.abs(condition.numpy()-cached)))
source_images = np.load(CP/'cp25.npz')['images'][reference['dataset_rows']].astype(np.float32)/255.
np.testing.assert_array_equal(images,source_images)
cache_check = dict(images=64,input_pixels='exactly equal',max_normalized_feature_difference=cache_difference,
                   note='Cached features were extracted on GPU; export reference runs on CPU. Record decoded path effect rather than assume byte equivalence.',path_effect={})
noise60 = np.random.default_rng(2026).normal(size=(64,60)).astype(np.float32)
for dim in DIMS:
    folder = ROOT/'orin'/f'flow_{dim}'
    folder.mkdir(parents=True,exist_ok=True)
    head_path = ROOT/f'flow_{dim}/runs/seed_51/head.keras'
    head = tf.keras.models.load_model(head_path)
    norm = np.load(ROOT/f'flow_{dim}/decoder.npz')
    weights, architecture = {}, {}
    for prefix, model in [('encoder',encoder),('head',head)]:
        architecture[prefix] = []
        for layer in model.layers:
            if not layer.weights: continue
            name = f'{prefix}_{len(architecture[prefix])}'
            weights[name+'_w'],weights[name+'_b'] = layer.get_weights()
            architecture[prefix].append(dict(name=name,type=type(layer).__name__,config=layer.get_config()))
    weights.update(feature_mean=features['mean'],feature_scale=features['scale'],basis=norm['basis'],path_mean=norm['mean'],path_scale=norm['scale'])
    np.savez(folder/'weights.npz',**weights)
    (folder/'architecture.json').write_text(json.dumps(architecture,indent=2))
    noise = noise60[:,:dim]
    state = tf.constant(noise)
    for i in range(20): state = state + head([condition,state,tf.fill((64,1),i/20)],training=False)/20
    paths = ((state*norm['scale'])@norm['basis']+norm['mean']).numpy().reshape(64,30,2)
    cached_state = tf.constant(noise)
    for i in range(20): cached_state += head([tf.constant(cached),cached_state,tf.fill((64,1),i/20)],training=False)/20
    cached_paths = ((cached_state*norm['scale'])@norm['basis']+norm['mean']).numpy().reshape(64,30,2)
    difference = np.linalg.norm(paths-cached_paths,axis=-1)
    cache_check['path_effect'][str(dim)] = dict(mean_waypoint_difference_m=float(difference.mean()),max_waypoint_difference_m=float(difference.max()))
    np.savez(folder/'reference.npz',images=images,noise=noise,paths_20=paths)
    (folder/'source.json').write_text(json.dumps(dict(dimensions=dim,training_seed=51,steps=20,
        encoder_sha256=sha(PARENT/'encoder.keras'),head_sha256=sha(head_path),decoder_sha256=sha(ROOT/f'flow_{dim}/decoder.npz')),indent=2))
    print('Exported Flow-',dim,flush=True)
(ROOT/'feature_cache_check.json').write_text(json.dumps(cache_check,indent=2))
