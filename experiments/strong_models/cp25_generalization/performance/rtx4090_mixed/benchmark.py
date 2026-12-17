"""Measure the exact animated checkpoint without changing the frozen experiments."""
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parents[1]
sys.path.insert(0, str(EXPERIMENT.parent))
from run import generate


if __name__ == '__main__':
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
    assert tf.config.list_physical_devices('GPU')
    model_root = EXPERIMENT/'mixed_cp26_cp25'
    encoder_path = model_root/'encoder.keras'
    head_path = model_root/'runs/learnedcrop_flow/head.keras'
    encoder = tf.keras.models.load_model(encoder_path)
    head = tf.keras.models.load_model(head_path)
    norm = np.load(model_root/'features_learnedcrop.npz')
    basis = np.load(model_root/'trajectory_basis.npz')
    selection = json.loads((EXPERIMENT/'animations/slide_2m/sampling.json').read_text())
    assert hashlib.sha256(encoder_path.read_bytes()).hexdigest() == selection['encoder_sha256']
    assert hashlib.sha256(head_path.read_bytes()).hexdigest() == selection['head_sha256']
    with tf.device('/GPU:0'):
        image = tf.constant(np.load(EXPERIMENT/'animations/slide_2m/planning_images.npz')['plan_images'][:1].astype(np.float32)/255.)
    report = {}
    for steps,samples in [(5,1),(10,1),(20,1),(20,6),(20,32)]:
        def inference(image):
            condition = (encoder(image,training=False)-norm['mean'])/norm['scale']
            condition = tf.repeat(condition,samples,axis=0)
            noise = tf.random.normal((samples,8))
            latent = generate(head,condition,noise,'flow',steps)
            return tf.reshape((latent*basis['scale'])@basis['basis']+basis['mean'],(samples,30,2))
        compiled = tf.function(inference,input_signature=[tf.TensorSpec((1,66,200,1),tf.float32)])
        for _ in range(20): compiled(image).numpy()
        timings = []
        for _ in range(200):
            start = time.perf_counter()
            output = compiled(image).numpy()
            timings.append((time.perf_counter()-start)*1000)
        assert output.shape == (samples,30,2) and np.isfinite(output).all()
        key = f'flow_{steps}_steps_K{samples}'
        report[key] = dict(median_ms=float(np.median(timings)),p95_ms=float(np.percentile(timings,95)))
        print(key,report[key],flush=True)
        if (steps,samples) == (20,1):
            inference(image).numpy()
            eager = []
            for _ in range(10):
                start = time.perf_counter()
                inference(image).numpy()
                eager.append((time.perf_counter()-start)*1000)
            report['python_eager_20_steps_K1'] = dict(median_ms=float(np.median(eager)),p95_ms=float(np.percentile(eager,95)))
            print('python_eager_20_steps_K1',report['python_eager_20_steps_K1'],flush=True)
    # MAC counts omit biases, activations and small elementwise operations.
    encoder_macs = 0
    for layer in encoder.layers:
        if isinstance(layer,tf.keras.layers.Conv2D):
            encoder_macs += int(np.prod(layer.output.shape[1:]))*int(np.prod(layer.kernel_size))*int(layer.input.shape[-1])
        if isinstance(layer,tf.keras.layers.Dense): encoder_macs += int(layer.input.shape[-1])*layer.units
    head_macs = sum(int(layer.input.shape[-1])*layer.units for layer in head.layers if isinstance(layer,tf.keras.layers.Dense))
    report['model'] = dict(encoder_parameters=encoder.count_params(),head_parameters=head.count_params(),
        encoder_macs=encoder_macs,head_macs_per_step_and_sample=head_macs,
        macs_single_image_single_path_20_steps=encoder_macs+20*head_macs,
        encoder_sha256=selection['encoder_sha256'],head_sha256=selection['head_sha256'])
    report['environment'] = dict(tensorflow=tf.__version__,gpu=tf.config.experimental.get_device_details(tf.config.list_physical_devices('GPU')[0]),
        input_dtype='float32',tf32_enabled=tf.config.experimental.tensor_float_32_execution_enabled())
    report['protocol'] = 'Batch-one preprocessed 200x66 grayscale image already on GPU; encoder, feature normalization, fresh noise, integration, PCA decode and output .numpy synchronization included. Compiled: 20 warmups and 200 timed calls. Eager: one warmup, ten timed calls. Camera acquisition/decode/calibration/crop/resize/input transfer and visualisation excluded.'
    report['xavier_nx'] = 'Not benchmarked; configured USB Jetson connection timed out. No NX latency claim is measured by this report.'
    (ROOT/'latency.json').write_text(json.dumps(report,indent=2))
