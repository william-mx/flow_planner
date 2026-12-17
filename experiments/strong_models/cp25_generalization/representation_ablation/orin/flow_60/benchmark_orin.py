"""TensorRT benchmark: source parity, synchronous latency and camera preprocessing.

Runs on saved frames only. Does not import ROS or access vehicle devices.
"""
import argparse
import ctypes
import hashlib
import json
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import tensorrt as trt
from cuda.bindings import runtime as cuda

ROOT = Path(__file__).resolve().parent
LOGGER = trt.Logger(trt.Logger.WARNING)


def checked(result):
    assert result[0] == cuda.cudaError_t.cudaSuccess, result[0]
    return result[1] if len(result) == 2 else result[1:]


def preprocess(raw, transform, crop_only=False):
    preview = np.asarray(Image.fromarray(raw).resize((320, 180)))
    canonical = cv2.warpPerspective(preview, transform, (640, 87) if crop_only else (640, 360), flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    cropped = Image.fromarray(canonical)
    if not crop_only:
        cropped = cropped.crop((0, 173, 640, 260))
    cropped = cropped.convert('L').resize((200, 66), Image.Resampling.BILINEAR)
    return np.asarray(cropped, np.float32)[None, ..., None]/255.


def build(onnx, precision):
    target = onnx.with_suffix(f'.{precision}.engine')
    if target.exists():
        return target
    builder = trt.Builder(LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, LOGGER)
    assert parser.parse(onnx.read_bytes()), [str(parser.get_error(i)) for i in range(parser.num_errors)]
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512*1024*1024)
    config.clear_flag(trt.BuilderFlag.TF32)
    if precision == 'fp16':
        config.set_flag(trt.BuilderFlag.FP16)
    cache_path = ROOT/'tactics.cache'
    cache = config.create_timing_cache(cache_path.read_bytes() if cache_path.exists() else b'')
    config.set_timing_cache(cache, False)
    start = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    assert serialized is not None
    target.write_bytes(bytes(serialized))
    cache_path.write_bytes(bytes(config.get_timing_cache().serialize()))
    print(f'Built {target.name} in {time.perf_counter()-start:.1f}s', flush=True)
    return target


class Predictor:
    """Fixed buffers; encoder, all Euler updates and PCA decoding share one engine."""
    def __init__(self, path):
        self.runtime = trt.Runtime(LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        self.context = self.engine.create_execution_context()
        self.stream = checked(cuda.cudaStreamCreate())
        self.host, self.gpu = {}, {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            assert self.engine.get_tensor_dtype(name) == trt.float32
            shape = tuple(self.engine.get_tensor_shape(name))
            count = int(np.prod(shape))
            pinned = checked(cuda.cudaHostAlloc(count*4, 0))
            self.host[name] = np.ctypeslib.as_array((ctypes.c_float*count).from_address(pinned)).reshape(shape)
            self.host[name].fill(0)
            self.gpu[name] = checked(cuda.cudaMalloc(count*4))
            checked(cuda.cudaMemset(self.gpu[name], 0, count*4))
            assert self.context.set_tensor_address(name, self.gpu[name])
        for _ in range(10):
            assert self.context.execute_async_v3(int(self.stream))
        checked(cuda.cudaStreamSynchronize(self.stream))
        checked(cuda.cudaStreamBeginCapture(self.stream, cuda.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal))
        assert self.context.execute_async_v3(int(self.stream))
        self.graph = checked(cuda.cudaStreamEndCapture(self.stream))
        self.graph_exec = checked(cuda.cudaGraphInstantiate(self.graph, 0))

    def predict(self, image, noise, graph=True):
        np.copyto(self.host['image'], image)
        np.copyto(self.host['noise'], noise)
        for name in ['image', 'noise']:
            checked(cuda.cudaMemcpyAsync(self.gpu[name], self.host[name].ctypes.data, self.host[name].nbytes,
                                         cuda.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
        if graph:
            checked(cuda.cudaGraphLaunch(self.graph_exec, self.stream))
        else:
            assert self.context.execute_async_v3(int(self.stream))
        checked(cuda.cudaMemcpyAsync(self.host['path'].ctypes.data, self.gpu['path'], self.host['path'].nbytes,
                                     cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
        checked(cuda.cudaStreamSynchronize(self.stream))
        return self.host['path'].copy()


def summary(values):
    return dict(median_ms=float(np.median(values)), p95_ms=float(np.percentile(values,95)),
                p99_ms=float(np.percentile(values,99)), max_ms=float(np.max(values)), n=len(values))


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--steps', type=int, default=20)
    args.add_argument('--samples', type=int, default=1)
    args.add_argument('--precision', choices=['fp32','fp16'], default='fp16')
    args.add_argument('--iterations', type=int, default=500)
    args.add_argument('--repeat', default='main')
    cfg = args.parse_args()
    cv2.setNumThreads(1)
    onnx = ROOT/(f'flow_{cfg.steps}.onnx' if cfg.samples==1 else f'flow_{cfg.steps}_K{cfg.samples}.onnx')
    engine_path = build(onnx, cfg.precision)
    model = Predictor(engine_path)
    data = dict(np.load(ROOT/'reference.npz'))
    camera = dict(np.load(ROOT/'camera_frames.npz'))
    crop_transform = camera['transform']@np.array([[1.,0.,0.],[0.,1.,173.],[0.,0.,1.]])
    preprocessing_check = dict(max_platform_pixel_difference=0., max_crop_pixel_difference=0., crop_changed_pixels=0)
    for raw, expected in zip(camera['raw'], camera['preprocessed']):
        full = preprocess(raw, camera['transform'])
        cropped = preprocess(raw, crop_transform, crop_only=True)
        reference = expected[None].astype(np.float32)/255.
        preprocessing_check['max_platform_pixel_difference'] = max(preprocessing_check['max_platform_pixel_difference'], float(abs(full-reference).max()*255))
        preprocessing_check['max_crop_pixel_difference'] = max(preprocessing_check['max_crop_pixel_difference'], float(abs(cropped-full).max()*255))
        preprocessing_check['crop_changed_pixels'] += int(np.count_nonzero(cropped!=full))
    # ARM/x86 OpenCV SIMD can round a few pixels differently despite matching versions.
    assert preprocessing_check['max_platform_pixel_difference'] < 1.01, preprocessing_check
    assert preprocessing_check['max_crop_pixel_difference'] < 1.01, preprocessing_check
    rng = np.random.default_rng(2026)
    images, noise = data['images'], data['noise']
    dim = noise.shape[-1]
    result = dict(steps=cfg.steps, samples=cfg.samples, precision=cfg.precision, repeat=cfg.repeat,
                  dimensions=dim, tensorrt=trt.__version__, cuda_runtime=checked(cuda.cudaRuntimeGetVersion()),
                  preprocessing_check=preprocessing_check,
                  onnx_sha256=hashlib.sha256(onnx.read_bytes()).hexdigest(),
                  engine_sha256=hashlib.sha256(engine_path.read_bytes()).hexdigest())
    if cfg.samples == 1:
        predictions = np.concatenate([model.predict(images[i:i+1], noise[i:i+1]) for i in range(64)])
        error = np.linalg.norm(predictions-data[f'paths_{cfg.steps}'], axis=-1)
        result['parity'] = dict(mean_waypoint_difference_m=float(error.mean()), max_waypoint_difference_m=float(error.max()), images=64)
        assert error.max() < (.005 if cfg.precision=='fp16' else .0001), result['parity']
    else:
        multi = np.load(ROOT/f'reference_K{cfg.samples}.npz')
        predictions = np.stack([model.predict(images[i:i+1], multi['noise'][i]) for i in range(64)])
        error = np.linalg.norm(predictions-multi['paths'], axis=-1)
        result['parity'] = dict(mean_waypoint_difference_m=float(error.mean()), max_waypoint_difference_m=float(error.max()), images=64)
        assert error.max() < (.005 if cfg.precision=='fp16' else .0001), result['parity']
    np.testing.assert_allclose(model.predict(images[:1], np.zeros((cfg.samples,dim),np.float32), graph=False),
                               model.predict(images[:1], np.zeros((cfg.samples,dim),np.float32), graph=True), atol=1e-6)
    for mode in ['ordinary', 'cuda_graph', 'camera_pipeline', 'camera_crop_only']:
        timings=[]
        for i in range(100+cfg.iterations):
            j=i%64
            start=time.perf_counter()
            if mode=='camera_pipeline':
                image=preprocess(camera['raw'][j], camera['transform'])
            elif mode=='camera_crop_only':
                image=preprocess(camera['raw'][j], crop_transform, crop_only=True)
            else:
                image=images[j:j+1]
            seed=rng.standard_normal((cfg.samples,dim),dtype=np.float32)
            output=model.predict(image, seed, graph=mode!='ordinary')
            elapsed=(time.perf_counter()-start)*1000
            if i>=100: timings.append(elapsed)
        assert np.isfinite(output).all()
        result[mode]=summary(timings)
        result[mode]['under_100ms_fraction']=float(np.mean(np.asarray(timings)<100.))
        np.save(ROOT/f'{engine_path.stem}.{cfg.repeat}.{mode}.timings.npy',timings)
        print(mode,result[mode],flush=True)
    # CUDA-event compute timing excludes copies, preprocessing, RNG and Python synchronization.
    timings=[]
    start_event,end_event=checked(cuda.cudaEventCreate()),checked(cuda.cudaEventCreate())
    for i in range(100+cfg.iterations):
        checked(cuda.cudaEventRecord(start_event, model.stream))
        checked(cuda.cudaGraphLaunch(model.graph_exec, model.stream))
        checked(cuda.cudaEventRecord(end_event, model.stream))
        checked(cuda.cudaEventSynchronize(end_event))
        if i>=100:timings.append(checked(cuda.cudaEventElapsedTime(start_event,end_event)))
    result['gpu_compute_only']=summary(timings)
    result['protocol']='100 warmups per mode; synchronous single request; fresh CPU noise per request; camera pipeline includes original PIL/OpenCV preprocessing of cached 640x360 RGB, CPU/GPU transfers, encoder, Euler integration, PCA decode and CPU output. Camera capture/decode, ROS, control and visualization excluded. Default 25W clocks, no other inference workloads.'
    (ROOT/f'{engine_path.stem}.{cfg.repeat}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
