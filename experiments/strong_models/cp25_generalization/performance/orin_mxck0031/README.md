# mxck0031 generative trajectory benchmark

Measured on 2026-12-17. **The existing 20-step predictor comfortably meets a 10 Hz inference budget on this Orin Nano Super 8 GB in its existing 25 W mode.** SSH access is repaired through `ssh mxck0031` or `ssh mxck031`, using a dedicated client key and the previously known device host key. Neither password authentication nor host-key verification was disabled.

## Recommended configuration and measured latency

Use the unchanged mixed CP26/CP25 model, **20 Euler steps, TensorRT FP16, CUDA Graph execution**, and crop-only camera warping. In the independent 1,000-request repeat:

| Work included | Median | p95 |
|---|---:|---:|
| GPU computation only, CUDA events | 0.354 ms | 0.357 ms |
| Predictor including fresh noise, transfers and CPU output | 0.560 ms | 0.759 ms |
| Original full-frame preprocessing plus predictor | 9.723 ms | 9.775 ms |
| Crop-only preprocessing plus predictor | 6.785 ms | 7.054 ms |

The last row corresponds to approximately **147 images/s as the reciprocal of median sequential latency**, not a measured live camera frame rate. The original, unoptimized TensorRT launch path takes 0.858 ms median for the predictor alone. CUDA Graphs reduce CPU launch overhead; the mathematical model is unchanged.

The more representative paced check requested one prediction every 100 ms with normal dynamic clocks: **300 measured requests over 30 seconds; 12.543 ms median, 13.032 ms p95, 13.916 ms maximum; zero missed deadlines**, including scheduling lateness. Idle gaps allow clocks to fall, so this is slower than continuous benchmarking. See [paced_10hz.json](paced_10hz.json) and [flow_20.fp16.repeat.json](flow_20.fp16.repeat.json).

These measurements begin with a decoded RGB image already in CPU memory. They exclude camera acquisition/decoding, ROS transport, control, visualization and competing perception workloads. This is inference feasibility evidence, not a closed-loop driving or vehicle-safety validation. This device is an **Orin Nano Super**, not a Xavier NX.

## Step and candidate comparison

Each entry is median / p95 milliseconds, with 100 warmup requests and 500 synchronous measured requests per mode. The encoder runs once even when generating six candidate trajectories.

| Euler steps | Precision | Candidates per image | Predictor + transfers | Crop preprocessing + predictor |
|---:|---|---:|---:|---:|
| 1 | FP16 | 1 | 0.350 / 0.504 | 6.494 / 6.552 |
| 2 | FP16 | 1 | 0.378 / 0.548 | 6.505 / 6.568 |
| 5 | FP16 | 1 | 0.414 / 0.605 | 6.605 / 6.655 |
| 10 | FP16 | 1 | 0.467 / 0.679 | 6.804 / 6.996 |
| 20 | FP16 | 1 | 0.564 / 0.757 | 6.802 / 6.993 |
| 20 | FP32 | 1 | 0.820 / 0.843 | 7.561 / 8.770 |
| 20 | FP16 | 6 | 0.858 / 1.085 | 7.769 / 9.225 |

Reducing the number of steps offers little pipeline benefit. Against the 20-step output with identical images and noise, one step changes waypoints by 3.78 cm on average and up to 33.38 cm; ten steps change them by 0.61 cm on average and up to 7.56 cm on the 64 checked inputs. These are differences between samplers, not ground-truth accuracy scores. Keep 20 steps unless a separate quality evaluation supports a reduction. Details: [step_comparison.json](step_comparison.json).

## Model and numerical checks

This benchmarks the **raw existing predictor**, without map centering, idealized paths, presentation corrections or retraining:

- PilotNet-style encoder: 66 × 200 grayscale image, five convolution layers, dense 128/64, 1,981,732 parameters.
- Conditional flow head: normalized 64-dimensional image feature + 8-dimensional trajectory latent + scalar time; three 128-unit ELU layers and an 8-dimensional velocity output; 43,528 parameters.
- Gaussian starting latent, explicit Euler integration, then the original PCA decoder to 30 two-dimensional waypoints covering the next 3 metres. This is a distance horizon; speed is not an input or prediction.

The original TensorFlow checkpoint hashes are pinned in [source.json](source.json). The direct ONNX export differs from TensorFlow by less than 2 micrometres across the checked step configurations. TensorRT FP32 at 20 steps has a maximum difference below 1 micrometre. FP16 at 20 steps differs by **0.588 mm mean / 4.811 mm maximum** on 64 held-out images and fixed noise. The six-candidate FP16 export differs by 0.542 mm mean / 4.415 mm maximum from the validated ONNX reference. These are numerical conversion checks, not lane-following accuracy measurements.

Original preprocessing resizes RGB 640 × 360 to 320 × 180, applies the saved homography into a canonical 640 × 360 image, crops rows 173–259, converts to grayscale, and resizes to 200 × 66. The optimized version computes only those 87 warped rows. On this ARM device, the two versions differ by one grey level at 12 pixels across 64 images. Cross-platform rounding differences also remain with matched library versions. Four noise seeds per image gave a crop-only trajectory difference of **0.033 mm mean / 2.762 mm maximum**; see [preprocessing_path_check.json](preprocessing_path_check.json). Thus crop-only warping is numerically close, not byte-identical on this device. Retain the full preprocessing path if exact operation ordering is required; it also meets 10 Hz.

## Environment and reproduction

Ubuntu 24.04.4 ARM64, Jetson Linux R39.2.1 / JetPack 7.2.1, TensorRT 10.16.2.10, CUDA runtime 13.2.86, cuda-bindings 13.2.0, NumPy 2.5.5, Pillow 13.0.0, OpenCV headless 5.1.0.95. Existing 25 W mode and dynamic clocks were retained; no `jetson_clocks` override was applied. Device details, image metadata and telemetry are saved in `device.txt`, `container_image.json` and `tegrastats.log`. Telemetry spans engine compilation and benchmarking, so its aggregate power/memory readings are not isolated inference measurements.

All GPU runs used an isolated Docker container with no network, no ROS or actuator processes, and no competing inference containers. Host Python/CUDA packages were not changed. The built image and engines remain on the device for reuse at `/home/mxck/trajectory-benchmark`. All benchmark containers and the temporary telemetry process were stopped afterward.

```bash
ssh mxck0031
cd /home/mxck/trajectory-benchmark
bash run_benchmarks.sh       # skips completed main results; reruns paced check
bash run_final_checks.sh     # preprocessing comparison and 1,000-request repeat
```

`benchmark_orin.py` contains explicit engine construction, buffers, copies, CUDA Graph capture, correctness checks and timing. `benchmark_paced.py` adds the 10 Hz request schedule. `reference.py` reads the frozen source model; `export_onnx.py` exports its operations. Target-built engines are hardware/runtime-specific. The Dockerfile builds the isolated runtime, using the locally staged NVIDIA package identified in `runtime_package.json`.

Raw per-request timing arrays accompany each report. [verification.json](verification.json) records checks against those arrays, engine/ONNX hashes and unchanged source files. `manifest.json` hashes the saved artifact bundle. Original experiments and datasets were not modified.

Implementation references: [TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/python-api-docs.html), [TensorRT benchmarking](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/benchmarking.html), [CUDA Python runtime API](https://nvidia.github.io/cuda-python/cuda-bindings/latest/module/runtime.html).
