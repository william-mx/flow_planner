# Flow Planner

Small TensorFlow models for predicting the next **3 metres of driving path** from a camera image. This repository brings together the MXcarkit trajectory experiments, trained models, tests, notebooks, visual results and Jetson benchmarks. Camera datasets and feature caches stay local.

**Recommended starting point: PilotNet + Flow-8.** Five convolution blocks produce 64 image features. A three-layer, 128-unit MLP predicts a velocity in an eight-dimensional trajectory representation. Starting from Gaussian noise, 20 explicit Euler steps produce eight PCA coefficients; a fixed linear decoder returns 30 XY waypoints. This is **conditional flow matching**, with no diffusion library, transformer, speed prediction or navigation input.

![Raw predictions: Flow-60, Flow-16, Flow-8 and Flow-4 on the same road images](experiments/strong_models/cp25_generalization/representation_ablation/road_comparison.png)

The image above shows raw predictions without ground truth or trajectory smoothing. See the [complete comparison](experiments/strong_models/cp25_generalization/representation_ablation/README.md) for frame selection, training curves and limitations.

## Start here

| Goal | Entry point |
|---|---|
| Run the recommended trained model | [Simple inference example](examples/predict.py), [model bundle](models/current/README.md) |
| Understand multimodal flow matching | [Synthetic obstacle notebook](experiments/01_synthetic_multimodal_flow.ipynb) |
| Teach camera-conditioned generation | [Structured trajectory notebook](experiments/strong_models/student_demo/structured_trajectory_flow.ipynb), using the earlier CP26-only classroom model |
| Compare direct XY and PCA outputs | [Flow-60 / 16 / 8 / 4](experiments/strong_models/cp25_generalization/representation_ablation/README.md) |
| Inspect every approach and result | [Experiment index](docs/EXPERIMENTS.md) |
| Attach private datasets or reproduce runs | [Data and reproduction](docs/DATA.md) |
| Inspect device latency | [Orin benchmark](experiments/strong_models/cp25_generalization/performance/orin_mxck0031/README.md) |

## Install and test

Python 3.11 or 3.12 is recommended. Model loading and tests were checked with TensorFlow 2.20. Large models, prediction arrays and animations use **Git LFS**; install it before cloning.

```bash
git lfs install
git clone https://github.com/william-mx/flow_planner.git
cd flow_planner
git lfs pull
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/verify_artifacts.py
```

For a small inference-only checkout, clone with `GIT_LFS_SKIP_SMUDGE=1` and then run `git lfs pull --include="models/current/**"`. The full integrity check requires all published LFS assets; the unit tests only need the current model and the four small ablation decoders.

Run the model on an **already calibrated, cropped 200×66 grayscale PNG**:

```bash
python examples/predict.py /path/to/crop.png --samples 8 --steps 20 --seed 42
```

This writes `outputs/predictions.npz`: final trajectories and the full noise-to-path progression, in metres with **x forward, y left**. The example deliberately requires the correct input size; see [preprocessing requirements](models/current/README.md) before using a raw camera image. Load the bundle once when calling it repeatedly from Python. This educational TensorFlow example is not the optimized TensorRT benchmark implementation.

## Measured results

The matched representation comparison used a shared frozen encoder, three training seeds and 32 samples per observation. Below are mean ADEs over all samples and waypoints at 20 Euler steps; these are not best-of-N errors.

| Representation | Generated values | CP25 ADE | CP26 ADE | Spatial roughness |
|---|---|---:|---:|---:|
| Flow-60 | 30 XY pairs directly; no PCA | 14.72 cm | 10.25 cm | 60.73 mm |
| Flow-16 | 16 PCA coefficients | 14.43 cm | 9.84 cm | 4.93 mm |
| **Flow-8** | **8 PCA coefficients** | **14.26 cm** | **9.85 cm** | **4.83 mm** |
| Flow-4 | 4 PCA coefficients | 14.25 cm | 10.41 cm | 4.50 mm |

Roughness is the RMS second spatial difference, including genuine curvature. Flow-8 is a useful compact baseline; the small Flow-8/16 error difference does not establish a decisive winner. The shared encoder was trained using an eight-component teacher, which limits the representation comparison.

Mixed training uses **3,983 CP25+CP26 images**, with 912 validation and 1,236 test images, split by recording. Forks may be visible, but branch driving and its approach windows are excluded. Targets follow an approximate map/pose-derived main-route centreline. These are exploratory same-laboratory results on previously inspected recordings, not an untouched new-road test. The model does not yet establish obstacle avoidance or multimodal route choice in real images. Matched MSE regression remains competitive; the synthetic obstacle task supplies the clear multimodal teaching demonstration.

On **mxck0031, a Jetson Orin Nano Super 8 GB at 25 W**, the four TensorRT FP16 models took about **7 ms per request including crop preprocessing**, or 0.56–0.59 ms for the predictor alone, at 20 steps and one trajectory. These 500-request measurements exclude live camera capture/decoding, ROS and control. They are Orin measurements, not Xavier NX measurements. [Full timing protocol and parity checks](experiments/strong_models/cp25_generalization/representation_ablation/README.md#measured-inference-speed).

## Repository organization

- `models/current/`: ready-to-load mixed CP25+CP26 Flow-8 weights and normalization.
- `examples/`, `tests/`, `scripts/`: portable inference, regression tests, local data attachment and integrity checking.
- `experiments/`: original experiment tree, including unsuccessful baselines, all saved candidates, notebooks, training histories, numerical predictions, reports, exports, videos and benchmark code.
- `artifacts/`: byte-level import inventory and a separate list of private local dependencies.
- `docs/`: experiment navigation and reproduction notes.

Imported experiment files retain their original bytes and historical path references. The old READMEs describe their respective stages; use this README for the current recommendation. No original PilotNet experiments or datasets were modified. Presentation animations include explicitly idealized, map-centered paths; use the raw prediction figures and numerical reports to assess model quality.
