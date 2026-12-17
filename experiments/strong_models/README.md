# A working small trajectory generator

The road task is learnable. The first model was a weak configuration: a narrow image bottleneck, independent noisy waypoint coordinates and inconsistent camera framing. The replacement keeps the five PilotNet convolution blocks, learns 64 image features, and generates eight correlated trajectory coefficients with the requested three-layer, 128-unit flow MLP. A train-only linear PCA decoder returns all 30 vehicle-frame waypoints. **No smoothing or collision rejection is applied after generation.**

![Same real camera frames before and after the changes](results/road_before_after.png)

Left: original raw-coordinate flow. Right: replacement flow. Green: map-derived centreline reference. These are the exact three frames previously shown as failures, with eight fixed samples and 20 Euler steps. [Frame provenance](results/road_before_after.json) records the native recording/frame joins. The map is used to make targets and these evaluation overlays; map position and vehicle pose are not model inputs.

Start with [the TensorFlow student notebook](student_demo/structured_trajectory_flow.ipynb), or upload [the self-contained Colab bundle](structured_trajectory_teaching.zip). It includes prepared data and small trained models. Preview, live inference, the synthetic mixture appendix and a 1,000-update training smoke test pass in fresh kernels. `TRAIN_HEADS=True` enables the explicit classroom training loop. All original PilotNet experiments and the first trajectory experiment remain unchanged.

## What was actually compared

The [experiment table](experiments.csv) records configuration, validation ADE, runtime and checkpoint hash. The initial matched comparison trained **40 heads**: eight feature configurations crossed with five output methods.

| Factor | Tested choices |
|---|---|
| Frozen original PilotNet features | Final 10 features; intermediate 100 features |
| Frozen external features | ImageNet MobileNetV3Small and EfficientNetV2B0, each cropped and full RGB |
| Task-trained PilotNet features | Cropped and full grayscale, 64 features; convolution initialization shared with the original train-only parent |
| Output/training | MSE regression; Gaussian-source velocity flow; regression-anchored flow; endpoint-prediction flow; four-component Gaussian mixture |

Subsequent runs added five training recordings, compared unaligned/aligned views, trained matched 60-coordinate flow controls, and repeated the final configuration with an independent encoder/head seed. Frozen ImageNet features did not beat the task-trained encoder in the matched validation comparison. Larger backbones alone were insufficient.

The additional recordings exposed a real preprocessing mismatch: their camera-to-ground calibrations put the same near-field road about 40–60 pixels lower. `rectify_views.py` aligns every recording to a fixed **training-recording** camera using its static saved calibration, then crops `(0,173):(640,260)` and resizes to 200×66 grayscale. The warp does not depend on the current pose or selected path. [Rectification metadata](rectification.json) includes the matrices and source hash. The per-recording calibrations are offline fits with unverified absolute accuracy.

The selected encoder is fine-tuned for 10,000 updates with intensity gain 0.85–1.15 and offset ±0.04; no geometric flips or warps are used as augmentation. The flow head trains for 20,000 updates. Validation generated ADE selects checkpoints, rather than velocity loss alone. This is roughly 32 seconds of encoder training plus 16 seconds for the selected cached-feature head on the 4090, excluding data preparation and validation overhead outside those recorded timers. The encoder is then frozen for the matched heads.

## Real-road measurements

Mean ADE averages all samples and all 30 points; it is not best-of-32 error. Evaluation uses 200 uniformly selected observations across each two-recording group. Real paths span 0.1–3.0 metres at 0.1-metre arc intervals, vehicle x forward/y left. The assumed speed is 1 m/s, giving a 3-second horizon; no speed is learned. These CP26 sources have no synchronized navigation command, so that input is omitted.

| Configuration | Original test ADE | Additional drives ADE | Original test acceleration RMS |
|---|---:|---:|---:|
| Original frozen raw-60 flow, 20 steps | 16.8 cm | — | 10.32 m/s² |
| More training data, improved features, unaligned 8D flow | 10.4 cm | 18.2 cm | 0.35 m/s² |
| **Aligned 8D velocity flow, 20 steps** | **9.0 cm** | **7.4 cm** | **0.39 m/s²** |
| Aligned 8D MSE, same encoder | 8.9 cm | 7.2 cm | 0.39 m/s² |
| Aligned 8D flow, independent seed | 9.5 cm | 7.1 cm | See saved metrics |
| Aligned raw-60 flow, same encoder, coordinate normalization | 9.4 cm | — | 5.08 m/s² |

The matched raw-coordinate control shows that the representation removes jitter without sacrificing accuracy. It does not show a real-data accuracy advantage for generation over MSE. First-metre ADE is 3.8 cm for the selected flow; final-waypoint error is about 26 cm on the original test group. The average generated spread is only about 1.1 cm. One centreline target per image does not establish multimodal route choice or calibrated uncertainty.

`rectified/selected_before_test.json` pins the validation ranking, data hash and selected weights. [Full real metrics](rectified/selected_metrics.json), [independent repeat](rectified_seed73/selected_metrics.json), [matched raw controls](raw_controls/metrics.json) and all run histories are retained. The similarly named `rectified_repeat` is a same-seed repeat, not an independent trial.

![Validation training, horizon error and Euler-step tradeoff](results/training_and_steps.png)

**Split limitation:** whole recordings remain separate, but the research test drives were inspected during iteration. The `fresh` array label denotes two additional recordings that were subsequently revisited when correcting camera framing. These results are exploratory diagnostics, not untouched confirmation. All recordings share the physical CP26 track; this does not demonstrate a new map, roundabout exit choice or obstacle avoidance. Targets use only the closed outer centreline, never concatenated disconnected map routes. Real metric obstacle truth is unavailable, so no real collision rate is reported. Source engineering eligibility flags remain unchanged.

## A genuine multimodal teaching example

Each synthetic scene has exactly the same obstacle observation paired with two valid paths. Regression averages through the obstacle; generation can represent both alternatives. These numbers use 200 test scenes and 32 raw samples per scene, except deterministic regression.

| Method | ADE to closest known maneuver | Collision rate | Scenes with both safe modes represented |
|---|---:|---:|---:|
| MSE | 22.0 cm | 100% | 0% |
| 8D velocity flow, 20 steps | 1.34 cm | 3.61% | 100% |
| 8D endpoint flow, 20 steps | 1.12 cm | 2.23% | 100% |
| **Four-component mixture density** | **0.22 cm** | **0 / 6,400 samples** | **100%** |

Coverage requires at least one collision-free sample within 10 cm average displacement of each known maneuver. Mixture samples divide 49.7%/50.3% between modes. The collision check tests every polyline segment against the obstacle expanded by a 10-cm vehicle radius. Zero observed collisions is a finite toy result, not a safety guarantee.

![Regression, flow and mixture on the same obstacle](results/multimodal_comparison.png)

The original raw-60 synthetic flow had lower collision rate (0.47%) than the smoother 8D flow, despite worse ADE. This failure is retained: better mean error and smoothness do not guarantee safer tail samples. The mixture-density model is the strongest simple challenger here and belongs in the lesson. [All synthetic metrics](synthetic/metrics.json), [training curves](results/synthetic_training.png) and the notebook show both results explicitly.

## Timing and reproduction

The selected 20-step flow takes **1.07 ms median / 1.19 ms p95** for one path on Autoware's RTX 4090. Generating 32 paths takes 1.21 ms median / 1.32 ms p95. [All 1/2/5/10/20-step timings](rectified/latency.json) include encoder, normalization, random noise, Euler integration, decode and GPU synchronization. Camera decoding, rectification/cropping and input transfer are excluded. There is substantial model-compute headroom for 10 Hz; end-to-end vehicle timing and control have not been tested.

The notebook is self-contained with TensorFlow, NumPy, Matplotlib and Pillow; Colab supplies them. The research scripts additionally use OpenCV and MCAP for preparation. From this folder, with the prepared research arrays available:

```bash
python train_encoder.py --view crop --updates 10000 --dataset rectified.npz --output-root my_rectified --seed 61 --head-seed 51
python assess.py --root my_rectified --data rectified.npz
python raw_controls.py
python synthetic_check.py
python mode_coverage.py
python benchmark.py
python verify.py
```

Use a new output directory when training your own comparison. The shipped notebook never overwrites supplied checkpoints. [Verification](verification.json) checks recording separation, unique native joins, train-only PCA, calibration round trips, live/cached inference agreement and all 75 original frozen experiment files. [Run manifest](run_manifest.json) pins the new sources and selected artifacts.

Flow interpolation, velocity loss and numerical integration follow the [official standalone flow-matching example](https://facebookresearch.github.io/flow_matching/notebooks/standalone_flow_matching.html), with explicit Euler integration as requested. A compact trajectory basis has precedent in [MotionDiffuser](https://openaccess.thecvf.com/content/CVPR2023/html/Jiang_MotionDiffuser_Controllable_Multi-Agent_Motion_Prediction_Using_Diffusion_CVPR_2023_paper.html); this lesson implements a much smaller conditional MLP, not that architecture. See the [vision experiment report](../../generative_vision/strong_models/README.md) for all other requested experiment families.
