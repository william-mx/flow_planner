# Generative trajectory planning

**Use the synthetic obstacle notebook as the main student exercise.** It demonstrates a clear advantage over deterministic averaging: flow matching learns both left and right alternatives. The real-camera extension works as a comparison, but this pilot does **not** show an advantage for flow over conventional centreline regression.

Independent TensorFlow experiment, trained on Autoware's RTX 4090. Original PilotNet experiments, other generative experiments, recordings and labels were not modified. Source preservation checks cover the eight bags, eight pose products, map and two original notebooks.

![MSE versus iterative flow generation](results/teaching_example.png)

## Start here

1. [01_synthetic_multimodal_flow.ipynb](01_synthetic_multimodal_flow.ipynb): two valid maneuvers for an identical obstacle observation. Self-contained; runs without the MXcarkit data or pretrained weights. Set `TRAIN_MODELS=True` to train the explicit loops, or load the included pilot weights.
2. [02_pilotnet_camera_trajectories.ipynb](02_pilotnet_camera_trajectories.ipynb): replace the obstacle vector with PilotNet image features. Inspect camera/target pairs, compare frozen heads, examine joint fine-tuning, read measured results. `TRAIN_HEADS=True` trains fresh heads; `RUN_JOINT_DEMO=True` runs an optional joint-update exercise.

For Colab, upload `generative_trajectory_planning_teaching.zip` in its Files panel and run the notebook. The setup cell extracts it under `/content/generative_trajectory_planning`. No account credentials or model downloads are needed. TensorFlow, NumPy, Matplotlib and Pillow suffice. `executed/` contains completed previews. The supplied models are small; the prepared image archive is the largest part of the teaching bundle.

Both notebooks were executed in fresh kernels using saved weights, and again with training enabled. The optional joint-training cell was also executed. The compact notebook loop uses a constant learning rate; the measured pilot script additionally uses cosine decay, fixed validation noise, gradient clipping and saved checkpoints. Newly trained classroom weights will differ slightly from the measured pilot.

## What stays the same, and what changes

| Model | Input to head | Output | MSE target |
|---|---|---|---|
| Original PilotNet | Camera features | One steering value | Steering angle |
| Trajectory regression | Same camera features | 60 coordinates | Clean trajectory |
| Conditional flow | Same camera features + 60 noisy coordinates + scalar flow time | 60 velocities | Clean trajectory minus initial noise |

Both new heads have **three hidden layers of 128 ELU neurons**, with linear outputs. PilotNet retains the original Conv24/36/48/64/64 and Dense100/50/10 architecture, including its dropout layers. The input is a small 66×200 grayscale crop. No transformers, U-Nets, diffusion packages, pretrained generative models or speed head are involved.

No compatible saved PilotNet checkpoint was found in the accessible sources. The supplied shared parent is therefore a **new centreline-regression warm-up on training recordings**, using the existing architecture. It is not a recovered steering checkpoint. Both frozen comparisons use its identical cached features with dropout disabled. Both joint comparisons reload that same parent and their respective frozen head before fine-tuning. The parent hash, data hash and recording lineage are in [lineage.json](results/real/lineage.json); original notebook hashes are in [sources.json](sources.json). Validation selects checkpoints; test recordings receive no gradient updates.

## Geometry and data

Every target has **30 `(forward, left)` waypoints** at arc distances 0.1, 0.2, …, 3.0 m. An assumed constant **1 m/s** gives a 3 s planning horizon and 0.1 s between target waypoints. Actual recorded speed is not an input, target or prediction. These are geometric planning targets rather than the actual future at recorded speed.

Vehicle coordinates use the approximate rear axle: x forward, y left, yaw positive counterclockwise. For map displacement `(dx,dy)`:

```python
forward = cos(yaw)*dx + sin(yaw)*dy
left    = -sin(yaw)*dx + cos(yaw)*dy
```

For the real pilot, the closest point on the CP26 closed outer centreline starts the target; advance along its arc in the direction agreeing with vehicle heading. Preserve the actual vehicle pose, including its lateral offset. The source centre array contains disconnected routes: **only rows 0:2375 form the selected closed outer loop**. Other routes are not concatenated. Wrapping this established closed loop is permitted. A 3 m arc on a curve may leave the camera view.

Preparation reads exact native image IDs and checks acquisition timestamps and bag receipt times against the saved pose rows. It retains engineering-screened poses, centre offset <0.30 m and heading cosine magnitude >0.90, then takes every third native image (~5 Hz). Original eligibility flags are unchanged; these remain experimental offline pseudo-labels, not surveyed ground truth. Absolute pose/map/calibration accuracy is unverified. Camera preprocessing: native RGB640×360 → crop rows160:270 → grayscale → bilinear200×66 → divide255. No augmentation or flips are used in this initial matched pilot.

| Split | Whole recordings | Images |
|---|---|---:|
| Train | `bc_left_cp26_1`, `bc_right_cp26_1`, `bc_left_cp26_5`, `bc_right_cp26_5` | 1,296 |
| Validation | `bc_left_cp26_2`, `bc_right_cp26_2` | 498 |
| Test | `bc_left_cp26_3`, `bc_right_cp26_3` | 481 |

No synchronized high-level navigation command was found for this subset, so it is omitted from both heads. Steering commands, recording names, pose and future route identity are not used as substitutes. Other datasets can append a navigation one-hot vector to **both** heads. This pilot covers the CP26 outer loop; it does not claim learned choices at the fork or interior roundabout branches.

The split separates recordings, but the physical track is shared. It measures generalization to held-out drives of a known layout, not unseen-road generalization. [Preparation manifest](datasets/real_manifest.json) records source hashes, joins, exclusions and limitations. [Camera/target pairs](datasets/prepared_pairs.png) show both camera projection and vehicle coordinates; geometric overlays are not occlusion annotations.

## Flow matching in four operations

Following the objective in [Meta's standalone example](https://facebookresearch.github.io/flow_matching/notebooks/standalone_flow_matching.html):

```python
x0 = tf.random.normal(tf.shape(x1))
t = tf.random.uniform((batch_size, 1))
xt = (1 - t)*x0 + t*x1
loss = tf.reduce_mean((model([condition, xt, t]) - (x1 - x0))**2)
```

Normalize using a train-only 60-coordinate mean and a fixed 0.5 m scalar scale. Flow starts with independent Gaussian noise in all 60 normalized coordinates. The mean is common to all examples; it supplies no selected maneuver. During generation, start at `x=x0` and explicitly repeat:

```python
for step in range(steps):
    t = step / steps
    x = x + model([condition, x, t]) / steps
```

The tutorial uses midpoint integration; this experiment uses the requested **Euler** method. Flow time runs from 0 to 1 and is unrelated to the 3 s driving horizon. The camera encoder is evaluated once per observation, and its features are reused across integration steps and parallel samples.

## Synthetic result: a convincing generative lesson

There are 1,600 obstacle scenes, each with **two collision-free alternatives for exactly the same condition**. Split by scene: 1,200 train, 200 validation, 200 test. Both alternative labels remain in the same split. No left/right command leaks the desired mode. Each flow evaluation uses the same 32 noise seeds per test scene across step counts.

| Model | Mean ADE to closest valid alternative | Collision rate | Both safe sides found in 32 samples | p95 inference, one sample |
|---|---:|---:|---:|---:|
| MSE regression | 22.9 cm | 100% | 0% | 0.17 ms |
| Flow, 1 step | 22.9 cm | 99.19% | 0% | 0.34 ms |
| Flow, 2 steps | 8.4 cm | 22.36% | 100% | 0.23 ms |
| Flow, 5 steps | 5.0 cm | 2.88% | 100% | 0.39 ms |
| Flow, 10 steps | 4.4 cm | 0.89% | 100% | 0.91 ms |
| Flow, 20 steps | 4.6 cm | 0.47% | 100% | 2.15 ms |

**Teaching default:** three 128-unit layers and 20 Euler steps. Also show 1 step to demonstrate failure and 10 steps to discuss the accuracy/smoothness/safety trade-off. This is a pilot recommendation from these diagnostic results, not an independently tuned benchmark claim. Synthetic training took 2.9 s for regression (2,500 updates) and 10.2 s for flow (12,000 updates) on this GPU; times on other devices will differ.

Collision checks intersect **continuous path segments** with obstacle discs inflated by a toy 10 cm circular vehicle radius, including the origin-to-first-waypoint segment. Rates above are over all raw samples; there is no rejection, postprocessing or oracle choice. Both safe modes appearing in a set does not mean every member is safe. The model is a proposal generator, not a validated controller.

[Full comparisons](results/synthetic/comparison.png) · [Noise-to-path animation](results/synthetic/generation.gif) · [Training curves](results/synthetic/training_curves.png) · [Step comparison](results/synthetic/step_comparison.png)

## Real-camera result: conventional regression remains stronger

Evaluation uses 200 uniformly spaced observations spanning **both** held-out recordings, fixed before examining outcomes. Flow uses 32 noise seeds per observation; mean ADE measures a typical sample. For compactness this table shows five steps; the complete report contains 1, 2, 5, 10 and 20.

| Model | Mean ADE | minADE@K | RMS acceleration | Diversity | p95, one sample |
|---|---:|---:|---:|---:|---:|
| Shared parent regression | 19.2 cm | 19.2 cm, K=1 | 3.88 m/s² | 0 | 0.66 ms |
| Frozen encoder, MSE | **14.4 cm** | 14.4 cm, K=1 | **3.26 m/s²** | 0 | 0.43 ms |
| Frozen encoder, flow, 5 steps | 16.1 cm | 11.0 cm, K=32 | 7.43 m/s² | 8.4 cm | 1.44 ms |
| Joint fine-tune, MSE | 16.4 cm | 16.4 cm, K=1 | 5.13 m/s² | 0 | 0.99 ms |
| Joint fine-tune, flow, 5 steps | 21.9 cm | 10.0 cm, K=32 | 7.50 m/s² | 17.4 cm | 0.60 ms |

Shared encoder warm-up took 26.6 s. Additional training: frozen MSE 2.2 s / 2,500 updates; frozen flow 8.4 s / 10,000; joint MSE 19.7 s / 2,500; joint flow 33.5 s / 4,000. Joint times are additional to warm-up and frozen-head training. Validation selected checkpoints independently. Fine-tuning did not improve held-out mean ADE in this pilot.

Flow's smaller **best-of-32** error does not establish a typical-sample advantage over a single regression output. Increased diversity can just be uncertainty or jitter. Every real observation has only one selected centreline target; other sampled paths are not verified alternate maneuvers. Metric obstacle footprints are unavailable, so real collision rates are **not reported**. Image boxes alone cannot establish metric collisions.

Smoothness is the RMS norm of waypoint second differences divided by `(0.1 s)²`; reference trajectories score about 1.38 m/s² synthetic and 0.50 m/s² real. The complete CSV also reports spacing error. Even the deterministic outputs contain jitter; the 20-step real flow has ~3.2 cm mean error in adjacent 10 cm spacing. More integration steps do not enforce geometric constraints. **No smoothing or resampling hides those errors.**

[Frozen and joint visual comparison](results/real/frozen_and_joint.png) · [Training curves](results/real/training_curves.png) · [Step comparison](results/real/step_comparison.png) · [Generation progression](results/real/progression.png) · [All measured metrics](results/metrics.csv)

## Is 10 Hz feasible?

On the RTX 4090, measured p95 one-sample inference is below 4 ms for all tested models/step counts, including the camera encoder for real data. The 100 ms compute budget for 10 Hz is comfortably met. Measurements use 100 warmed batch-one calls, TensorFlow graph execution, noise generation and `.numpy()` GPU synchronization. Camera I/O, decode, crop/resize, transport and control are excluded. This does not establish 10 Hz on the car's embedded computer. Timing jitter can make adjacent step counts nonmonotonic; raw median/p95 numbers and parallel-32-sample measurements are in each `metrics.json`.

## Reproduce and inspect

```bash
python -m pip install -r requirements.txt
python train.py synthetic
python evaluate.py synthetic
python train.py real
python evaluate.py real
python verify.py
python build_report.py
```

To rebuild real data from the original sources, additionally install `mcap mcap-ros2-support` and run `python prepare_real.py --source /path/to/vayro-all-bc-trajectory-v1 --bags /path/to/cp26`. Those dependencies are not needed by the Colab notebooks. Training results write only under this experiment folder. Rerunning training replaces its own pilot checkpoints; copy the folder first to preserve this measured run.

Call flow: `prepare_real()` / `synthetic_dataset()` → PilotNet features → `train_head()` with trajectory or velocity MSE → `euler_sample()` → held-out metrics and figures. `make_notebooks.py` exports the same model/geometry definitions and exposes compact training code directly in notebook cells. `build_report.py` draws saved predictions without rerunning inference.

[Geometry checks](verification.json) cover axis rotation, spatial resampling, zero-length segments, scene/recording separation, unique native joins, collision-free demonstrations and continuous segment collision detection. [TensorFlow checks](verification_tensorflow.json) cover exact Euler integration of a constant field at every requested step count, normalization round-trip and deterministic frozen features. [Source preservation](source_preservation.json) records unchanged source hashes. [Run manifest](run_manifest.json) pins implementation and result artifacts. Both loading and training branches of the notebooks were executed in fresh kernels on the RTX 4090.
