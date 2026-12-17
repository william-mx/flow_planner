# CP25 main-route transfer and mixed training

**Adding CP25 improves CP25 predictions, with a small CP26 accuracy tradeoff.** The frozen CP26 flow model averages 20.2 cm error on the new CP25 test recordings. Matched CP26-only continued training stays at 20.0 cm; CP26+CP25 training reduces this to 14.3 cm. This is a 29.5% reduction from the frozen model. Generalization remains partial: some curves fail badly, and mean error alone hides those cases.

This is an independent experiment. The previous model, course bundles, source recordings, annotations and maps remain unchanged. Both new conditions trained on Autoware's RTX4090. The complete [protocol](protocol.json) was fixed before preparing data or inspecting model predictions.

## The fork is allowed to be visible

We include recordings with a fork in the physical layout, while retaining **main-route driving**. Source `route_is_fork` and `branch_provisional` flags exclude branch driving; the exclusion extends through the next 3 metres of actual recorded motion and the previous 0.5 metres. In addition, the entire future must follow the outer-route geometry, have sufficient original coarse support, avoid kinematic flags, and have a complete camera-time join. This is offline training-sample selection; no future observations are online network inputs.

**1,781 retained images come from fork-present recordings.** The `bc_fork` recording contributes 119 main-route samples. Its independently reviewed inside-fork frames 216/552/860/1272 are excluded. The branch-driving examples in `bc_acc_right_lidar` and `bc_noise_injection_vol_II` are also excluded with their lead-ins. [Per-recording counts and source hashes](preparation.json) and native-frame masks under `exclusions/` make the selection inspectable.

![Source branch driving excluded; main-route samples retained](route_filter.png)

The red points are source fork/provisional flags; blue points are retained main-route samples. These remain approximate map/pose estimates, not independently surveyed vehicle positions. Original `global_training_candidate` flags remain false; this experiment does not promote source-label eligibility.

## Data and split

| CP25 split | Recordings | Accepted images |
|---|---:|---:|
| Training | 9 | 1,499 |
| Validation | 3 | 414 |
| Test | 4 | 755 |

The combined training set has **3,983 images**: 2,484 CP26 plus 1,499 CP25. The common validation set has 912 images. Whole recordings remain in one split, and decoded source-image hashes do not overlap across CP25 splits. The sixteen CP25 recordings all contribute eligible samples. `bc_traffic_light` cannot be included because its local folder has no accessible camera MCAP or pose export.

CP25 training: `bc_acc_left`, `bc_acc_right`, `bc_acc_left_lidar`, `bc_acc_right_lidar`, `bc_fork`, `bc_left_vol_II`, `bc_left_vol_IV`, `bc_right_vol_II`, `bc_right_vol_IV`.

CP25 validation: `bc_left_vol_III`, `bc_right_vol_III`, `bc_noise_injection`.

CP25 test: `bc_left_vol_I`, `bc_right_vol_I`, `bc_left_III_test`, `bc_noise_injection_vol_II`. The last two use a fork-present layout. No CP25 test metrics were inspected until both fixed training conditions had finished. There was no test-based retuning. Some raw recordings appeared in earlier vision experiments; those models share no weights with this trajectory encoder.

Targets use the CP25 **original outer-loop centreline**, which is identical in the fork-present map. The branch centreline is never appended. The original 1.2 mm endpoint gap is explicitly closed. Targets are 30 vehicle-frame waypoints at 0.1–3.0 metres of path arc length, x forward/y left, assuming 1 m/s without predicting speed. Current pose offset is preserved.

Images use exactly the existing static calibration normalization and 200×66 grayscale crop. Current pose, recording identity, map position, steering and future route identity are not network inputs. Known per-recording calibration is required. The inherited CP26-only eight-component PCA basis is held fixed across all conditions; its CP25 validation reconstruction error is 0.65 cm, measured with true coefficients, not image predictions.

## Matched model comparison

The architecture is unchanged: PilotNet Conv24/36/48/64/64 → Dense128/64 image features; either a three-layer 128-unit MSE head or the same-sized conditional velocity-flow head. Flow uses eight coefficients plus flow time and image features, then a linear decoder returns 30 waypoints. The source is Gaussian noise and inference uses explicit Euler integration.

1. **Frozen CP26:** exact previously selected encoder, normalization and heads; no CP25 training or checkpoint selection.
2. **Continued CP26:** initialize the whole encoder/teacher from the selected CP26 model; train only on CP26 for 10,000 updates, then freeze the encoder and train fresh MSE/flow heads for up to 20,000 updates.
3. **Mixed CP26+CP25:** identical parent, seeds, schedules, budgets and intensity augmentation, with CP25 training samples added.

Both continued conditions select checkpoints on the **same pooled CP26+CP25 validation set**. Thus the continued control has access to CP25 validation for selection, but receives no CP25 training gradients. The pure frozen comparison remains the direct transfer measurement. Both conditions share the original CP26 train-only PCA basis/scale. The encoder initialization is pinned in each `encoder_config.json`; [evaluation_selection.json](evaluation_selection.json) pins selected head hashes before test inference.

The reused head trainer checks generated validation ADE every 1,000 updates and stops after eight stale checks. The continued MSE control stopped at 14,000; both flow heads and the mixed MSE head reached 20,000. Both encoders reached 10,000 updates (about 31–32 seconds each), followed by about 16 seconds for each selected flow-head run. The primary flow comparison therefore has equal update budgets and the same early-stopping rule. Actual counts and timings are recorded in the configs and histories.

No post-generation smoothing, lane snapping, collision rejection or selection of the closest sample is used in the mean-error numbers.

| 20-step flow, mean ADE over all samples/points | Frozen CP26 | Continued CP26 | Mixed CP26+CP25 |
|---|---:|---:|---:|
| **CP25 test: all 755 observations** | **20.2 cm** | **20.0 cm** | **14.3 cm** |
| CP25 first metre | 9.6 cm | 9.6 cm | 8.6 cm |
| CP25 final waypoint | 47.7 cm | 47.1 cm | 32.2 cm |
| CP25 95th percentile of scene ADE | 62.0 cm | 64.2 cm | 45.3 cm |
| CP26 test: all 481 observations | 8.7 cm | 8.6 cm | 9.9 cm |
| CP26 additional: all 269 observations | 7.5 cm | 7.6 cm | 7.8 cm |

These CP26 numbers use **all** eligible test frames, rather than the earlier uniformly sampled 200-frame report. The frozen weights are identical. CP26 evaluations were previously inspected and remain diagnostic. The new mixed model's CP25 acceleration RMS is 0.48 m/s² and sampled diversity is only 1.1 cm: the spread does not represent its much larger actual error or calibrated uncertainty.

MSE remains a strong baseline: mixed-model CP25 ADE is 14.1 cm versus flow's 14.3 cm. This real single-target task still does not establish an accuracy benefit for stochastic generation. The separate synthetic obstacle lesson demonstrates multimodal alternatives.

| CP25 test recording | Observations | Frozen flow | Mixed flow |
|---|---:|---:|---:|
| `bc_left_vol_I` | 191 | 8.0 cm | 5.5 cm |
| `bc_right_vol_I` | 226 | 24.3 cm | 14.4 cm |
| `bc_left_III_test` | 84 | 24.1 cm | 12.8 cm |
| `bc_noise_injection_vol_II` | 254 | 24.5 cm | 21.1 cm |

![Fixed CP25 test examples](road_comparison.png)

One frame per test recording is chosen closest to its temporal median with at least one third of the reference path visible; selection uses no model error. [Native frame provenance](road_comparison.json) is saved. Every column uses the same frame and eight fixed noise samples. These are raw decoded paths, with no display smoothing. Some examples get worse despite the aggregate improvement.

**Failures are retained:** [largest mixed-model error in each test recording](hard_cases.png), with [frame metadata](hard_cases.json). The noisy drive remains particularly difficult. Strong reflections, partial road visibility and approximate global registration/calibration can all affect this comparison; the experiment does not isolate their individual contributions. No absolute map/pose accuracy or real obstacle collision rate is available. The target follows the geometric main route and does not avoid visible vehicles.

![Training and Euler-step results](training_and_steps.png)

[metrics.json](metrics.json) contains pooled, per-recording, recording-macro, first-metre, endpoint, smoothness, diversity and 1/2/5/10/20-step results. `predictions.npz` stores every evaluated path. Both model folders retain actual encoder/head histories, configs, normalization and trained weights.

## Reproduce or use the candidate

From this directory with the existing prepared parent experiment available:

```bash
python prepare.py
python verify.py
python run_experiment.py train
python run_experiment.py evaluate
python report.py
```

Preparation needs NumPy, Pillow, OpenCV, MCAP and MCAP ROS2 support. Training uses the existing TensorFlow environment. Model preparation scripts document local source paths. Reproduce in a separate copy to retain these completed results.

The mixed candidate uses `mixed_cp26_cp25/encoder.keras`, feature mean/scale from `mixed_cp26_cp25/features_learnedcrop.npz`, `mixed_cp26_cp25/runs/learnedcrop_flow/head.keras`, and the inherited `trajectory_basis.npz`. The MSE alternative is stored beside the flow head. This experiment does not silently replace the existing student model or its Colab bundle, because CP26 accuracy regresses slightly.

[Verification](verification.json) checks native joins, source hashes, recording/image separation, complete fork-free actual futures, positive fork exclusion controls, unchanged label eligibility and frozen previous experiment files. [Run manifest](run_manifest.json) pins sources, data, configs, weights and comparisons. This is same-laboratory recording/layout-version transfer with approximate offline labels; it is not evidence of arbitrary new-road or unknown-camera generalization. These test results are now inspected evidence for any future iteration.
