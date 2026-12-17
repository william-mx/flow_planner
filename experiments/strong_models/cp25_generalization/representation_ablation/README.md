# Flow-60 / Flow-16 / Flow-8 / Flow-4

**Recommendation: keep Flow-8 for the current model.** Twelve matched training runs (three seeds per representation) show no clear benefit from increasing to 16 PCA components. Direct 60-coordinate flow has similar positional accuracy but about 12.6 times the spatial roughness of Flow-8. Flow-4 is viable, but sacrifices geometric detail without a useful reduction in total model size.

This independent experiment was completed on 2026-12-17. All original models, datasets and student notebooks remain unchanged. The new models are candidates; nothing was installed into a driving controller.

## Controlled comparison

All variants share the exact frozen mixed CP26/CP25 PilotNet encoder, feature normalization, recording splits, training examples, three hidden layers of 128 ELU units, Gaussian-source velocity loss and explicit Euler sampler. There is no navigation input or speed prediction. Each decoded path contains 30 vehicle-relative XY points at reference arc distances 0.1–3.0 metres. No output smoothing, centering, map snapping, rejection or best-sample selection is used.

| Variant | Generated state | Decoder | Flow-head parameters |
|---|---|---|---:|
| Flow-60 | 60 centered, normalized XY coordinates | Reshape to 30 XY points; no PCA | 56,892 |
| Flow-16 | 16 PCA coefficients | Linear PCA decoder | 45,584 |
| Flow-8 | 8 PCA coefficients | Exact existing PCA decoder | 43,528 |
| Flow-4 | 4 PCA coefficients | First four components of the same decoder | 42,500 |

The shared encoder has 1,981,732 parameters. Reducing the flow head by four dimensions barely changes the total model size.

PCA and coordinate statistics use the same original CP26 training rows only. This preserves the current Flow-8 decoder exactly; Flow-16 extends that basis and Flow-4 truncates it. PCA coefficient standard deviations have the inherited 0.05 floor. Flow-60 uses per-coordinate standard deviations with a 0.01 m floor, matching the earlier raw-coordinate control. The comparison therefore includes the natural normalization used by each representation.

Training uses 3,983 CP25+CP26 images, 912 validation images, seeds 51/73/97, batch 128, Adam with cosine decay from 1e-3 to 5e-5, and a 20,000-update budget. Checkpoints are selected by generated validation ADE, with eight fixed samples and 20 steps; eight stale checks would stop training. **All 12 runs reached the update limit.** Each head took 15.9–16.9 seconds in the recorded training loop on Autoware's RTX 4090, totaling 194.5 seconds, excluding loading, preparation and final evaluation. This is a fixed-budget comparison, not proof that longer training cannot improve any variant. The reused trainer consumes random numbers differently at different dimensions, so seeds/schedules are shared but minibatch sequences are not identical.

## Accuracy, smoothness and compression

Results use all 755 CP25 test images, all 481 CP26 test images, and a separate 269-image CP26 diagnostic group. Every observation has 32 generated trajectories. The table uses 20 Euler steps and reports mean ± sample standard deviation over three training seeds. This variation is not a confidence interval over recordings. ADE averages errors across every generated sample and all waypoints.

| Model | CP25 ADE (cm) | CP26 ADE (cm) | CP25 endpoint (cm) | Spatial roughness (mm) | Diversity (cm) | PCA reconstruction ADE (cm) |
|---|---:|---:|---:|---:|---:|---:|
| Flow-60 | 14.72 ± 0.02 | 10.25 ± 0.06 | 33.62 ± 0.17 | 60.73 ± 1.90 | 3.22 ± 0.06 | 0.000 |
| Flow-16 | 14.43 ± 0.15 | 9.84 ± 0.04 | 32.82 ± 0.38 | 4.93 ± 0.02 | 1.68 ± 0.07 | 0.068 |
| Flow-8 | 14.26 ± 0.01 | 9.85 ± 0.05 | 32.28 ± 0.07 | 4.83 ± 0.00 | 1.10 ± 0.04 | 0.607 |
| Flow-4 | 14.25 ± 0.02 | 10.41 ± 0.02 | 32.98 ± 0.10 | 4.50 ± 0.01 | 0.52 ± 0.01 | 3.702 |


Spatial roughness is the RMS magnitude of `p[i+1] - 2*p[i] + p[i-1]`, in millimetres. It includes genuine curvature as well as jitter; it is a spatial proxy, not a physical acceleration measurement. The last column reconstructs the true target using its exact coefficients, so it isolates information lost by compression and is not an image-prediction score.

- **Flow-8:** best mean validation ADE (8.327 cm), smooth predictions and a good balance of retained geometry and head size. Keep it as the student/runtime baseline.
- **Flow-16:** essentially ties Flow-8 on CP26 and is slightly worse on CP25. Its lower reconstruction error does not translate into better image-conditioned prediction at this budget.
- **Flow-4:** CP25 ADE differs from Flow-8 by only 0.13 mm, too little to support a useful advantage here. Its CP26 ADE and CP25 endpoint error are worse, and compression alone loses 3.70 cm on CP25 test paths. It is an informative compression demonstration.
- **Flow-60:** avoids PCA reconstruction loss but produces substantially rougher paths. Its larger diversity includes waypoint jitter; it does not demonstrate useful alternate maneuvers or calibrated uncertainty.

[Full metrics](metrics.json) include every seed, recording, step count, first metre, endpoint, spacing, diversity and mean-over-recordings score. [Summary](summary.json) aggregates seeds. [Reconstruction diagnostics](reconstruction_test.json) separate compression loss from prediction loss.

![Same camera images and raw predictions](road_comparison.png)

These are the existing four CP25 evaluation frames, reused without selecting on the new models' errors. Columns use the same eight evaluation noise prefixes and training seed 51. The overlays show predictions only. Projection subdivides straight waypoint segments for display; it does not smooth the trajectories. [Frame selection](visual_selection.json) records the source joins.

![Validation histories, generation steps and horizon error](training_and_steps.png)

## What the experiment can and cannot establish

The shared encoder was originally trained through an eight-component regression teacher. Holding it fixed is the requested clean output-head comparison, but may favor information useful to Flow-8. Jointly training each encoder/head could change the ranking and has not been tested here. More PCA components retain more target detail; the camera encoder and available labels may not support predicting that detail reliably.

The research test recordings have already been inspected in earlier experiments. This is a controlled exploratory comparison on the same laboratory tracks, not new-map confirmation. Ground truth is an approximate map/pose-derived main-route centreline; fork driving stays excluded under the existing selection, although a fork may be visible. One target per image does not establish multimodal route choice. Real collision rates are unavailable.

## Measured inference speed

All rows use **20 Euler steps and one trajectory per image**. Values are median / p95 over 500 synchronous requests, including fresh noise, transfers and CPU output. TensorFlow was measured on Autoware's RTX 4090; TensorRT FP16 with CUDA Graphs was measured on mxck0031's Orin Nano Super 8 GB in its unchanged 25 W mode. Different runtimes mean this is not a hardware-to-hardware comparison.

| Model | RTX 4090, TensorFlow (ms) | Orin, TensorRT predictor (ms) | Orin, with crop preprocessing (ms) |
|---|---:|---:|---:|
| Flow-60 | 1.611 / 5.552 | 0.591 / 0.634 | 7.065 / 7.147 |
| Flow-16 | 1.234 / 1.324 | 0.561 / 0.720 | 7.043 / 7.119 |
| Flow-8 | 1.233 / 1.324 | 0.566 / 0.591 | 7.025 / 7.724 |
| Flow-4 | 1.200 / 1.328 | 0.573 / 0.590 | 7.094 / 7.598 |

The representation makes little practical difference to Orin pipeline latency: all four take approximately **7 ms**, dominated by image preprocessing. The isolated predictor takes about 0.56–0.59 ms. Smaller outputs do not guarantee lower measured latency at this scale. The full-frame preprocessing alternative also stays below 100 ms in every measured request. These are continuous cached-frame tests; live camera acquisition/decoding, ROS, control and competing workloads are excluded. The earlier baseline's paced 10 Hz test is separate and was not repeated for each new representation.

FP16's maximum waypoint difference from the TensorFlow CPU reference ranges from 3.89 to 4.96 mm on 64 checked inputs. This conversion check is separate from the full test-set quality metrics, which use TensorFlow and cached encoder features. Crop-only preprocessing logs the same one-grey-level rounding differences as the previous benchmark. Detailed reports, engines, hashes and timing arrays are in `orin/`; `latency_orin.json` collects the four reports. The TensorFlow timings show some host/runtime variability, especially Flow-60's p95, and should not be treated as intrinsic MLP compute time.

## Reproduction and integrity

`run_ablation.py` calls the existing `run.fit_head` and `run.generate`; it does not replace the original implementations. `protocol.json` pins the data, encoder, cached features, source trainer and configuration before training. `selection_before_evaluation.json` pins all selected heads before evaluating test predictions. `verification.json` checks unchanged source hashes, recording separation, nested orthonormal PCA bases, exact retained Flow-8 statistics, checkpoint selection and reported ADE against saved predictions.

```bash
# Run in a new copy to preserve these completed results.
python run_ablation.py prepare
python run_ablation.py train
python run_ablation.py evaluate
python run_ablation.py benchmark
python report.py
python verify.py
```

The saved predictions include all 12 models at 20 steps. Metrics retain the 1/2/5/10/20-step comparison. Existing checkpoints are skipped by the training command. `prepare_orin.py` exports first-seed weights and TensorFlow references; `export_onnx.py` exports the same operations for TensorRT. Every ONNX export differs from its TensorFlow reference by less than 1 micrometre on 64 checked images. Cached GPU features and CPU export features have small numerical differences, with maximum decoded path effects below 0.75 mm; see `feature_cache_check.json`.
