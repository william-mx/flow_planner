# Experiment and result index

All original files are preserved under `experiments/`. This index separates stages so that an earlier result or model is not mistaken for the current recommendation.

| Stage | Code, reports and outputs | What it establishes |
|---|---|---|
| Initial synthetic and camera experiments | [Original README](../experiments/README.md), [training](../experiments/train.py), [evaluation](../experiments/evaluate.py), [verification](../experiments/verify.py), [results](../experiments/results/) | Explicit MSE versus flow matching; initial narrow PilotNet and direct-60 baseline |
| Broader model search | [Strong-model README](../experiments/strong_models/README.md), [40-head table](../experiments/strong_models/experiments.csv), [trainer](../experiments/strong_models/run.py) | Original PilotNet, MobileNetV3Small, EfficientNetV2B0 and task-trained encoders; MSE, velocity flow, anchored flow, endpoint flow and Gaussian mixture |
| Camera alignment and representation | [Rectification code](../experiments/strong_models/rectify_views.py), [selected model](../experiments/strong_models/rectified/), [raw-60 controls](../experiments/strong_models/raw_controls/), [independent repeat](../experiments/strong_models/rectified_seed73/) | Correct framing and structured output greatly reduce jitter; includes failures and repeat runs |
| Teaching materials | [Student notebook and README](../experiments/strong_models/student_demo/), [synthetic model results](../experiments/strong_models/synthetic/) | CP26-only classroom bundle and genuine two-route obstacle example |
| CP25 recording transfer | [Report](../experiments/strong_models/cp25_generalization/README.md), [training/evaluation](../experiments/strong_models/cp25_generalization/run_experiment.py), [verification](../experiments/strong_models/cp25_generalization/verify.py) | Frozen CP26, continued CP26 and mixed CP25+CP26, excluding fork driving |
| Flow-60 / 16 / 8 / 4 | [Report](../experiments/strong_models/cp25_generalization/representation_ablation/README.md), [runner](../experiments/strong_models/cp25_generalization/representation_ablation/run_ablation.py), [verification](../experiments/strong_models/cp25_generalization/representation_ablation/verify.py) | Twelve matched head runs, raw XY versus PCA, 1/2/5/10/20 steps and device latency |
| Device measurements | [RTX 4090](../experiments/strong_models/cp25_generalization/performance/rtx4090_mixed/), [Orin baseline](../experiments/strong_models/cp25_generalization/performance/orin_mxck0031/README.md), [all four representations](../experiments/strong_models/cp25_generalization/representation_ablation/orin/) | Export parity, TensorRT engines, timing arrays, cached-frame and paced tests |

## Figures, curves and animations

- [Raw road predictions across all four representations](../experiments/strong_models/cp25_generalization/representation_ablation/road_comparison.png).
- [Latest training curves, step-count comparison and horizon error](../experiments/strong_models/cp25_generalization/representation_ablation/training_and_steps.png).
- [CP25 transfer road comparison](../experiments/strong_models/cp25_generalization/road_comparison.png) and [retained hard cases](../experiments/strong_models/cp25_generalization/hard_cases.png).
- [Original synthetic noise-to-trajectory animation](../experiments/results/synthetic/generation.gif).
- [Flow-driving animation and provenance](../experiments/strong_models/cp25_generalization/animations/flow_drive/README.md).
- [Slide camera/map MP4 and GIF, with native camera cadence](../experiments/strong_models/cp25_generalization/animations/slide_2m_native_cadence/README.md).

The slide animations deliberately use idealized, map-centered presentation trajectories as requested during their creation. They are teaching illustrations, not raw-model accuracy evidence. Their READMEs and state arrays preserve that distinction. Raw numerical predictions and the comparison figures are the quality evidence.

## Historical receipts

JSON manifests retain source hashes, recording/frame identifiers, split definitions and checkpoint-selection evidence. Old absolute paths describe the original machines and are not rewritten to imply that this repository was the original training location. The new [import manifest](../artifacts/import_manifest.json) records the byte-preserving consolidation. Remote-only logs and results were recovered from Autoware and are marked accordingly.

Original bundle-validation receipts also cover teaching ZIP files that included private data. Those ZIPs remain local, while their unpacked notebooks, code, figures and models are published here. The original source notebooks are referenced by hash; only the trajectory code derived from their architecture is included.
