# Local data and reproduction

The repository includes trained weights and generated results. Raw recordings, prepared image/trajectory datasets, per-example feature caches, camera replay/reference frames, per-frame eligibility arrays and ZIP bundles containing data stay outside Git. Their expected paths, sizes and hashes are listed in [local_only.json](../artifacts/local_only.json). Curated camera overlays and videos remain published visual results.

## Attach existing datasets

The helper takes directories containing the **original experiment-relative paths**, checks file sizes, optionally verifies SHA256, and creates ignored symlinks under `experiments/`. It refuses to overwrite an existing file or a different symlink. It prints missing dependencies; partial attachment can be useful when only one experiment is needed.

```bash
python scripts/attach_local_data.py /path/to/generative_trajectory_planning --check-hash
```

On the original workstation, the complete set is available from two roots:

```bash
python scripts/attach_local_data.py \
  /home/william/PhDWorkspace/DriverGaze360-X/generative_trajectory_planning \
  /home/william/data/flow_planner --check-hash
```

The second directory contains recovered Autoware files, including the calibrated dataset that was previously available only on the training server. Symlinks do not alter source files. Do not write new training output over archived runs or linked datasets; work in a separate experiment copy and change output paths before retraining.

## Notebooks

Install `requirements-tools.txt` for notebook execution and optional preparation/export tools. Open the synthetic notebook with its working directory set to `experiments/`; it can generate its toy data itself. In Colab, clone this repository into `/content`, fetch the required LFS assets, and `%cd /content/flow_planner/experiments` before running its setup cell.

The structured real-road notebook lives in `experiments/strong_models/student_demo/`. Attach its private `data.npz` and set that folder as the notebook working directory. Its optional synthetic appendix uses `synthetic_data.npz`. The historical ZIP upload path remains supported if you have the local teaching bundle. Executed notebooks are retained for inspection; merely opening one does not rerun training. This classroom notebook uses the earlier CP26-only model, whereas `models/current/` contains the mixed CP25+CP26 model.

## Verification

```bash
# Portable checks without any camera dataset:
python -m unittest discover -s tests -v
python scripts/verify_artifacts.py

# With the original datasets attached: verify all 12 representation runs,
# recording splits, raw prediction ADE, selected checkpoints and runtime arrays.
python experiments/strong_models/cp25_generalization/representation_ablation/verify.py
```

The historical verification script rewrites its own verification receipt. Run it in a disposable copy if you need to preserve every archived file byte. Other historical verification/preparation scripts may require the original MCAP files, maps and calibration exports outside this experiment tree; their pinned paths/hashes are in their source manifests. The import verification checks published bytes and does not claim to reconstruct those external inputs.

## Reproduce training

Follow the stage-specific README linked from the [experiment index](EXPERIMENTS.md). The latest ablation's `run_ablation.py` imports the preserved parent trainer using relative paths, which this layout retains. It needs the local CP26 student dataset, CP25 dataset, selected encoder and mixed feature cache. Its `prepare`, `train`, `evaluate`, and `benchmark` commands retain the original protocol. Checkpoints already present are skipped; use a separate working copy/output directory for a fresh run.

TensorFlow models and plain NumPy decoders are portable. ONNX exports and export scripts are included. TensorRT engine files are retained as measured artifacts, not promised to deserialize on another Jetson or TensorRT release. The device benchmark READMEs record the tested environment and engine-building commands. TensorRT, CUDA Python bindings and the Jetson runtime are optional device-specific dependencies, not part of the classroom installation.

Two archived maintenance scripts, `strong_models/package_lessons.py` and `strong_models/freeze_results.py`, also refer to the separate historical `generative_vision` project. Their cross-project entry points are preserved as provenance, not standalone commands for this repository. Training, evaluation and the new artifact verification do not require that project. The slide preparation script also records the hash of the original locally stored slide design.

## Publishing new work

Keep large weights/results in Git LFS and datasets outside Git. Current private dependencies are individually ignored, rather than ignoring all NPZ files (many NPZ files are required results). When adding a new dataset or cache, add its path to `.gitignore` before staging. Inspect `git diff --cached --stat` and `git lfs ls-files` before committing.
