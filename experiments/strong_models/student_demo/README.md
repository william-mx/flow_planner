Open `structured_trajectory_flow.ipynb` in Google Colab and upload the accompanying
`structured_trajectory_teaching.zip` to `/content`. Run all cells. The notebook
extracts the archive and loads the small supplied TensorFlow models.

The default shows trained real-road predictions, explicit Euler integration and
the synthetic mixture-density comparison. Set `TRAIN_HEADS=True` for the optional
8,000-update head-training loop. It trains new in-memory models and does not
overwrite supplied checkpoints. A GPU is useful for training; no large model
download or private path is required.

Dependencies: TensorFlow, NumPy, Matplotlib, Pillow. Tested with TensorFlow 2.20.
`executed_preview.ipynb` contains saved output. `check_preview.json` and
`check_training.json` record fresh-kernel checks (training smoke:1,000 updates).
`bundle_manifest.json` lists SHA-256 for each included content file.

Targets use approximate map-derived centreline labels and calibrated camera
views. Whole recordings remain in separate splits, but research test recordings
were revisited during iteration. These are exploratory same-track results.
The synthetic scene has two known safe alternatives; real data supply one target.
Do not interpret the narrow real prediction spread as calibrated uncertainty.
The flow has nonzero synthetic collisions; the mixture challenger has none in
6,400 pilot samples. Neither result validates a vehicle controller.

Explicit flow construction follows:
https://facebookresearch.github.io/flow_matching/notebooks/standalone_flow_matching.html
