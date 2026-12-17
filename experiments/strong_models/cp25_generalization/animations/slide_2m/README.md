# Camera and bird's-eye animation for the trajectory slide

These are **idealised teaching illustrations**, as requested. There is no ground-truth/reference curve in either panel. The recorded camera images are real; the displayed trajectories are deliberately corrected to look centred and to leave the vehicle along its forward axis. Do not use these assets to claim raw model accuracy or successful closed-loop control.

| Asset | MP4 | Full-length looping GIF |
|---|---|---|
| Camera panel | [camera.mp4](camera.mp4), 1280 × 720 | [camera.gif](camera.gif), 640 × 360 |
| Bird's-eye panel | [bev.mp4](bev.mp4), 640 × 720 | [bev.gif](bev.gif), 320 × 360 |
| Combined preview | [camera_and_bev.mp4](camera_and_bev.mp4), 1944 × 720 | [camera_and_bev.gif](camera_and_bev.gif), 972 × 360 |

All three versions have the same 37.37-second timeline. MP4s use H.264 at 30 fps; GIFs use 12 fps and retain the whole sequence. The two separate panels can be placed in the slide and started together. Poster PNGs are also included. Styling follows the supplied `How generative models predict driving trajectories (1).png`: pink trajectories, dark teal grid and an upright car icon.

The seven planning views are 1.91–2.07 metres apart. Each camera pauses for 3.2 seconds to show convergence, then the **actual recorded footage** advances at a retimed 1 m/s before the next update. Each newly generated trajectory covers 3 metres; its remaining horizon decreases by the distance travelled. The clip covers 13.94 metres of the held-out CP25 recording `bc_left_vol_I`, native camera frames 129–401. This is the same continuous source clip as the earlier animation, shortened to seven approximately 2-metre segments. No frame was chosen by prediction error.

## Model output versus presentation correction

`sample.py` ran the frozen mixed CP26/CP25 PilotNet encoder and conditional flow-matching MLP on the Autoware RTX 4090. It stored all 20 explicit Euler updates for six Gaussian seeds in `flow_states.npz`. Their endpoints were checked against ordinary inference. The model predicts eight PCA trajectory coefficients, decoded into 30 waypoints. No training was performed, and neither pose nor map is a network input.

`render.py` applies the requested **display-only correction**:

```text
displayed_path(t, s) = ideal_path(s) + blend(s) × [raw_path(t, s) − raw_path(1, s)]
```

The ideal path starts at the vehicle origin, is straight for the first 18 cm and joins the map's lane centre with a broad quintic blend by 135 cm. This smoothly reconciles vehicle alignment with offsets in the recorded driving. From there it follows the map centre. The correction is recomputed as the recorded vehicle moves. The same spatial blend anchors the raw noise residual, so every displayed sample starts aligned with the car, while its initial uncertainty converges to the idealised route. The planning endpoint is therefore map-corrected, and the displayed convergence is **not the untouched learned flow**. The map is used internally for this correction; it is not shown as a reference curve. A small illustration label is embedded in each panel.

`presentation_states.npz` preserves the corrected planning states separately from the untouched model states. The renderer interpolates between Euler states and slows early updates for visibility; the 3.2-second pause is presentation timing, not inference latency. Sample zero is highlighted throughout, with no error-based sample selection.

## Reproduction and verification

Call flow: `prepare.py` reuses the already verified camera replay and selects 2-metre planning views → `sample.py` saves raw flow states on Autoware → `render.py` makes the corrected slide assets → `check.py` checks geometry, full video decoding, GIF durations, camera continuity and frozen parent hashes.

For local preparation/rendering, the existing `/tmp/vayro-mcap-audit-312/bin/python` environment supplies NumPy, OpenCV, Pillow and imageio-ffmpeg. Sampling used Autoware's existing `/home/konoha/training/generative_vision/.venv/bin/python` environment. No dependencies were installed. `replay.json`, `sampling.json`, `rendering.json`, `verification.json` and `manifest.json` record selection, hashes and checks. The original experiments, weights, dataset and previous animation remain unchanged.
