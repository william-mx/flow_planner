# Generate, drive three metres, repeat

[Watch the full MP4](flow_drive.mp4), or view the [short looping preview](preview.gif). The 1600 × 900 video at 30 fps lasts 34.4 seconds and contains **five planning cycles across 15.1 metres** of real CP25 camera footage.

![Looping preview](preview.gif)

Each cycle holds the camera at one position while the trained flow model transforms six Gaussian coefficient samples into trajectories through 20 explicit Euler steps. One fixed sample is highlighted; the others remain visible. The real camera then advances about 3 metres and the process repeats. The steps are actual inference states, not training iterations or an animation blended toward ground truth. Pausing and slowed flow are presentation timing; they do not represent measured inference latency.

The large view projects trajectories onto the road. The right view shows the same paths in the current vehicle frame. The inset follows the recorded vehicle position around the track. Cyan is the generated trajectory; dashed green is the approximate map-centreline evaluation reference. The reference is never supplied to the model. A conservative static hood mask keeps projected lines off the visible vehicle body; it changes display visibility only.

## What moves

The driving sections use **recorded camera/pose motion**, retimed by recorded arc distance to the assumed 1 m/s. The generated plan stays anchored in world coordinates while the camera moves. This is an offline planning replay, not closed-loop vehicle control or a synthesized camera view from following the prediction. The video itself labels that distinction.

The source is `bc_left_vol_I`, a previously evaluated CP25 test recording. Planning frames are 129, 189, 243, 303, 363; playback ends at 427. This is an illustrative recording with good earlier aggregate performance. Frames are the first five retained planning views spaced 3 m ± 0.1 m, without choosing by per-frame prediction error. Actual intervals are 2.975, 3.045, 2.991, 3.046, 3.021 m. No fork/provisional driving occurs in the replay. The camera images are original native 640×360 RGB, with acquisition joins within 225 ns of the saved label clocks.

## What is generated

The model is the fixed **CP26+CP25 velocity-flow model** from the parent experiment: PilotNet image features plus 8 noisy PCA coefficients and flow time enter an MLP with three 128-unit layers. A linear decoder produces 30 `(forward,left)` waypoints covering 3 metres. Model weights stay fixed throughout the video. All six seeds are retained; sample 0 is highlighted without best-of-sample selection.

Noise lives in the eight-coefficient trajectory representation, so initial paths already have correlated structure. No artificial point jitter was added to make the beginning look worse. For smooth video playback, the renderer linearly interpolates between the actual stored Euler states. Early steps are shown more slowly. Generated paths receive no smoothing, lane snapping or rejection.

`sampling.json` pins the encoder, head and representation hashes. `flow_states.npz` preserves all 21 states per planning position, including initial noise. Its final state is checked against ordinary 20-step model inference using the same noise. `replay.json` and `replay.npz` retain frame/pose provenance; `rendering.json` records exact phase times and frame counts.

## Reproduce

From this directory, using the existing environments:

```bash
python prepare.py  # NumPy,MCAP,MCAP-ROS2; original sources needed only here
python sample.py   # TensorFlow; reads the existing fixed parent checkpoint
python render.py  # NumPy,OpenCV,Pillow,imageio-ffmpeg
python check.py
```

`render.py --preview` writes the poster and [six-state contact sheet](convergence_contact_sheet.png) without encoding the full video. Sampling ran on Autoware's 4090; rendering ran locally. No retraining or edits to previous experiments were needed.

[Verification](verification.json) decodes the complete MP4, checks camera pauses and movement, checks continuity across replanning boundaries, checks projection round trips and GIF timing, and verifies all 63 frozen CP25 experiment files remain unchanged. [Manifest](manifest.json) pins the animation inputs, code and outputs. The clip illustrates the mechanism; the parent report retains aggregate errors and difficult cases.
