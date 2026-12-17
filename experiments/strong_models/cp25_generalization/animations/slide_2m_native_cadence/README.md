# Native-cadence trajectory animation

This revision fixes uneven RGB motion in the first slide export. The source clip is clean: 273 distinct, consecutive camera images, approximately 15 Hz, with timestamp gaps of 66.655–66.900 ms. The previous renderer selected images by estimated distance to force 1 m/s playback. That created uneven frame repetition and one skipped image. Its GIF was also reduced to 12 fps.

Here, **every camera image is shown in order at the native nominal 15 Hz cadence**. The 30 fps MP4 repeats each driving image exactly twice. No images are interpolated or generated. Total driving time is 18.133 seconds versus 18.149 seconds in the recorded timestamps, a 16 ms difference from normalising the tiny clock variation to nominal 15 Hz. The GIFs use 15 fps. This preserves the source's temporal resolution; the original camera captured approximately 15 distinct images per second.

The planning demonstration is spatial: **3 metres of lookahead**, with a fresh plan after approximately **2 metres travelled**. Vehicle speed follows the actual recording and is not forced to 1 m/s. Camera pauses of 3.2 seconds deliberately show trajectory convergence; footage then resumes in native frame order. The revised animations are 41.53 seconds long, including these pauses.

| View | Video | Full looping GIF |
|---|---|---|
| Camera | [camera.mp4](camera.mp4) | [camera.gif](camera.gif) |
| Bird's-eye map | [bev.mp4](bev.mp4) | [bev.gif](bev.gif) |
| Combined | [camera_and_bev.mp4](camera_and_bev.mp4) | [camera_and_bev.gif](camera_and_bev.gif) |

[original_camera_15fps.mp4](original_camera_15fps.mp4) provides the complete native RGB sequence without overlays or pauses for direct comparison. The camera, BEV and combined animation exports share one timeline and can be started together on the slide.

The overlay is the same explicitly **idealised teaching illustration** as the previous `slide_2m` version: centred and aligned with the vehicle, with no ground-truth/reference curve. It is not untouched model output or a car driven by the prediction. The frozen parent renderer supplies the drawing functions and correction; `render_native.py` changes only camera scheduling and export cadence. No model inference, training or dataset changes were required.

`camera_timeline.npz` records the source image index of every output frame. `check.py` verifies that all source images appear consecutively, every driving image is repeated exactly twice, panels/GIFs share a full timeline, decoded video matches the expected camera images, and all 26 frozen parent files remain unchanged. `rendering.json`, `verification.json` and `manifest.json` record timing, checks and hashes. Use the existing `/tmp/vayro-mcap-audit-312/bin/python` environment to run the renderer and checker.
