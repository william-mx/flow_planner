# Recommended mixed CP25+CP26 Flow-8 model

This bundle copies the **existing selected mixed-training model**, without retraining or changing its weights. It is not one of the newly trained representation-ablation heads. [Provenance](provenance.json) gives original paths and SHA256 hashes. Only the feature mean and scale were extracted from the private feature cache; no per-image features or training images are included.

| Stage | Operation |
|---|---|
| Input | Already calibrated grayscale image, `[batch,66,200,1]`, float32 in `[0,1]` |
| Encoder | Conv24/36/48 with 5×5 kernels, stride 2; Conv64/64 with 3×3 kernels, stride 1; same padding and ReLU; flatten; Dense128/64 with ELU |
| Normalize | `(features - mean) / scale`, using saved training statistics |
| Flow head | Concatenate 64 features, 8 noisy coefficients, 1 flow time; Dense128/128/128 ELU; Dense8 velocity |
| Generate | Gaussian source; `z += velocity / steps`, with `t = step / steps` |
| Decode | `(z * scale) @ basis + mean`; reshape to `[30,2]` |
| Output | Vehicle-relative metres, rear-axle reference, x forward / y left |

The encoder has 1,981,732 parameters and the flow head 43,528. Reference waypoints correspond to 0.1–3.0 metres along the target path. Generated point spacing is learned and may depart from exactly 10 cm. Flow time is a mathematical interpolation variable; it does not represent driving time. No current speed, vehicle pose or map location is supplied to the network.

## Camera preprocessing matters

Training images were normalized to a fixed training camera using a static, per-recording calibration warp. The canonical image is 640×360 RGB, cropped to `(left=0, top=173, right=640, bottom=260)`, converted to grayscale using Pillow, and resized bilinearly to 200×66. Intensities are divided by 255.

Use the existing calibrated processing code in [rectify_views.py](../../experiments/strong_models/rectify_views.py) and the [benchmark preprocessing implementation](../../experiments/strong_models/cp25_generalization/performance/orin_mxck0031/benchmark_orin.py). The [saved rectification metadata](../../experiments/strong_models/rectification.json) records the historical transforms. An arbitrary raw camera image must not simply be resized to fit this model: the correct camera transform is required.

The [portable example](../../examples/predict.py) accepts the finished crop and exposes each inference operation. It returns every intermediate decoded state for animation. It does not center, smooth, snap or reject generated paths. For optimized deployment, use the archived ONNX/TensorRT export code; serialized TensorRT engines are hardware/runtime specific and should be rebuilt when the environment changes.
