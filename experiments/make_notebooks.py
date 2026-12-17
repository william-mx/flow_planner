"""Build two self-contained teaching notebooks; core maths remain visible in cells."""
import ast
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parent


def definitions(filename, names):
    source = (ROOT / filename).read_text()
    tree = ast.parse(source)
    return "\n\n".join(ast.get_source_segment(source, node) for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names)


def cell(kind, source):
    result = dict(cell_type=kind, metadata={}, source=textwrap.dedent(source).strip()+"\n")
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def save(name, cells):
    notebook = dict(cells=cells, nbformat=4, nbformat_minor=5,
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python", version="3.12"),
                      colab=dict(name=name, provenance=[])))
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:03d}"
    (ROOT / name).write_text(json.dumps(notebook, indent=1))


setup = cell("code", '''
import os, json, time, zipfile
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Model, layers

tf.keras.utils.set_random_seed(41)
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)
print("TensorFlow:", tf.__version__, "GPUs:", tf.config.list_physical_devices("GPU"))

# In Colab: upload generative_trajectory_planning_teaching.zip in the Files panel.
# No Drive account, API key, external model or flow-matching library is required.
archive = Path("/content/generative_trajectory_planning_teaching.zip")
if archive.exists() and not Path("/content/generative_trajectory_planning").exists():
    with zipfile.ZipFile(archive) as z:
        z.extractall("/content")
candidates = [Path.cwd(), Path.cwd()/"generative_trajectory_planning", Path("/content/generative_trajectory_planning")]
ROOT = next((p for p in candidates if (p/"models.py").exists()), Path.cwd())
print("Experiment folder:", ROOT)
''')

geometry = cell("code", 'DISTANCE_M = np.arange(1, 31, dtype=np.float64) * .1\n\n' + definitions("data.py", ["resample_path", "synthetic_dataset", "collision_flags"]))
heads = cell("code", definitions("models.py", ["regression_head", "flow_head", "euler_sample"]))

explicit_training = cell("code", '''
# Only condition construction differs between synthetic obstacle data and camera features.
# Three hidden layers of 128 are used in BOTH heads.
def fit_heads(condition_train, target_train, condition_val, target_val,
              regression_updates=2500, flow_updates=12000):
    regression = regression_head(condition_train.shape[1])
    flow = flow_head(condition_train.shape[1])
    optimizer_mse = tf.keras.optimizers.Adam(1e-3)
    optimizer_flow = tf.keras.optimizers.Adam(1e-3)
    c_train = tf.constant(condition_train, tf.float32)
    y_train = tf.constant(target_train, tf.float32)
    c_val = tf.constant(condition_val, tf.float32)
    y_val = tf.constant(target_val, tf.float32)
    val_noise = tf.random.stateless_normal(y_val.shape, [8, 41])
    val_t = tf.random.stateless_uniform((len(y_val), 1), [9, 41])

    @tf.function
    def regression_step(c, target):
        with tf.GradientTape() as tape:
            prediction = regression(c, training=True)
            loss = tf.reduce_mean(tf.square(prediction-target))
        gradients = tape.gradient(loss, regression.trainable_variables)
        optimizer_mse.apply_gradients(zip(gradients, regression.trainable_variables))
        return loss

    @tf.function
    def flow_step(c, x1):
        x0 = tf.random.normal(tf.shape(x1))     # random trajectory, 60 numbers
        t = tf.random.uniform((tf.shape(x1)[0], 1))  # FLOW time, not driving time!
        xt = (1-t)*x0 + t*x1                  # straight interpolation during training
        target_velocity = x1-x0              # derivative of this interpolation
        with tf.GradientTape() as tape:
            velocity = flow([c, xt, t], training=True)
            loss = tf.reduce_mean(tf.square(velocity-target_velocity))
        gradients = tape.gradient(loss, flow.trainable_variables)
        optimizer_flow.apply_gradients(zip(gradients, flow.trainable_variables))
        return loss

    histories = {}
    for name, updates in [("regression", regression_updates), ("flow", flow_updates)]:
        history, best, best_weights = [], float("inf"), None
        start = time.perf_counter()
        for step in range(1, updates+1):
            indices = tf.random.uniform((128,), maxval=len(y_train), dtype=tf.int32)
            c, y = tf.gather(c_train, indices), tf.gather(y_train, indices)
            loss = regression_step(c, y) if name=="regression" else flow_step(c, y)
            if step % 250 == 0:
                if name=="regression":
                    val_loss = tf.reduce_mean(tf.square(regression(c_val, training=False)-y_val))
                    model = regression
                else:
                    xt = (1-val_t)*val_noise + val_t*y_val
                    val_loss = tf.reduce_mean(tf.square(flow([c_val, xt, val_t], training=False)-(y_val-val_noise)))
                    model = flow
                history.append((step, float(loss), float(val_loss)))
                if float(val_loss)<best:
                    best, best_weights = float(val_loss), model.get_weights()
        model.set_weights(best_weights)
        histories[name] = np.asarray(history)
        print(name, "seconds:", round(time.perf_counter()-start, 2), "best validation loss:", best)
    return regression, flow, histories
''')

draw = cell("code", definitions("evaluate.py", ["draw_paths", "path_metrics"]))

synthetic = [
    cell("markdown", """
    # 1. Why generate trajectories instead of averaging them?

    A car observes an obstacle. Passing on either side is valid. The observation contains no command selecting one side.
    We deliberately give **exactly the same condition two labels**. A deterministic MSE regressor learns their conditional mean, which can run through the obstacle.

    A flow model learns a velocity field moving random 60-dimensional trajectories toward a distribution of valid trajectories. Different random seeds can select different sides.

    This notebook uses TensorFlow, a three-layer MLP and explicit Euler integration. It requires no pretrained weights. Use a Colab GPU for training; saved pilot weights give an immediate preview if the teaching bundle is available.

    **Geometry:** 30 waypoints at 0.1…3.0 metres of path arc length, x forward/y left. A constant **assumed** speed of 1 m/s makes this a 3 s horizon. We do not predict speed. The flow time `t` is an artificial integration variable from 0 to 1, unrelated to those 3 driving seconds.
    """), setup,
    cell("markdown", """
    ## Build two alternatives for each scene

    We create a smooth detour and resample it by cumulative distance. Sampling x positions directly would give uneven spacing on curves.
    An obstacle is `(forward, left, radius)`. Both paths share the identical obstacle vector. Split entire scenes **before** expanding the two labels, so the same scene cannot enter two splits.
    """), geometry,
    cell("code", '''
data = synthetic_dataset()
train_scene, val_scene = data["split"]=="train", data["split"]=="val"
condition = np.repeat(data["condition"], 2, axis=0)
paths = data["targets"].reshape(-1, 60)
train, val = np.repeat(train_scene, 2), np.repeat(val_scene, 2)
# Train-only centering and a fixed 0.5 m scale improve numerical conditioning.
# The mean is common to every scene; it does not reveal the selected alternative.
mean, scale = paths[train].mean(axis=0), np.float32(.5)
target = (paths-mean)/scale
print("Scenes by split:", {s:int((data["split"]==s).sum()) for s in ["train","val","test"]})
print("One path:", paths.shape[1], "coordinates; valid target collision rate:", collision_flags(data["targets"], data["obstacles"]).mean())
'''),
    cell("markdown", """
    ## Two small heads and one explicit sampler

    Regression: `condition -> 128 -> 128 -> 128 -> 60 coordinates`.

    Flow: `[condition, 60 noisy coordinates, 1 time] -> 128 -> 128 -> 128 -> 60 velocities`.

    The output has **no activation**: coordinates and velocities can be positive or negative. We adapt the objective from [Meta's standalone example](https://facebookresearch.github.io/flow_matching/notebooks/standalone_flow_matching.html). That example samples with midpoint integration; here we intentionally use Euler.
    """), heads,
    cell("markdown", """
    ## Training samples and losses

    Regression minimizes `mean((predicted_path - target_path)**2)`.

    Flow draws `x0 ~ Normal(0, I)` and `t ~ Uniform(0, 1)`, then constructs:

    `xt = (1 - t)*x0 + t*x1` and `target_velocity = x1 - x0`.

    It minimizes `mean((predicted_velocity - target_velocity)**2)`. This is still MSE, but the **prediction target changes**. The interpolation is a training construction; inference follows the learned field and need not be a straight line in trajectory space.
    The code below is a compact classroom loop. The measured pilot script also decays the learning rate and writes checkpoints every 250 updates.
    """), explicit_training,
    cell("code", '''
TRAIN_MODELS = False  # Set True to run the explicit training loops above.
saved = ROOT/"results/synthetic"
histories = None
if TRAIN_MODELS or not (saved/"flow/head.keras").exists():
    regression, flow, histories = fit_heads(condition[train], target[train], condition[val], target[val])
else:
    regression = tf.keras.models.load_model(saved/"regression/head.keras")
    flow = tf.keras.models.load_model(saved/"flow/head.keras")
    normalization = np.load(saved/"normalization.npz")
    mean, scale = normalization["mean"], normalization["scale"]
    print("Loaded measured pilot. Set TRAIN_MODELS=True to train your own models.")
'''), draw,
    cell("code", '''
test_rows = np.flatnonzero(data["split"]=="test")
scene = test_rows[0]  # Fixed held-out example; not selected for appearance.
c = data["condition"][scene:scene+1]
noise = np.random.default_rng(2026).normal(size=(32,60)).astype(np.float32)
conditions = np.repeat(c, 32, axis=0)
regressed = (regression(c, training=False).numpy()*scale+mean).reshape(1,30,2)
fig, axes = plt.subplots(1, 6, figsize=(24,4), constrained_layout=True)
draw_paths(axes[0], regressed, data["obstacles"][scene], data["targets"][scene], "MSE regression")
for ax, steps in zip(axes[1:], [1,2,5,10,20]):
    generated, _ = euler_sample(flow, conditions, noise, steps)
    generated = (generated.numpy()*scale+mean).reshape(32,30,2)
    draw_paths(ax, generated, data["obstacles"][scene], data["targets"][scene], f"Flow: {steps} steps")
plt.show()
'''),
    cell("code", '''
# Same initial noise, shown along its integration path. No smoothing or safety filter.
_, history = euler_sample(flow, conditions[:12], noise[:12], steps=20)
history = (history.numpy()*scale+mean).reshape(21,12,30,2)
fig, axes = plt.subplots(1,5,figsize=(20,4),constrained_layout=True)
for ax, step in zip(axes,[0,1,5,10,20]):
    draw_paths(ax, history[step], data["obstacles"][scene], data["targets"][scene], f"t={step/20:g}")
    if step==0: ax.set(xlim=(-1,4), ylim=(-2,2))
plt.show()
'''),
    cell("code", '''
# All held-out scenes, 32 independent noise samples per scene. No best-example selection.
condition_test = np.repeat(data["condition"][test_rows], 32, axis=0)
noise_test = np.random.default_rng(2026).normal(size=(len(condition_test),60)).astype(np.float32)
truth = data["targets"][test_rows]
baseline = (regression(data["condition"][test_rows],training=False).numpy()*scale+mean).reshape(-1,1,30,2)
print("MSE:", path_metrics(baseline, truth), "collision:", collision_flags(baseline, data["obstacles"][test_rows]).mean())
for steps in [1,2,5,10,20]:
    prediction = euler_sample(flow, condition_test, noise_test, steps)[0].numpy()
    prediction = (prediction*scale+mean).reshape(-1,32,30,2)
    print(steps, "steps:", path_metrics(prediction,truth), "collision:", collision_flags(prediction,data["obstacles"][test_rows]).mean())
'''),
    cell("code", '''
# Warmed GPU timing, including synchronization. Excludes notebook plotting and camera I/O.
@tf.function
def timed_generation():
    return euler_sample(flow, tf.constant(c), tf.random.normal((1,60)), steps=10)[0]
for _ in range(10): timed_generation().numpy()
milliseconds=[]
for _ in range(100):
    start=time.perf_counter()
    timed_generation().numpy()  # wait for the GPU result before stopping the timer
    milliseconds.append(1000*(time.perf_counter()-start))
print("10 steps, median / p95 [ms]:",np.percentile(milliseconds,[50,95]))
if histories is None:
    histories={name:np.asarray([[h["step"],h["train_loss"],h["val_loss"]] for h in json.loads((saved/name/"history.json").read_text())]) for name in ["regression","flow"]}
fig,axes=plt.subplots(1,2,figsize=(10,3),constrained_layout=True)
for ax,(name,h) in zip(axes,histories.items()):
    ax.plot(h[:,0],h[:,2]); ax.set(title=name+" validation loss",xlabel="Updates",yscale="log"); ax.grid(alpha=.2)
plt.show()
'''),
    cell("markdown", """
    ## What this example establishes

    It demonstrates an advantage over deterministic averaging on an explicitly ambiguous problem. It does **not** make every generated path safe. Collision rates use continuous segment intersection with a circular obstacle inflated by a toy 10 cm vehicle radius. Grey dashed lines are the two known alternatives. There is no vehicle dynamics model or controller.

    Mean ADE measures a typical sample; minADE@32 measures whether at least one of 32 proposals matches a target. Always disclose K. Diversity alone is not quality. Smoothness is RMS acceleration using the assumed 0.1 s waypoint interval; spacing error checks whether raw outputs respect 10 cm sampling. More integration steps can reduce collisions while retaining or increasing local jitter.

    **Class exercise:** add a left/right navigation command to the condition. Once the command selects an alternative, the deterministic model no longer needs to average both paths. Then vary obstacle positions, remove one maneuver from training, or reduce Euler steps. A model cannot recover an unsupported maneuver just because its output is stochastic.
    """)]
save("01_synthetic_multimodal_flow.ipynb", synthetic)

real = [
    cell("markdown", """
    # 2. From PilotNet steering to generative centreline trajectories

    This notebook changes the first example's obstacle vector to **camera features**. The MLP, flow objective and Euler sampler stay the same.

    We reuse the five convolutions and 100/50/10 dense layers from the existing TensorFlow PilotNet notebook. The original steering output is replaced with a 60-value trajectory head. No compatible original checkpoint was available locally, so the supplied parent encoder was newly trained on **four training recordings only** using centreline regression. It is not a recovered pretrained steering model.

    Start with frozen cached features. The pilot also fine-tunes the encoder jointly for both heads, starting from the same pinned parent. Original PilotNet experiments and source data are unchanged.

    Upload and extract `generative_trajectory_planning_teaching.zip` in Colab. Select a GPU for training. TensorFlow, NumPy, Matplotlib and Pillow are sufficient; MCAP readers are needed only to rebuild the prepared data from source bags.
    """), setup,
    cell("code", '''
data = np.load(ROOT/"datasets/real.npz")
manifest = json.loads((ROOT/"datasets/real_manifest.json").read_text())
train, val, test = [data["split"]==s for s in ["train","val","test"]]
for s in ["train","val","test"]:
    print(s, int((data["split"]==s).sum()), sorted(set(data["recording"][data["split"]==s])))
assert not set(data["recording"][train]) & set(data["recording"][~train])
images = data["images"].astype(np.float32)/255.
normalization = np.load(ROOT/"results/real/normalization.npz")
mean, scale = normalization["mean"], normalization["scale"]
targets = (data["targets"].reshape(-1,60)-mean)/scale
print("Image shape:",images.shape[1:],"Trajectory shape:",targets.shape[1:])
'''),
    cell("markdown", """
    ## Understand the labels before training

    Images are cropped from native 640×360 to rows 160:270, converted to grayscale and resized to 200×66. No flips are applied. A flip would also require negating the left coordinate and any left/right navigation command.

    Pose is an approximate rear-axle reference `(map_x, map_y, yaw)`. We choose the closest point on the fixed **closed outer centreline**, then advance 0.1…3.0 m along its arc in the vehicle's driving direction. The map contains disconnected routes; these must never be concatenated. The closed route can wrap at its endpoint. The actual pose is retained so a vehicle offset from the line still has an offset target.

    Transform to vehicle coordinates: `forward = cos(yaw)*dx + sin(yaw)*dy`, `left = -sin(yaw)*dx + cos(yaw)*dy`. A 3 m arc on a sharp curve need not end 3 m in front of the vehicle. It may leave the camera view.

    Pose/map/calibration are offline pseudo-labels with unverified absolute accuracy. The recordings share one physical map, so this split tests held-out drives, not unseen-road generalization. The experiment selects engineering-screened rows without changing the source eligibility flags. No synchronized high-level navigation command is present; we do **not** infer a command from the future target.
    """),
    cell("code", '''
from PIL import Image
display(Image.open(ROOT/"datasets/prepared_pairs.png"))
# Show the actual network input alongside its target, including any lateral offset.
row=np.flatnonzero(test)[0]
fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
axes[0].imshow(images[row,:,:,0],cmap="gray"); axes[0].set_title("PilotNet input: 66 × 200 grayscale"); axes[0].axis("off")
axes[1].plot(data["targets"][row,:,0],data["targets"][row,:,1],"o-"); axes[1].plot(0,0,"ko")
axes[1].set(xlabel="forward [m]",ylabel="left [m]",aspect="equal",title="Next 3 m at 10 cm arc spacing")
plt.show()
'''),
    cell("markdown", """
    ## Keep the encoder familiar

    Architecture: Conv24/36/48 (5×5, stride2), Conv64/64 (3×3), flatten, Dense100/50/10, with the original dropout layers. Those ten features are the condition for either head. During frozen feature extraction we use `training=False`, so dropout is disabled and the same image always has the same condition.

    If navigation is available in another dataset, append its one-hot vector to these features for **both** heads, for example `condition = tf.concat([features, navigation_one_hot], axis=1)`.
    """),
    cell("code", definitions("models.py", ["pilotnet_encoder", "regression_head", "flow_head", "euler_sample"])),
    cell("code", '''
saved=ROOT/"results/real"
encoder=tf.keras.models.load_model(saved/"parent/encoder.keras")
encoder.trainable=False
features=np.concatenate([encoder(images[i:i+128],training=False).numpy() for i in range(0,len(images),128)])
print("Condition shape:",features.shape,"Encoder parameters:",encoder.count_params())
print(json.dumps(json.loads((saved/"lineage.json").read_text()),indent=2))
'''),
    cell("markdown", """
    ## Reuse exactly the first notebook's training construction

    The head receives ten image features instead of three obstacle coordinates. Its output remains 60 values. Flow training still draws 60 noise values and one scalar time, constructs the interpolated trajectory, and predicts velocity. Normalization uses the training set only. The optional training below writes no original checkpoints.
    """), explicit_training,
    cell("code", '''
TRAIN_HEADS=False  # True: learn your own frozen-feature comparison, using the explicit loop.
if TRAIN_HEADS:
    regression,flow,histories=fit_heads(features[train],targets[train],features[val],targets[val],flow_updates=10000)
else:
    regression=tf.keras.models.load_model(saved/"frozen_regression/head.keras")
    flow=tf.keras.models.load_model(saved/"frozen_flow/head.keras")
'''),
    cell("markdown", """
    ## Optional joint fine-tuning

    Freezing is useful to isolate the head comparison. Fine-tuning lets image features adapt to velocity prediction. Reload the **same parent** before each comparison; do not fine-tune the regression encoder and then give only that changed encoder to flow. Use a smaller learning rate. Training dropout remains enabled, as in the original PilotNet.

    The cell below shows the complete joint flow update. The measured pilot ran 4,000 updates with training recordings only, and selected a checkpoint with fixed validation noise. The script `train.py` also runs the matched MSE fine-tune. Run the synthetic experiment first.
    """),
    cell("code", '''
RUN_JOINT_DEMO=False  # Optional short exercise, separate in-memory models.
joint_encoder=tf.keras.models.load_model(saved/"parent/encoder.keras")
joint_encoder.trainable=True
joint_head=tf.keras.models.load_model(saved/"frozen_flow/head.keras")
joint_optimizer=tf.keras.optimizers.Adam(1e-4)

@tf.function
def joint_flow_update(image_batch,x1):
    x0=tf.random.normal(tf.shape(x1))
    t=tf.random.uniform((tf.shape(x1)[0],1))
    xt=(1-t)*x0+t*x1
    with tf.GradientTape() as tape:
        image_features=joint_encoder(image_batch,training=True)
        velocity=joint_head([image_features,xt,t],training=True)
        loss=tf.reduce_mean(tf.square(velocity-(x1-x0)))
    variables=joint_encoder.trainable_variables+joint_head.trainable_variables
    gradients=tape.gradient(loss,variables)
    joint_optimizer.apply_gradients(zip(gradients,variables))
    return loss

if RUN_JOINT_DEMO:
    rng=np.random.default_rng(41)
    training_rows=np.flatnonzero(train)
    for step in range(250):
        rows=rng.choice(training_rows,128)
        loss=joint_flow_update(images[rows],targets[rows])
    print("Last training velocity loss:",float(loss))
'''), draw,
    cell("code", '''
# Frozen-feature comparison, a fixed held-out image, 32 noise seeds.
row=np.flatnonzero(test)[0]
noise=np.random.default_rng(2026).normal(size=(32,60)).astype(np.float32)
conditions=np.repeat(features[row:row+1],32,axis=0)
baseline=(regression(features[row:row+1],training=False).numpy()*scale+mean).reshape(1,30,2)
fig,axes=plt.subplots(1,6,figsize=(24,5),constrained_layout=True)
draw_paths(axes[0],baseline,truth=data["targets"][row:row+1],title="Frozen PilotNet + MSE")
for ax,steps in zip(axes[1:],[1,2,5,10,20]):
    generated=euler_sample(flow,conditions,noise,steps)[0].numpy()
    generated=(generated*scale+mean).reshape(32,30,2)
    draw_paths(ax,generated,truth=data["targets"][row:row+1],title=f"Flow: {steps} Euler steps")
for ax in axes: ax.set(xlim=(-1,3.2),ylim=(-3,3))
plt.show()
'''),
    cell("code", '''
# Complete measured pilot: frozen AND joint models, all requested step counts.
metrics=json.loads((saved/"metrics.json").read_text())
print("Model | mean ADE [m] | minADE@K [m] | acceleration RMS | diversity [m] | p95 [ms]")
for name,m in metrics.items():
    if name=="evaluation": continue
    print(f"{name:25s} {m['mean_ADE_m']:.3f} {m['minADE_K_m']:.3f} (K={m['K']}) "
          f"{m['acceleration_RMS_m_s2']:.2f} {m['diversity_m']:.3f} {m['latency_one_sample']['p95_ms']:.2f}")
for name in ["comparison.png","training_curves.png","step_comparison.png","progression.png"]:
    display(Image.open(saved/name))
'''),
    cell("markdown", """
    ## Interpret the real-data result carefully

    Each camera frame has only one selected centreline target. Stochastic variation is **not evidence of safe alternative routes**. We can measure distance to that reference, raw smoothness, diversity and latency. We cannot report a real collision rate without metric obstacle footprints; image bounding boxes alone are insufficient. Synthetic obstacle tests supply that missing ground truth.

    Mean ADE compares typical proposals; minADE@32 has the advantage of choosing among 32 samples and must not be presented as a like-for-like improvement over one deterministic output. Smoothness and spacing are measured before any safety filter or smoothing.

    Latency numbers cover warmed batch-one observation inference, noise, the image encoder and GPU synchronization on an RTX 4090. Camera transport, image decode/resize and control are excluded. Compare p95 to the 100 ms budget for 10 Hz; embedded-vehicle feasibility still needs a device measurement.

    Use `README.md` for the measured recommendation and limitations. The synthetic notebook provides the clean multimodal lesson; this real-camera notebook shows how the same mathematics connects to PilotNet and where the evidence becomes weaker.
    """)]
save("02_pilotnet_camera_trajectories.ipynb", real)
print("Wrote both teaching notebooks.")
