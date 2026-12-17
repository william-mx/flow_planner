"""Matched stronger models: learn correlated trajectory coefficients, not point jitter.

All PCA/feature normalization fits use TRAIN only. Select heads on generated
VALIDATION trajectories; do not use test errors to choose a configuration.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT))
from evaluate import path_metrics


def build_head(condition_dim, trajectory_dim, method):
    c = layers.Input((condition_dim,), name="condition")
    if "flow" in method:
        z = layers.Input((trajectory_dim,), name="trajectory_state")
        t = layers.Input((1,), name="flow_time")
        x = layers.Concatenate()([c, z, t])
        inputs = [c, z, t]
    else:
        x, inputs = c, c
    for _ in range(3):
        x = layers.Dense(128, activation="elu")(x)
    output_dim = trajectory_dim if method != "mixture" else 4*(1+2*trajectory_dim)
    return Model(inputs, layers.Dense(output_dim)(x))


def generate(head, condition, noise, method, steps=20, anchor=None):
    if method == "regression":
        return head(condition, training=False)
    if method == "mixture":
        parameters = head(condition, training=False)
        dim = noise.shape[-1]
        logits, means, logstd = tf.split(parameters, [4, 4*dim, 4*dim], axis=-1)
        means = tf.reshape(means, (-1, 4, dim))
        logstd = tf.clip_by_value(tf.reshape(logstd, (-1, 4, dim)), -5., 1.)
        # A separate reproducible random draw chooses the categorical component.
        component = tf.random.stateless_categorical(logits, 1, [81, 26])[:, 0]
        mu = tf.gather(means, component, batch_dims=1)
        sigma = tf.exp(tf.gather(logstd, component, batch_dims=1))
        return mu + sigma*noise
    state = noise if anchor is None else anchor+noise*.20
    for i in range(steps):
        t = tf.fill((tf.shape(state)[0], 1), tf.cast(i/steps, tf.float32))
        prediction = head([condition, state, t], training=False)
        velocity = (prediction-state)/(1-t) if method=="endpoint_flow" else prediction
        state = state + velocity/steps
    return state


def prepare_features(data):
    images = data["images"].astype(np.float32)/255.
    tr = data["split"]=="train"
    original = tf.keras.models.load_model(PARENT / "results/real/parent/encoder.keras")
    outputs = [original.output, original.get_layer(index=8).output]
    multi = Model(original.input, outputs)
    old, rich = [], []
    for i in range(0,len(images),128):
        a,b = multi(images[i:i+128], training=False)
        old.append(a.numpy())
        rich.append(b.numpy())
    features = {"pilot10":np.concatenate(old), "pilot100":np.concatenate(rich)}
    for name in ["mobilenet", "efficientnet", "mobilefull", "efficientfull"]:
        if (ROOT / f"features_{name}.npz").exists():
            continue
        full = name.endswith("full")
        shape = (128,224,3) if full else (96,224,3)
        if name in ["mobilenet","mobilefull"]:
            backbone = tf.keras.applications.MobileNetV3Small(input_shape=shape, include_top=False, weights="imagenet", include_preprocessing=True)
        else:
            backbone = tf.keras.applications.EfficientNetV2B0(input_shape=shape, include_top=False, weights="imagenet", include_preprocessing=True)
        image = layers.Input((180,320,3) if full else (66,200,1))
        rgb = image if full else layers.Concatenate()([image,image,image])
        rgb = layers.Resizing(*shape[:2])(rgb)
        fmap = backbone(rgb, training=False)  # ImageNet model expects [0,255].
        fmap = layers.AveragePooling2D((2,2))(fmap)
        encoder = Model(image, layers.Flatten()(fmap), name=name+"_encoder")
        source = data["previews"].astype(np.float32) if full else images*255.
        values = [encoder(source[i:i+64], training=False).numpy() for i in range(0,len(images),64)]
        features[name] = np.concatenate(values)
        encoder.save(ROOT / f"{name}_encoder.keras")
        print("extracted", name, features[name].shape, flush=True)
    for name, f in features.items():
        mean, scale = f[tr].mean(0), np.maximum(f[tr].std(0), .05)
        np.savez_compressed(ROOT / f"features_{name}.npz", features=(f-mean)/scale, mean=mean, scale=scale)


def fit_head(features, z, truth, split, basis, mean, scale, name, method, seed=51, iterations=16000, output_root=None):
    tf.keras.utils.set_random_seed(seed)
    tr, va = split=="train", split=="val"
    dim = z.shape[1]
    ctrain, ytrain = tf.constant(features[tr]), tf.constant(z[tr])
    cv, yv = tf.constant(features[va]), tf.constant(z[va])
    head = build_head(features.shape[1], dim, method)
    output_root = ROOT if output_root is None else Path(output_root)
    out = output_root / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    anchor_model = None
    if method=="anchored_flow":
        anchor_model = tf.keras.models.load_model(output_root / "runs" / name.replace("anchored_flow","regression") / "head.keras")
        # Fixed per-image prior. It uses no target information at sampling time.
        prior_train = anchor_model(ctrain, training=False)
        prior_val = anchor_model(cv, training=False)
    else:
        prior_train = tf.zeros_like(ytrain)
        prior_val = None
    rng = tf.random.Generator.from_seed(seed)
    schedule = tf.keras.optimizers.schedules.CosineDecay(1e-3, iterations, alpha=.05)
    optimizer = tf.keras.optimizers.Adam(schedule, clipnorm=5.)
    variables = head.trainable_variables
    weights = tf.constant(scale.astype(np.float32))

    @tf.function
    def update():
        index = rng.uniform((128,), maxval=len(ytrain), dtype=tf.int32)
        c, x1 = tf.gather(ctrain,index), tf.gather(ytrain,index)
        with tf.GradientTape() as tape:
            if "flow" in method:
                noise = rng.normal(tf.shape(x1))
                x0 = tf.gather(prior_train,index)+noise*.20 if method=="anchored_flow" else noise
                t = rng.uniform((len(index),1))
                xt = (1-t)*x0+t*x1
                velocity = head([c,xt,t], training=True)
                loss = tf.reduce_mean(tf.square(velocity-(x1 if method=="endpoint_flow" else x1-x0)))
            elif method=="mixture":
                parameters = head(c, training=True)
                logits, mu, logstd = tf.split(parameters, [4,4*dim,4*dim], axis=-1)
                mu = tf.reshape(mu,(-1,4,dim))
                logstd = tf.clip_by_value(tf.reshape(logstd,(-1,4,dim)),-5.,1.)
                logprob = -.5*tf.reduce_sum(tf.square((x1[:,None]-mu)*tf.exp(-logstd))+2*logstd+np.log(2*np.pi),axis=-1)
                loss = -tf.reduce_mean(tf.reduce_logsumexp(tf.nn.log_softmax(logits)+logprob,axis=-1))
            else:
                error = (head(c, training=True)-x1)*weights
                loss = tf.reduce_mean(tf.square(error))
        grads = tape.gradient(loss,variables)
        optimizer.apply_gradients(zip(grads,variables))
        return loss

    fixed_noise = tf.constant(np.random.default_rng(515).normal(size=(int(va.sum())*8,dim)).astype(np.float32))
    val_conditions = tf.repeat(cv,8,axis=0)
    anchors = None if prior_val is None else tf.repeat(prior_val,8,axis=0)

    @tf.function
    def validation_paths():
        pred = generate(head,val_conditions,fixed_noise,method,20,anchors)
        return (pred*scale)@basis+mean

    start = time.perf_counter()
    history, best, stale = [], np.inf, 0
    running = []
    for step in range(1,iterations+1):
        running.append(float(update()))
        if step%1000==0:
            pred = validation_paths().numpy().reshape(int(va.sum()),8,30,2)
            reference = truth[va] if truth.ndim==4 else truth[va,None]
            metrics = path_metrics(pred,reference)
            row = dict(step=step, loss=float(np.mean(running)), seconds=time.perf_counter()-start, **metrics)
            history.append(row)
            running = []
            if metrics["mean_ADE_m"]<best:
                best, stale = metrics["mean_ADE_m"], 0
                head.save(out / "head.keras")
            else:
                stale+=1
            (out / "history.json").write_text(json.dumps(history,indent=2))
            print(name, json.dumps(row), flush=True)
            if stale>=8:
                break
    (out / "config.json").write_text(json.dumps(dict(name=name,method=method,seed=seed,iterations=step,dimensions=dim,
        hidden=[128,128,128],validation_mean_ADE_m=best,seconds=time.perf_counter()-start,selection="Mean generated ADE on validation recordings, 8 fixed noise samples, 20 Euler steps."),indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["features","train","evaluate"])
    parser.add_argument("--features", nargs="+", default=["pilot10","pilot100","mobilenet","efficientnet"])
    parser.add_argument("--methods", nargs="+", default=["regression","flow","anchored_flow","mixture"])
    parser.add_argument("--iterations",type=int,default=16000)
    args = parser.parse_args()
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu,True)
    data = np.load(PARENT / "datasets/real.npz")
    if args.stage=="features":
        prepare_features(data)
        return
    paths = data["targets"].reshape(-1,60)
    train = data["split"]=="train"
    mean = paths[train].mean(0)
    _, singular, vt = np.linalg.svd(paths[train]-mean,full_matrices=False)
    basis = vt[:8]
    coefficients = (paths-mean)@basis.T
    scale = np.maximum(coefficients[train].std(0),.05).astype(np.float32)
    z = (coefficients/scale).astype(np.float32)
    np.savez(ROOT / "trajectory_basis.npz",mean=mean,basis=basis,scale=scale)
    if args.stage=="train":
        for feature in args.features:
            f = np.load(ROOT/f"features_{feature}.npz")["features"]
            for method in args.methods:
                name = f"{feature}_{method}"
                if (ROOT / "runs" / name / "config.json").exists():
                    print("completed", name, flush=True)
                    continue
                fit_head(f,z,data["targets"],data["split"],basis,mean,scale,name,method,iterations=args.iterations)
    else:
        report, predictions = {}, {}
        test = np.flatnonzero(data["split"]=="test")
        rows = test[np.linspace(0,len(test)-1,200).astype(int)]
        truth = data["targets"][rows,None]
        for directory in sorted((ROOT/"runs").glob("*")):
            if not (directory/"config.json").exists():
                continue
            config = json.loads((directory/"config.json").read_text())
            feature = directory.name.split("_")[0]
            f = np.load(ROOT/f"features_{feature}.npz")["features"][rows]
            c = tf.constant(np.repeat(f,32,axis=0))
            noise = tf.constant(np.random.default_rng(2026).normal(size=(len(c),8)).astype(np.float32))
            head = tf.keras.models.load_model(directory/"head.keras")
            method = config["method"]
            anchor = None
            if method=="anchored_flow":
                anchor_model = tf.keras.models.load_model(directory.parent/directory.name.replace("anchored_flow","regression")/"head.keras")
                anchor = anchor_model(c,training=False)
            for steps in ([1,2,5,10,20] if "flow" in method else [1]):
                y = generate(head,c,noise,method,steps,anchor).numpy()
                pred = ((y*scale)@basis+mean).reshape(200,32,30,2)
                if method=="regression":
                    pred = pred[:,:1]
                key = directory.name+(f"_{steps}_steps" if "flow" in method else "")
                metrics = path_metrics(pred,truth)
                metrics.update(validation_selection=config["validation_mean_ADE_m"],method=method,K=pred.shape[1])
                report[key]=metrics
                predictions[key]=pred
                print(key,json.dumps(metrics),flush=True)
        (ROOT/"metrics.json").write_text(json.dumps(report,indent=2))
        np.savez_compressed(ROOT/"predictions.npz",rows=rows,**predictions)
        selection = sorted([(json.loads((d/"config.json").read_text())["validation_mean_ADE_m"],d.name) for d in (ROOT/"runs").glob("*") if (d/"config.json").exists()])
        (ROOT/"selection.json").write_text(json.dumps(dict(selection="Validation generated mean ADE only",ranking=selection),indent=2))


if __name__=="__main__":
    main()
