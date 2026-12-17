"""Remove the narrow/dropout bottleneck; fine-tune image features for smooth paths."""
import json
import os
import sys
import time
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model,layers

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from run import fit_head


def train_encoder(view="crop",updates=7000,dataset=None,output_root=None,seed=61,head_seed=51,methods=None):
    tf.keras.utils.set_random_seed(seed)
    root=ROOT if output_root is None else Path(output_root)
    root.mkdir(exist_ok=True,parents=True)
    data=np.load(ROOT.parent/"datasets/real.npz" if dataset is None else dataset)
    tr,va=data["split"]=="train",data["split"]=="val"
    truth=data["targets"]
    paths=truth.reshape(-1,60)
    mean=paths[tr].mean(0)
    _,_,vt=np.linalg.svd(paths[tr]-mean,full_matrices=False)
    basis=vt[:8]
    coefficients=(paths-mean)@basis.T
    scale=np.maximum(coefficients[tr].std(0),.05).astype(np.float32)
    z=(coefficients/scale).astype(np.float32)
    np.savez(root/"trajectory_basis.npz",mean=mean,basis=basis,scale=scale)
    if view=="crop":
        images=data["images"].astype(np.float32)/255.
    else:
        previews=data["previews"]
        images=tf.image.rgb_to_grayscale(tf.image.resize(previews,(96,256))).numpy()/255.
    image=layers.Input(images.shape[1:])
    x=image
    convolutions=[]
    for filters,kernel,stride in [(24,5,2),(36,5,2),(48,5,2),(64,3,1),(64,3,1)]:
        conv=layers.Conv2D(filters,kernel,strides=stride,padding="same",activation="relu")
        x=conv(x)
        convolutions.append(conv)
    x=layers.Flatten()(x)
    x=layers.Dense(128,activation="elu")(x)
    features=layers.Dense(64,activation="elu")(x)
    encoder=Model(image,features)
    output=layers.Dense(8)(features)
    teacher=Model(image,output)
    parent=tf.keras.models.load_model(ROOT.parent/"results/real/parent/encoder.keras")
    for dest,source in zip(convolutions,[l for l in parent.layers if isinstance(l,layers.Conv2D)]):
        dest.set_weights(source.get_weights())
    optimizer=tf.keras.optimizers.AdamW(tf.keras.optimizers.schedules.CosineDecay(3e-4,updates,alpha=.03),weight_decay=1e-4,clipnorm=5.)
    xtrain,ytrain=tf.constant(images[tr]),tf.constant(z[tr])
    xval=tf.constant(images[va])
    target_weights=tf.constant(scale)
    rng=tf.random.Generator.from_seed(seed)
    out=root/f"encoder_{view}"
    out.mkdir(exist_ok=True)

    @tf.function
    def update():
        rows=rng.uniform((64,),maxval=len(xtrain),dtype=tf.int32)
        x=tf.gather(xtrain,rows)
        # Photometric changes preserve trajectory geometry; no flips or image shifts.
        gain=rng.uniform((64,1,1,1),.85,1.15)
        offset=rng.uniform((64,1,1,1),-.04,.04)
        x=tf.clip_by_value(x*gain+offset,0.,1.)
        with tf.GradientTape() as tape:
            prediction=teacher(x,training=True)
            loss=tf.reduce_mean(tf.square((prediction-tf.gather(ytrain,rows))*target_weights))
        grads=tape.gradient(loss,teacher.trainable_variables)
        optimizer.apply_gradients(zip(grads,teacher.trainable_variables))
        return loss

    best=np.inf
    history=[]
    start=time.perf_counter()
    for step in range(1,updates+1):
        loss=float(update())
        if step%250==0:
            pred=np.concatenate([teacher(xval[i:i+128],training=False).numpy() for i in range(0,len(xval),128)])
            xy=((pred*scale)@basis+mean).reshape(-1,30,2)
            ade=float(np.linalg.norm(xy-truth[va],axis=-1).mean())
            h=dict(step=step,loss=loss,val_ADE_m=ade,seconds=time.perf_counter()-start)
            history.append(h)
            if ade<best:
                best=ade
                teacher.save(out/"teacher.keras")
                encoder.save(out/"encoder.keras")
            (out/"history.json").write_text(json.dumps(history,indent=2))
            print(view,json.dumps(h),flush=True)
    encoder=tf.keras.models.load_model(out/"encoder.keras")
    f=np.concatenate([encoder(images[i:i+128],training=False).numpy() for i in range(0,len(images),128)])
    fmean,fscale=f[tr].mean(0),np.maximum(f[tr].std(0),.05)
    name="learned"+view
    np.savez_compressed(root/f"features_{name}.npz",features=(f-fmean)/fscale,mean=fmean,scale=fscale)
    (out/"config.json").write_text(json.dumps(dict(view=view,updates=updates,best_validation_ADE_m=best,seed=seed,
        initialization="Convolutions from original train-only PilotNet parent; new Dense128/64, no dropout.",
        augmentation="Intensity gain0.85..1.15, offset+-0.04; no geometric augmentation.",selection="Validation generated trajectory ADE",seconds=time.perf_counter()-start),indent=2))
    for method in methods or ["regression","flow","endpoint_flow","anchored_flow","mixture"]:
        fit_head((f-fmean)/fscale,z,truth,data["split"],basis,mean,scale,f"{name}_{method}",method,iterations=20000,output_root=root,seed=head_seed)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--view",choices=["crop","full"],default="crop")
    parser.add_argument("--updates",type=int,default=7000)
    parser.add_argument("--dataset",type=Path)
    parser.add_argument("--output-root",type=Path)
    parser.add_argument("--seed",type=int,default=61)
    parser.add_argument("--head-seed",type=int,default=51)
    parser.add_argument("--methods",nargs="+")
    a=parser.parse_args()
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu,True)
    train_encoder(a.view,a.updates,a.dataset,a.output_root,a.seed,a.head_seed,a.methods)
