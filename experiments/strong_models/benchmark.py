"""Isolated warmed GPU latency of the complete selected image-to-path network."""
import json
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from run import generate

ROOT=Path(__file__).resolve().parent
if __name__=="__main__":
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu,True)
    root=ROOT/"rectified"
    data=np.load(ROOT/"rectified.npz")
    row=np.flatnonzero(data["split"]=="test")[0]
    image=tf.constant(data["images"][row:row+1].astype(np.float32)/255.)
    norm=np.load(root/"trajectory_basis.npz")
    features=np.load(root/"features_learnedcrop.npz")
    encoder=tf.keras.models.load_model(root/"encoder_crop/encoder.keras")
    report={}
    for method in ["regression","flow","endpoint_flow"]:
        head=tf.keras.models.load_model(root/f"runs/learnedcrop_{method}/head.keras")
        for samples in ([1] if method=="regression" else [1,32]):
            for steps in ([1] if method=="regression" else [1,2,5,10,20]):
                @tf.function
                def predict(image):
                    c=(encoder(image,training=False)-features["mean"])/features["scale"]
                    c=tf.repeat(c,samples,axis=0)
                    noise=tf.random.normal((samples,8))
                    latent=generate(head,c,noise,method,steps)
                    return (latent*norm["scale"])@norm["basis"]+norm["mean"]
                for _ in range(20):predict(image).numpy()
                timings=[]
                for _ in range(100):
                    start=time.perf_counter()
                    predict(image).numpy()
                    timings.append((time.perf_counter()-start)*1000)
                key=f"{method}_{steps}_steps_K{samples}"
                report[key]=dict(median_ms=float(np.median(timings)),p95_ms=float(np.percentile(timings,95)))
                print(key,report[key],flush=True)
    report["protocol"]="RTX4090, no concurrent training, batch-one observation. Includes encoder, feature normalization, fresh RNG, integration, PCA decode and .numpy GPU synchronization. Excludes camera decode, calibration warp, crop/resize and data transfer of input. 20warm-up,100timed calls."
    (root/"latency.json").write_text(json.dumps(report,indent=2))
