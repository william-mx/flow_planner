"""Matched64-feature raw60-coordinate controls isolate scaling/representation effects."""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from run import fit_head,generate
ROOT=Path(__file__).resolve().parent
if __name__=="__main__":
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu,True)
    data=np.load(ROOT/"rectified.npz")
    features=np.load(ROOT/"rectified/features_learnedcrop.npz")["features"]
    paths=data["targets"].reshape(-1,60)
    tr=data["split"]=="train"
    mean=paths[tr].mean(0)
    out=ROOT/"raw_controls"
    out.mkdir(exist_ok=True)
    report={}
    test=np.flatnonzero(data["split"]=="test")
    rows=test[np.linspace(0,len(test)-1,200).astype(int)]
    predictions={"rows":rows}
    for name,scale in [("scalar",np.ones(60,np.float32)*.5),("coordinate",np.maximum(paths[tr].std(0),.01))]:
        z=((paths-mean)/scale).astype(np.float32)
        fit_head(features,z,data["targets"],data["split"],np.eye(60,dtype=np.float32),mean,scale,name,"flow",iterations=20000,output_root=out)
        head=tf.keras.models.load_model(out/f"runs/{name}/head.keras")
        c=tf.constant(np.repeat(features[rows],32,axis=0))
        noise=tf.constant(np.random.default_rng(2026).normal(size=(len(c),60)).astype(np.float32))
        pred=(generate(head,c,noise,"flow",20).numpy()*scale+mean).reshape(200,32,30,2)
        from evaluate import path_metrics
        report[name]=path_metrics(pred,data["targets"][rows,None])
        predictions[name]=pred
        print(name,report[name],flush=True)
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    np.savez_compressed(out/"predictions.npz",**predictions)
