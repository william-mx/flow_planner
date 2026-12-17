"""Check that the smoother parameterization still represents BOTH obstacle maneuvers."""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from run import fit_head,generate
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from data import collision_flags
from evaluate import path_metrics
from mode_coverage import mode_metrics

if __name__=="__main__":
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu,True)
    data=np.load(ROOT.parent/"datasets/synthetic.npz")
    c=np.repeat(data["condition"],2,axis=0)
    paths=data["targets"].reshape(-1,60)
    split=np.repeat(data["split"],2)
    tr=split=="train"
    mean=paths[tr].mean(0)
    _,_,v=np.linalg.svd(paths[tr]-mean,full_matrices=False)
    basis=v[:8]
    coef=(paths-mean)@basis.T
    scale=np.maximum(coef[tr].std(0),.05).astype(np.float32)
    z=(coef/scale).astype(np.float32)
    truth=np.repeat(data["targets"],2,axis=0)
    out=ROOT/"synthetic"
    out.mkdir(exist_ok=True)
    np.savez(out/"trajectory_basis.npz",mean=mean,basis=basis,scale=scale)
    for method in ["regression","flow","endpoint_flow","mixture"]:
        fit_head(c,z,truth,split,basis,mean,scale,method,method,iterations=24000,output_root=out)
    test=np.flatnonzero(data["split"]=="test")
    condition=tf.constant(np.repeat(data["condition"][test],32,axis=0))
    noise=tf.constant(np.random.default_rng(2026).normal(size=(len(condition),8)).astype(np.float32))
    report,predictions={},{}
    for method in ["regression","flow","endpoint_flow","mixture"]:
        head=tf.keras.models.load_model(out/f"runs/{method}/head.keras")
        for steps in ([1,2,5,10,20] if "flow" in method else [1]):
            coefficients=generate(head,condition,noise,method,steps).numpy()
            prediction=((coefficients*scale)@basis+mean).reshape(-1,32,30,2)
            if method=="regression":prediction=prediction[:,:1]
            metrics=path_metrics(prediction,data["targets"][test])
            metrics["collision_rate"]=float(collision_flags(prediction,data["obstacles"][test]).mean())
            metrics.update(mode_metrics(prediction,data["targets"][test],data["obstacles"][test]))
            key=method+(f"_{steps}_steps" if "flow" in method else "")
            report[key]=metrics
            predictions[key]=prediction
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    np.savez_compressed(out/"predictions.npz",rows=test,**predictions)
    print(json.dumps(report,indent=2),flush=True)
