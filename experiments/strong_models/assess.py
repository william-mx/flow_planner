"""Freeze validation selection, then evaluate the old test and fresh recordings."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from run import generate
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from evaluate import path_metrics

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--data",type=Path,default=ROOT.parent/"datasets/real.npz")
    args=parser.parse_args()
    root=args.root.resolve()
    data=np.load(args.data)
    norm=np.load(root/"trajectory_basis.npz")
    mean,basis,scale=norm["mean"],norm["basis"],norm["scale"]
    configs=[]
    for folder in (root/"runs").glob("*"):
        if (folder/"config.json").exists():configs.append(json.loads((folder/"config.json").read_text()))
    ranking=sorted(configs,key=lambda c:c["validation_mean_ADE_m"])
    best_flow=next(c for c in ranking if c["method"]=="flow")
    best_generative=next(c for c in ranking if "flow" in c["method"])
    best_regression=next(c for c in ranking if c["method"]=="regression")
    selection=dict(policy="Ranked only by validation generated mean ADE before evaluating test/fresh.",
        best_velocity_flow=best_flow,best_generative=best_generative,best_regression=best_regression,
        all_configurations=ranking,data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        selected_checkpoint_sha256={c["name"]:hashlib.sha256((root/f"runs/{c['name']}/head.keras").read_bytes()).hexdigest() for c in [best_regression,best_flow,best_generative]})
    (root/"selected_before_test.json").write_text(json.dumps(selection,indent=2))
    report,predictions={},{}
    for split in ["test","fresh"]:
        eligible=np.flatnonzero(data["split"]==split)
        if not len(eligible):continue
        rows=eligible[np.linspace(0,len(eligible)-1,min(200,len(eligible))).astype(int)]
        predictions[split+"_rows"]=rows
        report[split]={}
        for config in {c["name"]:c for c in [best_regression,best_flow,best_generative]}.values():
            name,method=config["name"],config["method"]
            features=np.load(root/f"features_{name.split('_')[0]}.npz")["features"][rows]
            c=tf.constant(np.repeat(features,32,axis=0))
            noise=tf.constant(np.random.default_rng(2026).normal(size=(len(c),8)).astype(np.float32))
            head=tf.keras.models.load_model(root/f"runs/{name}/head.keras")
            anchor=None
            if method=="anchored_flow":
                anchor=tf.keras.models.load_model(root/f"runs/{name.replace('anchored_flow','regression')}/head.keras")(c,training=False)
            for steps in ([1,2,5,10,20] if "flow" in method else [1]):
                code=generate(head,c,noise,method,steps,anchor).numpy()
                pred=((code*scale)@basis+mean).reshape(len(rows),32,30,2)
                if method=="regression":pred=pred[:,:1]
                key=name+(f"_{steps}_steps" if "flow" in method else "")
                metrics=path_metrics(pred,data["targets"][rows,None])
                error=np.linalg.norm(pred-data["targets"][rows,None],axis=-1)
                metrics.update(ADE_first_1m_m=float(error[...,:10].mean()),ADE_first_2m_m=float(error[...,:20].mean()),
                    error_by_distance_m=error.mean(axis=(0,1)).tolist(),K=pred.shape[1],scenes=len(rows))
                report[split][key]=metrics
                predictions[split+"_"+key]=pred
                print(split,key,json.dumps(metrics),flush=True)
    (root/"selected_metrics.json").write_text(json.dumps(report,indent=2))
    np.savez_compressed(root/"selected_predictions.npz",**predictions)
