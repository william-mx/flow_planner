"""Show improved predictions on the SAME road frames as the failed first pilot."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

ROOT=Path(__file__).resolve().parent


def project(ax,path,h,color,offset=0,alpha=1.,dashed=False):
    q=np.linspace(0,29,360)
    points=np.stack([np.interp(q,np.arange(30),path[:,k]) for k in range(2)],axis=-1)
    pixel=np.c_[points,np.ones(len(points))]@np.linalg.inv(h).T
    uv=pixel[:,:2]/pixel[:,2:]
    valid=np.isfinite(uv).all(1)&(points[:,0]>.35)&(uv[:,0]>10)&(uv[:,0]<630)&(uv[:,1]>173+offset)&(uv[:,1]<258+offset)
    ix=np.flatnonzero(valid)
    for run in np.split(ix,np.flatnonzero(np.diff(ix)>1)+1):
        if len(run)<2:continue
        if dashed:ax.plot(uv[run,0],uv[run,1],color="black",linewidth=3,alpha=.7)
        ax.plot(uv[run,0],uv[run,1],color=color,lw=2 if dashed else 1.4,alpha=alpha,ls="--" if dashed else "-")


def build_visuals():
    data=np.load(ROOT/"extended.npz")
    old=np.load(ROOT.parent/"results/real/predictions.npz")
    new=np.load(ROOT/"rectified/selected_predictions.npz")
    original_examples=json.loads((ROOT.parent/"results/real/road_overlays.json").read_text())["examples"]
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    selected=[(e["category"],e["data_row"],e["prediction_index"]) for e in original_examples]
    image_map={}
    for name in sorted(set(str(data["recording"][r]) for _,r,_ in selected)):
        wanted={int(data["frames"][r]) for _,r,_ in selected if data["recording"][r]==name}
        with Path(f"/tmp/vayro-bag-audit/recordings/cp26/{name}.mcap").open("rb") as stream:
            reader=make_reader(stream,decoder_factories=[DecoderFactory()])
            for frame,(_,_,_,image) in enumerate(reader.iter_decoded_messages(topics=["/camera/camera/color/image_raw"])):
                if frame not in wanted:continue
                raw=np.frombuffer(image.data,np.uint8).reshape(image.height,image.step)[:,:image.width*3].reshape(image.height,image.width,3)
                image_map[(name,frame)]=raw.copy() if image.encoding=="rgb8" else raw[...,::-1].copy()
    fig,axes=plt.subplots(3,2,figsize=(15,8),constrained_layout=True)
    evidence=[]
    for pair,(label,row,old_i) in zip(axes,selected):
        name,frame=str(data["recording"][row]),int(data["frames"][row])
        index=int(np.flatnonzero(new["test_rows"]==row)[0])
        paths=[old["frozen_flow_20_steps"][old_i,:8],new["test_learnedcrop_flow_20_steps"][index,:8]]
        for col,ax in enumerate(pair):
            ax.imshow(image_map[(name,frame)])
            for path in paths[col]:project(ax,path,data["homography"][row],"#ff9927" if col==0 else "#00d9ff",alpha=.7)
            project(ax,data["targets"][row],data["homography"][row],"#62ff4b",dashed=True)
            ax.set(xlim=(0,640),ylim=(283,135));ax.axis("off")
            ax.set_title(f"{label} | {name}, frame{frame}\n"+("First raw-waypoint flow" if col==0 else "Improved: calibrated view + learned features +8D flow"),fontsize=10)
        evidence.append(dict(recording=name,frame=frame,data_row=int(row),old_prediction_row=int(old_i),new_prediction_row=index))
    fig.legend(handles=[Line2D([0],[0],color="#55bb35",lw=3,ls="--",label="Centreline reference"),
        Line2D([0],[0],color="#ff9927",lw=3,label="First flow model"),Line2D([0],[0],color="#00b8dc",lw=3,label="Improved flow model")],
        loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.5,1.04))
    fig.supxlabel("Same held-out camera frames,8 fixed noise seeds,20 Euler steps. Raw decoded predictions; no display smoothing.",fontsize=10)
    fig.savefig(out/"road_before_after.png",dpi=160,bbox_inches="tight")
    plt.close(fig)
    (out/"road_before_after.json").write_text(json.dumps(evidence,indent=2))
    # Multimodal control includes the strongest challenger, rather than only MSE.
    synthetic=np.load(ROOT.parent/"datasets/synthetic.npz")
    predictions=np.load(ROOT/"synthetic/predictions.npz")
    row=predictions["rows"][0]
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for ax,key,title in zip(axes,["regression","flow_20_steps","mixture"],["MSE: averages through obstacle","8D flow:20 steps","Mixture density: one pass"]):
        for path in synthetic["targets"][row]:ax.plot(path[:,0],path[:,1],"--",color=".5",lw=2)
        for path in predictions[key][0]:ax.plot(path[:,0],path[:,1],alpha=.5,lw=1.2,color="#1676bd" if path[15,1]>0 else "#db8a13")
        obstacle=synthetic["obstacles"][row]
        ax.add_patch(plt.Circle(obstacle[:2],obstacle[2]+.1,color="crimson",alpha=.13))
        ax.add_patch(plt.Circle(obstacle[:2],obstacle[2],color="crimson",alpha=.8))
        ax.set(xlim=(-.1,3.2),ylim=(-.85,.85),aspect="equal",title=title,xlabel="forward[m]",ylabel="left[m]")
        ax.grid(alpha=.2)
    fig.savefig(out/"multimodal_comparison.png",dpi=160)
    plt.close(fig)
    print("Wrote road and multimodal comparisons.")


if __name__=="__main__":
    build_visuals()
