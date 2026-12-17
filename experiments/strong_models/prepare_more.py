"""Add unused training drives and reserve two NEW recordings for final confirmation."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

ROOT=Path(__file__).resolve().parent
SOURCE=Path("/home/william/backups/ava-audit-20261214/vayro-all-bc-trajectory-v1")
BAGS=Path("/tmp/vayro-bag-audit/recordings/cp26")

if __name__=="__main__":
    original=np.load(ROOT.parent/"datasets/real.npz")
    extra={k:[] for k in original.files}
    groups={"train":["bc_acc_left_cp26_1","bc_acc_right_cp26_1","bc_left_cp26_7","bc_right_cp26_4","bc_right_cp26_9"],
            "fresh":["bc_left_cp26_6","bc_right_cp26_8"]}
    center=np.load(SOURCE/"inputs/cp26-map.npz")["center"][:2375]
    center=center[np.r_[True,np.linalg.norm(np.diff(center,axis=0),axis=1)>1e-10]]
    delta=np.diff(center,axis=0)
    length=np.linalg.norm(delta,axis=1)
    arc=np.r_[0.,np.cumsum(length)]
    report=[]
    for split,names in groups.items():
        for name in names:
            source=SOURCE/f"results/{name}.npz"
            data=np.load(source)
            p=data["poses"]
            offset=p[:,None,:2]-center[None,:-1]
            fraction=np.clip(np.sum(offset*delta,axis=-1)/length**2,0,1)
            error=np.linalg.norm(offset-fraction[...,None]*delta,axis=-1)
            near=error.argmin(1)
            distance=error[np.arange(len(p)),near]
            cosine=np.sum(delta[near]*np.c_[np.cos(p[:,2]),np.sin(p[:,2])],axis=-1)/length[near]
            start=arc[near]+fraction[np.arange(len(p)),near]*length[near]
            direction=np.where(cosine>0,1,-1)
            keep=data["coarse_position_supported"]&(distance<.30)&(abs(cosine)>.90)&(data["frames"]%3==0)
            wanted={int(data["frames"][i]):i for i in np.flatnonzero(keep)}
            count=0
            bag=BAGS/f"{name}.mcap"
            with bag.open("rb") as stream:
                reader=make_reader(stream,decoder_factories=[DecoderFactory()])
                for frame,(_,_,_,image) in enumerate(reader.iter_decoded_messages(topics=["/camera/camera/color/image_raw"])):
                    if frame not in wanted:continue
                    i=wanted[frame]
                    stamp=int(image.header.stamp.sec)*10**9+int(image.header.stamp.nanosec)
                    assert abs(stamp-int(data["timestamps_ns"][i]))<=2000
                    raw=np.frombuffer(image.data,np.uint8).reshape(image.height,image.step)[:,:image.width*3].reshape(image.height,image.width,3)
                    if image.encoding=="bgr8":raw=raw[...,::-1]
                    else:assert image.encoding=="rgb8"
                    rgb=Image.fromarray(raw)
                    s=(start[i]+direction[i]*np.arange(1,31)*.1)%arc[-1]
                    world=np.stack([np.interp(s,arc,center[:,a]) for a in range(2)],axis=-1)
                    c,si=np.cos(p[i,2]),np.sin(p[i,2])
                    target=(world-p[i,:2])@np.array([[c,-si],[si,c]])
                    values=dict(images=np.asarray(rgb.crop((0,160,640,270)).convert("L").resize((200,66),Image.Resampling.BILINEAR))[...,None],
                        previews=np.asarray(rgb.resize((320,180))),targets=target.astype(np.float32),recording=name,split=split,
                        frames=frame,timestamps_ns=data["timestamps_ns"][i],poses=p[i],homography=data["homography"],center_offset_m=distance[i],direction=direction[i])
                    for k,v in values.items():extra[k].append(v)
                    count+=1
            assert count==len(wanted)
            report.append(dict(recording=name,split=split,accepted=count,source_pose_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),bag=str(bag)))
            print(report[-1],flush=True)
    result={k:np.concatenate([original[k],np.asarray(v)],axis=0) for k,v in extra.items()}
    np.savez_compressed(ROOT/"extended.npz",**result)
    (ROOT/"extended_manifest.json").write_text(json.dumps(dict(records=report,groups=groups,
        original_sha256=hashlib.sha256((ROOT.parent/"datasets/real.npz").read_bytes()).hexdigest(),
        policy="Original splits preserved. Fresh recordings must not influence model/step selection. Same geometry/screens/preprocessing as first pilot."),indent=2))
