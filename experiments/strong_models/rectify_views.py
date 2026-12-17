"""Rectify floor images into one camera view using STATIC calibration, never vehicle pose.

Later-source camera coordinates have a declared40px shift. Per-record flat-ground
homographies also differ in perspective/scale. The first train recording fixes the
canonical view. This uses known offline calibration, whose absolute accuracy is unverified.
"""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
if __name__=="__main__":
    source=ROOT/"extended.npz"
    data=dict(np.load(source))
    original=data["images"].copy()
    reference_row=np.flatnonzero(data["recording"]=="bc_left_cp26_1")[0]
    reference=data["homography"][reference_row]
    # Native previews keep colour and complete context; all views use the same320x180 source.
    scale_to_native=np.diag([2.,2.,1.])
    report=[]
    for name in sorted(set(data["recording"].tolist())):
        rows=np.flatnonzero(data["recording"]==name)
        h=data["homography"][rows[0]]
        assert np.all(data["homography"][rows]==h)
        canonical_to_source=np.linalg.inv(scale_to_native)@np.linalg.inv(h)@reference
        for i in rows:
            canonical=cv2.warpPerspective(data["previews"][i],canonical_to_source,(640,360),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT)
            crop=Image.fromarray(canonical).crop((0,173,640,260)).convert("L").resize((200,66),Image.Resampling.BILINEAR)
            data["images"][i]=np.asarray(crop)[...,None]
        report.append(dict(recording=name,rows=len(rows),calibration=h.tolist(),destination_to_source=canonical_to_source.tolist()))
    np.savez_compressed(ROOT/"rectified.npz",**data)
    (ROOT/"rectification.json").write_text(json.dumps(dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        reference_recording="bc_left_cp26_1 (train)",reference_homography=reference.tolist(),crop_native=[0,173,640,260],
        uses_vehicle_pose_as_input=False,uses_map_geometry_as_input=False,uses_static_saved_calibration=True,
        training_input="All recordings start from their320x180 RGB previews, warped to canonical640x360 floor view, grayscale200x66.",
        claim_limit="Calibrations were fitted offline with unverified absolute accuracy; this is a calibrated-camera experiment, not evidence that arbitrary uncalibrated cameras generalize. Fresh recordings were already evaluated before this source-motivated preprocessing correction, so they are now revisited diagnostics.",recordings=report),indent=2))
    print("Rectified",len(data["images"]),"images; mean pixel change",float(abs(original.astype(float)-data["images"]).mean()),flush=True)
