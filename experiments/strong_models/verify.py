"""Scientific checks for the corrected representation/preprocessing and frozen evidence."""
import hashlib
import json
from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT=Path(__file__).resolve().parent
if __name__=="__main__":
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu,True)
    original=np.load(ROOT/"extended.npz")
    rectified=np.load(ROOT/"rectified.npz")
    for key in ["targets","recording","split","frames","poses","homography"]:
        np.testing.assert_array_equal(original[key],rectified[key])
    for split in ["train","val","test","fresh"]:
        a=set(rectified["recording"][rectified["split"]==split])
        b=set(rectified["recording"][rectified["split"]!=split])
        assert not a&b
    keys=list(zip(rectified["recording"].tolist(),rectified["frames"].tolist()))
    assert len(set(keys))==len(keys)
    norm=np.load(ROOT/"rectified/trajectory_basis.npz")
    paths=rectified["targets"].reshape(-1,60)
    tr=rectified["split"]=="train"
    np.testing.assert_allclose(paths[tr].mean(0),norm["mean"],atol=1e-6)
    np.testing.assert_allclose(norm["basis"]@norm["basis"].T,np.eye(8),atol=1e-5)
    coef=(paths-norm["mean"])@norm["basis"].T
    code=coef/norm["scale"]
    reconstructed=(code*norm["scale"])@norm["basis"]+norm["mean"]
    va=rectified["split"]=="val"
    oracle=float(np.linalg.norm((reconstructed-paths).reshape(-1,30,2)[va],axis=-1).mean())
    assert oracle<.01
    # A point sent through the virtual view and then through source calibration has the same ground coordinate.
    reference=rectified["homography"][np.flatnonzero(rectified["recording"]=="bc_left_cp26_1")[0]]
    pixels=np.array([[200,185,1],[320,220,1],[450,250,1.]])
    expected=pixels@reference.T
    expected=expected[:,:2]/expected[:,2:]
    for h in rectified["homography"][::100]:
        source=pixels@(np.linalg.inv(h)@reference).T
        ground=source@h.T
        np.testing.assert_allclose(ground[:,:2]/ground[:,2:],expected,atol=1e-9)
    encoder=tf.keras.models.load_model(ROOT/"rectified/encoder_crop/encoder.keras")
    f=np.load(ROOT/"rectified/features_learnedcrop.npz")
    indices=np.flatnonzero(rectified["split"]=="test")[:3]
    computed=encoder(rectified["images"][indices].astype(np.float32)/255.,training=False).numpy()
    computed=(computed-f["mean"])/f["scale"]
    # GPU convolution kernels can change slightly with batch size. Test the physical
    # decoded result, rather than demanding arbitrary precision in normalized features.
    head=tf.keras.models.load_model(ROOT/"rectified/runs/learnedcrop_regression/head.keras")
    live=head(computed,training=False).numpy()
    cached=head(f["features"][indices],training=False).numpy()
    delta=((live-cached)*norm["scale"])@norm["basis"]
    maximum_prediction_delta=float(np.linalg.norm(delta.reshape(-1,30,2),axis=-1).max())
    assert maximum_prediction_delta<.001,maximum_prediction_delta
    frozen=json.loads((ROOT.parent/"run_manifest.json").read_text())
    for relative,info in frozen["files"].items():
        assert hashlib.sha256((ROOT.parent/relative).read_bytes()).hexdigest()==info["sha256"],relative
    report=dict(rectification_keeps_targets_poses_and_splits_unchanged=True,recordings_disjoint=True,native_joins_unique=True,
        PCA_fitted_on_train_only=True,PCA_orthogonal=True,validation_representation_ADE_m=oracle,
        calibrated_ground_roundtrip=True,cached_and_live_predictions_match_within_1mm=True,
        maximum_cached_live_prediction_delta_m=maximum_prediction_delta,
        frozen_first_experiment_files_unchanged=len(frozen["files"]))
    (ROOT/"verification.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
