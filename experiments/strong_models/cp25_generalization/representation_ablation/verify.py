"""Check frozen sources, representation nesting, selected checkpoints and reported ADE."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
CP = ROOT.parent
STRONG = CP.parent
protocol = json.loads((ROOT/'protocol.json').read_text())
selection = json.loads((ROOT/'selection_before_evaluation.json').read_text())
metrics = json.loads((ROOT/'metrics.json').read_text())
predictions = np.load(ROOT/'predictions.npz')
original = np.load(STRONG/'student_demo/data.npz')
cp25 = np.load(CP/'cp25.npz')
targets = np.concatenate([original['targets'],cp25['targets']])
splits = np.concatenate([original['split'],cp25['split']])
records = np.concatenate([original['recording'],cp25['recording']])
for path,expected in protocol['source_hashes'].items():
    assert hashlib.sha256((STRONG.parent/path).read_bytes()).hexdigest()==expected,path
assert hashlib.sha256((ROOT/'run_ablation.py').read_bytes()).hexdigest()==protocol['code_sha256']
original_basis = np.load(CP/'mixed_cp26_cp25/trajectory_basis.npz')
for dim in protocol['dimensions']:
    norm = np.load(ROOT/f'flow_{dim}/decoder.npz')
    np.testing.assert_allclose(norm['basis']@norm['basis'].T,np.eye(dim),atol=1e-5)
    if dim==60: np.testing.assert_array_equal(norm['basis'],np.eye(60))
    else:
        n = min(dim,8)
        np.testing.assert_array_equal(norm['basis'][:n],original_basis['basis'][:n])
        np.testing.assert_array_equal(norm['scale'][:n],original_basis['scale'][:n])
    for seed in protocol['training_seeds']:
        folder = ROOT/f'flow_{dim}/runs/seed_{seed}'
        expected = selection[f'flow_{dim}_seed_{seed}']
        assert hashlib.sha256((folder/'head.keras').read_bytes()).hexdigest()==expected['head_sha256']
        history = json.loads((folder/'history.json').read_text())
        assert min(row['mean_ADE_m'] for row in history)==expected['config']['validation_mean_ADE_m']
        for group in ['cp25_test','cp26_test','cp26_additional']:
            rows = predictions[group+'_rows']
            assert (splits[rows]==('fresh' if group=='cp26_additional' else 'test')).all()
            assert not set(records[rows])&set(protocol['recording_splits']['train'])
            paths = predictions[f'flow_{dim}_seed_{seed}_{group}']
            assert paths.shape==(len(rows),32,30,2) and np.isfinite(paths).all()
            ade = np.linalg.norm(paths-targets[rows,None],axis=-1).mean()
            assert abs(float(ade)-metrics[str(dim)][str(seed)][group]['20']['mean_ADE_m'])<1e-7
result = dict(frozen_source_hashes='unchanged',recording_separation='passed',PCA_nesting_and_Flow8_decoder='passed',
              checkpoints='12 selected by validation only; hashes match pre-evaluation selection',
              raw_predictions='finite shapes, full recording groups and saved ADE agree for all 12 models',
              limitation='Encoder inherited an 8D teacher. Existing research test recordings are not newly unseen.')
if (ROOT/'latency_orin.json').exists():
    for dim in protocol['dimensions']:
        folder = ROOT/f'orin/flow_{dim}'
        runtime = json.loads((folder/'flow_20.fp16.main.json').read_text())
        for suffix,key in [('onnx','onnx_sha256'),('fp16.engine','engine_sha256')]:
            assert hashlib.sha256((folder/f'flow_20.{suffix}').read_bytes()).hexdigest()==runtime[key]
        assert runtime['dimensions']==dim and runtime['parity']['max_waypoint_difference_m']<.005
        for mode in ['ordinary','cuda_graph','camera_pipeline','camera_crop_only']:
            timings = np.load(folder/f'flow_20.fp16.main.{mode}.timings.npy')
            assert len(timings)==500 and np.isfinite(timings).all() and (timings>0).all()
            assert abs(float(np.median(timings))-runtime[mode]['median_ms'])<1e-10
            assert abs(float(np.percentile(timings,95))-runtime[mode]['p95_ms'])<1e-10
    result['runtime'] = 'All four ONNX/engine hashes, dimension metadata, FP16 parity and 500-request timing arrays verified.'
(ROOT/'verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
