"""Check both known safe modes, rather than inferring coverage from collision rate."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from data import collision_flags


def mode_metrics(prediction, targets, obstacles, tolerance=.10):
    # A mode counts only if at least one RAW sample is collision-free AND within
    # 10 cm average displacement of that known reference maneuver.
    error = np.linalg.norm(prediction[:, :, None] - targets[:, None], axis=-1).mean(-1)
    nearest = error.argmin(-1)
    accurate = error.min(-1) < tolerance
    safe = ~collision_flags(prediction, obstacles)
    covered = np.stack([((nearest == mode) & accurate & safe).any(1) for mode in range(2)], axis=1)
    return dict(both_safe_modes_fraction=float(covered.all(1).mean()),
                mean_modes_covered=float(covered.sum(1).mean()),
                mode_0_sample_fraction=float((nearest == 0).mean()),
                coverage_ADE_tolerance_m=tolerance,
                scenes=len(prediction), samples_per_scene=prediction.shape[1])


if __name__ == '__main__':
    data = np.load(ROOT.parent / 'datasets/synthetic.npz')
    predictions = np.load(ROOT / 'synthetic/predictions.npz')
    rows = predictions['rows']
    report = json.loads((ROOT / 'synthetic/metrics.json').read_text())
    for name in report:
        report[name].update(mode_metrics(predictions[name], data['targets'][rows], data['obstacles'][rows]))
    (ROOT / 'synthetic/metrics.json').write_text(json.dumps(report, indent=2))
    for name in ['regression', 'flow_20_steps', 'endpoint_flow_20_steps', 'mixture']:
        print(name, {k: v for k, v in report[name].items() if 'mode' in k or k == 'collision_rate'})
