"""Plot measured training/step tradeoffs; no inference or curve smoothing."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
if __name__ == '__main__':
    out = ROOT / 'results'
    metrics = json.loads((ROOT / 'rectified/selected_metrics.json').read_text())['test']
    latency = json.loads((ROOT / 'rectified/latency.json').read_text())
    fig, axes = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)
    for method, label in [('regression', 'MSE'), ('flow', 'Velocity flow'), ('endpoint_flow', 'Endpoint flow')]:
        history = json.loads((ROOT / f'rectified/runs/learnedcrop_{method}/history.json').read_text())
        axes[0].plot([h['step'] for h in history], [100*h['mean_ADE_m'] for h in history], label=label)
        key = 'learnedcrop_' + method + ('_20_steps' if 'flow' in method else '')
        axes[1].plot(np.arange(1, 31)*.1, np.array(metrics[key]['error_by_distance_m'])*100, label=label)
    axes[0].set(xlabel='Training updates', ylabel='Validation mean ADE [cm]', title='Checkpoint selection on validation')
    axes[1].set(xlabel='Reference arc distance [m]', ylabel='Mean point error [cm]', title='Errors grow toward the horizon')
    steps = [1, 2, 5, 10, 20]
    axes[2].plot(steps, [100*metrics[f'learnedcrop_flow_{s}_steps']['mean_ADE_m'] for s in steps], 'o-', color='tab:blue')
    axes[2].set(xlabel='Euler steps', ylabel='Test mean ADE [cm]', title='Flow quality and compute')
    timing = axes[2].twinx()
    timing.plot(steps, [latency[f'flow_{s}_steps_K1']['p95_ms'] for s in steps], 's--', color='tab:orange')
    timing.set_ylabel('4090 p95 latency [ms]', color='tab:orange')
    for ax in axes:
        ax.grid(alpha=.2)
    for ax in axes[:2]: ax.legend()
    fig.savefig(out / 'training_and_steps.png', dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for method in ['regression', 'flow', 'endpoint_flow', 'mixture']:
        history = json.loads((ROOT / f'synthetic/runs/{method}/history.json').read_text())
        ax.plot([h['step'] for h in history], [100*h['mean_ADE_m'] for h in history], label=method)
    ax.set(xlabel='Training updates', ylabel='Validation ADE to closest known mode [cm]', title='Synthetic multimodal training')
    ax.grid(alpha=.2); ax.legend()
    fig.savefig(out / 'synthetic_training.png', dpi=150)
