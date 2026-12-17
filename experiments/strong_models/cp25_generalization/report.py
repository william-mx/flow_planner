"""Fixed real-road comparisons, plus hard cases and the branch-exclusion evidence."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/home/william/backups/ava-audit-20261214/vayro-all-bc-trajectory-v1')
CONDITIONS = ['frozen_cp26', 'continued_cp26', 'mixed_cp26_cp25']
TITLES = ['Original CP26 model', 'More CP26 training', 'CP26 + CP25 training']
COLORS = ['#fa9825', '#d671e8', '#00d5fc']


def project(path, h):
    q = np.linspace(0, 29, 300)
    dense = np.stack([np.interp(q, np.arange(30), path[:, a]) for a in range(2)], axis=-1)
    pixel = np.c_[dense, np.ones(len(dense))]@np.linalg.inv(h).T
    uv = pixel[:, :2]/pixel[:, 2:]
    valid = np.isfinite(uv).all(1) & (dense[:, 0] > .35) & (uv[:, 0] > 4) & (uv[:, 0] < 636) & (uv[:, 1] > 90) & (uv[:, 1] < 300)
    return uv/2, valid


def road_grid(data, prediction, selected, filename, subtitle):
    fig, axes = plt.subplots(len(selected), 3, figsize=(16, 2.15*len(selected)), squeeze=False, constrained_layout=True)
    rows = prediction['cp25_test_rows']
    cp25_offset = int(rows[0])-int(np.flatnonzero(data['split'] == 'test')[0])
    receipt = []
    for pair, local_row in zip(axes, selected):
        position = int(np.flatnonzero(rows == local_row+cp25_offset)[0])
        name, frame = str(data['recording'][local_row]), int(data['frames'][local_row])
        for ax, condition, title, color in zip(pair, CONDITIONS, TITLES, COLORS):
            ax.imshow(data['previews'][local_row])
            for path in prediction[f'{condition}_cp25_test_flow_20_steps'][position, :8]:
                uv, valid = project(path, data['homography'][local_row])
                for indices in np.split(np.flatnonzero(valid), np.flatnonzero(np.diff(np.flatnonzero(valid)) > 1)+1):
                    if len(indices) >= 2: ax.plot(uv[indices, 0], uv[indices, 1], color=color, alpha=.65, lw=1.2)
            uv, valid = project(data['targets'][local_row], data['homography'][local_row])
            for indices in np.split(np.flatnonzero(valid), np.flatnonzero(np.diff(np.flatnonzero(valid)) > 1)+1):
                if len(indices) >= 2:
                    ax.plot(uv[indices, 0], uv[indices, 1], color='black', lw=2.8)
                    ax.plot(uv[indices, 0], uv[indices, 1], '--', color='#7aff46', lw=1.8)
            ax.set(xlim=(0, 320), ylim=(150, 45), title=f'{title}\n{name}, frame {frame}')
            ax.axis('off')
        receipt.append(dict(recording=name, native_frame=frame, cp25_row=int(local_row), prediction_row=position))
    fig.suptitle(subtitle)
    fig.supxlabel('Green: approximate map-centreline reference. Eight fixed samples,20 Euler steps; raw decoded predictions, no smoothing.')
    fig.savefig(ROOT/filename, dpi=150)
    plt.close(fig)
    return receipt


if __name__ == '__main__':
    data = np.load(ROOT/'cp25.npz')
    # Show that branch driving is removed even from recordings containing it.
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), constrained_layout=True)
    map_data = np.load(SOURCE/'inputs/cp25_fork_v2-map.npz')
    for ax, name in zip(axes, ['bc_fork', 'bc_acc_right_lidar', 'bc_noise_injection_vol_II']):
        source = np.load(SOURCE/f'results/{name}.npz')
        exclusion = np.load(ROOT/f'exclusions/{name}.npz')
        ax.plot(*map_data['center'].T, color='.6', lw=1)
        ax.plot(*map_data['fork_center'].T, color='#e8a647', lw=2)
        ax.scatter(*source['poses'][:, :2].T, s=2, color='.8')
        branch = source['route_is_fork'] | source['branch_provisional']
        ax.scatter(*source['poses'][branch, :2].T, s=5, color='crimson')
        ax.scatter(*source['poses'][exclusion['keep'], :2].T, s=5, color='#007cbb')
        ax.set(title=name, xlabel='map x[m]', ylabel='map y[m]', aspect='equal')
    fig.legend(handles=[Line2D([0], [0], color='#e8a647', label='Fork map'),
                        Line2D([0], [0], color='crimson', marker='.', label='Source fork/provisional driving: excluded'),
                        Line2D([0], [0], color='#007cbb', marker='.', label='Retained main-route samples')],
               loc='outside lower center', ncol=3, frameon=False)
    fig.savefig(ROOT/'route_filter.png', dpi=150)
    plt.close(fig)
    if not (ROOT/'metrics.json').exists(): raise SystemExit('Filter figure written; train/evaluate before prediction plots.')
    metrics = json.loads((ROOT/'metrics.json').read_text())
    predictions = np.load(ROOT/'predictions.npz')
    selected = []
    for name in sorted(set(data['recording'][data['split'] == 'test'])):
        eligible = np.flatnonzero((data['split'] == 'test') & (data['recording'] == name))
        visible = np.array([project(data['targets'][i], data['homography'][i])[1].sum() for i in eligible])
        candidates = eligible[visible >= 100]
        assert len(candidates), name
        selected.append(candidates[np.argmin(abs(candidates-np.median(eligible)))])
    receipt = road_grid(data, predictions, selected, 'road_comparison.png', 'CP25 test recordings: main-route driving, forks may be visible')
    (ROOT/'road_comparison.json').write_text(json.dumps(dict(selection='One frame per test recording, closest to its temporal median with >=1/3 reference path visible; no model-error selection.', frames=receipt), indent=2))
    # Keep the largest new-model errors visible, not only illustrative successes.
    rows = predictions['cp25_test_rows']
    offset = int(rows[0])-int(np.flatnonzero(data['split'] == 'test')[0])
    paths = predictions['mixed_cp26_cp25_cp25_test_flow_20_steps']
    error = np.linalg.norm(paths-data['targets'][rows-offset, None], axis=-1).mean((1, 2))
    hard = [int(rows[np.argmax(np.where(data['recording'][rows-offset] == name, error, -1))]-offset) for name in sorted(set(data['recording'][data['split'] == 'test']))]
    hard_receipt = road_grid(data, predictions, hard, 'hard_cases.png', 'Largest mixed-model ADE in each CP25 test recording; diagnostic hard cases')
    (ROOT/'hard_cases.json').write_text(json.dumps(hard_receipt, indent=2))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for condition, color in zip(CONDITIONS[1:], COLORS[1:]):
        h = json.loads((ROOT/condition/'encoder_history.json').read_text())
        axes[0].plot([x['step'] for x in h], [100*x['val_ADE_m'] for x in h], label=condition, color=color)
    axes[0].set(xlabel='Encoder updates', ylabel='Pooled validation ADE[cm]', title='Same validation set in both continuations')
    for condition, title, color in zip(CONDITIONS, TITLES, COLORS):
        m = metrics[condition]['cp25_test']
        axes[1].plot([1, 2, 5, 10, 20], [100*m[f'flow_{s}_steps']['mean_ADE_m'] for s in [1, 2, 5, 10, 20]], 'o-', label=title, color=color)
        axes[2].plot(np.arange(1, 31)*.1, np.array(m['flow_20_steps']['error_by_distance_m'])*100, label=title, color=color)
    axes[1].set(xlabel='Euler steps', ylabel='CP25 test ADE[cm]', title='All755 eligible test observations')
    axes[2].set(xlabel='Reference arc distance[m]', ylabel='Mean point error[cm]', title='Full3m horizon')
    for ax in axes: ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(ROOT/'training_and_steps.png', dpi=150)
    plt.close(fig)
    print('Wrote fixed comparisons, hard cases and training curves.')
