"""Summarize every seed and show fixed, previously declared camera examples."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DIMS = [60,16,8,4]
SEEDS = [51,73,97]
COLORS = {60:'#e48125',16:'#9160c7',8:'#008fb8',4:'#369849'}


def project(path, h):
    # Project actual waypoint segments. No trajectory smoothing or recentering.
    q = np.linspace(0,29,300)
    xy = np.stack([np.interp(q,np.arange(30),path[:,axis]) for axis in range(2)],axis=-1)
    pixel = np.c_[xy,np.ones(len(xy))]@np.linalg.inv(h).T
    uv = pixel[:,:2]/pixel[:,2:]
    valid = np.isfinite(uv).all(1)&(xy[:,0]>.35)&(uv[:,0]>4)&(uv[:,0]<636)&(uv[:,1]>90)&(uv[:,1]<300)
    return uv/2, valid


if __name__=='__main__':
    report = json.loads((ROOT/'metrics.json').read_text())
    oracle = json.loads((ROOT/'reconstruction_test.json').read_text())
    summary = {}
    fields = ['mean_ADE_m','mean_FDE_m','ADE_first_1m_m','ADE_p95_scenes_m','second_difference_RMS_m','spacing_MAE_m','diversity_m','macro_ADE_recordings_m']
    for dim in DIMS:
        summary[str(dim)] = {}
        for group in ['cp25_test','cp26_test','cp26_additional']:
            summary[str(dim)][group] = {field:dict(mean=float(np.mean([report[str(dim)][str(s)][group]['20'][field] for s in SEEDS])),
                std_over_training_seeds=float(np.std([report[str(dim)][str(s)][group]['20'][field] for s in SEEDS],ddof=1))) for field in fields}
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2))

    fig,axes = plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    for dim in DIMS:
        histories = [json.loads((ROOT/f'flow_{dim}/runs/seed_{s}/history.json').read_text()) for s in SEEDS]
        for i,h in enumerate(histories):
            axes[0].plot([r['step'] for r in h],[100*r['mean_ADE_m'] for r in h],color=COLORS[dim],alpha=.65,label=f'Flow-{dim}' if i==0 else None)
        steps = [1,2,5,10,20]
        values = np.array([[report[str(dim)][str(s)]['cp25_test'][str(n)]['mean_ADE_m']*100 for n in steps] for s in SEEDS])
        axes[1].errorbar(steps,values.mean(0),yerr=values.std(0,ddof=1),marker='o',color=COLORS[dim],label=f'Flow-{dim}')
        axes[2].plot(np.arange(1,31)*.1,np.mean([report[str(dim)][str(s)]['cp25_test']['20']['error_by_distance_m'] for s in SEEDS],axis=0)*100,color=COLORS[dim],label=f'Flow-{dim}')
    axes[0].set(title='Validation selects checkpoints',xlabel='Training updates',ylabel='Generated ADE [cm]')
    axes[1].set(title='CP25: integration steps',xlabel='Euler steps',ylabel='Mean ADE [cm]')
    axes[2].set(title='CP25: error along the path',xlabel='Reference arc distance [m]',ylabel='Point error [cm]')
    for ax in axes: ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(ROOT/'training_and_steps.png',dpi=150);plt.close(fig)

    data = np.load(ROOT.parent/'cp25.npz')
    original = np.load(ROOT.parent.parent/'student_demo/data.npz')
    previews, homographies = data['previews'], data['homography']
    original_count = len(original['images'])
    predictions = np.load(ROOT/'predictions.npz')
    selected = json.loads((ROOT.parent/'road_comparison.json').read_text())['frames']
    rows = predictions['cp25_test_rows']
    fig,axes = plt.subplots(len(selected),4,figsize=(16,8.5),constrained_layout=True)
    for row,receipt in enumerate(selected):
        j = receipt['cp25_row']
        pos = int(np.flatnonzero(rows==j+original_count)[0])
        for col,dim in enumerate(DIMS):
            ax = axes[row,col]
            ax.imshow(previews[j])
            paths = predictions[f'flow_{dim}_seed_51_cp25_test'][pos,:8]
            for path in paths:
                uv,valid = project(path,homographies[j])
                indices = np.flatnonzero(valid)
                for segment in np.split(indices,np.flatnonzero(np.diff(indices)>1)+1):
                    if len(segment)>1: ax.plot(uv[segment,0],uv[segment,1],color=COLORS[dim],alpha=.65,lw=1.1)
            ax.set(xlim=(0,320),ylim=(150,45),title=f'Flow-{dim} | {receipt["recording"]}\nframe {receipt["native_frame"]}',xticks=[],yticks=[])
    fig.suptitle('Same camera image, four representations: 20 Euler steps',fontsize=15)
    fig.supxlabel('Raw predictions only; 8 noise samples; fixed training seed 51. Existing frame selection reused without inspecting new errors.',fontsize=10)
    fig.savefig(ROOT/'road_comparison.png',dpi=170);plt.close(fig)
    (ROOT/'visual_selection.json').write_text(json.dumps(dict(source='../road_comparison.json',frames=selected,training_seed=51,noise_samples=8,steps=20,postprocessing='None'),indent=2))

    lines = ['| Model | CP25 ADE (cm) | CP26 ADE (cm) | CP25 endpoint (cm) | Spatial roughness (mm) | Diversity (cm) | PCA reconstruction ADE (cm) |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for dim in DIMS:
        a = summary[str(dim)]['cp25_test']; b = summary[str(dim)]['cp26_test']
        def display(item,scale): return f'{item["mean"]*scale:.2f} ± {item["std_over_training_seeds"]*scale:.2f}'
        lines.append(f'| Flow-{dim} | {display(a["mean_ADE_m"],100)} | {display(b["mean_ADE_m"],100)} | {display(a["mean_FDE_m"],100)} | {display(a["second_difference_RMS_m"],1000)} | {display(a["diversity_m"],100)} | {oracle[str(dim)]["cp25_test"]["mean_ADE_m"]*100:.3f} |')
    (ROOT/'results_table.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
