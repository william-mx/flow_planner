"""Package the selected SMALL TensorFlow model with explicit classroom maths."""
import json
import shutil
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def cell(kind,source):
    result=dict(cell_type=kind,metadata={},source=source.strip()+"\n")
    if kind=="code":result.update(execution_count=None,outputs=[])
    return result


def make_lesson():
    out=ROOT/"student_demo"
    out.mkdir(exist_ok=True)
    root=ROOT/"rectified"
    data=np.load(ROOT/"rectified.npz")
    np.savez_compressed(out/"data.npz",**{k:data[k] for k in ["images","targets","recording","split","frames"]})
    for source,dest in [(root/"encoder_crop/encoder.keras","image_encoder.keras"),(root/"runs/learnedcrop_flow/head.keras","flow.keras"),
            (root/"runs/learnedcrop_regression/head.keras","regression.keras"),(root/"trajectory_basis.npz","trajectory_basis.npz"),
            (root/"selected_metrics.json","measured_metrics.json"),(root/"latency.json","latency.json")]:
        shutil.copy2(source,out/dest)
    norm=np.load(root/"features_learnedcrop.npz")
    np.savez(out/"feature_normalization.npz",mean=norm["mean"],scale=norm["scale"])
    for name in ["road_before_after.png","multimodal_comparison.png"]:
        if (ROOT/"results"/name).exists():shutil.copy2(ROOT/"results"/name,out/name)
    shutil.copy2(ROOT.parent/"datasets/synthetic.npz",out/"synthetic_data.npz")
    shutil.copy2(ROOT/"synthetic/trajectory_basis.npz",out/"synthetic_basis.npz")
    shutil.copy2(ROOT/"synthetic/metrics.json",out/"synthetic_metrics.json")
    for method in ["flow","mixture"]:
        shutil.copy2(ROOT/f"synthetic/runs/{method}/head.keras",out/f"synthetic_{method}.keras")
    cells=[
        cell("markdown","""# Smooth generative trajectories with a small flow MLP

The first raw-waypoint model produced jittery paths. We keep the original five PilotNet convolution blocks, use64 learned image features, and generate **eight correlated trajectory coefficients** rather than60 independent coordinates. A simple linear decoder turns them into30 waypoints.

Targets remain at0.1…3.0 metres of path arc length, x forward/y left. The assumed speed is1m/s, so this is a3s horizon. There is no speed prediction. Flow time runs from0 to1 and is unrelated to driving time.

Camera views are aligned with each recording's static flat-ground calibration before making the66x200 grayscale input. No current vehicle pose or map position is a network input. Absolute map/pose/calibration accuracy remains unverified. These are geometric planning predictions, not a validated controller.

Upload `structured_trajectory_teaching.zip` to Colab. Select a GPU for optional training. No pretrained model download is needed: the included small encoder was trained only on our training recordings. Original experiments remain unchanged."""),
        cell("code","""import os,json,time,zipfile
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Model,layers
from IPython.display import display
from PIL import Image
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu,True)
tf.keras.utils.set_random_seed(51)
archive=Path('/content/structured_trajectory_teaching.zip')
if archive.exists() and not Path('/content/structured_trajectory_teaching').exists():
    with zipfile.ZipFile(archive) as z:z.extractall('/content')
candidates=[Path.cwd(),Path.cwd()/'student_demo',Path('/content/structured_trajectory_teaching')]
ROOT=next(p for p in candidates if (p/'data.npz').exists())
data=np.load(ROOT/'data.npz')
train,val,test=[data['split']==s for s in ['train','val','test']]
for s in ['train','val','test','fresh']:
    print(s,int((data['split']==s).sum()),sorted(set(data['recording'][data['split']==s])))
assert not set(data['recording'][train]) & set(data['recording'][~train])
images=data['images'].astype(np.float32)/255.
paths=data['targets'].reshape(-1,60)
print('Input:',images.shape,'Target:',paths.shape)"""),
        cell("markdown","""## A transparent trajectory representation

PCA finds the main ways the TRAINING trajectories vary. It does not use validation/test labels to fit the representation. Here eight coefficients retain almost all the path geometry. This is a trajectory prior learned from the data, not a smoothing filter applied after generation.

The following four operations are the complete encoder/decoder. The mean is common to all images and contains no selected maneuver. The decoder still returns60 coordinates."""),
        cell("code","""mean=paths[train].mean(axis=0)
_,_,Vt=np.linalg.svd(paths[train]-mean,full_matrices=False)
basis=Vt[:8]
coefficients=(paths-mean)@basis.T
scale=np.maximum(coefficients[train].std(axis=0),.05).astype(np.float32)
targets=(coefficients/scale).astype(np.float32)

def decode(coefficients):
    return ((coefficients*scale)@basis+mean).reshape(-1,30,2)

reconstruction=decode(targets[val])
oracle_error=np.linalg.norm(reconstruction-data['targets'][val],axis=-1).mean()
print('Representation reconstruction error [m]:',oracle_error)
print('This uses the true target coefficients; it is NOT image-prediction accuracy.')
# The supplied model uses exactly this train-only representation.
saved=np.load(ROOT/'trajectory_basis.npz')
np.testing.assert_allclose(mean,saved['mean'],atol=1e-5)
# PCA component signs are arbitrary and can differ between numerical libraries.
# Use the recorded coordinate convention with the supplied trained weights.
mean,basis,scale=saved['mean'],saved['basis'],saved['scale']
targets=((paths-mean)@basis.T/scale).astype(np.float32)"""),
        cell("markdown","""## Camera features, shared by both heads

The included encoder uses the familiar Conv24/36/48/64/64 blocks, followed by Dense128/64. It replaces the original narrow10-feature bottleneck and heavy dropout. Both heads receive the same64 features. The encoder was learned with trajectory MSE on training recordings; validation selects its checkpoint. Here we freeze it so students can isolate the two small heads."""),
        cell("code","""encoder=tf.keras.models.load_model(ROOT/'image_encoder.keras')
encoder.trainable=False
normalization=np.load(ROOT/'feature_normalization.npz')
features=np.concatenate([encoder(images[i:i+128],training=False).numpy() for i in range(0,len(images),128)])
features=(features-normalization['mean'])/normalization['scale']
print('Features:',features.shape)
display(Image.open(ROOT/'road_before_after.png'))"""),
        cell("markdown","""## Almost identical MLPs

Regression: image features → three128-unit ELU layers → eight clean coefficients.

Flow: image features + eight noisy coefficients + scalar time → the same three128-unit layers → eight coefficient velocities.

Both outputs are linear. The trained representation converts either output into the requested30 waypoints. The complete numerical integration is visible below."""),
        cell("code","""def regression_head():
    c=layers.Input((64,))
    x=c
    for _ in range(3):x=layers.Dense(128,activation='elu')(x)
    return Model(c,layers.Dense(8)(x))

def flow_head():
    c=layers.Input((64,));z=layers.Input((8,));t=layers.Input((1,))
    x=layers.Concatenate()([c,z,t])
    for _ in range(3):x=layers.Dense(128,activation='elu')(x)
    return Model([c,z,t],layers.Dense(8)(x))

def euler(model,condition,noise,steps=20):
    state=tf.convert_to_tensor(noise,tf.float32)
    history=[state]
    for step in range(steps):
        t=tf.fill((tf.shape(state)[0],1),tf.cast(step/steps,tf.float32))
        state=state+model([condition,state,t],training=False)/steps
        history.append(state)
    return state,tf.stack(history)

regression=tf.keras.models.load_model(ROOT/'regression.keras')
flow=tf.keras.models.load_model(ROOT/'flow.keras')"""),
        cell("markdown","""## Optional explicit training

Regression minimizes coefficient MSE weighted by physical scale, equivalent up to a constant to decoded path MSE in the orthogonal basis. Flow minimizes velocity MSE in normalized coefficient space.

Flow samples `z0~Normal(0,I)` and `t~Uniform(0,1)`, constructs `zt=(1-t)*z0+t*z1`, and predicts `z1-z0`. The pilot uses longer cosine-decayed training and selects generated validation ADE, rather than assuming a lower velocity loss guarantees better sampled paths. The compact classroom loop below keeps the important operations visible and writes no original checkpoints."""),
        cell("code","""TRAIN_HEADS=False
UPDATES=8000
if TRAIN_HEADS:
    regression,flow=regression_head(),flow_head()
    optimizer_mse=tf.keras.optimizers.Adam(1e-3)
    optimizer_flow=tf.keras.optimizers.Adam(1e-3)
    ctrain=tf.constant(features[train]);ytrain=tf.constant(targets[train])

    @tf.function
    def update(c,z1):
        with tf.GradientTape() as tape:
            predicted=regression(c,training=True)
            mse=tf.reduce_mean(tf.square((predicted-z1)*scale))
        gradients=tape.gradient(mse,regression.trainable_variables)
        optimizer_mse.apply_gradients(zip(gradients,regression.trainable_variables))

        z0=tf.random.normal(tf.shape(z1))
        t=tf.random.uniform((tf.shape(z1)[0],1))
        zt=(1-t)*z0+t*z1
        with tf.GradientTape() as tape:
            velocity=flow([c,zt,t],training=True)
            flow_loss=tf.reduce_mean(tf.square(velocity-(z1-z0)))
        gradients=tape.gradient(flow_loss,flow.trainable_variables)
        optimizer_flow.apply_gradients(zip(gradients,flow.trainable_variables))
        return mse,flow_loss

    for step in range(UPDATES):
        rows=tf.random.uniform((128,),maxval=len(ytrain),dtype=tf.int32)
        mse,flow_loss=update(tf.gather(ctrain,rows),tf.gather(ytrain,rows))
        if (step+1)%1000==0:print(step+1,float(mse),float(flow_loss))"""),
        cell("code","""row=np.flatnonzero(test)[0]
condition=tf.constant(np.repeat(features[row:row+1],32,axis=0))
noise=np.random.default_rng(2026).normal(size=(32,8)).astype(np.float32)
fig,axes=plt.subplots(1,6,figsize=(22,5),constrained_layout=True)
baseline=decode(regression(features[row:row+1],training=False).numpy())
axes[0].plot(baseline[0,:,0],baseline[0,:,1],color='tab:blue');axes[0].set_title('MSE')
for ax,steps in zip(axes[1:],[1,2,5,10,20]):
    prediction=decode(euler(flow,condition,noise,steps)[0].numpy())
    for path in prediction:ax.plot(path[:,0],path[:,1],alpha=.3,color='tab:orange')
    ax.set_title(f'Flow:{steps} steps')
for ax in axes:
    path=data['targets'][row]
    ax.plot(path[:,0],path[:,1],'--',color='forestgreen',lw=2)
    ax.plot(0,0,'ko');ax.set(xlim=(-1,3.2),ylim=(-3,3),aspect='equal',xlabel='forward[m]',ylabel='left[m]');ax.grid(alpha=.2)
plt.show()"""),
        cell("code","""_,history=euler(flow,condition[:8],noise[:8],20)
fig,axes=plt.subplots(1,5,figsize=(18,4),constrained_layout=True)
for ax,step in zip(axes,[0,1,5,10,20]):
    for path in decode(history[step].numpy()):ax.plot(path[:,0],path[:,1],alpha=.5)
    ax.set(title=f't={step/20:g}',xlim=(-2,4),ylim=(-3,3),aspect='equal');ax.grid(alpha=.2)
plt.show()
metrics=json.loads((ROOT/'measured_metrics.json').read_text())
for split,models in metrics.items():
    print(split)
    for name,m in models.items():
        if name.endswith('_20_steps') or 'regression' in name:
            print(name,'ADE:',round(m['mean_ADE_m'],3),'first1m:',round(m['ADE_first_1m_m'],3),'accelerationRMS:',round(m['acceleration_RMS_m_s2'],3))
print(json.dumps(json.loads((ROOT/'latency.json').read_text()),indent=2))"""),
        cell("markdown","""## What is, and is not, demonstrated

The output is now smooth and follows the road substantially better than the first raw-coordinate flow. Calibrated view alignment, richer image features, a trajectory representation and generated-validation checkpoint selection matter more than blindly increasing the number of integration steps.

Real images have one selected centreline target. Their narrow generated spread does not establish calibrated uncertainty or validated alternate routes. The separate synthetic obstacle test has two known alternatives: compare flow with a mixture-density head there. That simpler challenger achieved the lowest sampled collision rate in our pilot. No post-generation smoothing or rejection is hidden in the road numbers.

Whole recordings stay in one split. However these research test recordings were inspected during iteration; `fresh` is a historical marker for additional recordings subsequently revisited while correcting camera framing. Treat the results as exploratory, not an untouched benchmark. The static calibrations themselves are offline fits. Reference labels are approximate map-derived centreline targets.

Inference timing includes the encoder, normalization, fresh noise, integration, PCA decode and GPU synchronization on a4090. Camera decode/rectification/cropping and input transfer are excluded. Meeting a100ms compute budget is not a controller or vehicle safety validation."""),
    ]
    cells.extend([
        cell("markdown","""## Optional: the strongest simple multimodal challenger

The synthetic obstacle problem has two known safe paths for the SAME condition. Image features are replaced with three obstacle coordinates; the trajectory decoder is still linear. The small mixture-density head predicts four mixture weights, four coefficient means and four coefficient standard deviations. Sampling first chooses a component, then draws Gaussian noise around that mean. It needs one network pass.

This challenger had zero observed collisions in6400 pilot samples and lower trajectory error than either flow version. The improved PCA flow has smoother/closer trajectories than the original raw flow, but a worse rare collision rate: do not confuse low mean error with safety. Report raw samples before any explicit collision rejection. Both approaches learn both alternatives; the deterministic MSE mean passes through the obstacle."""),
        cell("code","""# The complete conditional Gaussian-mixture negative log likelihood.
def mixture_nll(parameters,target):
    logits,means,log_std=tf.split(parameters,[4,32,32],axis=-1)
    means=tf.reshape(means,(-1,4,8))
    log_std=tf.clip_by_value(tf.reshape(log_std,(-1,4,8)),-5.,1.)
    log_prob=-.5*tf.reduce_sum(tf.square((target[:,None]-means)*tf.exp(-log_std))+2*log_std+np.log(2*np.pi),axis=-1)
    return -tf.reduce_mean(tf.reduce_logsumexp(tf.nn.log_softmax(logits)+log_prob,axis=-1))

synthetic=np.load(ROOT/'synthetic_data.npz')
snorm=np.load(ROOT/'synthetic_basis.npz')
scene=np.flatnonzero(synthetic['split']=='test')[0]
c=tf.constant(np.repeat(synthetic['condition'][scene:scene+1],32,axis=0))
mixture=tf.keras.models.load_model(ROOT/'synthetic_mixture.keras')
logits,mu,log_std=tf.split(mixture(c,training=False),[4,32,32],axis=-1)
component=tf.random.stateless_categorical(logits,1,[81,26])[:,0]
mu=tf.gather(tf.reshape(mu,(-1,4,8)),component,batch_dims=1)
sigma=tf.exp(tf.gather(tf.reshape(tf.clip_by_value(log_std,-5.,1.),(-1,4,8)),component,batch_dims=1))
noise=tf.random.stateless_normal((32,8),[20,26])
z=mu+sigma*noise
sampled=((z.numpy()*snorm['scale'])@snorm['basis']+snorm['mean']).reshape(-1,30,2)
fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
for path in synthetic['targets'][scene]:ax.plot(path[:,0],path[:,1],'--',color='gray')
for path in sampled:ax.plot(path[:,0],path[:,1],alpha=.5,color='tab:blue' if path[15,1]>0 else 'tab:orange')
obstacle=synthetic['obstacles'][scene]
ax.add_patch(plt.Circle(obstacle[:2],obstacle[2]+.1,color='crimson',alpha=.15))
ax.add_patch(plt.Circle(obstacle[:2],obstacle[2],color='crimson'))
ax.set(xlim=(0,3.2),ylim=(-.9,.9),aspect='equal',title='Same obstacle,32 sampled alternatives',xlabel='forward[m]',ylabel='left[m]')
plt.show()
for name,m in json.loads((ROOT/'synthetic_metrics.json').read_text()).items():
    if name in ['regression','mixture','flow_20_steps','endpoint_flow_20_steps']:
        print(name,'meanADE:',m['mean_ADE_m'],'collision rate:',m['collision_rate'])"""),
    ])
    notebook=dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name="python3",display_name="Python3",language="python"),language_info=dict(name="python",version="3.12")))
    for i,c in enumerate(cells):c["id"]=f"cell-{i:03d}"
    (out/"structured_trajectory_flow.ipynb").write_text(json.dumps(notebook,indent=1))
    print("Prepared student demo:",out,flush=True)


if __name__=="__main__":
    make_lesson()
