# %% # Task 6: Tiny Defect Model for an Edge Device
# Karghil Karunakaran • Torodo AI & Machine Learning
#
# Can a small classifier spot defects on unfamiliar rolls after compression? The four synthetic Torodo files are embedded for reproducibility. Run all cells in a CPU runtime. ChatGPT assisted with programming, analysis and documentation.
# %% DATA
# %% ## 1. Inspect the cloth and hold out complete rolls
# Images from the same roll can share lighting and weave, so shuffling individual patches may overstate accuracy. Testing on complete unseen rolls measures how the model handles different cloth.
# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import time, json, shutil
out=Path('edge_results')
out.mkdir(exist_ok=True)
def read(tag):
    d=pd.read_csv('data/patches_'+tag+'.csv')
    x=np.load('data/patches_'+tag+'.npy',allow_pickle=False)
    assert x.shape==(len(d),24,24) and x.dtype==np.uint8
    assert np.array_equal(d['index'],np.arange(len(d))) and not d.isna().any().any()
    return d,x
d,x=read('dev')
labels=sorted(d.label.unique())
y=np.array([labels.index(c) for c in d.label])
def split(idx):
    a,b=next(GroupShuffleSplit(1,test_size=.2,random_state=42).split(idx,groups=d.roll_id.iloc[idx]))
    return idx[a],idx[b]
rest,te=split(np.arange(len(d)))
tr,va=split(rest)
sets=[set(d.roll_id.iloc[i]) for i in [tr,va,te]]
assert sum(map(len,sets))==len(set.union(*sets))
d['split']='train'
d.loc[va,'split']='validation'
d.loc[te,'split']='test'
d.to_csv(out/'split.csv',index=False)
print(pd.crosstab(d.split,d.label),'\nRoll counts in train, validation and test:',[len(s) for s in sets])
def finish(name):
    plt.tight_layout()
    plt.savefig(out/(name+'.png'),dpi=115,bbox_inches='tight')
    plt.show()
    plt.close()
fig,axes=plt.subplots(5,5,figsize=(8,8))
for c,row in enumerate(axes):
    for ax,i in zip(row,tr[y[tr]==c][:5]):
        ax.imshow(x[i],cmap='gray',vmin=0,vmax=255)
        ax.set_title(labels[c],fontsize=9)
        ax.axis('off')
finish('examples')
# %% ## 2. Train a two-layer convolutional network
# Each patch is centred and scaled separately. This reduces dependence on brightness but can amplify noise, so the scale has a lower bound. Class weights give rare holes more influence. Validation loss selects the checkpoint within ten epochs.
# %%
import tensorflow as tf
tf.keras.utils.set_random_seed(42)
def prep(a):
    z=a.astype('float32')
    return np.clip((z-z.mean((1,2),keepdims=True))/np.maximum(z.std((1,2),keepdims=True),5),-5,5)[...,None]
X=prep(x)
L=tf.keras.layers
model=tf.keras.Sequential([L.Input((24,24,1)),L.Conv2D(16,3,activation='relu',padding='same'),
    L.MaxPooling2D(),L.Conv2D(32,3,activation='relu',padding='same'),L.MaxPooling2D(3),
    L.Flatten(),L.Dense(5,activation='softmax')])
model.compile(tf.keras.optimizers.Adam(.003),'sparse_categorical_crossentropy',metrics=['accuracy'])
counts=np.bincount(y[tr])
weights={i:float(len(tr)/(5*n)) for i,n in enumerate(counts)}
checkpoint=tf.keras.callbacks.ModelCheckpoint('best.weights.h5',save_weights_only=True,save_best_only=True)
hist=model.fit(X[tr],y[tr],validation_data=(X[va],y[va]),epochs=10,batch_size=32,class_weight=weights,callbacks=[checkpoint],verbose=2)
model.load_weights('best.weights.h5')
pd.DataFrame(hist.history).to_csv(out/'training.csv',index=False)
model.save(out/'fabric.keras')
pred=model(X[te],training=False).numpy().argmax(1)
acc=np.mean(pred==y[te])
print(f'{model.count_params():,} parameters. Test accuracy {acc:.2%}')
# %% ## 3. Inspect mistakes on unseen rolls
# %%
def matrix(actual,p,title):
    ConfusionMatrixDisplay(confusion_matrix(actual,p,labels=range(5)),display_labels=labels).plot(cmap='Blues',xticks_rotation=35,colorbar=False)
    plt.title(title)
    finish(title.replace(' ','_'))
matrix(y[te],pred,'Keras test rolls')
wrong=np.flatnonzero(y[te]!=pred)
print(len(wrong),'errors')
fig,axes=plt.subplots(2,3,figsize=(10,6))
for ax in axes.flat: ax.axis('off')
for ax,j in zip(axes.flat,wrong[:6]):
    ax.imshow(x[te[j]],cmap='gray',vmin=0,vmax=255)
    ax.set_title(f'True: {labels[y[te[j]]]}\nPredicted: {labels[pred[j]]}')
finish('mistakes')
# %% ## 4. Convert to signed 8-bit TensorFlow Lite
# Compare two inference files to isolate compression from the extra information in the Keras training archive. Only training images calibrate activation ranges.
# %%
def convert(integer):
    c=tf.lite.TFLiteConverter.from_keras_model(model)
    if integer:
        c.optimizations=[tf.lite.Optimize.DEFAULT]
        def samples():
            for i in np.random.default_rng(42).choice(tr,300,replace=False):
                yield [X[i:i+1]]
        c.representative_dataset=samples
        c.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        c.inference_input_type=tf.int8
        c.inference_output_type=tf.int8
    return c.convert()
fp=convert(False)
q=convert(True)
(out/'float.tflite').write_bytes(fp)
(out/'fabric.tflite').write_bytes(q)
(out/'labels.json').write_text(json.dumps(labels))
print('Bytes in Keras, FP32 Lite and INT8 Lite:',(out/'fabric.keras').stat().st_size,len(fp),len(q))
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    Interpreter=tf.lite.Interpreter
rt=Interpreter(model_content=q,num_threads=1)
rt.allocate_tensors()
inp=rt.get_input_details()[0]
op=rt.get_output_details()[0]
assert inp['dtype']==op['dtype']==np.int8
scale,zero=inp['quantization']
def predict_one(img):
    a=prep(img[None])
    rt.set_tensor(inp['index'],np.clip(np.rint(a/scale)+zero,-128,127).astype('int8'))
    rt.invoke()
    return rt.get_tensor(op['index'])[0].argmax()
# %% ## 5. Compare every held-out patch
# One interpreter thread, 30 warm-up calls, then one timed pass with preprocessing and class selection. This measures the notebook host. Repeat on the laptop before claiming it meets the speed requirement.
# %%
for i in te[:30]: predict_one(x[i])
timings=[]
results=[]
for i in te:
    start=time.perf_counter_ns()
    results.append(predict_one(x[i]))
    timings.append((time.perf_counter_ns()-start)/1e6)
p=np.array(results)
med,slow=np.percentile(timings,[50,99])
qa=np.mean(p==y[te])
print(f'INT8 accuracy {qa:.2%}, loss {(acc-qa)*100:.2f} percentage points. Changed answers: {(pred!=p).sum()}/{len(te)}')
print(f'Median {med:.3f} ms, p99 {slow:.3f} ms')
d.iloc[te].assign(keras=np.take(labels,pred),int8=np.take(labels,p),ms=timings).to_csv(out/'paired.csv',index=False)
matrix(y[te],p,'INT8 test rolls')
def recalls(actual,predicted):
    m=confusion_matrix(actual,predicted,labels=range(5))
    return pd.Series(m.diagonal()/m.sum(1),index=labels)
r=recalls(y[te],p)
other=r.drop(['hole','ok']).mean()
fa=1-r.ok
hits=((p==labels.index('hole'))&(y[te]==labels.index('hole'))).sum()
holes=(y[te]==labels.index('hole')).sum()
for key,value,passed in [('Size <= 60000 bytes',len(q),len(q)<=60000),('Host p99 <= 2 ms',slow,slow<=2),('Hole recall >= 95%',r.hole,r.hole>=.95),('Other defect mean >= 88%',other,other>=.88),('False alarms <= 4%',fa,fa<=.04)]:
    print(key,round(value,5),'PASS' if passed else 'FAIL')
# %% ## 6. Test the untouched camera
# %%
nd,nx=read('new_camera')
assert not set(nd.roll_id)&set(d.roll_id)
ny=np.array([labels.index(c) for c in nd.label])
npred=np.array([predict_one(a) for a in nx])
na=np.mean(ny==npred)
nr=recalls(ny,npred)
table=pd.DataFrame({'Keras old':recalls(y[te],pred),'INT8 old':r,'INT8 new':nr})
print('Recall by class\\n',table.round(4))
table.to_csv(out/'recall.csv')
matrix(ny,npred,'INT8 new camera')
def stats(a):
    return a.mean(),a.std((1,2)).mean(),np.abs(np.diff(a.astype(float),axis=2)).mean()
old=stats(x[te][y[te]==labels.index('ok')])
new=stats(nx[ny==labels.index('ok')])
print('Good patches only. Brightness, contrast, mean horizontal step:',old,new)
change=(nr-r).idxmin()
print(f'Camera accuracy {na:.2%}. Change {(na-qa)*100:+.2f} percentage points.')
# %% ## 7. Model card
# %%
from IPython.display import display,Markdown
card=f"""### Fabric inspection • 24 × 24 grayscale
This two-convolution Keras model assigns one of five labels to each synthetic cloth patch. It was trained on {len(tr)} patches from {len(sets[0])} rolls, with separate validation and test rolls. The training examples show compact dark holes and thinner broken threads. Faint oil marks can resemble normal weave.

**Compression.** On {len(te)} unseen patches Keras reached {acc:.2%} accuracy and INT8 reached {qa:.2%}. The signed 8-bit model takes {len(q):,} bytes versus {len(fp):,} bytes for FP32 Lite, a {1-len(q)/len(fp):.1%} reduction. Rounding intermediate values can shift close decisions.

**Operational limits.** It identified {hits}/{holes} holes ({r.hole:.1%}), averaged {other:.1%} recall across the three remaining defects and raised false alarms on {fa:.1%} of good cloth. The host median was {med:.3f} ms and p99 was {slow:.3f} ms. This small hole sample cannot establish reliability on real machinery.

**Camera change.** Accuracy on {len(nx)} untouched patches was {na:.2%} ({100*(na-qa):+.2f} percentage points). The lowest recall change was for {change.replace('_',' ')} ({100*(nr-r).min():+.1f} points). On good cloth, mean intensity changed from {old[0]:.1f} to {new[0]:.1f} and within-patch contrast from {old[1]:.1f} to {new[1]:.1f}. Differences in contrast or texture could change how clearly small defects stand out. Different rolls and class proportions also affect this comparison, so camera causation remains uncertain.

**Decision.** Keep the classifier in supervised evaluation. Do not use it to stop a loom automatically or to clear damaged, blank or unfamiliar images. Collect paired images of identical cloth under both cameras and measure missed holes, false alarms and latency on the intended device before deployment."""
display(Markdown(card))
(out/'model_card.md').write_text(card,encoding='utf8')
shutil.make_archive('Task6-results','zip',out)
print('Saved Task6-results.zip')
