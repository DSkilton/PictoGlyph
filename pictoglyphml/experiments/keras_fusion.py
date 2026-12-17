"""Independent Keras gated-fusion baseline; exact approved development inputs only."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
from .observation_downstream import prepare, unit, supports, evaluate, sha


def run(snapshot, cohort, out, epochs=40, device='cuda:0', augmented=None, tensorboard=True, patience=8, seeds=(17,42,73), batch=128, dim=256):
    import tensorflow as tf
    from tensorflow import keras
    gpu=tf.config.list_physical_devices('GPU')
    if device.startswith('cuda'):
        if not gpu: raise RuntimeError('TensorFlow cannot see a GPU; no silent CPU fallback')
        tf.config.set_visible_devices(gpu[0],'GPU');tf.config.experimental.set_memory_growth(gpu[0],True)
    elif device=='cpu': tf.config.set_visible_devices([],'GPU')
    else: raise ValueError('Use cuda:0 or cpu')
    rows,cohort,n,groups,labels,classes,x,m,vocab=prepare(snapshot,cohort)
    if not vocab: raise ValueError('No verified contextual predictors')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    class_index={v:i for i,v in enumerate(classes)};y=np.array([class_index.get(v,-1) for v in labels],np.int32)
    weights=(1/np.sqrt(np.bincount(y[:n],minlength=len(classes)))).astype(np.float32);weights/=weights.mean()
    aug_by={}
    if augmented is not None:
        vectors=unit(augmented['vectors']); parents=np.asarray(augmented['parent_crop_sha256']).astype(str)
        if len(parents)!=len(vectors) or vectors.shape[1]!=x.shape[1] or not set(parents)<=set(r['crop_sha256'] for r in rows[:n]): raise ValueError('Augmentation must be approved reference views')
        for key,v in zip(parents,vectors): aug_by.setdefault(key,[]).append(v)
    runs=[];raw=[]
    for seed in seeds:
        keras.utils.set_random_seed(seed);rng=np.random.default_rng(seed);selected=supports(labels,groups,n,classes,seed);raw.append({'seed':seed,'metrics':evaluate(x,n,labels,classes,selected,(1,3,5,10))})
        image=keras.Input((x.shape[1],),name='image');meta=keras.Input((m.shape[1],),name='metadata')
        def projection(v):return keras.layers.Dense(dim)(keras.layers.Dropout(.1)(keras.layers.Dense(dim,activation='gelu')(v)))
        def norm(v):return keras.layers.UnitNormalization(axis=-1)(v)
        present=keras.layers.Lambda(lambda a:tf.cast(tf.reduce_any(a!=0,axis=-1,keepdims=True),tf.float32))(meta)
        v=norm(projection(image));c=keras.layers.Multiply()([norm(projection(meta)),present]);combined=keras.layers.Concatenate()([v,c,present]);proposal=norm(projection(combined));gate=keras.layers.Multiply()([keras.layers.Dense(1,activation='sigmoid',kernel_initializer='zeros',bias_initializer=keras.initializers.Constant(-2.))(combined),present]);z=norm(keras.layers.Add()([keras.layers.Multiply()([keras.layers.Lambda(lambda a:1-a)(gate),v]),keras.layers.Multiply()([gate,proposal])]))
        logits=keras.layers.Dense(len(classes),name='classifier')(z);encoder=keras.Model([image,meta],[z,logits,gate]);
        class LearningModel(keras.Model):
            def __init__(self):super().__init__();self.encoder=encoder;self.loss_tracker=keras.metrics.Mean(name='loss')
            @property
            def metrics(self):return [self.loss_tracker]
            def call(self,inputs,training=False):return self.encoder(inputs,training=training)
            def train_step(self,data):
                inputs, target=data; original,context,view,matched=inputs;w=tf.gather(weights,target)
                with tf.GradientTape() as tape:
                    a,la,_=self([original,context],training=True);b,lb,_=self([view,context],training=True)
                    ce=(keras.losses.sparse_categorical_crossentropy(target,la,from_logits=True)+keras.losses.sparse_categorical_crossentropy(target,lb,from_logits=True))/2
                    consistency=tf.math.divide_no_nan(tf.reduce_sum((1-tf.reduce_sum(a*b,axis=1))*matched),tf.reduce_sum(matched));loss=tf.reduce_mean(w*ce)+.5*consistency
                grads=tape.gradient(loss,self.trainable_variables);self.optimizer.apply_gradients(zip(grads,self.trainable_variables));self.loss_tracker.update_state(loss);return {'loss':self.loss_tracker.result()}
        model=LearningModel();model.compile(optimizer=keras.optimizers.AdamW(learning_rate=.001,weight_decay=.01)); model([x[:1],m[:1]])
        # Deterministic cached augmented view selection; no validation augmentation.
        views=x[:n].copy();matched=np.zeros(n,np.float32)
        for i,r in enumerate(rows[:n]):
            candidates=aug_by.get(r['crop_sha256'],[])
            if candidates:views[i]=candidates[rng.integers(len(candidates))];matched[i]=1
        tag=f'keras_fusion-{seed}';history=[]
        class RetrievalCallback(keras.callbacks.Callback):
            def on_epoch_end(self,epoch,logs=None):
                zz,_,_=encoder.predict([x,m],batch_size=batch,verbose=0); val=evaluate(unit(zz),n,labels,classes,selected,(10,))['10'];logs['val_mrr']=val['mrr'];history.append({'epoch':epoch+1,'loss':float(logs['loss']),'validation_mrr':val['mrr'],'validation':val,'lr':float(tf.keras.backend.get_value(self.model.optimizer.learning_rate)),'augmented_parents':int(matched.sum())})
        callbacks=[RetrievalCallback(),keras.callbacks.EarlyStopping(monitor='val_mrr',mode='max',patience=patience,restore_best_weights=True),keras.callbacks.ReduceLROnPlateau(monitor='val_mrr',mode='max',factor=.5,patience=max(1,patience//3)),keras.callbacks.ModelCheckpoint(str(out/f'{tag}-best.weights.h5'),monitor='val_mrr',mode='max',save_best_only=True,save_weights_only=True),keras.callbacks.CSVLogger(str(out/f'{tag}-epochs.csv'))]
        if tensorboard:callbacks.append(keras.callbacks.TensorBoard(log_dir=str(out/'tensorboard'/tag)))
        model.fit((x[:n],m[:n],views,matched),y[:n],batch_size=batch,epochs=epochs,callbacks=callbacks,verbose=2)
        zz,_,g=encoder.predict([x,m],batch_size=batch,verbose=0);zz=unit(zz);gallery=zz.copy();vectors=[];owners=[]
        for i,r in enumerate(rows[:n]):
            for view in aug_by.get(r['crop_sha256'],[]):vectors.append(view);owners.append(i)
        if vectors:
            az,_,_=encoder.predict([np.asarray(vectors),m[owners]],batch_size=batch,verbose=0); sums=zz[:n].copy();np.add.at(sums,owners,unit(az));gallery[:n]=unit(sums)
        np.savez_compressed(out/f'{tag}.npz',observation_ids=np.asarray([r['observation_id'] for r in cohort]),embedding=zz,gallery_embedding=gallery,gate=g,labels=labels,partition=np.asarray([r['partition'] for r in cohort])); (out/f'{tag}-config.json').write_text(json.dumps({'vocabulary':vocab,'classes':classes,'profile_key':snapshot['profile_key'],'dimension':dim,'image_dimension':x.shape[1],'metadata_dimension':m.shape[1]}))
        runs.append({'arm':'keras_fusion','seed':seed,'history':history,'best_epoch':max(history,key=lambda h:h['validation_mrr'])['epoch'],'metrics':evaluate(zz,n,labels,classes,selected,(1,3,5,10)),'pooled_gallery_metrics':evaluate(gallery,n,labels,classes,selected,(1,3,5,10)) if vectors else None})
    return {'status':'DEVELOPMENT_VALIDATION_ONLY','architecture':'Keras independent gated-fusion baseline','device':device,'reference':n,'validation':len(rows)-n,'raw_crop':raw,'runs':runs,'augmentation':'matched_cached_reference_views' if augmented is not None else 'none'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot','cohort','approval','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--augmentation',type=Path);p.add_argument('--epochs',type=int,default=40);p.add_argument('--device',default='cuda:0');p.add_argument('--tensorboard',action='store_true');p.add_argument('--patience',type=int,default=8);p.add_argument('--arms',nargs='+',default=['keras_fusion']);a=p.parse_args()
    approval=json.loads(a.approval.read_text());hashes={k+'_sha256':sha(getattr(a,k)) for k in ('snapshot','cohort')};hashes['augmentation_sha256']=sha(a.augmentation) if a.augmentation else None
    if not all(approval.get(k) is True for k in ('training_approved','reserved_test_excluded','groups_reviewed')) or any(approval.get(k)!=v for k,v in hashes.items()) or not all(str(approval.get(k,'')).strip() for k in ('reviewer','evidence')):raise ValueError('Exact reviewed inputs and training approval required')
    with a.cohort.open(newline='',encoding='utf-8-sig') as f:cohort=list(csv.DictReader(f))
    aug=None
    if a.augmentation:
        with np.load(a.augmentation,allow_pickle=False) as d:aug={k:d[k] for k in ('vectors','parent_crop_sha256')}
    result=run(json.loads(a.snapshot.read_text()),cohort,a.output,a.epochs,a.device,aug,a.tensorboard,a.patience);result.update(hashes,approval_sha256=sha(a.approval));(a.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
