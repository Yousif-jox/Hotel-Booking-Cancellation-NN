"""Validation-only training runner for Week 12."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/week12'
DATA = OUT / 'data'
FIELDS = 'run_id architecture optimizer learning_rate batch_size dropout l2 early_stopping epochs_trained best_val_loss val_accuracy val_precision_canceled val_recall_canceled val_f1_canceled val_macro_f1 val_roc_auc true_negatives false_positives false_negatives true_positives duration_seconds seed'.split()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def load_data():
    import numpy as np
    from sklearn.utils.class_weight import compute_class_weight
    from src.data import LEAKAGE_COLUMNS
    manifest = read_json(DATA / 'data_manifest.json')
    if manifest.get('random_state') != 42 or manifest.get('feature_count') != 869 or manifest.get('target') != 'is_canceled':
        raise ValueError('Unexpected data contract')
    excluded = manifest.get('excluded_columns', [])
    if not set(LEAKAGE_COLUMNS).issubset(excluded):
        raise ValueError('Manifest does not confirm required leakage exclusions')
    arrays = []
    checksums = manifest.get('checksums', manifest.get('sha256', manifest.get('file_checksums', {})))
    for name, rows in [('train', 83573), ('validation', 17908)]:
        pair = []
        for prefix in ('X', 'y'):
            filename = f'{prefix}_{name}.npy'
            path = DATA / filename
            expected = manifest.get('artifacts', {}).get(f'{prefix}_{name}', {}).get('sha256', checksums.get(filename))
            if isinstance(expected, dict):
                expected = expected.get('sha256')
            if not isinstance(expected, str):
                raise ValueError(f'Missing manifest checksum for {filename}; confirm schema with Judy')
            with path.open('rb') as f:
                actual = hashlib.file_digest(f, 'sha256').hexdigest()
            if actual != expected:
                raise ValueError(f'Checksum mismatch: {filename}')
            a = np.load(path, allow_pickle=False, mmap_mode='r')
            if prefix == 'X':
                if a.shape != (rows, 869) or a.dtype != np.float32:
                    raise ValueError(f'Unexpected shape/dtype: {filename}: {a.shape}, {a.dtype}')
            else:
                if a.shape not in ((rows,), (rows, 1)):
                    raise ValueError(f'Unexpected label shape: {filename}')
                a = a.reshape(-1)
                if not np.isin(a, [0, 1]).all():
                    raise ValueError(f'Non-binary labels: {filename}')
            for start in range(0, rows, 4096):
                if not np.isfinite(a[start:start+4096]).all():
                    raise ValueError(f'Nonfinite data: {filename}')
            pair.append(a)
        arrays.extend(pair)
    x, y, xv, yv = arrays
    classes = np.array([0, 1])
    actual = compute_class_weight('balanced', classes=classes, y=y)
    weights = {int(k): float(v) for k,v in manifest['class_weights'].items()}
    if set(weights) != {0,1} or not np.allclose([weights[0], weights[1]], actual, rtol=1e-5):
        raise ValueError('Class weights do not match training labels')
    return x, y, xv, yv, weights

def run(config, tag, seed):
    if os.environ.get('PYTHONHASHSEED') != str(seed):
        raise RuntimeError('Launch with matching PYTHONHASHSEED')
    import random
    import numpy as np
    import tensorflow as tf
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix)
    from src.models import build_model_from_config, compile_model, count_parameters
    random.seed(seed); np.random.seed(seed)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    x,y,xv,yv,weights = load_data()
    if config['input_dim'] != x.shape[1]:
        raise ValueError('Config input_dim differs from data')
    folder = OUT / tag
    checkpoint = ROOT / 'models/week12' / f'{tag}.keras'
    if folder.exists() or checkpoint.exists():
        raise FileExistsError(f'Run {tag} already exists; archive it before rerunning')
    folder.mkdir(parents=True); checkpoint.parent.mkdir(parents=True, exist_ok=True)
    use_class_weights = bool(config.get('use_class_weights', True))
    evaluate_final = bool(config.get('evaluate_final_weights', False))
    (folder/'config.json').write_text(json.dumps(config, indent=2))
    (folder/'run_metadata.json').write_text(json.dumps({'seed':seed,'tensorflow':tf.__version__,'numpy':np.__version__,'manifest_sha256':hashlib.sha256((DATA/'data_manifest.json').read_bytes()).hexdigest(),'use_class_weights':use_class_weights}, indent=2))
    train = tf.data.Dataset.from_tensor_slices((x,y)).shuffle(len(y),seed=seed,reshuffle_each_iteration=True).batch(config['batch_size']).prefetch(tf.data.AUTOTUNE)
    val = tf.data.Dataset.from_tensor_slices((xv,yv)).batch(config['batch_size']).prefetch(tf.data.AUTOTUNE)
    model = compile_model(build_model_from_config(config),config['optimizer'],config['learning_rate'])
    (folder/'parameter_count.txt').write_text(str(count_parameters(model)))
    early = config['early_stopping']
    callbacks = [tf.keras.callbacks.ModelCheckpoint(str(checkpoint),monitor='val_loss',mode='min',save_best_only=True),tf.keras.callbacks.CSVLogger(str(folder/'history.csv'))]
    if early['enabled']:
        callbacks.append(tf.keras.callbacks.EarlyStopping(monitor='val_loss',mode='min',patience=early['patience'],min_delta=early['min_delta'],restore_best_weights=True))
    start = time.perf_counter()
    history = model.fit(train,validation_data=val,epochs=config['epochs'],class_weight=weights if use_class_weights else None,callbacks=callbacks,verbose=2)
    if evaluate_final:
        if early['enabled']:
            raise ValueError('evaluate_final_weights is only meaningful with early_stopping disabled')
        p_final = model.predict(val.map(lambda features, labels: features),verbose=0).reshape(-1)
        pred_final = (p_final >= .5).astype(int)
        tn_f,fp_f,fn_f,tp_f = confusion_matrix(yv,pred_final,labels=[0,1]).ravel()
        final_metrics = {'epochs_trained':len(history.history['loss']),'final_val_loss':float(history.history['val_loss'][-1]),'accuracy':accuracy_score(yv,pred_final),'precision_canceled':precision_score(yv,pred_final,zero_division=0),'recall_canceled':recall_score(yv,pred_final,zero_division=0),'f1_canceled':f1_score(yv,pred_final,zero_division=0),'macro_f1':f1_score(yv,pred_final,average='macro',zero_division=0),'roc_auc':roc_auc_score(yv,p_final),'true_negatives':int(tn_f),'false_positives':int(fp_f),'false_negatives':int(fn_f),'true_positives':int(tp_f)}
        (folder/'final_weights_metrics.json').write_text(json.dumps(final_metrics, indent=2),encoding='utf-8')
        print('final_weights_metrics', final_metrics)
    # The checkpoint is the absolute minimum validation-loss epoch in every run.
    # Run 11 trains all epochs but uses the same checkpoint rule for comparison.
    best = tf.keras.models.load_model(checkpoint)
    p = best.predict(val.map(lambda features, labels: features),verbose=0).reshape(-1)
    pred = (p >= .5).astype(int)
    tn,fp,fn,tp = confusion_matrix(yv,pred,labels=[0,1]).ravel()
    row = {k:config[k] for k in ('architecture','optimizer','learning_rate','batch_size','dropout','l2')}
    row.update(run_id=tag,early_stopping=early['enabled'],epochs_trained=len(history.history['loss']),best_val_loss=min(history.history['val_loss']),val_accuracy=accuracy_score(yv,pred),val_precision_canceled=precision_score(yv,pred,zero_division=0),val_recall_canceled=recall_score(yv,pred,zero_division=0),val_f1_canceled=f1_score(yv,pred,zero_division=0),val_macro_f1=f1_score(yv,pred,average='macro',zero_division=0),val_roc_auc=roc_auc_score(yv,p),true_negatives=tn,false_positives=fp,false_negatives=fn,true_positives=tp,duration_seconds=round(time.perf_counter()-start,3),seed=seed)
    result = OUT/'results.csv'
    with result.open('a',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        if f.tell()==0: writer.writeheader()
        writer.writerow(row)
    print(row)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True); parser.add_argument('--tag',required=True); parser.add_argument('--seed',type=int,default=42)
    a=parser.parse_args()
    if not a.tag or not all(c.isalnum() or c in '_-' for c in a.tag): parser.error('Invalid tag')
    if os.environ.get('PYTHONHASHSEED') != str(a.seed):
        os.environ['PYTHONHASHSEED']=str(a.seed)
        import subprocess
        raise SystemExit(subprocess.call([sys.executable, '-m', 'src.train', *sys.argv[1:]], env=os.environ.copy()))
    run(read_json(a.config),a.tag,a.seed)

if __name__=='__main__': main()
