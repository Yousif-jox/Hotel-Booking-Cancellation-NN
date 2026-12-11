"""Run required experiments sequentially and record validation-only selection."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from src.train import ROOT, OUT, read_json

def launch(tag, config, seed):
    cfgdir=OUT/'run_configs'; cfgdir.mkdir(parents=True,exist_ok=True)
    path=cfgdir/f'{tag}.json'; path.write_text(json.dumps(config,indent=2))
    subprocess.run([sys.executable,'-m','src.train','--config',str(path),'--tag',tag,'--seed',str(seed)],cwd=ROOT,check=True)

def rows():
    p=OUT/'results.csv'
    if not p.exists(): return {}
    with p.open() as f:
        data=list(csv.DictReader(f))
    if len({r['run_id'] for r in data}) != len(data): raise ValueError('Duplicate run IDs')
    return {r['run_id']:r for r in data}

def main():
    grid=read_json(ROOT/'configs/week12_grid.json')
    from src.train import load_data
    load_data() # fail before starting any experiment
    for item in grid['runs']:
        cfg=read_json(ROOT/item['base']); overrides=dict(item['overrides'])
        cfg['early_stopping']['enabled']=overrides.pop('early_stopping_enabled'); cfg.update(overrides)
        if item['tag'] not in rows(): launch(item['tag'],cfg,item['seed'])
        elif read_json(OUT/item['tag']/'config.json') != cfg: raise ValueError('Existing run config mismatch')
    results=rows(); rank=lambda r:(float(r['val_f1_canceled']),float(r['val_roc_auc']))
    candidates=[results[i['tag']] for i in grid['runs']]
    best=max(candidates,key=rank)
    stability_source=max((r for r in candidates if r['early_stopping']=='True'),key=rank)
    cfg=read_json(OUT/stability_source['run_id']/'config.json')
    tag=grid['stability']['tag']
    if tag not in results: launch(tag,cfg,123)
    elif read_json(OUT/tag/'config.json') != cfg: raise ValueError('Stability config mismatch')
    stable=rows()[tag]
    baseline=0.728065712001163
    delta=float(best['val_f1_canceled'])-baseline
    text=f'''# Week 12 model selection\n\nSelection uses validation F1 for class 1, with ROC-AUC as tie-break. Test data was not loaded.\n\nWinning run (seed 42): **{best['run_id']}**\n\n| Metric | Validation |\n|---|---:|\n| F1 canceled | {best['val_f1_canceled']} |\n| ROC-AUC | {best['val_roc_auc']} |\n| Accuracy | {best['val_accuracy']} |\n| Precision canceled | {best['val_precision_canceled']} |\n| Recall canceled | {best['val_recall_canceled']} |\n| Macro F1 | {best['val_macro_f1']} |\n\nDifference from Week 10 logistic regression F1: {delta:+.6f}.\n\nStability check (seed 123) repeats {stability_source['run_id']} with early stopping enabled, as required by the matrix. F1: {stable['val_f1_canceled']}; AUC: {stable['val_roc_auc']}. Seed 123 is not used to choose the winner.\n\nThe optimizer comparisons with different learning rates are joint comparisons, not isolated optimizer effects. All runs use the minimum validation-loss checkpoint; run 11 disables early termination.\n\nCheckpoint: `models/week12/{best['run_id']}.keras`. Ahmed owns the tuned config.\n'''
    (OUT/'selection.md').write_text(text,encoding='utf-8'); print(text)

if __name__=='__main__': main()
