"""Fit SARIMA-LSTM on all 720 SC1 observations for the next seven days."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse, csv, hashlib, json, sys, platform
from importlib.metadata import version
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'/'forecast'))
import numpy as np
import torch
from unified_models import fit_sarima, forecast_model, set_seed
def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def predict(folder):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    source=ROOT/'data/hourly/SC1.csv'
    cfgfile=ROOT/'code/forecast/config.json'
    config=json.loads(cfgfile.read_text(encoding='utf-8'))
    series=np.loadtxt(source,delimiter=',',encoding='utf-8-sig')
    assert series.shape==(720,) and np.isfinite(series).all() and (series>=0).all()
    cfg={**config['neural'],**config['datasets']['hourly']}
    seed=42
    effective=seed+config['seed_derivation']['outer_offset']
    H=168
    print('Fitting SARIMA on hours 1-720 for SC1...',flush=True)
    sarima=fit_sarima(series,H,cfg['seasonal_period'])
    print('Selected SARIMA',sarima[2]['order'],sarima[2]['seasonal_order'],'training residual LSTM, seed',effective,flush=True)
    set_seed(seed)
    pred,meta=forecast_model('SARIMA-LSTM',series,H,cfg,effective,'cpu',sarima)
    assert pred.shape==(H,) and np.isfinite(pred).all() and meta['lstm']['channels']==1 and 'ceemdan' not in meta
    demand=np.maximum(pred,0.)
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/'SC1_forecast.csv'
    with dest.open('w',encoding='utf-8-sig',newline='') as fh:
        w=csv.writer(fh,lineterminator='\n')
        w.writerow(['horizon','source_index_1based','forecast_day','hour','y_pred_raw','y_pred_for_schedule'])
        for i,(p,u) in enumerate(zip(pred,demand)):
            w.writerow([i+1,721+i,1+i//24,i%24+1,float(p),float(u)])
    meta.update({'site':'SC1','forecast_retrained':True,'seed_label':seed,'train_hours':[1,720],
        'future_hours':[721,888],'clipped_at_zero':int((pred<0).sum()),
        'observed_sha256':hashfile(source),'forecast_sha256':hashfile(dest),'config_sha256':hashfile(cfgfile),
        'forecast_module_sha256':hashfile(ROOT/'code/forecast/unified_models.py'),
        'daily_forecast_totals':demand.reshape(7,24).sum(axis=1).tolist(),
        'python':platform.python_version(),'threads':torch.get_num_threads(),
        'versions':{p:version(p) for p in ['numpy','pandas','scipy','statsmodels','torch','EMD-signal']}})
    (folder/'forecast_run.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8')
    print('Daily projected cargo:',meta['daily_forecast_totals'],'Nonnegative adjustment:',meta['clipped_at_zero'],flush=True)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'rerun',
                        help='Output folder for SC1_forecast.csv and forecast_run.json')
    path = predict(parser.parse_args().out)
    print('Forecast SHA-256', hashfile(path))
    print('Matches archived forecast:', hashfile(path) == hashfile(ROOT/'data/SC1_forecast.csv'))
