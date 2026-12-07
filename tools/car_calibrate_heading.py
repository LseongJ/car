"""Map-separated calibration of heading fusion and camera-to-hull curvature term.
Only camera estimates are runtime features; physical poses are offline labels.
"""
import json,math,os
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'output/car_restart_20261207/pose_input_replay';idx=json.loads((ROOT/'output/local_improvement_01/generalization_01/observation_dataset_index.json').read_text(encoding='utf-8-sig'))['cases'];rows=[]
for c in idx:
 p=D/c['run'];q=json.loads((p/'summary.json').read_text(encoding='utf-8-sig'));assert q.get('physics_exact') and q['max_nn_error']<1e-4 and q['max_poly_error']<1e-4;rows.extend(json.loads((p/'rows.json').read_text(encoding='utf-8-sig')))
assert len({r['seed'] for r in rows})==8
wrap=lambda x:(x+np.pi)%(2*np.pi)-np.pi
def arrays(rs):
 old=np.array([r['heading_existing'] for r in rs]);nn=np.array([r['heading_nn'] for r in rs]);gt=np.array([r['heading_gt'] for r in rs]);k=np.array([r['kappa'] for r in rs]);q=np.array([r['q_nn'] for r in rs]);shift=1.2*k*np.cos(nn)/np.clip(1-k*q,.72,1.38);eligible=np.array([r['road_cov']>=.045 for r in rs]);return old,nn,gt,shift,eligible
params=[(float(g),float(c)) for g in np.linspace(0,1,21) for c in np.linspace(0,2,21)]
def choose(rs):
 losses=np.zeros(len(params));seeds=sorted({r['seed'] for r in rs})
 for seed in seeds:
  part=[r for r in rs if r['seed']==seed];old,nn,gt,shift,eligible=arrays(part);g=np.array([p[0] for p in params]);c=np.array([p[1] for p in params]);pred=old[:,None]+eligible[:,None]*(g[None,:]*wrap(nn-old)[:,None]+c[None,:]*shift[:,None]);losses+=abs(wrap(pred-gt[:,None])).mean(axis=0)/len(seeds)
 best=min(range(len(params)),key=lambda i:(losses[i],params[i][0]+params[i][1]));return params[best]
def metrics(rs,g,c):
 old,nn,gt,shift,eligible=arrays(rs);pred=old+eligible*(g*wrap(nn-old)+c*shift);e=np.degrees(abs(wrap(pred-gt)));return dict(mae_deg=float(e.mean()),p95_deg=float(np.percentile(e,95)),max_deg=float(e.max()))
folds=[]
for seed in sorted({r['seed'] for r in rows}):
 tr=[r for r in rows if r['seed']!=seed];te=[r for r in rows if r['seed']==seed];g,c=choose(tr);folds.append(dict(seed=seed,samples=len(te),nn_gain=g,camera_curvature_gain=c,baseline=metrics(te,0,0),candidate=metrics(te,g,c)))
g,c=choose(rows);old=float(np.mean([f['baseline']['mae_deg'] for f in folds]));new=float(np.mean([f['candidate']['mae_deg'] for f in folds]));ot=float(np.mean([f['baseline']['p95_deg'] for f in folds]));nt=float(np.mean([f['candidate']['p95_deg'] for f in folds]));wins=sum(f['candidate']['mae_deg']<=f['baseline']['mae_deg'] for f in folds)
report=dict(samples=len(rows),maps=8,nn_gain=g,camera_curvature_gain=c,folds=folds,nonworse_maps=wins,baseline_mean_mae_deg=old,candidate_mean_mae_deg=new,baseline_mean_p95_deg=ot,candidate_mean_p95_deg=nt,supported_for_closed_loop=bool(wins>=6 and new<=.95*old and nt<=ot),runtime_features=['existing heading estimate','camera NN heading','signed perceived curvature','NN lateral pose','road coverage'],low_coverage_fallback_unchanged=True,limitations=['Calibrated local-frame heading; no guarantee on unseen geometry','Original steering and predicted control still need whole-loop verification'])
(D/'heading_crossvalidation.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
