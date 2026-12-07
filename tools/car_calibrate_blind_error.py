"""Map-separated empirical blind-track position envelopes; GT is offline labels only."""
import os,json
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OLD=ROOT/'output/local_improvement_01';OUT=ROOT/'output/car_restart_20261207/blind_error_calibration';OUT.mkdir(exist_ok=True)
idx=json.loads((OLD/'generalization_01/observation_dataset_index.json').read_text(encoding='utf-8-sig'))['cases'];rows=[]
for case in idx:
 d=json.loads((OLD/case['run']/'spine_error_labels.json').read_text(encoding='utf-8-sig'));assert d['native_commands_exact'] and d['physics_metrics_exact']
 for r in d['rows']:
  if not r.get('label_valid') or r.get('duplicate_actor_hypotheses') or r.get('binding',{}).get('identity_conflict'):continue
  if r['missed']<=0 or r['hits']<12 or not(-6.5<=r['y']<=8.5):continue
  if not r.get('risk',{}).get('included') or r['risk'].get('conf',0)<.45:continue
  rows.append(dict(seed=case['seed'],moto=(r['class']==0 or r['width']<1.25),tau=r['missed']*.02,error=abs(r['error_q']),curvature=r['risk_context']['curvature'],x=abs(r['x']),y=r['y'],width=r['width'],speed=r['risk_context']['speed_mps']))
def fit(rs,Q):
 seeds=sorted({r['seed'] for r in rs}); counts={s:sum(r['seed']==s for r in rs) for s in seeds};w=np.array([1/len(seeds)/counts[r['seed']] for r in rs]);t=np.sqrt([r['tau'] for r in rs]);y=np.array([r['error'] for r in rs]);best=None
 for a in np.linspace(0,2,41):
  bs=np.linspace(0,1.5,31);pred=a+t[:,None]*bs[None,:];e=y[:,None]-pred;loss=np.sum(w[:,None]*np.where(e>=0,Q*e,(Q-1)*e),axis=0);j=int(np.argmin(loss));item=(float(loss[j]),float(a),float(bs[j]));best=item if best is None or item<best else best
 return dict(intercept=best[1],sqrt_seconds_gain=best[2])
def metrics(rs,p,Q):
 y=np.array([r['error'] for r in rs]);v=p['intercept']+p['sqrt_seconds_gain']*np.sqrt([r['tau'] for r in rs]);e=y-v;be=y-.34
 return dict(loss=float(np.where(e>=0,Q*e,(Q-1)*e).mean()),baseline_loss=float(np.where(be>=0,Q*be,(Q-1)*be).mean()),coverage=float((y<=v).mean()),mean_radius=float(v.mean()),samples=len(rs))
reports=[]
for Q in [.90,.95]:
 models={};folds=[]
 for moto in [False,True]:
  rs=[r for r in rows if r['moto']==moto];assert len({r['seed'] for r in rs})>=6
  models['moto' if moto else 'vehicle']=fit(rs,Q)
  for seed in sorted({r['seed'] for r in rs}):
   tr=[r for r in rs if r['seed']!=seed];te=[r for r in rs if r['seed']==seed];p=fit(tr,Q);folds.append(dict(seed=seed,moto=moto,model=p,**metrics(te,p,Q)))
 wins=sum(f['loss']<=f['baseline_loss'] for f in folds);old=np.mean([f['baseline_loss'] for f in folds]);new=np.mean([f['loss'] for f in folds]);report=dict(quantile=Q,samples=len(rows),unique_maps=len(set(r['seed'] for r in rows)),features=['predicted motorcycle class or width','seconds since last observation'],models=models,folds=folds,nonworse_class_map_folds=wins,total_class_map_folds=len(folds),baseline_mean_loss=float(old),candidate_mean_loss=float(new),supported_for_exploratory_closed_loop=bool(wins>=.75*len(folds) and new<=.95*old),limitations=['Empirical current-position residual quantile, not guaranteed safety probability.','Conditional on older policy trajectories; closed-loop validation required.','No seed/weather/GT at runtime.'])
 reports.append(report);(OUT/f'quantile_{int(Q*100)}.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k not in ('folds','limitations')}))
(OUT/'rows.json').write_text(json.dumps(rows),encoding='utf-8')
