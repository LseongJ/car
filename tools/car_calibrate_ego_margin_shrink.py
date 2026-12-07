"""Nested map validation for shrinkage of a pose-margin model; no policy mutation."""
import ast,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'output/car_restart_20261207/ego_fusion_calibration';helper=ROOT/'tools/car_calibrate_ego_margin.py';code=helper.read_text();tree=ast.parse(code);ns=dict(np=np,Q=.9,BASE=.26)
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)],type_ignores=[]),'<margin_helpers>','exec'),ns)
xy,weights,train,predict,loss=[ns[k] for k in ['xy','weights','train','predict','loss']]
rows=json.loads((D/'development_rows.json').read_text());cv=json.loads((D/'crossvalidation.json').read_text());BASE=.26;ALPHAS=[0.,.1,.25,.5,.75,1.]
def inner(rs,g):
 scores={a:[] for a in ALPHAS}
 for seed in sorted({r['seed'] for r in rs}):
  tr=[r for r in rs if r['seed']!=seed];te=[r for r in rs if r['seed']==seed];X,y=xy(tr,g);model=train(X,y,weights(tr),tr);Xt,yt=xy(te,g);p=predict(model,Xt);w=weights(te)
  for a in ALPHAS:scores[a].append(loss(yt,BASE+a*(p-BASE),w))
 mean={a:float(np.mean(v)) for a,v in scores.items()};a=min(ALPHAS,key=lambda v:(mean[v],v));return a,mean
folds=[]
for fold in cv['folds']:
 seed=fold['seed'];g=fold['gain'];tr=[r for r in rows if r['seed']!=seed];te=[r for r in rows if r['seed']==seed];alpha,_=inner(tr,g);X,y=xy(tr,g);model=train(X,y,weights(tr),tr);Xt,yt=xy(te,g);p=BASE+alpha*(predict(model,Xt)-BASE);w=weights(te)
 folds.append(dict(seed=seed,gain=g,alpha=alpha,baseline_loss=loss(yt,np.full(len(yt),BASE),w),candidate_loss=loss(yt,p,w),baseline_coverage=float(np.dot(w,yt<=BASE)),candidate_coverage=float(np.dot(w,yt<=p)),mean_margin=float(np.dot(w,p))))
g=cv['gain'];alpha,selection=inner(rows,g);X,y=xy(rows,g);model=train(X,y,weights(rows),rows);old=float(np.mean([f['baseline_loss'] for f in folds]));new=float(np.mean([f['candidate_loss'] for f in folds]));nonworse=sum(f['candidate_loss']<=f['baseline_loss']+1e-12 for f in folds)
report=dict(gain=g,alpha=alpha,tree=model,baseline_margin=BASE,folds=folds,nonworse_maps=nonworse,baseline_mean_loss=old,candidate_mean_loss=new,supported_for_closed_loop=bool(new<=.95*old and nonworse>=6 and alpha>0),inner_selection=selection,validation='Outer heldout map never used to select gain, tree, or shrinkage; shrinkage selected on inner training-map folds.',helper_sha256=hashlib.sha256(code.encode()).hexdigest(),limitations=['Empirical current lateral position margin, not safety probability','Physics/model prediction and new-domain errors remain'])
(D/'uncertainty_shrink_crossvalidation.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
