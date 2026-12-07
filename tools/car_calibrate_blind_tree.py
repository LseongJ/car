import json,os
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
D=Path('output/car_restart_20261207/blind_error_calibration');rows=json.loads((D/'rows.json').read_text(encoding='utf-8'));features=['moto','tau','curvature','x','y','width','speed'];Q=.95;BASE=.34
X=np.array([[float(r[k]) for k in features] for r in rows]);y=np.array([r['error'] for r in rows]);seeds=np.array([r['seed'] for r in rows])
def weights(ss):return np.array([1./sum(ss==s)/len(set(ss)) for s in ss])
def quantile(y,w):
 i=np.argsort(y);c=np.cumsum(w[i]);return max(BASE,float(y[i[min(np.searchsorted(c,Q*c[-1]),len(i)-1)]]))
def loss(y,p,w):
 e=y-p;return float(np.dot(w,np.where(e>=0,Q*e,(Q-1)*e))/sum(w))
def fit(X,y,w,ss,depth=0):
 v=quantile(y,w);score=loss(y,np.full(len(y),v),w);choice=None
 if depth<2:
  for f in range(X.shape[1]):
   for t in np.unique(np.quantile(X[:,f],[.2,.4,.6,.8])):
    mask=X[:,f]<=t
    if min(sum(mask),sum(~mask))<36 or min(len(set(ss[mask])),len(set(ss[~mask])))<3:continue
    a,b=quantile(y[mask],w[mask]),quantile(y[~mask],w[~mask]);val=loss(y,np.where(mask,a,b),w)
    if val<score-1e-12:score=val;choice=(f,float(t),mask)
 if choice is None:return dict(value=v)
 f,t,m=choice;return dict(feature=f,threshold=t,left=fit(X[m],y[m],w[m],ss[m],depth+1),right=fit(X[~m],y[~m],w[~m],ss[~m],depth+1))
def predict(tree,X):
 if 'value' in tree:return np.full(len(X),tree['value'])
 m=X[:,tree['feature']]<=tree['threshold'];v=np.empty(len(X));v[m]=predict(tree['left'],X[m]);v[~m]=predict(tree['right'],X[~m]);return v
folds=[]
for seed in sorted(set(seeds)):
 tr=seeds!=seed;te=~tr;p=predict(fit(X[tr],y[tr],weights(seeds[tr]),seeds[tr]),X[te]);w=weights(seeds[te]);folds.append(dict(seed=int(seed),baseline_loss=loss(y[te],np.full(sum(te),BASE),w),candidate_loss=loss(y[te],p,w),coverage=float(np.mean(y[te]<=p)),mean_radius=float(p.mean()),samples=int(sum(te))))
old=np.mean([r['baseline_loss'] for r in folds]);new=np.mean([r['candidate_loss'] for r in folds]);wins=sum(r['candidate_loss']<=r['baseline_loss'] for r in folds);tree=fit(X,y,weights(seeds),seeds)
r=dict(features=features,quantile=Q,baseline=BASE,tree=tree,folds=folds,samples=len(rows),maps=len(set(seeds)),nonworse_maps=wins,baseline_mean_loss=float(old),candidate_mean_loss=float(new),supported_for_exploratory_closed_loop=bool(wins>=6 and new<=.95*old),limitations=['Current residual envelope, not proof of future safety.','All8maps previously examined; requires new whole-loop states and fresh prospective maps.','No seed or weather features.'])
(D/'tree_quantile95.json').write_text(json.dumps(r,indent=2),encoding='utf-8');print(json.dumps(r,indent=2))
