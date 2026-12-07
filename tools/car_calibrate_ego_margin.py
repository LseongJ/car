"""Map-separated calibration of ego lateral uncertainty after fixed mean fusion.
Input features are camera-derived estimates and measured speed only. GT is labels only.
"""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'output/car_restart_20261207/ego_fusion_calibration';rows=json.loads((D/'development_rows.json').read_text());cv=json.loads((D/'crossvalidation.json').read_text())
Q=.9;BASE=.26;FEATURES=['abs_q','abs_q_over_width','poly_nn_disagreement','poly_current_disagreement','curvature','speed_mps','estimated_width']
def xy(rs,g):
 q=np.array([(1-g)*r['q0']+g*r['nn'] for r in rs]);X=np.array([[abs(z),abs(z)/r['width'],abs(r['poly']-r['nn']),abs(r['poly']-z),r['curv'],r['speed'],r['width']] for r,z in zip(rs,q)]);y=np.array([abs(z-r['gt']) for r,z in zip(rs,q)]);return X,y
def weights(rs):
 counts={s:sum(r['seed']==s for r in rs) for s in {r['seed'] for r in rs}};return np.array([1./len(counts)/counts[r['seed']] for r in rs])
def quantile(y,w):
 ix=np.argsort(y);cum=np.cumsum(w[ix]);return max(BASE,float(y[ix[min(np.searchsorted(cum,Q*cum[-1]),len(ix)-1)]]))
def loss(y,p,w):
 e=y-p;return float(np.dot(w,np.where(e>=0,Q*e,(Q-1)*e))/w.sum())
def train(X,y,w,rs,depth=0):
 value=quantile(y,w);best=loss(y,np.full(len(y),value),w);choice=None
 if depth<2:
  for f in range(X.shape[1]):
   for threshold in np.unique(np.quantile(X[:,f],[.2,.4,.6,.8])):
    left=X[:,f]<=threshold;right=~left
    if min(left.sum(),right.sum())<36:continue
    if min(len({rs[i]['seed'] for i in np.flatnonzero(left)}),len({rs[i]['seed'] for i in np.flatnonzero(right)}))<3:continue
    a,b=quantile(y[left],w[left]),quantile(y[right],w[right]);score=loss(y,np.where(left,a,b),w)
    if score<best-1e-12:best=score;choice=(f,float(threshold),left)
 if choice is None:return dict(value=value)
 f,t,left=choice
 return dict(feature=f,threshold=t,left=train(X[left],y[left],w[left],[rs[i] for i in np.flatnonzero(left)],depth+1),right=train(X[~left],y[~left],w[~left],[rs[i] for i in np.flatnonzero(~left)],depth+1))
def predict(tree,X):
 if 'value'in tree:return np.full(len(X),tree['value'])
 left=X[:,tree['feature']]<=tree['threshold'];p=np.empty(len(X));p[left]=predict(tree['left'],X[left]);p[~left]=predict(tree['right'],X[~left]);return p
folds=[]
for fold in cv['folds']:
 seed=fold['seed'];g=fold['gain'];tr=[r for r in rows if r['seed']!=seed];te=[r for r in rows if r['seed']==seed];X,y=xy(tr,g);tree=train(X,y,weights(tr),tr);Xt,yt=xy(te,g);p=predict(tree,Xt);w=weights(te)
 folds.append(dict(seed=seed,gain=g,samples=len(te),baseline_loss=loss(yt,np.full(len(yt),BASE),w),candidate_loss=loss(yt,p,w),baseline_coverage=float(np.dot(w,yt<=BASE)),candidate_coverage=float(np.dot(w,yt<=p)),mean_margin=float(np.dot(w,p))))
old=np.mean([f['baseline_loss'] for f in folds]);new=np.mean([f['candidate_loss'] for f in folds]);nonworse=sum(f['candidate_loss']<=f['baseline_loss'] for f in folds);g=cv['gain'];X,y=xy(rows,g);tree=train(X,y,weights(rows),rows)
report=dict(features=FEATURES,quantile=Q,baseline_margin=BASE,folds=folds,nonworse_maps=nonworse,baseline_mean_loss=float(old),candidate_mean_loss=float(new),supported_for_closed_loop=bool(new<=.95*old and nonworse>=6),tree=tree,gain=g,limitations=['Current-pose empirical quantile, not a Gaussian confidence interval or safety probability','Development maps only; future-control model error and perception domain shift remain','No GT or seed/weather id is a feature'])
(D/'uncertainty_crossvalidation.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
