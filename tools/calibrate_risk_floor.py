"""Map/track-balanced empirical current-position risk-floor calibration; no policy mutation."""
import json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/local_improvement_01';D=OUT/'generalization_01';DEST=OUT/'risk_calibration_01';DEST.mkdir(exist_ok=True)
Q=.90;FEATURES=['predicted_class','missed_seconds','length','width','s','abs_relative_q','curvature','ego_speed_mps','Ps00','Pq00']
def features(row):
    c=row['risk_context'];return [row['class'],min(8.,row['missed']*.02),row['length'],row['width'],row['s'],min(8.,abs(row['q']-c['q0'])),min(.14,c['curvature']),c['speed_mps'],min(4.,row['Ps00']),min(4.,row['Pq00'])]
def weights(rows):
    maps={z['seed'] for z in rows};groups={}
    for z in rows:groups[(z['seed'],z['track_id'])]=groups.get((z['seed'],z['track_id']),0)+1
    tracks={s:sum(k[0]==s for k in groups) for s in maps}
    return np.array([1./len(maps)/tracks[z['seed']]/groups[(z['seed'],z['track_id'])] for z in rows])
def quantile(y,w):
    ix=np.argsort(y);c=np.cumsum(w[ix]);return float(y[ix[min(np.searchsorted(c,Q*c[-1]),len(ix)-1)]])
def loss(y,p,w):
    e=y-p;return float(np.dot(w,np.where(e>=0,Q*e,(Q-1)*e))/w.sum())
def train(X,y,w,rows,depth=0):
    value=quantile(y,w);bestloss=loss(y,np.full(len(y),value),w);best=None
    if depth<2:
        for f in range(X.shape[1]):
            values=np.unique(X[:,f]);thresholds=(values[:-1]+values[1:])*.5 if len(values)<=5 else np.unique(np.quantile(values,[.2,.4,.6,.8]))
            for threshold in thresholds:
                left=X[:,f]<=threshold;right=~left
                if min(left.sum(),right.sum())<36:continue
                if any(len({rows[i]['seed'] for i in np.flatnonzero(mask)})<3 or len({(rows[i]['seed'],rows[i]['track_id']) for i in np.flatnonzero(mask)})<6 for mask in [left,right]):continue
                lv,rv=quantile(y[left],w[left]),quantile(y[right],w[right]);pred=np.where(left,lv,rv);candidate=loss(y,pred,w)
                if candidate<bestloss-1e-8:bestloss=candidate;best=(f,float(threshold),left,right)
    if best is None:return {'value':value,'rows':len(y),'maps':len({z['seed'] for z in rows}),'tracks':len({(z['seed'],z['track_id']) for z in rows})}
    f,t,l,r=best;return {'feature':f,'threshold':t,'left':train(X[l],y[l],w[l],[rows[i] for i in np.flatnonzero(l)],depth+1),'right':train(X[r],y[r],w[r],[rows[i] for i in np.flatnonzero(r)],depth+1)}
def predict(tree,X):
    if 'value' in tree:return np.full(len(X),tree['value'])
    mask=X[:,tree['feature']]<=tree['threshold'];result=np.empty(len(X));result[mask]=predict(tree['left'],X[mask]);result[~mask]=predict(tree['right'],X[~mask]);return result
plan={'quantile':Q,'max_depth':2,'minimum_leaf_rows':36,'minimum_leaf_maps':3,'minimum_leaf_tracks':6,'weighting':'Equal maps, equal anchored tracks within map, equal observations per track','axis_selection_rule':'Enable axis only if leave-one-map-out mean pinball loss improves>=5% and at least6of8maps have nonworse pinball loss. Coverage alone cannot pass.','gating':'Original risk loop included; hits>=12;exist>=.75;-12<=estimateds<=15; label valid; GT within25m for local chart evaluation','model_interpretation':'Empirical spatial risk scale floor; not Gaussian sigma or probability guarantee. Runtime keeps original model/growth and takes max, never narrows existing scale.','features':FEATURES,'label_target':'Actual risk current mean(s0_ob, clipped q) minus GT projected in same policy spine; tracker error retained separately in source labels','future_validation':'Preselected6k8maps remain untouched until candidate freeze'}
(DEST/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
idx=json.loads((D/'observation_dataset_index.json').read_text());rows=[];quality=[]
for case in idx['cases']:
    p=OUT/case['run']/'spine_error_labels.json';assert p.exists(),('Labels missing',case['seed']);r=json.loads(p.read_text());assert r['native_commands_exact'] and r['physics_metrics_exact']
    selected=[dict(z,seed=case['seed']) for z in r['rows'] if z['label_valid'] and z['risk'] and z['risk']['included'] and z['hits']>=12 and z['exist']>=.75 and -12<=z['s']<=15 and math.hypot(z['actual_x'],z['actual_y'])<=25]
    quality.append(dict(seed=case['seed'],all_rows=len(r['rows']),fit_rows=len(selected),label_summary=r['summary']));rows.extend(selected)
seeds=sorted({z['seed'] for z in rows});assert len(seeds)==8
X=np.array([features(z) for z in rows]);assert np.isfinite(X).all();report={'plan':plan,'label_quality':quality,'fit_rows':len(rows),'fit_tracks':len({(z['seed'],z['track_id']) for z in rows}),'axes':{},'policy_changed':False};model={'features':FEATURES,'gating':{'hits':12,'exist':.75,'s_min':-12.,'s_max':15.},'quantile':Q,'trees':{}}
for axis in ['s','q']:
    residual=np.array([z['risk']['s0']-z['true_s'] if axis=='s' else float(np.clip(z['q'],-z['risk_context']['half_width']+.25,z['risk_context']['half_width']-.25))-z['true_q'] for z in rows]);y=np.abs(residual);base=np.array([z['risk']['sig_'+axis+'0'] for z in rows]);future=np.array([.32*.08 if axis=='s' else (.28 if z['class']==0 or z['width']<1.25 else .12)*.08 for z in rows]);folds=[]
    for seed in seeds:
        tr=np.array([z['seed']!=seed for z in rows]);te=~tr;trainrows=[rows[i] for i in np.flatnonzero(tr)];testrows=[rows[i] for i in np.flatnonzero(te)];tree=train(X[tr],y[tr],weights(trainrows),trainrows);floor=predict(tree,X[te]);pred=np.maximum(base[te],floor+future[te]);w=weights(testrows)
        folds.append({'heldout_seed':seed,'rows':len(testrows),'tracks':len({z['track_id'] for z in testrows}),'baseline_pinball':loss(y[te],base[te],w),'candidate_pinball':loss(y[te],pred,w),'baseline_coverage':float(np.dot(w,y[te]<=base[te])/w.sum()),'candidate_coverage':float(np.dot(w,y[te]<=pred)/w.sum()),'baseline_mean_scale':float(np.dot(w,base[te])/w.sum()),'candidate_mean_scale':float(np.dot(w,pred)/w.sum())})
    old=float(np.mean([f['baseline_pinball'] for f in folds]));new=float(np.mean([f['candidate_pinball'] for f in folds]));nonworse=sum(f['candidate_pinball']<=f['baseline_pinball'] for f in folds);enabled=new<=.95*old and nonworse>=6
    model['trees'][axis]=train(X,y,weights(rows),rows) if enabled else None;report['axes'][axis]={'enabled':bool(enabled),'baseline_loss_mean_maps':old,'candidate_loss_mean_maps':new,'nonworse_maps':nonworse,'folds':folds}
report['candidate_supported_for_native_trial']=any(x['enabled'] for x in report['axes'].values());(DEST/'model.json').write_text(json.dumps(model,indent=2),encoding='utf-8');(DEST/'crossvalidation.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k not in ['plan','label_quality']},indent=2))
