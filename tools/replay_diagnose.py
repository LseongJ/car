"""Replay recorded applied native commands for offline ground-truth diagnosis only."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy'
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'env'))
from assignment3_sim import FinalDrivingEnv
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args()
d=Path(a.run).resolve();assert d.is_relative_to(ROOT/'output')
original=json.loads((d/'result.json').read_text(encoding='utf-8'))
assert not original.get('error'),'Invalid native run cannot be performance evidence'
actions=np.load(d/'applied_actions.npy',allow_pickle=False)
log=Path(original['native_result_path']).parent/'participant.log'
states={}
for line in log.read_text(encoding='utf-8',errors='replace').splitlines():
    if line.startswith('{'):
        r=json.loads(line)
        if 'observation_step' in r:states[int(r['observation_step'])]=r
controls={}
for line in (d/'control_trace.jsonl').read_text(encoding='utf-8').splitlines():
    r=json.loads(line);controls[int(r['step'])]=r
samples=[];raw_samples=[];events=[]
env=FinalDrivingEnv(max_steps=10000,render_camera=False)
_,info=env.reset(seed=original['seed'])
try:
    for frame,action in enumerate(actions,1):
        _,_,term,trunc,info=env.step(action)
        if frame in states:
            state=states[frame];car=env.car.hull;ca,sa=math.cos(car.angle),math.sin(car.angle)
            objects=[]
            for ob in env.scenario['obstacles']:
                dx,dy=ob['x']-car.position.x,ob['y']-car.position.y
                objects.append((dx*ca+dy*sa,-dx*sa+dy*ca,ob))
            for tr in state['tracks']:
                if tr['hits']<5:continue
                x,y,ob=min(objects,key=lambda o:math.hypot(o[0]-tr['x'],o[1]-tr['y']))
                error=math.hypot(x-tr['x'],y-tr['y'])
                sample={'step':frame,'class':tr['class'],'missed':tr['missed'],'hits':tr['hits'],'position_error':error,'dx':tr['x']-x,'dy':tr['y']-y,'width_error':tr['width']-ob['width'],'length_error':tr['length']-ob['length'],'actual_type':ob['vehicle_type'],'object_id':ob['id'],'association_ambiguous':error>5.}
                sample.update(estimated_x=tr['x'],estimated_y=tr['y'],s=tr['s'],q=tr['q'],v_s=tr['v_s'],v_q=tr['v_q'],exist=tr['exist'],width=tr['width'],length=tr['length'],actual_x=x,actual_y=y,poly=state.get('poly'),q_ego=state.get('q_ego'),ego_speed_kmh=state.get('speed'))
                samples.append(sample)
            for raw in state.get('raw_obstacles',[]):
                x,y,ob=min(objects,key=lambda o:math.hypot(o[0]-raw['x'],o[1]-raw['y']))
                error=math.hypot(raw['x']-x,raw['y']-y)
                distances=sorted(math.hypot(o[0]-raw['x'],o[1]-raw['y']) for o in objects)
                gap=distances[1]-distances[0] if len(distances)>1 else float('inf')
                raw_samples.append({'step':frame,'class':raw['class'],'score':raw['score'],'x':raw['x'],'y':raw['y'],'width':raw['width'],'length':raw['length'],'actual_x':x,'actual_y':y,'dx':raw['x']-x,'dy':raw['y']-y,'position_error':error,'actual_type':ob['vehicle_type'],'object_id':str(ob['id'])+':'+str(ob['generation']),'width_error':raw['width']-ob['width'],'length_error':raw['length']-ob['length'],'nearest_second_gap_m':gap,'association_ambiguous':error>5. or gap<1.,'road_cov':state.get('road_cov'),'poly':state.get('poly')})
        fresh=env.metrics.events[len(events):]
        for event in fresh:
            i=event['step']
            matching=[s for s in controls if s<i and np.allclose(controls[s]['command'],action,rtol=0,atol=1e-10)]
            prior=max(matching,default=max((s for s in controls if s<i),default=None))
            sampled=max((s for s in states if s<i),default=None)
            event=dict(event,applied_command=list(action),source_step=prior,source_command_matched=bool(matching),decision=controls[prior].get('decision') if prior is not None else None,nearest_state=states[sampled] if sampled is not None else None)
            events.append(event)
        if term or trunc:break
finally:env.close()
keys=('progress','lane_reward','collision_count','traffic_violations','elapsed','termination_reason')
expected={k:original['metrics'][k] for k in keys};actual={k:info[k] for k in keys}
assert all((abs(actual[k]-expected[k])<1e-8 if isinstance(actual[k],(int,float)) else actual[k]==expected[k]) for k in keys),(expected,actual)
groups=defaultdict(list)
for s in samples:
    bucket='visible' if s['missed']==0 else 'blind_0_1s' if s['missed']<=50 else 'blind_1_3s' if s['missed']<=150 else 'blind_over_3s'
    groups[(s['class'],bucket)].append(s)
summary=[]
for (cls,bucket),values in sorted(groups.items()):
    errs=np.array([r['position_error'] for r in values])
    summary.append({'class':cls,'bucket':bucket,'samples':len(values),'position_error_p50_p90_max':np.percentile(errs,[50,90,100]).tolist(),'ambiguous_matches':sum(r['association_ambiguous'] for r in values)})
report={'native_metrics_reproduced':True,'expected':expected,'actual':actual,'samples':len(samples),'track_samples':samples,'raw_observation_samples':raw_samples,'groups':summary,'events':events,'notes':['Offline ground truth only; never sent to controller.','Nearest-object matching can be ambiguous; >5m matches explicitly flagged.','Safety mask is a model prediction, not a guarantee of actual safety.']}
(d/'offline_diagnosis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'matched':True,'samples':len(samples),'groups':summary,'events':[{k:v for k,v in e.items() if k!='nearest_state'} for e in events]},ensure_ascii=False,indent=2))
