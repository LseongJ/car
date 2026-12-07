"""Reconstruct native policy inputs, then shadow-test grid additions without applying them."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy'
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'env'))
from assignment3_sim import FinalDrivingEnv
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--sizes-only',action='store_true');a=p.parse_args()
d=Path(a.run).resolve();assert d.is_relative_to(ROOT/'output')
result=json.loads((d/'result.json').read_text(encoding='utf-8'));assert not result.get('error')
manifest=json.loads((d/'manifest.json').read_text(encoding='utf-8'))
source=Path(manifest['source']);sys.path.insert(0,str(source.parent))
spec=importlib.util.spec_from_file_location('replayed_controller',source)
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
records=[json.loads(l) for l in (d/'control_trace.jsonl').read_text(encoding='utf-8').splitlines()]
actions=np.load(d/'applied_actions.npy',allow_pickle=False)
geom=[json.loads(l) for l in (d/'event_geometry.jsonl').read_text(encoding='utf-8').splitlines()]
collisions=[e for g in geom for e in g['events'] if e['kind']=='collision']
assert collisions,'No collision available for this diagnostic'
end=collisions[0]['step'];start=max(0,end-100)
original_estimate=m.RolloutMPCDriver._estimate_ego_frenet
original_grid=m.RolloutMPCDriver._build_candidate_grid

def estimate(self,*args):
    value=original_estimate(self,*args);self._shadow_params=value;return value

def grid(self,*args):
    value=original_grid(self,*args)
    self._shadow_grid=(value,{k:getattr(self,k) for k in ('prev_steer_deg','prev_speed_cmd','prev_target_q')})
    return value
m.RolloutMPCDriver._estimate_ego_frenet=estimate
m.RolloutMPCDriver._build_candidate_grid=grid
driver=m.AutonomousDriver()
env=FinalDrivingEnv(max_steps=10000)
rgb,_=env.reset(seed=result['seed'])
index=0;max_error=0.;rows=[]

def consume(frame,rgb):
    global index,max_error
    while index<len(records) and records[index]['step']==frame:
        native=records[index];state=env.vehicle_state()
        speed=round(float(state['speed_kmh']),3);steer=round(float(state['steering_deg']),3)
        command=driver.step(rgb,speed,steer)
        error=float(np.max(np.abs(np.asarray(command)-native['command'])));max_error=max(max_error,error)
        assert error<1e-5,('Policy replay diverged',frame,error,command,native['command'])
        if a.sizes_only and frame%10==0:
            target=next((o for o in env.scenario['obstacles'] if o['id']+':'+str(o['generation'])==collisions[0]['object_id']),None)
            if target is not None:
                import math
                car=env.car.hull;dx=target['x']-car.position.x;dy=target['y']-car.position.y;ca,sa=math.cos(car.angle),math.sin(car.angle)
                x,y=dx*ca+dy*sa,-dx*sa+dy*ca
                if math.hypot(x,y)<35:
                    raw=driver._last_perc.obstacles
                    det=min(raw,key=lambda z:math.hypot(z.x_near-x,z.y_center+1.2-y)) if raw else None
                    tracks=driver.tracker.tracks
                    tr=min(tracks,key=lambda z:math.hypot(z.x_ego-x,z.y_ego-y)) if tracks else None
                    rows.append({'step':frame,'actual_type':target['vehicle_type'],'actual_width':target['width'],'actual_length':target['length'],'actual_x':x,'actual_y':y,'raw':{'width':det.width,'length':det.length,'score':det.score,'class':det.cls_id,'y_center':det.y_center,'y_near':det.y_near,'x':det.x_near,'match_error':math.hypot(det.x_near-x,det.y_center+1.2-y)} if det is not None else None,'track':{'width':tr.width,'length':tr.length,'hits':tr.hits,'missed':tr.missed,'class':tr.cls_id,'match_error':math.hypot(tr.x_ego-x,tr.y_ego-y)} if tr is not None else None})
        if not a.sizes_only and start<=frame<end and frame%5==0 and hasattr(driver,'_shadow_grid'):
            saved={k:getattr(driver,k) for k in ('prev_steer_deg','prev_speed_cmd','prev_target_q')}
            saved_diag=driver._diagnostic_cost
            grid_value,planning_state=driver._shadow_grid
            q_base,v_base,q_limit,edge_margin,min_clear,close=grid_value
            hw,aa,b,c,qcam,q0,theta,kappa,curv,offroad=driver._shadow_params
            if not offroad:
                for label,add_stop,add_hold in [('stop',True,False),('hold',False,True),('stop_hold',True,True)]:
                    for key,value in planning_state.items():setattr(driver,key,value)
                    qs=np.unique(np.r_[q_base,q0]) if add_hold and abs(q0)<=q_limit else q_base
                    vs=np.unique(np.r_[0.,v_base]) if add_stop else v_base
                    qq,vv=np.meshgrid(qs,vs,indexing='ij');qt,vt=qq.ravel(),vv.ravel()/3.6
                    sm=speed/3.6;delta=np.clip(steer/m.MAX_STEER_DEG*m.MAX_WHEEL_ANGLE_RAD,-m.MAX_WHEEL_ANGLE_RAD,m.MAX_WHEEL_ANGLE_RAD)
                    trajectory=driver._rollout_trajectories(q0,theta,delta,sm,kappa,curv,qt,vt)
                    costs=driver._evaluate_trajectory_cost(driver._last_perc,hw,b,kappa,curv,q_limit,min_clear,close,driver.tracker.tracks,qt,vt,vs,*trajectory,q0=q0,speed_mps=sm)
                    dc=driver._diagnostic_cost;safe=(dc['edge_violation']<=1e-9)&(dc['collision_margin_overlap']<=1e-9)
                    ix=np.flatnonzero(safe);best=int(ix[np.argmin(costs[ix])]) if len(ix) else None
                    rows.append({'step':frame,'addition':label,'native':native.get('decision'),'safe_count':len(ix),'safe_best_q':float(qt[best]) if best is not None else None,'safe_best_speed':float(vt[best]*3.6) if best is not None else None})
            for key,value in saved.items():setattr(driver,key,value)
            driver._diagnostic_cost=saved_diag
        index+=1

try:
    consume(0,rgb)
    for frame,action in enumerate(actions[:end],1):
        rgb,_,_,_,_=env.step(action)
        consume(frame,rgb)
finally:env.close()
report={'native_policy_prefix_reproduced':True,'prefix_end_step':end,'max_command_error':max_error,'shadow_rows':rows,'notes':['Replayed original applied commands; shadow additions never applied.','Feasibility refers to existing model/margins, not actual safety guarantee.']}
(d/('size_replay.json' if a.sizes_only else 'grid_shadow.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'matched':True,'end_step':end,'max_command_error':max_error,'last_rows':rows[-5:]},indent=2))
