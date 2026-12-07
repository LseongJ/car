"""Reproduce production native actions and diagnose exact physical safety events offline."""
import argparse,json,math,os,sys
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'env'))
from assignment3_sim import FinalDrivingEnv
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();d=Path(a.run).resolve();assert d.is_relative_to(ROOT/'output')
r=json.loads((d/'result.json').read_text());assert not r.get('error');actions=np.load(d/'applied_actions.npy',allow_pickle=False)
env=FinalDrivingEnv(max_steps=10000,render_camera=False);env.reset(seed=r['seed']);events=[];off=[];low=[];off_open=None;low_open=None;off_steps=0;event_count=0;first_loss=None

def body_flags():
    rows=[]
    for i,body in enumerate([env.car.hull,*env.car.wheels]):
        point=tuple(float(x) for x in body.position);cell=tuple(math.floor(x/16) for x in point)
        on=any(f.TestPoint(point) for f in env._road_cells.get(cell,()))
        local=env.car.hull.GetLocalPoint(point)
        name='hull' if i==0 else ('front' if local[1]>0 else 'rear')+('_right' if local[0]>0 else '_left')
        rows.append({'body':name,'on_road':bool(on),'position':list(point)})
    return rows

def context(frame,command):
    car=env.car.hull;ca,sa=math.cos(car.angle),math.sin(car.angle);near=[]
    for ob in env.scenario['obstacles']:
        dx,dy=ob['x']-car.position.x,ob['y']-car.position.y;x,y=dx*ca+dy*sa,-dx*sa+dy*ca
        if math.hypot(x,y)<=24:
            near.append({'id':str(ob['id'])+':'+str(ob['generation']),'type':ob['vehicle_type'],'width':ob['width'],'length':ob['length'],'right_m':x,'forward_m':y,'relative_yaw_rad':float(ob['angle']-car.angle),'speed_kmh':ob.get('speed_kmh')})
    _,center_error,segment=env.metrics.project(car.position)
    return {'step':frame,'time':frame*.02,'progress':env.metrics.progress,'applied_command':list(command),'vehicle':env.vehicle_state(),'road_segment':segment,'center_error_m':center_error,'nearby_objects':near}
try:
    for frame,cmd in enumerate(actions,1):
        _,_,term,trunc,info=env.step(cmd)
        if first_loss is None and info['progress']-info['lane_reward']>1e-9:first_loss=context(frame,cmd)
        if info['lane_departure']:
            off_steps+=1
            if off_open is None:off_open={**context(frame,cmd),'body_flags':body_flags(),'start_step':frame}
        elif off_open is not None:
            off_open.update(end_step=frame-1,duration_seconds=(frame-off_open['start_step'])*.02,return_context=context(frame,cmd));off.append(off_open);off_open=None
        if abs(env.vehicle_state()['speed_kmh'])<5.:
            if low_open is None:low_open={**context(frame,cmd),'start_step':frame}
        elif low_open is not None:
            if frame-low_open['start_step']>=100:low_open.update(end_step=frame-1,duration_seconds=(frame-low_open['start_step'])*.02);low.append(low_open)
            low_open=None
        fresh=env.metrics.events[event_count:];event_count+=len(fresh)
        for event in fresh:events.append(dict(event,context=context(frame,cmd)))
        if term or trunc:break
    if off_open is not None:off_open.update(end_step=frame,duration_seconds=(frame-off_open['start_step']+1)*.02);off.append(off_open)
    if low_open is not None and frame-low_open['start_step']+1>=100:low_open.update(end_step=frame,duration_seconds=(frame-low_open['start_step']+1)*.02);low.append(low_open)
finally:env.close()
keys=['progress','lane_reward','collision_count','traffic_violations','elapsed','termination_reason']
for key in keys:
    expected=r['metrics'][key];actual=info[key]
    assert (abs(actual-expected)<1e-8 if isinstance(expected,(int,float)) else actual==expected),(key,actual,expected)
assert frame==len(actions)
report={'seed':r['seed'],'native_metrics_reproduced':True,'actions_replayed':len(actions),'metrics':info,'total_off_road_seconds':off_steps*.02,'off_road_intervals':off,'first_lane_score_loss':first_loss,'events':events,'low_speed_intervals_over2s':low,'notes':['Offline exact physical replay; privileged scene values never enter policy.','Nearby GT objects and applied commands identify physical situations, not internal detection/tracker/planning decisions.','body_flags use original road fixtures and original hull/wheel-center membership rule.','low_speed threshold5kmh is diagnostic, not official stop_timeout threshold.']}
(d/'physical_safety_replay.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({'seed':r['seed'],'matched':True,'total_off_road_seconds':report['total_off_road_seconds'],'off_road_intervals':len(off),'events':events,'low_speed_intervals_over2s':len(low)},indent=2))
