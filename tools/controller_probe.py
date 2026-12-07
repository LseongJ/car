"""Read-only native-run instrumentation; never used by submission launch.py."""
import argparse
import base64
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--source', required=True)
p.add_argument('--elapsed-time', action='store_true')
p.add_argument('--deduplicate-step',action='store_true')
a=p.parse_args()
source=Path(a.source).resolve()
sys.path.insert(0,str(source.parent))
spec=importlib.util.spec_from_file_location('measured_controller', source)
m=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=m
spec.loader.exec_module(m)

def receive():
    try:
        for line in sys.stdin:
            packet=json.loads(line)
            rgb=np.frombuffer(base64.b64decode(packet['rgb']),dtype=np.uint8).reshape(180,320,3)
            obs=(rgb,float(packet['speed_kmh']),float(packet['steering_deg']),packet.get('time'),packet.get('step'),time.perf_counter())
            with m.condition:
                m.latest=obs
                m.condition.notify()
    finally:
        with m.condition:
            m.finished=True
            m.condition.notify()

record_stream=Path(os.environ['CAR_PROBE_RECORD']).open('w',encoding='utf-8') if os.environ.get('CAR_PROBE_RECORD') else None
previous_step=None
count=0
skipped=0
samples=[]
ages=[]

def measured_control(rgb,speed,steer,sim_time,step,received_at):
    global previous_step,count,skipped
    if previous_step is not None and step is not None:
        skipped+=max(0,int(step)-previous_step-1)
    previous_step=step
    started=time.perf_counter()
    if a.deduplicate_step:
        command=m._driver.step(rgb,speed,steer,observation_step=step)
    elif a.elapsed_time:
        command=m._driver.step(rgb,speed,steer,observation_time=sim_time)
    else:
        command=m._driver.step(rgb,speed,steer)
    samples.append((time.perf_counter()-started)*1000)
    ages.append((time.perf_counter()-received_at)*1000)
    count+=1
    if record_stream is not None:
        record={'step':step,'command':command}
        if hasattr(m._driver,'_diagnostic_cost'):
            dc=m._driver._diagnostic_cost
            costs=sum(dc[k] for k in ('road','grip','obstacle','blind','progress','visibility','smooth'))
            best=int(np.argmin(costs))
            safe=(dc['edge_violation']<=1e-9)&(dc['collision_margin_overlap']<=1e-9)
            alternatives=np.flatnonzero(safe)
            sb=int(alternatives[np.argmin(costs[alternatives])]) if len(alternatives) else None
            record['decision']={'q0':dc['q0'],'chosen_q':float(dc['q_target'][best]),'chosen_speed':float(dc['v_target'][best]),'chosen_edge':float(dc['edge_violation'][best]),'chosen_overlap':float(dc['collision_margin_overlap'][best]),'chosen_rollout_steer':float(dc['rollout_steer'][best]),'safe_count':int(len(alternatives)),'candidate_count':int(len(costs)),'safe_best_q':float(dc['q_target'][sb]) if sb is not None else None,'safe_best_speed':float(dc['v_target'][sb]) if sb is not None else None}
        record_stream.write(json.dumps(record,default=float)+'\n')
    if count%10==0:
        driver=m._driver
        perc=driver._last_perc
        print(json.dumps({'observation_step':step,'time':sim_time,'speed':speed,'steering':steer,'command':command,'target_q':driver.prev_target_q,'risk_floors':getattr(driver,'_risk_floor_observed',None),'unstick_count':driver.unstick_count,'yield_hold_frames':driver.yield_hold_frames,'half_width':perc.half_width_est,'physical_half_width':getattr(perc,'physical_half_width_est',None),'raw_obstacles':[{'x':z.x_near,'y':z.y_center+1.2,'width':z.width,'length':z.length,'class':z.cls_id,'score':z.score} for z in perc.obstacles],'q_ego':getattr(perc,'q_ego_nn',None),'poly':np.asarray(perc.poly_coeffs).tolist(),'tracks':[{'s':t.s,'q':t.q,'v_s':t.v_s,'v_q':t.v_q,'x':t.x_ego,'y':t.y_ego,'width':t.width,'length':t.length,'class':t.cls_id,'hits':t.hits,'missed':t.missed,'exist':t.p_exist} for t in driver.tracker.tracks]},default=float),file=sys.stderr,flush=True)
    if count%10==0 and hasattr(m._driver,'_diagnostic_cost') and sim_time is not None and 110 <= sim_time <= 130:
        dc=m._driver._diagnostic_cost
        costs=sum(dc[k] for k in ('road','grip','obstacle','blind','progress','visibility','smooth'))
        best=int(np.argmin(costs))
        hold_q=float(dc['q_target'][np.argmin(np.abs(dc['q_target']-dc['q0']))])
        indices=np.unique(np.r_[best,np.flatnonzero(dc['q_target']==hold_q)])
        print(json.dumps({'cost_diagnostic_step':step,'q0':dc['q0'],'rows':[{k:float(np.broadcast_to(v,costs.shape)[i]) for k,v in dc.items() if k!='q0'}|{'total':float(costs[i])} for i in indices]},default=float),file=sys.stderr,flush=True)
    if count%100==0:
        print(json.dumps({'probe':True,'step':step,'processed':count,'driver_updates':m._driver.perception._frame_idx,'skipped':skipped,'compute_ms_p50_p95_p99':np.percentile(samples,[50,95,99]).tolist(),'receive_to_output_ms_p95':float(np.percentile(ages,95))}),file=sys.stderr,flush=True)
        samples.clear();ages.clear()
    return command

m.receive=receive
m.control=measured_control
try:
    m.main()
finally:
    if record_stream is not None:record_stream.close()
