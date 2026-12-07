"""Export common-input vehicle response data from strictly safe native episodes."""
import argparse
import json
import os
from pathlib import Path
import sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy'
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'env'))
from assignment3_sim import FinalDrivingEnv
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args()
d=Path(a.run).resolve();assert d.is_relative_to(ROOT/'output')
r=json.loads((d/'result.json').read_text(encoding='utf-8'));m=r['metrics']
assert not r.get('error') and m['lap_finished'] and m['collision_count']==0 and m['traffic_violations']==0 and abs(m['lane_reward']-100.)<1e-9
manifest=json.loads((d/'manifest.json').read_text(encoding='utf-8'))
actions=np.load(d/'applied_actions.npy',allow_pickle=False)
env=FinalDrivingEnv(max_steps=10000,render_camera=False);env.reset(seed=r['seed']);samples=[]
try:
    for frame,cmd in enumerate(actions,1):
        before=env.vehicle_state();_,_,term,trunc,info=env.step(cmd);after=env.vehicle_state()
        samples.append([round(float(before['speed_kmh']),3)/3.6,round(float(before['steering_deg']),3),float(cmd[0]),float(cmd[1])/3.6,round(float(after['speed_kmh']),3)/3.6,round(float(after['steering_deg']),3),.02])
        if term or trunc:break
finally:env.close()
for key in ['progress','lane_reward','collision_count','traffic_violations','elapsed','termination_reason']:
    assert (abs(info[key]-m[key])<1e-8 if isinstance(info[key],(int,float)) else info[key]==m[key]),(key,info[key],m[key])
columns=['speed_mps','measured_steering_deg','applied_steering_command_deg','applied_target_speed_mps','next_speed_mps','next_measured_steering_deg','dt_seconds']
np.savez_compressed(d/'vehicle_dynamics.npz',samples=np.asarray(samples,dtype=np.float64))
report={'seed':r['seed'],'bundle_id':manifest.get('bundle_id'),'samples':len(samples),'columns':columns,'native_physics_reproduced':True,'input_label_scope':'Only measured speed/steering and applied commands; no privileged scene labels','source_run':d.name,'role':'offline system identification; not a new driving performance test'}
(d/'vehicle_dynamics.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
