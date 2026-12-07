"""Reference only: original policy in lockstep, never a native safety acceptance run."""
from datetime import datetime
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy'
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);a=p.parse_args()
source=ROOT/'output/local_improvement_01/baseline/controller.py'
sys.path.insert(0,str(source.parent));sys.path.insert(0,str(ROOT/'env'))
from assignment3_sim import FinalDrivingEnv
sp=importlib.util.spec_from_file_location('reference_controller',source);m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m)
env=FinalDrivingEnv(max_steps=10000);rgb,info=env.reset(seed=a.seed);driver=m.AutonomousDriver()
try:
    for step in range(10000):
        state=env.vehicle_state();action=driver.step(rgb,float(state['speed_kmh']),float(state['steering_deg']))
        rgb,_,term,trunc,info=env.step(action)
        if term or trunc:break
finally:env.close()
report={'seed':a.seed,'test_role':'lockstep_reference_only','max_sim_seconds':200,'source':str(source),'metrics':info}
out=ROOT/'output/local_improvement_01'/f'{datetime.now():%Y%m%d_%H%M%S}_lockstep_reference_{a.seed}'
out.mkdir();(out/'reference_result.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
