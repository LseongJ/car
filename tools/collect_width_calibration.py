"""Offline road-width calibration data; scene labels never enter controller decisions."""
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
sys.path.insert(0,str(ROOT/'env'));sys.path.insert(0,str(ROOT/'output/local_improvement_01/baseline'))
from assignment3_sim import FinalDrivingEnv
sp=importlib.util.spec_from_file_location('calibration_controller',ROOT/'output/local_improvement_01/baseline/controller.py')
m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m)
p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--partition',choices=['train','validation'],required=True);a=p.parse_args()
out=ROOT/'output/local_improvement_01/width_calibration';out.mkdir(exist_ok=True)
split=json.loads((out/'split.json').read_text(encoding='utf-8'))
assert set(a.seeds).issubset({r['seed'] for r in split[a.partition]})
for seed in a.seeds:
    env=FinalDrivingEnv(max_steps=120);rgb,_=env.reset(seed=seed);driver=m.AutonomousDriver();measure={};rows=[]
    original_run=driver.perception.sess.run;original_extract=driver.perception._extract_ipm_centerline_samples
    def run(*args,**kw):
        value=original_run(*args,**kw);measure['nn_width']=float(value[3][0][16]);return value
    def extract(*args,**kw):
        value=original_extract(*args,**kw);measure['width_observations']=list(value[3]);return value
    driver.perception.sess.run=run;driver.perception._extract_ipm_centerline_samples=extract
    try:
        for frame in range(120):
            state=env.vehicle_state();cmd=driver.step(rgb,float(state['speed_kmh']),float(state['steering_deg']))
            rows.append({'frame':frame,'nn_half_width':measure['nn_width'],'ipm_widths':measure['width_observations'],'fused_half_width':driver._last_perc.half_width_est,'road_cov':driver._last_perc.road_cov,'width_locked':driver.perception._hw_locked,'width_sample_count':len(driver.perception._hw_samples)})
            rgb,_,term,trunc,info=env.step(cmd)
            if term or trunc:break
        report={'seed':seed,'partition':a.partition,'mode':'offline_calibration_only','weather':env.scenario['weather'],'true_half_width':env.half_width,'frames':len(rows),'feature_frame':99,'locked_estimate':rows[99]['fused_half_width'],'width_locked_at_feature':rows[99]['width_locked'],'width_sample_count_at_feature':rows[99]['width_sample_count'],'nn_median':float(np.median([r['nn_half_width'] for r in rows[55:100]])),'rows':rows}
        (out/f'{a.partition}_{seed}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)
    finally:env.close()
