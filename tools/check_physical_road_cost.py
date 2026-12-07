"""BR2 keeps all legacy perception outputs and isolates physical road-bound costs."""
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy'
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'output/local_improvement_01/candidates/CAR-B1'));sys.path.insert(0,str(ROOT/'env'))
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
oldp=load('legacy_perception',ROOT/'output/local_improvement_01/candidates/CAR-B1/perception.py')
newp=load('physical_field_perception',ROOT/'output/local_improvement_01/candidates/CAR-BR2/perception.py')
oldc=load('legacy_costs',ROOT/'output/local_improvement_01/candidates/CAR-B1/controller.py')
newc=load('physical_costs',ROOT/'output/local_improvement_01/candidates/CAR-BR2/controller.py')
a,b=oldc.RolloutMPCDriver(None),newc.RolloutMPCDriver(None)
qs=np.repeat(np.linspace(-3.,3.,13),3);vel=np.array([3.5,12.,30.]);vt=np.tile(vel/3.6,13)
t=a._rollout_trajectories(.5,.2,.1,4.,.03,.04,qs,vt)
perc=SimpleNamespace(confidence=1.,y_samples_cnt=8,poly_coeffs=np.zeros(3))
def cost(d):return d._evaluate_trajectory_cost(perc,4.5,.2,.03,.04,3.,99.,False,[],qs,vt,vel,*t,q0=.5,speed_mps=4.)
baseline=cost(a);np.testing.assert_array_equal(cost(b),baseline)
perc.physical_half_width_est=4.5;np.testing.assert_array_equal(cost(b),baseline)
perc.physical_half_width_est=3.8;strict=cost(b)
assert np.all(strict>=baseline-1e-10) and np.any(strict>baseline+1.)
# Adding the optional field preserves old positional dataclass parameters.
x=newp.RoadPerception(4.,np.zeros(3),0.,1.,[],None,1.2);assert x.q_ego_nn==1.2 and x.physical_half_width_est is None

def equal(x,y):
    if isinstance(x,np.ndarray):np.testing.assert_array_equal(x,y)
    elif dataclasses.is_dataclass(x):
        for f in dataclasses.fields(x):equal(getattr(x,f.name),getattr(y,f.name))
    elif isinstance(x,list):
        assert len(x)==len(y)
        for xx,yy in zip(x,y):equal(xx,yy)
    else:assert x==y,(x,y)
from assignment3_sim import FinalDrivingEnv
frames=0
for seed in [527,1003]:
    env=FinalDrivingEnv(max_steps=110);rgb,_=env.reset(seed=seed)
    pa=oldp.PerspectivePerception(ROOT/'perspective_net.onnx');pb=newp.PerspectivePerception(ROOT/'perspective_net.onnx')
    driver=oldc.RolloutMPCDriver(pa)
    try:
        for i in range(110):
            vs=env.vehicle_state();cmd=driver.step(rgb,float(vs['speed_kmh']),float(vs['steering_deg']))
            result=pb.process(rgb);equal(driver._last_perc,result)
            assert 3.6<=result.physical_half_width_est<=5.
            rgb,_,_,_,_=env.step(cmd);frames+=1
    finally:env.close()
report={'physical_width_cost_only':True,'absent_or_equal_width_legacy_cost_exact':True,'smaller_physical_width_never_reduces_road_cost':True,'legacy_dataclass_positions_preserved':True,'all_legacy_perception_outputs_exact_on_identical_inputs':True,'actual_image_frames_compared':frames,'maps':2}
print(json.dumps(report,indent=2))
(ROOT/'output/local_improvement_01/physical_road_cost_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
