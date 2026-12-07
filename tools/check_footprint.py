"""Check planner invariance to q-block ordering against the saved original."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module.RolloutMPCDriver(None)

base=load('baseline_driver',ROOT/'output/local_improvement_01/baseline/controller.py')
new=load('candidate_driver',ROOT/'controller.py')
perc=SimpleNamespace(confidence=1.,y_samples_cnt=8,poly_coeffs=np.zeros(3))
vel=np.array([3.5,17.])
qs=np.repeat([-1.5,0.,1.5],len(vel))
vs=np.tile(vel/3.6,3)
t=base.t_grid[None,:]
perm=np.array([4,5,2,3,0,1])
results=[]
for sign in [-1,1]:
    for rear_s in [-4.,-2.,0.,2.]:
        for lateral in [-2.3,-1.,1.,2.3]:
            track=SimpleNamespace(cls_id=1,width=2.2,length=6.8,hits=100,missed=0,p_exist=1.,y_center=rear_s,y_ego=rear_s,x_ego=lateral,q=lateral,v_ob_y=1.5,v_q=0.,Py=np.eye(2)*.12,Pq=np.eye(2)*.05,tx=0.)
            q_arr=qs[:,None]*(1.-np.exp(-t))
            s_arr=vs[:,None]*t
            th_arr=sign*(.10+qs[:,None]*.20)*(1.+.25*t)
            v_arr=np.broadcast_to(vs[:,None],q_arr.shape).copy()
            alat=np.zeros_like(v_arr)
            steer=np.arange(len(qs),dtype=float)
            def cost(driver,order,straight=False):
                return driver._evaluate_trajectory_cost(perc,4.5,.3,sign*.045,.045,3.,4.,True,[track],qs[order],vs[order],vel,q_arr[order],s_arr[order],np.zeros_like(th_arr[order]) if straight else th_arr[order],v_arr[order],alat[order],steer[order],q0=0.,speed_mps=4.)
            identity=np.arange(len(qs))
            errors={}
            for label,driver in [('baseline',base),('candidate',new)]:
                c=cost(driver,identity)
                cp=cost(driver,perm)[np.argsort(perm)]
                errors[label]=float(np.max(np.abs(c-cp)))
                if label=='candidate':np.testing.assert_allclose(c,cp,rtol=1e-12,atol=1e-9)
            np.testing.assert_allclose(cost(base,identity,True),cost(new,identity,True),rtol=1e-12,atol=1e-9)
            results.append(errors)
assert any(r['baseline']>1. for r in results),'Fixture must expose the original defect'
summary={'cases':len(results),'baseline_order_dependent_cases':sum(r['baseline']>1e-9 for r in results),'baseline_max_cost_change':max(r['baseline'] for r in results),'candidate_max_cost_change':max(r['candidate'] for r in results),'straight_path_baseline_equivalence':'passed'}
print(json.dumps(summary,indent=2))
(ROOT/'output/local_improvement_01/footprint_check.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
