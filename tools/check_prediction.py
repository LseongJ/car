"""Verify execution-law equivalence and first-command consistency for CAR-P1."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'output/local_improvement_01/candidates/CAR-P1'))

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
old=load('old_controller',ROOT/'output/local_improvement_01/candidates/CAR-F1/controller.py')
new=load('new_controller',ROOT/'output/local_improvement_01/candidates/CAR-P1/controller.py')
a=old.RolloutMPCDriver(None);b=new.RolloutMPCDriver(None)
source=(ROOT/'output/local_improvement_01/candidates/CAR-F1/controller.py').read_text(encoding='utf-8')
start=source.index('        shift_ok = ',source.index('    def _plan_mpc'))
end=source.index('        self.prev_target_q = ',start)
body='\n'.join(line[4:] for line in source[start:end].splitlines())
code='def legacy(self,best_q,s0d_best,hw,a,b,c,q_cam,q0,speed_mps,eff_curv,edge_margin0,min_ahead_clear,has_close_lat_obs,tl_cap_kmh):\n'+body+'\n    return best_steer_deg\n'
ns=dict(old.__dict__);exec(code,ns);legacy=ns['legacy']
rng=np.random.default_rng(20261205);errors=[]
for _ in range(2048):
    b.prev_target_q=float(rng.uniform(-2.5,2.5));b.prev_steer_deg=float(rng.uniform(-30,30))
    args=(float(rng.uniform(-3.,3.)),float(rng.uniform(-30,30)),float(rng.uniform(3.6,5.)),float(rng.uniform(-.06,.06)),float(rng.uniform(-1.4,1.4)),float(rng.uniform(-4.,4.)),float(rng.uniform(-4.,4.)),float(rng.uniform(-3.,3.)),float(rng.choice([0.,.79,.8,1.79,1.8,3.,10.,15.])),float(rng.uniform(0,.14)),float(rng.uniform(1.5,2.4)),float(rng.uniform(0,20)),bool(rng.integers(2)),None if rng.integers(2) else 0.)
    before=(b.prev_target_q,b.prev_steer_deg)
    expected=legacy(b,*args);actual=float(b._candidate_steering(*args))
    errors.append(abs(expected-actual))
    np.testing.assert_allclose(actual,expected,atol=1e-11,rtol=0)
    assert before==(b.prev_target_q,b.prev_steer_deg)
qs=np.repeat(np.linspace(-2.,2.,5),3);vs=np.tile([3.5,12.,30.],5)/3.6
args=(.5,-.2,.1,8.,.03,.04,qs,vs)
base=a._rollout_trajectories(*args);untouched=b._rollout_trajectories(*args)
for x,y in zip(base,untouched):np.testing.assert_array_equal(x,y)
np.testing.assert_array_equal(b._rollout_trajectories(*args,first_command_only=True),base[-1])
identity=b._rollout_trajectories(*args,first_steer_deg=base[-1])
for x,y in zip(base,identity):np.testing.assert_allclose(x,y,atol=1e-11,rtol=0)
override=np.linspace(-30,30,len(qs));changed=b._rollout_trajectories(*args,first_steer_deg=override)
np.testing.assert_array_equal(changed[-1],base[-1])
assert np.max(np.abs(changed[0]-base[0]))>1e-4
perm=np.arange(len(qs)).reshape(-1,3)[::-1].ravel()
p_args=(*args[:6],qs[perm],vs[perm])
pred=b._rollout_trajectories(*p_args,first_steer_deg=override[perm])
for x,y in zip(changed,pred):np.testing.assert_allclose(x,y[np.argsort(perm)],atol=1e-12,rtol=0)
# Capture the prediction override, force each candidate to win, and compare final execution EMA.
for winner in range(6):
    driver=new.RolloutMPCDriver(None);driver.prev_steer_deg=-8.;driver.prev_target_q=.5
    driver._estimate_ego_frenet=lambda *unused:(4.5,.02,.2,-1.,1.,.8,-.2,.03,.04,False)
    driver._build_candidate_grid=lambda *unused:(np.array([-2.,0.,2.]),np.array([12.,23.]),2.5,1.8,4.,True)
    def costs(*unused,**kw):
        c=np.ones(6);c[winner]=0;return c
    driver._evaluate_trajectory_cost=costs
    original=driver._rollout_trajectories;capture={}
    def rollout(*args,**kw):
        if 'first_steer_deg' in kw:capture['command']=kw['first_steer_deg'].copy()
        return original(*args,**kw)
    driver._rollout_trajectories=rollout
    steer,speed=driver._plan_mpc(None,[],8.,5.,None)
    actual=.82*steer+.18*(-8.)
    np.testing.assert_allclose(actual,capture['command'][winner],atol=1e-12,rtol=0)
report={'legacy_execution_cases':2048,'max_steering_difference_deg':max(errors),'helper_state_unchanged':True,'override_none_exact_parity':True,'nominal_override_equivalence':True,'nominal_steer_preserved':True,'candidate_block_order_invariance':True,'prediction_vs_final_output_cases':6}
print(json.dumps(report,indent=2))
(ROOT/'output/local_improvement_01/prediction_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
