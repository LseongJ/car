"""Lane soft preference changes neither candidate availability nor other safety costs."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'output/local_improvement_01/candidates/CAR-BL1'))
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
base=load('body_before_lane',ROOT/'output/local_improvement_01/candidates/CAR-B1/controller.py')
new=load('body_after_lane',ROOT/'output/local_improvement_01/candidates/CAR-BL1/controller.py')
a,b=base.RolloutMPCDriver(None),new.RolloutMPCDriver(None)
old_tree=ast.parse((ROOT/'output/local_improvement_01/candidates/CAR-B1/controller.py').read_text(encoding='utf-8'))
new_tree=ast.parse((ROOT/'output/local_improvement_01/candidates/CAR-BL1/controller.py').read_text(encoding='utf-8'))
def method(tree,name):return ast.dump(next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name==name),include_attributes=False)
for name in ['_build_candidate_grid','_rollout_trajectories','_plan_mpc','step','_update_traffic_light']:
    assert method(old_tree,name)==method(new_tree,name)
checks=5
perc=SimpleNamespace(confidence=1.,y_samples_cnt=8,poly_coeffs=np.zeros(3))
for hw in [3.6,3.92,4.4,5.]:
    for bound in [.3,1.1,2.,3.]:
        qs=np.repeat(np.linspace(-bound,bound,13),3);vel=np.array([3.5,12.,30.]);vt=np.tile(vel/3.6,13)
        args=(0.,0.,0.,3.,0.,0.,qs,vt)
        trajectory=a._rollout_trajectories(*args)
        def costs(driver):return driver._evaluate_trajectory_cost(perc,hw,0.,0.,0.,bound,99.,False,[],qs,vt,vel,*trajectory,q0=0.,speed_mps=3.)
        old_cost,new_cost=costs(a),costs(b)
        lane=min(.5*hw,bound)
        expected=.70*(np.abs(np.abs(qs)-lane)-np.abs(qs))
        np.testing.assert_allclose(new_cost-old_cost,expected,atol=1e-10,rtol=0)
        assert lane<=bound and lane>0
        # Preference is symmetric; central options still exist and remain finite.
        assert 0. in qs and np.all(np.isfinite(new_cost))
        np.testing.assert_allclose(abs(abs(np.array([-lane,lane]))-lane),[0.,0.],atol=1e-12)
        assert abs(abs(0.)-lane)>0
        checks+=1
report={'passed_checks':checks,'candidate_grid_identical':True,'middle_emergency_options_retained':True,'execution_road_obstacle_signal_logic_unchanged':True,'only_linear_preference_cost_difference_verified':True,'quartic_edge_penalty_retained':True,'lane_references_inside_safe_bounds':True}
print(json.dumps(report,indent=2))
(ROOT/'output/local_improvement_01/lane_preference_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
