"""Same-frame idempotence and legacy API checks for CAR-D1."""
import base64
import importlib.util
import io
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'output/local_improvement_01/candidates/CAR-D1'))
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
old=load('baseline_policy',ROOT/'output/local_improvement_01/baseline/controller.py')
new=load('deduplicated_policy',ROOT/'output/local_improvement_01/candidates/CAR-D1/controller.py')
class Perception:
    def __init__(self):self._frame_idx=0;self.features=[]
    def process(self,rgb):self._frame_idx+=1;self.features.append(int(rgb[0,0,0]));return SimpleNamespace(obstacles=[])
class Tracker:
    def __init__(self):self.steps=0
    def step(self,*args):self.steps+=1;return []
    def clear_coasted(self):pass

def make(module):
    d=module.RolloutMPCDriver(Perception());d.tracker=Tracker();d.plan_calls=0
    def plan(*unused):d.plan_calls+=1;return (float(d.plan_calls+3),30.)
    d._plan_mpc=plan;d._update_traffic_light=lambda *unused:None
    return d

def state(d):return pickle.dumps({k:v for k,v in vars(d).items() if not callable(v)})
rgb=np.zeros((180,320,3),dtype=np.uint8)
d=make(new);reference=make(old);updates=0;previous=None;checks=0
for step in [0,0,1,1,None,None,1,0,0,2,2]:
    before=state(d)
    result=d.step(rgb,20.,0.,observation_step=step)
    duplicate=step is not None and step==previous
    if duplicate:
        assert state(d)==before
        np.testing.assert_array_equal(result,last)
    else:
        expected=reference.step(rgb,20.,0.)
        np.testing.assert_array_equal(result,expected);updates+=1
    assert d.perception._frame_idx==updates and d.tracker.steps==updates and d.plan_calls==updates
    last=result.copy();previous=step;checks+=1
assert updates==7
# Returned arrays must not expose the internal cache.
x=make(new);original=x.step(rgb,20.,0.,observation_step=0);expected=original.copy();original[0]=999.
np.testing.assert_array_equal(x.step(rgb,20.,0.,observation_step=0),expected);checks+=1
fresh=make(new);fresh.step(rgb,20.,0.,observation_step=0);assert fresh.plan_calls==1;checks+=1
# Common metadata reaches the real control interface; local debug metrics do not reach the driver.
class Spy:
    def step(self,rgb,speed,steer,observation_step=None):
        self.args=(speed,steer,observation_step);return [1.,2.]
spy=Spy();new._driver=spy
assert new.control(rgb,20.,0.,debug_metrics={'collision_count':999},observation_step=0)==[1.,2.]
assert spy.args==(20.,0.,0);checks+=1
packet={'rgb':base64.b64encode(rgb.tobytes()).decode(),'speed_kmh':20.,'steering_deg':0.,'step':0,'time':0.}
previous_stdin=sys.stdin
try:
    sys.stdin=io.StringIO(json.dumps(packet)+'\n');new.receive()
finally:sys.stdin=previous_stdin
assert len(new.latest)==5 and new.latest[4]==0;checks+=1
report={'passed_checks':checks,'packet_calls':11,'unique_driver_updates':updates,'duplicate_state_unchanged':True,'same_rgb_new_step_updates':True,'none_calls_match_original':True,'none_invalidates_cache':True,'decreasing_step_not_cached':True,'new_driver_cache_empty':True,'returned_command_cannot_mutate_cache':True,'control_and_receive_metadata_wiring':True}
print(json.dumps(report,indent=2))
(ROOT/'output/local_improvement_01/deduplicate_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
