"""Instrument the original asynchronous runner without modifying env/ or policy inputs."""
import argparse
from datetime import datetime
import hashlib
import json
import os
import shutil
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--variant',choices=['baseline','footprint','diagnostic','cartesian','prediction','deduplicated','body','body_road','body_lane','body_road_lane','body_road_cost','response','safe_observe','uncertainty'],required=True)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--max-steps',type=int,default=10000)
p.add_argument('--production',action='store_true')
p.add_argument('--record-geometry',action='store_true')
a=p.parse_args()
os.chdir(ROOT)
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['TEMP']=os.environ['TMP']=str(ROOT/'.venv/.tmp')
os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy'
sys.path.insert(0,str(ROOT/'env'))
import local_controller
import local

out=ROOT/'output/local_improvement_01'/f'{datetime.now():%Y%m%d_%H%M%S}_{a.variant}_{a.seed}'
out.mkdir(parents=True)
source=ROOT/({'baseline':'output/local_improvement_01/baseline/controller.py','footprint':'output/local_improvement_01/candidates/CAR-F1/controller.py','diagnostic':'output/local_improvement_01/candidates/CAR-F1-diagnostic/controller.py','cartesian':'output/local_improvement_01/candidates/CAR-C1/controller.py','prediction':'output/local_improvement_01/candidates/CAR-P1/controller.py','deduplicated':'output/local_improvement_01/candidates/CAR-D1/controller.py','body':'output/local_improvement_01/candidates/CAR-B1/controller.py','body_road':'output/local_improvement_01/candidates/CAR-BR1/controller.py','body_lane':'output/local_improvement_01/candidates/CAR-BL1/controller.py','body_road_lane':'output/local_improvement_01/candidates/CAR-BRL1/controller.py','body_road_cost':'output/local_improvement_01/candidates/CAR-BR2/controller.py','response':'output/local_improvement_01/candidates/CAR-R1/controller.py','safe_observe':'output/local_improvement_01/candidates/CAR-SAFE1-observe/controller.py','uncertainty':'output/local_improvement_01/candidates/CAR-U1/controller.py'}[a.variant])
tracked=json.loads((ROOT/'output/local_improvement_01/baseline_sha256.json').read_text())
protected=[f for f in tracked if f.startswith('env/') or f=='launch.py']
assert all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==tracked[f] for f in protected)
manifest={'variant':a.variant,'seed':a.seed,'python':sys.executable,'source':str(source),'mode':'native_async_50hz','max_sim_seconds':a.max_steps*.02,'hashes':{f:hashlib.sha256((source.parent/f).read_bytes()).hexdigest() for f in ['controller.py','odom_spine.py','perception.py','perspective_net.onnx']}}
bundle_id=hashlib.sha256(json.dumps(manifest['hashes'],sort_keys=True).encode()).hexdigest()
manifest['bundle_id']=bundle_id
manifest['geometry_recording']=a.record_geometry
manifest['test_role']='full_native' if a.max_steps==10000 else 'protocol_smoke'
manifest['controller_transport']='production' if a.production else 'instrumented'
snapshot=ROOT/'output/local_improvement_01/source_archive'/bundle_id
snapshot.mkdir(parents=True,exist_ok=True)
for f in manifest['hashes']:
    target=snapshot/f
    if not target.exists():shutil.copy2(source.parent/f,target)
    assert hashlib.sha256(target.read_bytes()).hexdigest()==manifest['hashes'][f]
manifest['source_snapshot']=str(snapshot)
manifest['instrumentation_hashes']={str(f):hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in [Path('tools/controller_probe.py'),Path('tools/native_benchmark.py')]}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
os.environ['CAR_PROBE_RECORD']=str(out/'control_trace.jsonl')
actions=[]
trace=(out/'trace.jsonl').open('w',encoding='utf-8')
original_publish=local_controller.LocalController.publish
original_close=local_controller.LocalController.close
previous_events=None

def publish(self,rgb,step,vehicle,debug_metrics=None):
    global previous_events
    original_publish(self,rgb,step,vehicle,debug_metrics)
    if debug_metrics is not None:
        events=(debug_metrics.get('collision_count'),debug_metrics.get('traffic_violations'))
        if step%50==0 or (previous_events is not None and events!=previous_events):
            trace.write(json.dumps({'step':step,'vehicle':vehicle,'command':self.last,'metrics':debug_metrics},default=float)+'\n')
            trace.flush()
        previous_events=events

def close(self):
    (out/'protocol.json').write_text(json.dumps({'responses':self.responses,'sender_dropped_frames':self.dropped_frames,'error':self.error},indent=2),encoding='utf-8')
    return original_close(self)

local_controller.LocalController.publish=publish
local_controller.LocalController.close=close
if a.variant=='diagnostic' or a.record_geometry:
    import assignment3_sim
    original_step=assignment3_sim.FinalDrivingEnv.step
    def observed_step(self,action):
        actions.append(list(action))
        result=original_step(self,action)
        fresh=self.metrics.events[getattr(self,'_diagnostic_event_count',0):]
        self._diagnostic_event_count=len(self.metrics.events)
        if fresh or self.step_count%50==0:
            car=self.car.hull
            record={'time':self.step_count*.02,'half_width':self.half_width,'progress':self.metrics.progress,'events':fresh,'ego':{'x':float(car.position.x),'y':float(car.position.y),'angle':float(car.angle)},'objects':[{k:o.get(k) for k in ('id','generation','vehicle_type','width','length','x','y','angle')} for o in self.scenario['obstacles']]}
            with (out/'event_geometry.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(record,default=float)+'\n')
        return result
    assignment3_sim.FinalDrivingEnv.step=observed_step
if not (a.variant=='diagnostic' or a.record_geometry):
    import assignment3_sim
    original_step=assignment3_sim.FinalDrivingEnv.step
    def recorded_step(self,action):
        actions.append(list(action))
        return original_step(self,action)
    assignment3_sim.FinalDrivingEnv.step=recorded_step
before=set((ROOT/'output').glob('*/result.json'))
cmd=[sys.executable,'-u',str(ROOT/'tools/controller_probe.py'),'--source',str(source)]
if a.variant=='deduplicated':cmd+=['--deduplicate-step']
if a.production:cmd=[sys.executable,'-u',str(source)]
sys.argv=['env/local.py','--headless','--seed',str(a.seed),'--max-steps',str(a.max_steps),'--',*cmd]
try:
    local.main()
finally:
    trace.close()
    if actions:
        import numpy as np
        np.save(out/"applied_actions.npy",np.asarray(actions,dtype=np.float64),allow_pickle=False)
    created=set((ROOT/'output').glob('*/result.json'))-before
    for path in created:
        result=json.loads(path.read_text(encoding='utf-8'))
        result['native_result_path']=str(path)
        result['comparison_variant']=a.variant
        metrics=result.get('metrics',{})
        result['capped_200']=metrics.get('termination_reason')=='time_limit' and metrics.get('elapsed',0)>=199.99
        (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('BENCHMARK',out,flush=True)
