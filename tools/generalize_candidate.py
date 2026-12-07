"""Prospective fixed-source native generalization suite. No policy updates or remote writes."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/local_improvement_01';D=OUT/'generalization_01'
plan=json.loads((D/'plan.json').read_text());state={'checkpoint':plan['checkpoint'],'bundle_id':plan['bundle_id'],'status':'running','completed':[],'plan':'plan.json','active_source_changed':False};job=D/'job.json'
def save():job.write_text(json.dumps(state,indent=2),encoding='utf-8')
try:
    for item in plan['runs']:
        seed=item['seed'];state.update(current_seed=seed);save();before=set(OUT.glob(f'20*_body_road_cost_{seed}/result.json'))
        proc=subprocess.Popen([sys.executable,'-B',str(ROOT/'tools/native_benchmark.py'),'--variant','body_road_cost','--seed',str(seed),'--production','--record-geometry'],cwd=ROOT,env=dict(os.environ));state['owned_pid']=proc.pid;save()
        try:code=proc.wait(timeout=500)
        except subprocess.TimeoutExpired:
            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True)
            state['completed'].append({**item,'valid':False,'passed':False,'error':'Owned test exceeded500s wall guard'});save();continue
        created=set(OUT.glob(f'20*_body_road_cost_{seed}/result.json'))-before
        if len(created)!=1:
            state['completed'].append({**item,'valid':False,'passed':False,'error':f'Expected one result; received{len(created)};exit{code}'});save();continue
        path=created.pop();r=json.loads(path.read_text());m=r['metrics'];manifest=json.loads((path.parent/'manifest.json').read_text());assert manifest['bundle_id']==plan['bundle_id']
        valid=code==0 and not r.get('error');passed=valid and m['lap_finished'] and m['collision_count']==0 and m['traffic_violations']==0 and m['lane_reward']==100.
        row={**item,'run':path.parent.name,'valid':valid,'passed':bool(passed),'metrics':m,'error':r.get('error')};state['completed'].append(row);save();print('GENERALIZATION_RESULT',json.dumps(row),flush=True)
    state.update(status='complete',current_seed=None,owned_pid=None);state['passed_runs']=sum(r['passed'] for r in state['completed']);state['all_passed']=all(r['passed'] for r in state['completed']);save();print('GENERALIZATION_COMPLETE',state['passed_runs'],len(state['completed']),flush=True)
except BaseException as exc:
    state.update(status='error',error=str(exc));save();raise
