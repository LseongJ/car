"""Frozen U1 gate: cause repeats, all prior maps, then untouched maps. Never promote here."""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/local_improvement_01';D=OUT/'risk_calibration_01';candidate=json.loads((OUT/'candidates/CAR-U1/checkpoint.json').read_text());fresh=json.loads((OUT/'generalization_01/future_validation_plan.json').read_text())
phases=[('cause_observer',[4006,4005,4003],False),('regression_production',[4006,4005,4003,4011,4002,4024,4004,4000,527,1003,101,1001,1004,1009,1036,1067],True),('fresh_production',[r['seed'] for r in fresh['cases']],True)]
state={'status':'running','candidate':'CAR-U1','bundle_id':candidate['bundle_id'],'phases':[{'name':name,'seeds':seeds,'production':production} for name,seeds,production in phases],'completed':[],'adoptable':False,'root_changed':False};path=D/'native_gate_job.json'
def save():path.write_text(json.dumps(state,indent=2),encoding='utf-8')
def safe(m):return m['lap_finished'] and m['collision_count']==0 and m['traffic_violations']==0 and m['lane_reward']==100.
try:
    for phase,seeds,production in phases:
        for seed in seeds:
            state.update(phase=phase,current_seed=seed);save();before=set(OUT.glob(f'20*_uncertainty_{seed}/result.json'));cmd=[sys.executable,'-B',str(ROOT/'tools/native_benchmark.py'),'--variant','uncertainty','--seed',str(seed),'--record-geometry']
            if production:cmd.append('--production')
            proc=subprocess.Popen(cmd,cwd=ROOT);state['owned_pid']=proc.pid;save()
            try:code=proc.wait(timeout=500)
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True);raise RuntimeError('Owned U1test exceeded wall guard')
            created=set(OUT.glob(f'20*_uncertainty_{seed}/result.json'))-before;assert len(created)==1;p=created.pop();r=json.loads(p.read_text());manifest=json.loads((p.parent/'manifest.json').read_text());assert manifest['bundle_id']==candidate['bundle_id']
            passed=code==0 and not r.get('error') and safe(r['metrics']);row={'phase':phase,'seed':seed,'run':p.parent.name,'passed':bool(passed),'error':r.get('error'),'metrics':r['metrics']};state['completed'].append(row);save();print('U1_RESULT',json.dumps(row),flush=True)
            if not passed and phase!='cause_observer':state.update(status='rejected_native_gate',current_seed=None,owned_pid=None);save();sys.exit(0)
        if phase=='cause_observer' and not all(r['passed'] for r in state['completed']):state.update(status='rejected_cause_group',current_seed=None,owned_pid=None);save();sys.exit(0)
    state.update(status='all_gates_passed',adoptable=True,current_seed=None,owned_pid=None);save();print('U1_ALL_GATES_PASSED',flush=True)
except BaseException as exc:
    if not isinstance(exc,SystemExit):state.update(status='error',error=str(exc));save()
    raise
