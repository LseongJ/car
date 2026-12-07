"""Collect observer repeats on passed control maps; development data, never heldout."""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/local_improvement_01';D=OUT/'generalization_01'
original=json.loads((D/'job.json').read_text());seeds=[4011,4002,4024,4004,4000];assert all(next(r for r in original['completed'] if r['seed']==s)['passed'] for s in seeds)
state={'status':'running','purpose':'Development calibration controls previously examined; not prospective validation','source':'CAR-SAFE1-observe: original math unchanged','seeds':seeds,'completed':[]};path=D/'control_observations_job.json'
def save():path.write_text(json.dumps(state,indent=2),encoding='utf-8')
try:
    for seed in seeds:
        state.update(current_seed=seed);save();before=set(OUT.glob(f'20*_safe_observe_{seed}/result.json'))
        proc=subprocess.Popen([sys.executable,'-B',str(ROOT/'tools/native_benchmark.py'),'--variant','safe_observe','--seed',str(seed),'--record-geometry'],cwd=ROOT);state['owned_pid']=proc.pid;save()
        try:code=proc.wait(timeout=500)
        except subprocess.TimeoutExpired:
            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True);raise RuntimeError('Owned control-case test exceeded wall guard')
        created=set(OUT.glob(f'20*_safe_observe_{seed}/result.json'))-before;assert len(created)==1
        p=created.pop();r=json.loads(p.read_text());state['completed'].append({'seed':seed,'run':p.parent.name,'returncode':code,'error':r.get('error'),'metrics':r['metrics']});save();print('CONTROL_CASE',seed,json.dumps(r['metrics']),flush=True)
    state.update(status='complete',owned_pid=None,current_seed=None);save()
except BaseException as exc:state.update(status='error',error=str(exc));save();raise
