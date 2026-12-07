"""Confirm a frozen candidate through its production stdin/stdout path."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/local_improvement_01'
variant='body_road_cost';source=OUT/'candidates/CAR-BR2'
hashes={f:hashlib.sha256((source/f).read_bytes()).hexdigest() for f in ['controller.py','odom_spine.py','perception.py','perspective_net.onnx']}
bundle=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
state={'candidate':'CAR-BR2','variant':variant,'bundle_id':bundle,'status':'running','completed':[],'development_order':[101,1001,527,1003,1001,101],'heldout_order':[1004,1009,1036,1067],'adoptable':False}
job=OUT/'confirmation_job.json'
def save():job.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
def safe(metrics):return bool(metrics['lap_finished'] and metrics['collision_count']==0 and metrics['traffic_violations']==0 and abs(metrics['lane_reward']-100.)<=1e-9)
try:
    for phase,seeds in [('development',state['development_order']),('heldout',state['heldout_order'])]:
        for seed in seeds:
            state.update(phase=phase,current_seed=seed);save()
            before=set(OUT.glob(f'20*_{variant}_{seed}/result.json'))
            cmd=[sys.executable,str(ROOT/'tools/native_benchmark.py'),'--variant',variant,'--seed',str(seed),'--production']
            process=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ))
            state['owned_runner_pid']=process.pid;save()
            try:code=process.wait(timeout=500)
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True)
                raise RuntimeError('Native test exceeded wall-clock guard; marked invalid, not a safety pass')
            created=set(OUT.glob(f'20*_{variant}_{seed}/result.json'))-before
            assert len(created)==1,(seed,created)
            result_path=created.pop();result=json.loads(result_path.read_text(encoding='utf-8'))
            manifest=json.loads((result_path.parent/'manifest.json').read_text(encoding='utf-8'))
            assert manifest['bundle_id']==bundle,'Candidate changed during confirmation'
            passed=code==0 and not result.get('error') and safe(result['metrics'])
            state['completed'].append({'phase':phase,'seed':seed,'run':result_path.parent.name,'passed':passed,'metrics':result['metrics'],'error':result.get('error')})
            if not passed:
                state.update(status='stopped_after_failed_gate',adoptable=False);save()
                print('CONFIRMATION_STOPPED',seed,json.dumps(result['metrics']),flush=True);sys.exit(0)
            save()
    gate=subprocess.run([sys.executable,str(ROOT/'tools/check_adoption.py'),'--variant',variant,'--bundle',bundle,'--heldout',*[str(x) for x in state['heldout_order']]],cwd=ROOT)
    assert gate.returncode==0
    report=json.loads((OUT/'adoption_gate.json').read_text(encoding='utf-8'))
    # Require at least one actual production-path success on each development map.
    assert {101,527,1001,1003}.issubset({r['seed'] for r in state['completed'] if r['phase']=='development' and r['passed']})
    state.update(status='complete',adoptable=bool(report['adoptable']));save()
    print('CONFIRMATION_COMPLETE',state['adoptable'],flush=True)
except BaseException as exc:
    if not isinstance(exc,SystemExit):state.update(status='error',error=str(exc));save()
    raise
