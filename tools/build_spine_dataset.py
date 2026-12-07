"""Build identity-aware same-policy spine labels on the fixed development cases."""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/local_improvement_01';D=OUT/'generalization_01'
index=json.loads((D/'observation_dataset_index.json').read_text());state={'status':'running','role':'Development8maps only; same-policy road chart/identity-aware labels','completed':[]};path=D/'spine_label_job.json'
def save():path.write_text(json.dumps(state,indent=2),encoding='utf-8')
try:
    for case in index['cases']:
        run=case['run'];dest=OUT/run/'spine_error_labels.json';state['current_seed']=case['seed'];save()
        if not dest.exists():
            proc=subprocess.Popen([sys.executable,'-B',str(ROOT/'tools/label_spine_errors.py'),str(OUT/run)],cwd=ROOT);state['owned_pid']=proc.pid;save()
            try:code=proc.wait(timeout=500)
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True);raise RuntimeError('Owned label replay exceeded wall guard')
            assert code==0,(run,code)
        r=json.loads(dest.read_text());assert r['native_commands_exact'] and r['physics_metrics_exact'];state['completed'].append({'seed':case['seed'],'run':run,'max_command_error':r['max_command_error'],'summary':r['summary']});save()
    state.update(status='complete',current_seed=None,owned_pid=None);save()
except BaseException as exc:state.update(status='error',error=str(exc));save();raise
