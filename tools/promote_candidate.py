"""Promote the frozen BR2 only after all native safety gates pass; no Git writes."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/local_improvement_01'
FILES=['controller.py','odom_spine.py','perception.py','perspective_net.onnx']
BUNDLE='0388846ae364bed448b5e1c2d81dc8cd7d8191d587c87bddae8b5b1ada3e2966'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
subprocess.run([sys.executable,str(ROOT/'tools/check_adoption.py'),'--variant','body_road_cost','--bundle',BUNDLE,'--heldout','1004','1009','1036','1067'],cwd=ROOT,check=True)
gate=read(OUT/'adoption_gate.json');job=read(OUT/'confirmation_job.json')
assert gate['adoptable'] is True and job['adoptable'] is True and job['status']=='complete'
assert gate['bundle_id']==job['bundle_id']==BUNDLE
heldout=job['heldout_order'];assert len(heldout)==len(set(heldout))==4 and not set(heldout)&{101,527,1001,1003}
assert all(sum(r['seed']==s for r in gate['runs'])>=n for s,n in {101:2,527:2,1001:2,1003:2,1004:1,1009:1,1036:1,1067:1}.items())
assert {r['run'] for r in job['completed']}.issubset({r['run'] for r in gate['runs']})
assert len(gate['runs'])>=12 and len(job['completed'])==10 and all(r['passed'] for r in job['completed'])
source=OUT/'candidates/CAR-BR2';hashes={f:digest(source/f) for f in FILES}
assert hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()==BUNDLE
for run in gate['runs']:
    d=OUT/run['run'];m=read(d/'manifest.json');r=read(d/'result.json');metric=r['metrics']
    assert m['seed']==r['seed']==run['seed']
    assert m['bundle_id']==BUNDLE and m['hashes']==hashes and m['mode']=='native_async_50hz'
    assert not r.get('error') and metric['lap_finished'] and metric['collision_count']==0 and metric['traffic_violations']==0 and metric['lane_reward']==100.
    for f in FILES:assert digest(Path(m['source_snapshot'])/f)==hashes[f]
for run in job['completed']:
    assert read(OUT/run['run']/'manifest.json')['controller_transport']=='production'
baseline=read(OUT/'baseline_sha256.json')
for f,h in baseline.items():
    if f not in FILES[:3]:assert digest(ROOT/f)==h,('Protected file changed',f)
for f in FILES[:3]:
    assert digest(ROOT/f) in (baseline[f],hashes[f]),('Unexpected active policy',f)
    ast.parse((source/f).read_text(encoding='utf-8'))
checkpoint=ROOT/'checkpoints/CAR-SAFE1';checkpoint.mkdir(exist_ok=True)
for f in FILES:
    destination=checkpoint/f
    if destination.exists():assert digest(destination)==hashes[f]
    else:shutil.copy2(source/f,destination)
for f in ['adoption_gate.json','confirmation_job.json','official_environment_check.json']:
    shutil.copy2(OUT/f,checkpoint/f)
expected={'launch.py','requirements.txt',*FILES,*[f for f in baseline if f.startswith('env/')]}
staging=checkpoint/'submission.checked.zip'
with zipfile.ZipFile(staging,'w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(expected):z.write(source/f if f in FILES[:3] else ROOT/f,f)
with zipfile.ZipFile(staging) as z:
    assert set(z.namelist())==expected and z.testzip() is None
    for f in expected:
        wanted=hashes[f] if f in FILES else baseline[f]
        assert hashlib.sha256(z.read(f)).hexdigest()==wanted
assert staging.stat().st_size<300*1024**2
previous={f:(ROOT/f).read_bytes() for f in FILES[:3]}
previous_zip=(ROOT/'submission.zip').read_bytes() if (ROOT/'submission.zip').exists() else None
try:
    for f in FILES[:3]:shutil.copy2(source/f,ROOT/f)
    assert {f:digest(ROOT/f) for f in FILES}==hashes
    shutil.copy2(staging,ROOT/'submission.zip')
    assert digest(ROOT/'submission.zip')==digest(staging)
except BaseException:
    for f,data in previous.items():(ROOT/f).write_bytes(data)
    if previous_zip is not None:(ROOT/'submission.zip').write_bytes(previous_zip)
    raise
report={'checkpoint':'CAR-SAFE1','origin_candidate':'CAR-BR2','status':'qualified on recorded finite validation set','bundle_id':BUNDLE,'hashes':hashes,'full_native_passes':len(gate['runs']),'production_passes':len(job['completed']),'unique_seeds':sorted(set(r['seed'] for r in gate['runs'])),'protected_files_unchanged':True,'zip_sha256':digest(ROOT/'submission.zip'),'zip_bytes':(ROOT/'submission.zip').stat().st_size,'remote_mutations':False,'limitations':'Finite maps and repetitions; not a guarantee for all future random maps.'}
(checkpoint/'checkpoint.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
for p in [ROOT/'WORK_STATE.json',OUT/'session_state.json']:
    state=read(p);state.update(active_policy='CAR-SAFE1',active_candidate='CAR-BR2',candidate_status='Qualified and promoted after finite strict native validation',policy_changed_files=FILES[:3],frozen_files=['env/','launch.py','requirements.txt','perspective_net.onnx'],active_task='Preserve qualified checkpoint; assess measured vehicle dynamics before further optimization',confirmation_status='complete',current_native_session=None,accepted_bundle_id=BUNDLE,accepted_evidence=str(checkpoint/'adoption_gate.json'))
    state['candidate_outcomes']['CAR-BR2']='Qualified: every recorded native test finished with collision0/red0/lane100'
    p.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
