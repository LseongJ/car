"""Strict per-run safety and completion gate; never averages away failures."""
import argparse
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/local_improvement_01'
p=argparse.ArgumentParser();p.add_argument('--variant',default='prediction');p.add_argument('--bundle',required=True);p.add_argument('--heldout',nargs='*',type=int,default=[]);a=p.parse_args()
dev=[1003,527,101,1001]
assert len(a.heldout)==len(set(a.heldout)),'Heldout seeds must be unique'
assert not set(a.heldout)&set(dev),'Heldout seeds must be disjoint from development'
requirements={s:2 for s in dev};requirements.update({s:1 for s in a.heldout})
runs=[];invalid=[]
for path in sorted(OUT.glob('20*/result.json')):
    manifest=json.loads((path.parent/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('variant')!=a.variant or manifest.get('bundle_id')!=a.bundle or manifest.get('test_role')!='full_native':continue
    result=json.loads(path.read_text(encoding='utf-8'));m=result['metrics']
    failed_safety=m['collision_count']!=0 or m['traffic_violations']!=0 or m['lane_reward']<m['progress']-1e-9
    if result.get('error'):
        invalid.append({'run':path.parent.name,'error':result['error'],'partial_safety_failure':failed_safety});continue
    passed=(m['lap_finished'] and m['collision_count']==0 and m['traffic_violations']==0 and abs(m['lane_reward']-100.)<=1e-9)
    runs.append({'run':path.parent.name,'seed':result['seed'],'passed':bool(passed),'metrics':m})
counts={str(s):sum(r['seed']==s for r in runs) for s in requirements}
missing={str(s):max(0,n-counts[str(s)]) for s,n in requirements.items() if counts[str(s)]<n}
failures=[r['run'] for r in runs if not r['passed']]
partial_failures=[r['run'] for r in invalid if r['partial_safety_failure']]
passed=not missing and not failures and not partial_failures and len(a.heldout)>=4
report={'variant':a.variant,'bundle_id':a.bundle,'adoptable':passed,'required_repeats':requirements,'valid_counts':counts,'missing':missing,'failures':failures,'partial_safety_failures':partial_failures,'invalid_runs':invalid,'runs':runs,'notes':['Safety/completion required for every full native run; no rounded percentages or averaged safety.','Development: two runs on each of four environments; additional four maps require at least one each.','Finite-map validation cannot guarantee safety on every future map.']}
(OUT/'adoption_gate.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='runs'},ensure_ascii=False,indent=2))
