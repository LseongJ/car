"""Sequential unchanged official50Hz runner for frozen personal-car candidates.
No simulator/controller instrumentation. Native stdout and original result are preserved.
"""
import argparse,datetime,hashlib,json,os,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output/car_restart_20261207'
def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--variants',nargs='+',default=['github_original','grid_pose_margin']);p.add_argument('--tag',required=True);a=p.parse_args()
 assert all((BASE/v/'controller.py').is_file() and (BASE/v).resolve().is_relative_to(BASE) for v in a.variants)
 out=BASE/a.tag;out.mkdir(exist_ok=True)
 manifest={v:{f:hashlib.sha256((BASE/v/f).read_bytes()).hexdigest() for f in ['controller.py','perception.py','odom_spine.py','perspective_net.onnx']} for v in a.variants}
 (out/'manifest.json').write_text(json.dumps(dict(mode='original_env_local_50Hz_sequential',seeds=a.seeds,variants=a.variants,max_sim_seconds=200,hashes=manifest),indent=2),encoding='utf-8')
 results=[]
 for seed in a.seeds:
  for variant in a.variants:
   cmd=[sys.executable,str(ROOT/'env/local.py'),'--headless','--max-steps','10000','--seed',str(seed),'--',sys.executable,'-u',str(BASE/variant/'controller.py')]
   start=datetime.datetime.now().astimezone().isoformat()
   process=subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
   (out/f'{variant}_seed{seed}.log').write_text(process.stdout,encoding='utf-8')
   paths=re.findall(r'로컬 결과:\s*(.+?result\.json)',process.stdout)
   record=dict(seed=seed,variant=variant,started_at=start,mode='original_env_local_50Hz_sequential',returncode=process.returncode)
   if paths:
    source=Path(paths[-1].strip());record.update(native_result_path=str(source),**json.loads(source.read_text(encoding='utf-8-sig')))
   else:record['error']='No official result path in stdout'
   results.append(record);(out/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
   m=record.get('metrics',{});print(json.dumps(dict(variant=variant,seed=seed,finished=m.get('lap_finished'),elapsed=m.get('elapsed'),lane=m.get('lane_reward'),hits=m.get('collision_count'),red=m.get('traffic_violations'),error=record.get('error'))),flush=True)
   if process.returncode:raise RuntimeError(f'Official native runner failed: {variant} {seed}')
if __name__=='__main__':main()
