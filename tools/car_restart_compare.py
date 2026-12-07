"""Paired car-only lockstep assessment. Fresh process per map and policy; max200simsec.
Simulator truth is used only in development metrics. No source policy is modified.
"""
import argparse,csv,hashlib,json,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output/car_restart_20261207'
def child(a):
 for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
 os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy'
 import numpy as np
 folder=BASE/a.variant
 sys.path[:0]=[str(folder),str(ROOT/'env')]
 from assignment3_sim import FinalDrivingEnv
 from controller import AutonomousDriver
 env=FinalDrivingEnv(max_steps=10000)
 actions=[];events=[];times=[];info={};old=(0,False)
 try:
  rgb,info=env.reset(seed=a.seed)
  drv=AutonomousDriver(num_threads=1)
  drv.perception.process(np.zeros((180,320,3),dtype=np.uint8))
  drv=AutonomousDriver(num_threads=1)
  for step in range(10000):
   vs=env.vehicle_state();t=time.perf_counter()
   action=drv.step(rgb,float(vs['speed_kmh']),float(vs['steering_deg']))
   times.append((time.perf_counter()-t)*1000);actions.append(list(action))
   rgb,_,term,trunc,info=env.step(action)
   current=(info.get('collision_count',0),info.get('lane_departure',False))
   if current!=old:events.append(dict(step=step+1,command=list(action),metrics=dict(info)))
   old=current
   if term or trunc:break
  result=dict(variant=a.variant,seed=a.seed,weather=env.scenario.get('weather'),road_width=env.half_width*2,mode='fresh_process_lockstep',max_sim_seconds=200,step_ms_mean=float(np.mean(times)),step_ms_p95=float(np.percentile(times,95)),metrics=info)
 finally:env.close()
 out=BASE/a.tag/a.variant/f'seed{a.seed}';out.mkdir(parents=True,exist_ok=True)
 (out/'result.json').write_text(json.dumps(result,indent=2,default=float),encoding='utf-8')
 (out/'events.json').write_text(json.dumps(events,indent=2,default=float),encoding='utf-8')
 np.save(out/'actions.npy',np.asarray(actions,dtype=np.float64),allow_pickle=False)
 print('__RESULT__'+json.dumps(result,default=float),flush=True)
def trial(variant,seed,tag):
 env=dict(os.environ,PYTHONHASHSEED='0',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
 p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--child','--variant',variant,'--seed',str(seed),'--tag',tag],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
 for line in reversed(p.stdout.splitlines()):
  if line.startswith('__RESULT__'):return json.loads(line[len('__RESULT__'):])
 return dict(variant=variant,seed=seed,error=dict(returncode=p.returncode,stderr=p.stderr[-3000:],stdout=p.stdout[-1000:]))
def main():
 p=argparse.ArgumentParser();p.add_argument('--child',action='store_true');p.add_argument('--variant',choices=['github_original','local_before','road_only','tracking_only','consistent_road','grid_shape','grid_risk','grid_domain','grid_domain_safe','grid_fused','grid_scaled','grid_margin','grid_frenet','grid_exec','grid_coherent','grid_pose','grid_pose_frenet','grid_pose_margin','grid_pose_full','grid_align_q','grid_align_pose','align_stop','align_guard','align_brake','align_yield','pose_edge','pose_edge_margin']);p.add_argument('--seed',type=int);p.add_argument('--seeds',nargs='+',type=int,default=[527,1003,4006,4005,4003,4011,4002,4024]);p.add_argument('--jobs',type=int,default=4);p.add_argument('--variants',nargs='+',default=['github_original','local_before'],choices=['github_original','local_before','road_only','tracking_only','consistent_road','grid_shape','grid_risk','grid_domain','grid_domain_safe','grid_fused','grid_scaled','grid_margin','grid_frenet','grid_exec','grid_coherent','grid_pose','grid_pose_frenet','grid_pose_margin','grid_pose_full','grid_align_q','grid_align_pose','align_stop','align_guard','align_brake','align_yield','pose_edge','pose_edge_margin']);p.add_argument('--tag',default='paired_lockstep');a=p.parse_args()
 if a.child:return child(a)
 out=BASE/a.tag;out.mkdir(exist_ok=True)
 manifest={variant:{f:hashlib.sha256((BASE/variant/f).read_bytes()).hexdigest() for f in ['controller.py','perception.py','odom_spine.py','perspective_net.onnx']} for variant in a.variants}
 (out/'manifest.json').write_text(json.dumps(dict(seeds=a.seeds,jobs=a.jobs,hashes=manifest,cap_seconds=200),indent=2),encoding='utf-8')
 rows=[]
 with ThreadPoolExecutor(max_workers=a.jobs) as pool:
  jobs=[pool.submit(trial,variant,seed,a.tag) for seed in a.seeds for variant in a.variants]
  for f in as_completed(jobs):
   row=f.result();rows.append(row)
   (out/'results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
   m=row.get('metrics',{});print(json.dumps(dict(variant=row['variant'],seed=row['seed'],finished=m.get('lap_finished'),time=m.get('lap_time'),progress=m.get('progress'),lane=m.get('lane_reward'),hits=m.get('collision_count'),red=m.get('traffic_violations'),error=row.get('error'))),flush=True)
 fields=['variant','seed','finished','elapsed','progress','lane_reward','collision_count','traffic_violations','termination_reason']
 with (out/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as stream:
  w=csv.DictWriter(stream,fieldnames=fields);w.writeheader()
  for row in sorted(rows,key=lambda x:(x['seed'],x['variant'])):
   m=row.get('metrics',{});w.writerow(dict(variant=row['variant'],seed=row['seed'],finished=m.get('lap_finished'),**{k:m.get(k) for k in fields[3:]}))
if __name__=='__main__':main()
