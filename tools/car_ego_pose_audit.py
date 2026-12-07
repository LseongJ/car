"""Development-only signed ego lateral estimate audit. Saved poses, no policy changes.
Exact applied-action replay labels at original observation step, never policy inputs.
"""
import bisect,csv,json,math,os,sys
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy'
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/local_improvement_01'
sys.path.insert(0,str(ROOT/'env'))
from assignment3_sim import FinalDrivingEnv
idx=json.loads((OUT/'generalization_01/observation_dataset_index.json').read_text())['cases']
idx=idx+[dict(seed=4006,run='20261206_230100_uncertainty_4006')]
rows=[];summary=[]
for case in idx:
 d=OUT/case['run'];result=json.loads((d/'result.json').read_text());native=Path(result['native_result_path']).parent
 observations=[]
 for line in (native/'participant.log').read_text(encoding='utf-8',errors='replace').splitlines():
  try:r=json.loads(line)
  except ValueError:continue
  if 'q_ego' in r and r.get('q_ego') is not None and r.get('time') is not None:observations.append(r)
 by_step={}
 for obs in observations:by_step.setdefault(int(obs['observation_step']),[]).append(obs)
 actions=np.load(d/'applied_actions.npy',allow_pickle=False)
 env=FinalDrivingEnv(max_steps=10000,render_camera=False);env.reset(seed=case['seed']);local=[]
 try:
  for frame in range(len(actions)+1):
   if frame:
    _,_,term,trunc,info=env.step(actions[frame-1])
   for obs in by_step.get(frame,[]):
    car=env.car.hull;angle=float(car.angle);position=np.array(car.position,dtype=float);forward=np.array([-math.sin(angle),math.cos(angle)]);camera=position+1.2*forward
    def project(point):
     s,_,_=env.metrics.project(point);center,normal=env._geometry.pose(s);normal=normal/np.linalg.norm(normal)
     return float(np.dot(point-center,normal))
    gt_hull,gt_camera=project(position),project(camera)
    a,b,c=obs['poly'];norm=math.hypot(1.,b);poly=-c/min(2.2,norm)+1.2*b/max(1.,norm)
    row=dict(seed=case['seed'],run=case['run'],time=frame*.02,time_gap=0.,gt_hull_q=gt_hull,gt_camera_q=gt_camera,nn_q=obs['q_ego'],poly_hull_q=poly,nn_hull_error=obs['q_ego']-gt_hull,nn_camera_error=obs['q_ego']-gt_camera,poly_hull_error=poly-gt_hull,half_width=env.half_width,physical_half_width=obs.get('physical_half_width'),curvature_poly=abs(2*a)/(norm**3),speed=obs['speed'],target_q=obs['target_q'])
    rows.append(row);local.append(row)
  for key in ['progress','lane_reward','collision_count','traffic_violations','elapsed']:
   assert abs(info[key]-result['metrics'][key])<1e-8,(case['seed'],key,info[key],result['metrics'][key])
 finally:env.close()
 if local:
  summary.append(dict(seed=case['seed'],run=case['run'],samples=len(local),nn_hull_mae=float(np.mean([abs(x['nn_hull_error']) for x in local])),nn_camera_mae=float(np.mean([abs(x['nn_camera_error']) for x in local])),poly_hull_mae=float(np.mean([abs(x['poly_hull_error']) for x in local])),nn_hull_p95=float(np.percentile([abs(x['nn_hull_error']) for x in local],95)),poly_hull_p95=float(np.percentile([abs(x['poly_hull_error']) for x in local],95))))
 print(json.dumps(summary[-1] if local else dict(seed=case['seed'],samples=0)),flush=True)
dest=ROOT/'output/car_restart_20261207/ego_pose_audit';dest.mkdir(exist_ok=True)
with (dest/'samples.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(dest/'summary.json').write_text(json.dumps(dict(cases=summary,matched_samples=len(rows),max_time_gap_seconds=0.,physics_metrics_exact=True,policy_changed=False,limitation='Development maps only; pose projection uses simulator centerline interpolation; not evidence of a closed-loop improvement.'),indent=2),encoding='utf-8')
