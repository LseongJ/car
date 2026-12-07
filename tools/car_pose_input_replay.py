"""Replay exact saved native camera inputs through perception only, for pose labels.
GT never enters perception/policy. Validates logged NN output and final physics metrics.
"""
import argparse,json,os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OLD=ROOT/'output/local_improvement_01';DEST=ROOT/'output/car_restart_20261207/pose_input_replay'
def child(run):
 for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
 os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy';os.environ['PYTHONDONTWRITEBYTECODE']='1'
 import math,numpy as np
 d=OLD/run;r=json.loads((d/'result.json').read_text(encoding='utf-8-sig'));manifest=json.loads((d/'manifest.json').read_text(encoding='utf-8-sig'));source=Path(manifest['source']).parent
 sys.path[:0]=[str(source),str(ROOT/'env')]
 from perception import PerspectivePerception
 from assignment3_sim import FinalDrivingEnv
 actions=np.load(d/'applied_actions.npy',allow_pickle=False);controls=[json.loads(v) for v in (d/'control_trace.jsonl').read_text(encoding='utf-8-sig').splitlines()]
 logged=[]
 for line in (Path(r['native_result_path']).parent/'participant.log').read_text(encoding='utf-8',errors='replace').splitlines():
  try:z=json.loads(line)
  except ValueError:continue
  if 'observation_step'in z:logged.append(z)
 model=PerspectivePerception(source/'perspective_net.onnx',num_threads=1);env=FinalDrivingEnv(max_steps=10000);rgb,info=env.reset(seed=r['seed']);index=count=li=0;rows=[];max_nn=max_poly=0.
 try:
  for frame in range(len(actions)+1):
   while index<len(controls) and controls[index]['step']==frame:
    perc=model.process(rgb);index+=1;count+=1
    if count%10:continue
    assert li<len(logged);log=logged[li];li+=1;assert log['observation_step']==frame,(run,frame,log['observation_step'])
    ne=abs(perc.q_ego_nn-log['q_ego']);pe=float(np.max(abs(np.asarray(perc.poly_coeffs)-log['poly'])));max_nn=max(max_nn,ne);max_poly=max(max_poly,pe);assert ne<1e-4 and pe<1e-4,(run,frame,ne,pe)
    car=env.car.hull;position=np.asarray(car.position);angle=float(car.angle);forward=np.array([-math.sin(angle),math.cos(angle)]);normal_pos=[]
    def gt(point):
     arc,_,_=env.metrics.project(point);center,normal=env._geometry.pose(arc);normal=normal/np.linalg.norm(normal);tangent=np.array([-normal[1],normal[0]]);return float(np.dot(point-center,normal)),float(np.arctan2(np.dot(forward,normal),np.dot(forward,tangent)))
    q,h=gt(position);qc,hc=gt(position+1.2*forward);a,b,c=map(float,perc.poly_coeffs);nnw=min(1.,max(0.,(perc.curvature-.032)/.055)) if perc.road_cov>=.045 else 0.;hn=-math.atan(float(np.clip(perc.b0_nn,-2.,2.)));hp=-math.atan(b);he=-math.atan((1-.55*nnw)*b+.55*nnw*float(np.clip(perc.b0_nn,-2.,2.)))
    rows.append(dict(seed=r['seed'],run=run,step=frame,q_gt=q,heading_gt=h,camera_q_gt=qc,camera_heading_gt=hc,q_nn=perc.q_ego_nn,heading_nn=hn,heading_poly=hp,heading_existing=he,curvature=perc.curvature,kappa=2*a/(1+b*b)**1.5,road_cov=perc.road_cov,near_cov=perc.near_road_cov,legacy_width=perc.half_width_est,physical_width=getattr(perc,'physical_half_width_est',None),poly=[a,b,c],speed=env.vehicle_state()['speed_kmh'],on_road=not info.get('lane_departure',False)))
   if frame==len(actions):break
   rgb,_,term,trunc,info=env.step(actions[frame])
  assert index==len(controls)
  for k in ['progress','lane_reward','collision_count','traffic_violations','elapsed']:assert abs(info[k]-r['metrics'][k])<1e-8,(run,k)
 finally:env.close()
 out=DEST/run;out.mkdir(parents=True,exist_ok=True);(out/'rows.json').write_text(json.dumps(rows),encoding='utf-8');summary=dict(seed=r['seed'],run=run,samples=len(rows),max_nn_error=max_nn,max_poly_error=max_poly,physics_exact=True);(out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print('__RESULT__'+json.dumps(summary),flush=True)
def trial(run):
 p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--child',run],cwd=ROOT,env=dict(os.environ,PYTHONHASHSEED='0',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1'),capture_output=True,text=True,encoding='utf-8',errors='replace')
 for line in reversed(p.stdout.splitlines()):
  if line.startswith('__RESULT__'):return json.loads(line[10:])
 return dict(run=run,error=dict(code=p.returncode,stderr=p.stderr[-2000:],stdout=p.stdout[-500:]))
def main():
 p=argparse.ArgumentParser();p.add_argument('--child');p.add_argument('--jobs',type=int,default=3);a=p.parse_args()
 if a.child:return child(a.child)
 DEST.mkdir(exist_ok=True);cases=json.loads((OLD/'generalization_01/observation_dataset_index.json').read_text(encoding='utf-8-sig'))['cases'];rows=[]
 with ThreadPoolExecutor(max_workers=a.jobs) as pool:
  jobs=[pool.submit(trial,c['run']) for c in cases]
  for f in as_completed(jobs):
   z=f.result();rows.append(z);(DEST/'index.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');print(json.dumps(z),flush=True)
if __name__=='__main__':main()
