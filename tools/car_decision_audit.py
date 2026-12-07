"""Exact-input policy replay: capture decision costs and camera near a failed event.
All simulator truth stays in this diagnostic tool. Submitted policy files are untouched.
"""
import argparse,ast,inspect,json,os,sys,textwrap
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'output/car_restart_20261207'
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--start',type=float,required=True);p.add_argument('--end',type=float,required=True);a=p.parse_args()
d=Path(a.run).resolve();assert d.is_relative_to(BASE)
r=json.loads((d/'result.json').read_text());source=BASE/r['variant'];sys.path[:0]=[str(source),str(ROOT/'env')]
import controller as m
from assignment3_sim import FinalDrivingEnv
method=m.RolloutMPCDriver._evaluate_trajectory_cost
tree=ast.parse(textwrap.dedent(inspect.getsource(method)))
class Capture(ast.NodeTransformer):
 def visit_AugAssign(self,node):
  if isinstance(node.target,ast.Name) and node.target.id=='cost_obs' and any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='sum' for n in ast.walk(node.value)):
   code="""if self._capture_cost:
    self._track_audit.append(dict(track_s=tr.s,track_q=tr.q,s0=s0_ob,v_s=tr.v_s,v_q=tr.v_q,width=tr.width,length=tr.length,cls=tr.cls_id,hits=tr.hits,missed=tr.missed,exist=tr.p_exist,x_ego=tr.x_ego,y_ego=tr.y_ego,tx=tr.tx,ty=tr.ty,ob_eff_hw=ob_eff_hw,conf=conf,min_s=np.minimum(gap_sf,gap_sr).min(axis=1).copy(),min_q=np.minimum(gap_qf,gap_qr).min(axis=1).copy(),hard_overlap=hard_ov.max(axis=1).copy(),sig_s=np.asarray(sig_s).ravel().copy(),sig_q=np.asarray(sig_q).ravel().copy()))"""
   return ast.parse(code).body+[node]
  return node
 def visit_Return(self,node):
  code="""if self._capture_cost:
   self._cost_audit=dict(q0=q0,b=b,hw=hw,road_hw=locals().get('road_hw',hw),curvature=eff_curv,kappa=kappa_signed,speed_mps=speed_mps,q_target=q_tgt.copy(),v_target=(v_tgt_mps*3.6).copy(),rollout_steer=steer0_deg.copy(),edge=edge_viol.max(axis=1).copy(),road=cost_road.copy(),grip=cost_grip.copy(),obstacle=cost_obs.copy(),blind=cost_blind.copy(),progress=cost_prog.copy(),visibility=np.broadcast_to(cost_vis,cost_road.shape).copy(),smooth=cost_smooth.copy(),q_prediction=q_arr.copy(),s_prediction=s_arr.copy(),heading_prediction=th_arr.copy())"""
  return ast.parse(code).body+[node]
tree=Capture().visit(tree);tree.body[0].body[0:0]=ast.parse('if self._capture_cost: self._track_audit=[]').body;ast.fix_missing_locations(tree);ns={};exec(compile(tree,'<read_only_decision_observer>','exec'),m.__dict__,ns);m.RolloutMPCDriver._evaluate_trajectory_cost=ns[method.__name__]
# Match the original paired-lockstep model warmup and reset sequence.
actions=np.load(d/'actions.npy',allow_pickle=False)
env=FinalDrivingEnv(max_steps=10000);rgb,info=env.reset(seed=r['seed'])
warm=m.AutonomousDriver(num_threads=1);warm.perception.process(np.zeros((180,320,3),dtype=np.uint8));del warm
drv=m.AutonomousDriver(num_threads=1);out=d/'decision_audit';out.mkdir(exist_ok=True);rows=[];max_error=0.
try:
 for frame in range(min(len(actions),int(a.end*50)+1)):
  current=frame*.02;capture=a.start<=current<=a.end and frame%10==0
  drv._capture_cost=capture;drv._track_audit=[]
  vs=env.vehicle_state();command=drv.step(rgb,float(vs['speed_kmh']),float(vs['steering_deg']))
  error=float(np.max(np.abs(np.asarray(command)-actions[frame])));max_error=max(max_error,error)
  assert error<1e-5,('Policy replay mismatch',frame,error)
  if capture:
   audit=getattr(drv,'_cost_audit',None)
   if audit:
    total=sum(audit[k] for k in ('road','grip','obstacle','blind','progress','visibility','smooth'));raw_best=int(np.argmin(total));mask=getattr(drv,'_model_feasible',None);best=int(np.argmin(np.where(mask,total,np.inf))) if mask is not None and np.any(mask) else (int(np.argmin(np.where(drv._model_overlap<=float(np.min(drv._model_overlap))+1e-9,total,np.inf))) if hasattr(drv,'_model_overlap') else raw_best);audit.update(best=best,raw_best=raw_best,model_feasible=mask,total=total)
   perc=drv._last_perc;car=env.car.hull;ca,sa=np.cos(car.angle),np.sin(car.angle);gt=[]
   for ob in env.scenario['obstacles']:
    dx,dy=ob['x']-car.position.x,ob['y']-car.position.y;x,y=dx*ca+dy*sa,-dx*sa+dy*ca
    if x*x+y*y<25**2:gt.append(dict(id=str(ob['id'])+':'+str(ob['generation']),type=ob['vehicle_type'],right=x,forward=y,width=ob['width'],length=ob['length'],yaw=float(ob['angle']-car.angle)))
   raw=[{k:getattr(z,k) for k in ('x_near','y_center','width','length','sin_beta','cos_beta','cls_id','score')} for z in perc.obstacles]
   ego_s,_,_=env.metrics.project(car.position);center,normal=env._geometry.pose(ego_s);normal=normal/np.linalg.norm(normal);forward=np.array([-sa,ca]);tangent=np.array([-normal[1],normal[0]]);gt_q=float(np.dot(np.asarray(car.position)-center,normal));gt_heading=float(np.arctan2(np.dot(forward,normal),np.dot(forward,tangent)))
   rows.append(dict(gt_ego_q=gt_q,gt_heading=gt_heading,nn_heading=perc.b0_nn,perception_curvature=perc.curvature,road_cov=perc.road_cov,near_cov=perc.near_road_cov,step=frame,time=current,progress=info['progress'],command=command,speed=vs['speed_kmh'],steering=vs['steering_deg'],target_q=drv.prev_target_q,yield_hold=drv.yield_hold_frames,yield_cooldown=drv.yield_cooldown,unstick=drv.unstick_frames,physical_width=getattr(perc,'physical_half_width_est',None),legacy_width=perc.half_width_est,poly=perc.poly_coeffs.copy(),q_nn=perc.q_ego_nn,decision=audit,tracks=drv._track_audit,raw=raw,gt=gt,true_half_width=env.half_width))
   if frame%50==0:
    import cv2
    cv2.imwrite(str(out/f'frame_{frame:05d}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
  rgb,_,term,trunc,info=env.step(command)
  if term or trunc:break
finally:env.close()
def encode(v):return v.tolist() if hasattr(v,'tolist') else float(v)
(out/'trace.json').write_text(json.dumps(dict(seed=r['seed'],variant=r['variant'],prefix_commands_exact=True,max_command_error=max_error,start=a.start,end=a.end,rows=rows),default=encode),encoding='utf-8')
print(json.dumps(dict(output=str(out),frames=len(rows),max_error=max_error)),flush=True)
