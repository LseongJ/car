"""Same-image, same-action shadow tracker audit. Candidate commands never affect physics."""
import argparse,importlib.util,json,math,os,sys
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import onnxruntime
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--target',required=True);a=p.parse_args();d=Path(a.run).resolve();assert d.is_relative_to(ROOT/'output')
r=json.loads((d/'result.json').read_text());manifest=json.loads((d/'manifest.json').read_text());source=Path(manifest['source']);sys.path.insert(0,str(source.parent))
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
m=load('audit_native',source);v=load('audit_v1',ROOT/'output/local_improvement_01/candidates/CAR-V1/odom_spine.py')
sys.path.insert(0,str(ROOT/'env'));from assignment3_sim import FinalDrivingEnv
native=m.AutonomousDriver();candidate=v.OdomSpineTracker();records=[json.loads(l) for l in (d/'control_trace.jsonl').read_text().splitlines()];actions=np.load(d/'applied_actions.npy');index=0;max_error=0.;rows=[];calls=0
env=FinalDrivingEnv(max_steps=10000);rgb,_=env.reset(seed=r['seed'])
def consume(frame,rgb):
    global index,max_error,calls
    while index<len(records) and records[index]['step']==frame:
        state=env.vehicle_state();speed=round(float(state['speed_kmh']),3);steer=round(float(state['steering_deg']),3)
        command=native.step(rgb,speed,steer);error=float(np.max(abs(np.asarray(command)-records[index]['command'])));max_error=max(max_error,error);assert error<1e-5,('Native policy input replay diverged',frame,error)
        perc=native._last_perc;candidate.step(perc.obstacles,max(0.,speed)/3.6,steer,perc);calls+=1
        if calls%10==0:
            ob=next((o for o in env.scenario['obstacles'] if str(o['id'])+':'+str(o['generation'])==a.target),None)
            if ob is not None:
                e=env.car.hull;ca,sa=math.cos(e.angle),math.sin(e.angle);dx,dy=ob['x']-e.position.x,ob['y']-e.position.y;x,y=dx*ca+dy*sa,-dx*sa+dy*ca
                if math.hypot(x,y)<=22:
                    row={'step':frame,'time':frame*.02,'actual_x':x,'actual_y':y,'actual_size':[ob['width'],ob['length']]}
                    for label,tracks in [('baseline',native.tracker.tracks),('candidate',candidate.tracks)]:
                        eligible=[t for t in tracks if t.hits>=5];tr=min(eligible,key=lambda t:math.hypot(t.x_ego-x,t.y_ego-y)) if eligible else None
                        row[label]=None if tr is None else {'x':tr.x_ego,'y':tr.y_ego,'dx':tr.x_ego-x,'dy':tr.y_ego-y,'error_m':math.hypot(tr.x_ego-x,tr.y_ego-y),'missed':tr.missed,'hits':tr.hits,'class':tr.cls_id,'width':tr.width,'length':tr.length,'ambiguous':math.hypot(tr.x_ego-x,tr.y_ego-y)>5.}
                    raw=min(perc.obstacles,key=lambda z:math.hypot(z.x_near-x,z.y_center+1.2-y)) if perc.obstacles else None
                    row['raw']=None if raw is None else {'error_m':math.hypot(raw.x_near-x,raw.y_center+1.2-y),'score':raw.score,'visibility_proxy':v._projected_footprint_visibility(raw,raw.width,raw.length)}
                    rows.append(row)
        index+=1
try:
    consume(0,rgb)
    for frame,cmd in enumerate(actions,1):
        rgb,_,term,trunc,info=env.step(cmd);consume(frame,rgb)
        if term or trunc:break
finally:env.close()
assert index==len(records),(index,len(records))
for key in ['progress','lane_reward','collision_count','traffic_violations','elapsed','termination_reason']:
    expected=r['metrics'][key];actual=info[key];assert (abs(actual-expected)<1e-8 if isinstance(expected,(int,float)) else actual==expected),(key,actual,expected)
summary=[]
for phase in ['all_near','seen','blind']:
    pair=[z for z in rows if z['baseline'] and z['candidate'] and not z['baseline']['ambiguous'] and not z['candidate']['ambiguous'] and (phase=='all_near' or (phase=='seen' and z['baseline']['missed']==0) or (phase=='blind' and z['baseline']['missed']>0))]
    for label in ['baseline','candidate']:
        errors=[z[label]['error_m'] for z in pair]
        if errors:summary.append({'phase':phase,'tracker':label,'paired_samples':len(errors),'error_p50_p90_max':np.percentile(errors,[50,90,100]).tolist()})
report={'seed':r['seed'],'target':a.target,'native_input_commands_reproduced':True,'max_native_command_error':max_error,'physics_metrics_reproduced':True,'candidate':'CAR-V1','candidate_commands_applied':False,'summary':summary,'rows':rows,'limitations':['Recorded actions and identical original perception outputs; not closed-loop candidate performance.','Nearest-track associations over5m flagged; paired summary excludes either ambiguous/missing association, so censored tails and missing-track rates must also be inspected.','Samples within a map are correlated.']}
(d/'visibility_shadow.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({k:report[k] for k in ['seed','target','max_native_command_error','summary']},indent=2))
