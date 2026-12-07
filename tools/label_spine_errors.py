"""Exact native input replay with identity-anchored GT labels in the policy's own road chart."""
import argparse,ast,inspect,importlib.util,json,math,os,sys,textwrap,weakref
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import onnxruntime
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--infer-production',action='store_true');a=p.parse_args();d=Path(a.run).resolve();assert d.is_relative_to(ROOT/'output')
r=json.loads((d/'result.json').read_text(encoding='utf-8'));manifest=json.loads((d/'manifest.json').read_text());source=Path(manifest['source']);sys.path.insert(0,str(source.parent))
sp=importlib.util.spec_from_file_location('label_native',source);m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m)
# Observer-only AST insertion. Original costs, states and returned commands are untouched.
method=m.RolloutMPCDriver._evaluate_trajectory_cost;lines,start=inspect.getsourcelines(method);tree=ast.parse(textwrap.dedent(''.join(lines)))
class Observe(ast.NodeTransformer):
    in_tracks=False
    def visit_For(self,node):
        if isinstance(node.target,ast.Name) and node.target.id=='tr':
            previous=self.in_tracks;self.in_tracks=True;node=self.generic_visit(node);self.in_tracks=previous
            node.body=ast.parse("self._risk_audit[id(tr)]={'included':False,'skip_line':None}").body+node.body
            return node
        return self.generic_visit(node)
    def visit_Continue(self,node):
        if self.in_tracks:return ast.parse(f"self._risk_audit[id(tr)]['skip_line']={start+node.lineno-1}").body+[node]
        return node
    def visit_AugAssign(self,node):
        if self.in_tracks and isinstance(node.target,ast.Name) and node.target.id=='cost_obs':
            marker="self._risk_audit[id(tr)].update(included=True,conf=float(conf),sig_s0=float(np.asarray(sig_s).ravel()[0]),sig_q0=float(np.asarray(sig_q).ravel()[0]),s0=float(s0_ob),min_gap_s=float(np.min(np.minimum(gap_sf,gap_sr))),min_gap_q=float(np.min(np.minimum(gap_qf,gap_qr))),max_overlap=float(np.max(hard_ov)))"
            return ast.parse(marker).body+[node]
        return node
modified=Observe().visit(tree);modified.body[0].body=ast.parse("self._risk_audit={}\nself._risk_context=dict(frame_idx=self.perception._frame_idx,q0=q0,curvature=eff_curv,kappa=kappa_signed,speed_mps=speed_mps,half_width=hw)").body+modified.body[0].body
ast.fix_missing_locations(modified);ns={};exec(compile(modified,'<offline_risk_observer>','exec'),m.__dict__,ns);m.RolloutMPCDriver._evaluate_trajectory_cost=ns[method.__name__]
sys.path.insert(0,str(ROOT/'env'));from assignment3_sim import FinalDrivingEnv
native=m.AutonomousDriver();actions=np.load(d/'applied_actions.npy')
if a.infer_production:
    assert manifest['controller_transport']=='production'
    records=[{'step':i,'command':cmd.tolist()} for i,cmd in enumerate(actions)]
else:
    records=[json.loads(l) for l in (d/'control_trace.jsonl').read_text().splitlines()]
index=0;max_error=0.;calls=0;rows=[];registry=weakref.WeakKeyDictionary();bindings={};next_id=0

def actor_id(ob):return str(ob['id'])+':'+str(ob['generation'])
def true_class(ob):
    name=ob['vehicle_type']
    return 0 if 'motorcycle' in name else (2 if any(k in name for k in ['truck','trailer','bus']) else 1)
env=FinalDrivingEnv(max_steps=10000);rgb,_=env.reset(seed=r['seed'])
def consume(frame,rgb):
    global index,max_error,calls,next_id
    while index<len(records) and records[index]['step']==frame:
        state=env.vehicle_state();speed=round(float(state['speed_kmh']),3);steer=round(float(state['steering_deg']),3)
        cmd=native.step(rgb,speed,steer);error=float(np.max(abs(np.asarray(cmd)-records[index]['command'])));max_error=max(max_error,error);assert error<1e-5,('Native commands differ',frame,error)
        calls+=1
        if calls%10==0:
            car=env.car.hull;ca,sa=math.cos(car.angle),math.sin(car.angle);objects=[]
            for ob in env.scenario['obstacles']:
                dx,dy=ob['x']-car.position.x,ob['y']-car.position.y;objects.append((dx*ca+dy*sa,-dx*sa+dy*ca,ob))
            byid={actor_id(o[2]):o for o in objects};pending=[]
            for tr in native.tracker.tracks:
                if tr not in registry:registry[tr]=next_id;next_id+=1
                tid=registry[tr];ordered=sorted(objects,key=lambda o:math.hypot(o[0]-tr.x_ego,o[1]-tr.y_ego));near=ordered[0];distance=math.hypot(near[0]-tr.x_ego,near[1]-tr.y_ego);gap=math.hypot(ordered[1][0]-tr.x_ego,ordered[1][1]-tr.y_ego)-distance
                if tid not in bindings and tr.hits>=5 and tr.missed==0 and distance<2. and gap>3. and tr.cls_id==true_class(near[2]):bindings[tid]={'actor':actor_id(near[2]),'anchor_step':frame,'identity_conflict':False}
                binding=bindings.get(tid)
                if binding and tr.missed==0 and distance<2. and gap>3. and actor_id(near[2])!=binding['actor']:binding['identity_conflict']=True
                context=getattr(native,'_risk_context',{})
                fresh=context.get('frame_idx')==native.perception._frame_idx
                risk=getattr(native,'_risk_audit',{}).get(id(tr)) if fresh else None
                row={'step':frame,'track_id':tid,'s':tr.s,'q':tr.q,'x':tr.x_ego,'y':tr.y_ego,'class':tr.cls_id,'length':tr.length,'width':tr.width,'missed':tr.missed,'hits':tr.hits,'exist':tr.p_exist,'Ps00':float(tr.Ps[0,0]),'Pq00':float(tr.Pq[0,0]),'nearest_actor':actor_id(near[2]),'nearest_distance':distance,'nearest_second_gap':gap,'binding':dict(binding) if binding else None,'risk':risk,'risk_context':context if fresh else None,'label_valid':False}
                if binding and binding['actor'] in byid:
                    x,y,ob=byid[binding['actor']];sg,qg=native.tracker.spine.ego_to_sq(x,y);row.update(actor=binding['actor'],true_s=sg,true_q=qg,error_s=tr.s-sg,error_q=tr.q-qg,error_x=tr.x_ego-x,error_y=tr.y_ego-y,error_cartesian=math.hypot(tr.x_ego-x,tr.y_ego-y),actual_x=x,actual_y=y,actual_type=ob['vehicle_type'],anchor_step=binding['anchor_step'],label_valid=not binding['identity_conflict'])
                pending.append(row)
            counts={}
            for row in pending:
                if row.get('actor'):counts[row['actor']]=counts.get(row['actor'],0)+1
            for row in pending:
                row['duplicate_actor_hypotheses']=counts.get(row.get('actor'),0)>1
                if row['duplicate_actor_hypotheses']:row['label_valid']=False
                rows.append(row)
        index+=1
try:
    if a.infer_production:
        initial=env.vehicle_state();native.step(rgb,round(float(initial['speed_kmh']),3),round(float(initial['steering_deg']),3))
    consume(0,rgb)
    for frame,cmd in enumerate(actions,1):
        rgb,_,term,trunc,info=env.step(cmd);consume(frame,rgb)
        if frame%1000==0:print('LABEL_PROGRESS',r['seed'],frame,flush=True)
        if term or trunc:break
finally:env.close()
assert index==len(records)
for key in ['progress','lane_reward','collision_count','traffic_violations','elapsed','termination_reason']:
    expected=r['metrics'][key];actual=info[key];assert (abs(actual-expected)<1e-8 if isinstance(expected,(int,float)) else actual==expected),(key,actual,expected)
valid=[z for z in rows if z['label_valid']];report={'seed':r['seed'],'run':d.name,'native_commands_exact':True,'max_command_error':max_error,'physics_metrics_exact':True,'coordinate_labels':'GT Cartesian center projected through same live policy spine; errors=estimated-true in s/q','identity_rule':'Weak object-key track IDs; visible unique<2m and second-gap>3m class-compatible anchor; generation-aware identity held through coasting; visible conflicts and duplicates flagged, never silently relabeled','rows':rows,'summary':{'rows':len(rows),'valid':len(valid),'unbound':sum(z['binding'] is None for z in rows),'conflicts':sum(z['binding'] is not None and z['binding']['identity_conflict'] for z in rows),'duplicates':sum(z['duplicate_actor_hypotheses'] for z in rows),'risk_included_valid':sum(bool(z['risk'] and z['risk']['included']) for z in valid)},'limitations':['Anchoring is conservative offline correspondence, not infallible ground-truth track identity.','Samples within a map/track are correlated.','No GT is given to policy; replay uses recorded commands and verifies every native output.']}
report['production_sequence_inferred']=a.infer_production
report['inference_assumption']='Two initial step0updates, then one update per physics frame; every applied command must match exactly; any mismatch aborts, never loosen tolerance.' if a.infer_production else None
(d/('spine_error_labels_production_inferred.json' if a.infer_production else 'spine_error_labels.json')).write_text(json.dumps(report,indent=2),encoding='utf-8');print('LABEL_COMPLETE',r['seed'],json.dumps(report['summary']),flush=True)
