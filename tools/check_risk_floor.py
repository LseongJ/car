"""Serialization, state invariance and risk monotonicity checks for the uncertainty-only candidate."""
import copy,hashlib,importlib.util,json,os,pickle,sys
from pathlib import Path
from types import SimpleNamespace
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/local_improvement_01';sys.path.insert(0,str(OUT/'candidates/CAR-BR2'))
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
old=load('risk_baseline',OUT/'candidates/CAR-BR2/controller.py');new=load('risk_candidate',OUT/'candidates/CAR-U1/controller.py');import odom_spine
model=json.loads((OUT/'risk_calibration_01/model.json').read_text());index=json.loads((OUT/'generalization_01/observation_dataset_index.json').read_text());checks=0;eligible=[]
def evaluate(tree,features):
    while 'value' not in tree:tree=tree['left'] if features[tree['feature']]<=tree['threshold'] else tree['right']
    return tree['value']
for case in index['cases']:
    r=json.loads((OUT/case['run']/'spine_error_labels.json').read_text())
    for z in r['rows']:
        c=z['risk_context']
        if c is None:continue
        tr=SimpleNamespace(hits=z['hits'],p_exist=z['exist'],y_center=z['s'],s=z['s'],cls_id=z['class'],missed=z['missed'],length=z['length'],width=z['width'],q=z['q'],Py=np.array([[z['Ps00'],0],[0,1]]),Pq=np.array([[z['Pq00'],0],[0,1]]))
        gated=z['hits']>=12 and z['exist']>=.75 and -12<=z['s']<=15
        f=[z['class'],min(8,z['missed']*.02),z['length'],z['width'],z['s'],min(8,abs(z['q']-c['q0'])),min(.14,c['curvature']),c['speed_mps'],min(4,z['Ps00']),min(4,z['Pq00'])]
        expected=evaluate(model['trees']['s'],f) if gated else 0.
        assert new._position_risk_floor(tr,c['curvature'],c['q0'],c['speed_mps'])==expected;checks+=1
        if gated and len(eligible)<20:eligible.append(z)
a,b=old.RolloutMPCDriver(None),new.RolloutMPCDriver(None);vel=np.array([3.5,12.,30.]);qs=np.repeat(np.linspace(-2.8,2.8,13),3);vt=np.tile(vel/3.6,13);perc=SimpleNamespace(confidence=1.,y_samples_cnt=8,poly_coeffs=np.array([-.03,-.15,-1.3]),physical_half_width_est=3.8)
traj=a._rollout_trajectories(1.2,.1,.1,2.1,-.08,.08,qs,vt)
def costs(d,tracks):return d._evaluate_trajectory_cost(perc,4.05,-.15,-.08,.08,2.6,8.,True,tracks,qs,vt,vel,*traj,q0=1.2,speed_mps=2.1)
np.testing.assert_array_equal(costs(a,[]),costs(b,[]));checks+=1
increased=0
for cls,w,l in [(0,.8,2.1),(1,2.,4.7),(2,2.38,6.91)]:
    det=SimpleNamespace(cls_id=cls,width=w,length=l,x_near=-4.4,y_center=2.6)
    tr=odom_spine.SpineTrack(det,4.68,-2.1,0.,0);tr.hits=100;tr.missed=92;tr.p_exist=.91;tr.Ps[0,0]=.2;tr.x_ego=-4.4;tr.y_ego=3.8
    before=pickle.dumps(tr.__dict__);base=costs(a,[tr]);candidate=costs(b,[tr]);assert np.all(candidate>=base-1e-8);increased+=bool(np.any(candidate>base+1e-7));assert pickle.dumps(tr.__dict__)==before;checks+=2
    tr.p_exist=.74;np.testing.assert_array_equal(costs(a,[tr]),costs(b,[tr]));checks+=1
assert increased==3
for f in ['odom_spine.py','perception.py','perspective_net.onnx']:assert (OUT/'candidates/CAR-U1'/f).read_bytes()==(OUT/'candidates/CAR-BR2'/f).read_bytes()
report={'checks':checks,'tree_inference_matches_calibration':True,'no_obstacle_cost_exact':True,'gated_out_cost_exact':True,'each_fixed_candidate_cost_never_decreases':True,'tracker_state_unchanged':True,'cost_increased_on3classes':increased,'non_controller_source_files_exact':True,'limitations':'These are model properties, not closed-loop safety evidence.'};(OUT/'risk_calibration_01/implementation_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
