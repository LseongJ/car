"""Geometric invariants for CAR-C1, independent of simulator rewards."""
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
old=load('old_spine',ROOT/'output/local_improvement_01/candidates/CAR-F1/odom_spine.py')
new=load('new_spine',ROOT/'output/local_improvement_01/candidates/CAR-C1/odom_spine.py')
class Chart:
    _last_kappa_s=0.
    def __init__(self,k=0.,shift=0.,clamp=False):self.k=k;self.shift=shift;self.clamp=clamp
    def sq_to_ego_pose(self,s,q):
        if self.k:
            t=self.k*s;sn,cs=math.sin(t),math.cos(t)
            return (1-cs)/self.k+q*cs+self.shift,sn/self.k-q*sn,sn,cs
        return self.shift+q,s,0.,1.
    def ego_to_sq(self,x,y):
        x-=self.shift
        if self.k:
            s=math.atan2(self.k*y,1-self.k*x)/self.k
            q=(1-math.hypot(1-self.k*x,self.k*y))/self.k
        else:s,q=y,x
        return (min(5.,max(-5.,s)) if self.clamp else s),q

def track(module,chart,s=8.,q=1.4,vs=0.,vq=0.):
    x,y,tx,ty=chart.sq_to_ego_pose(s,q)
    d=SimpleNamespace(cls_id=1,width=2.,length=4.4,x_near=x,y_center=y-1.2)
    t=module.SpineTrack(d,s,q,0.,0);t.hits=20;t.v_s=vs;t.v_q=vq
    t.x_ego,t.y_ego,t.tx,t.ty=x,y,tx,ty
    return t
checks=0;old_errors=[]
for shift in [-2.,-.5,.5,2.]:
    before=Chart();after=Chart(shift=shift)
    a=track(old,before);b=track(new,before)
    xy=np.array([b.x_ego,b.y_ego])
    a.predict(0.,after)
    b.predict(0.,after,previous_spine=before,ego_motion=(0.,0.))
    np.testing.assert_allclose([b.x_ego,b.y_ego],xy,atol=1e-12)
    old_errors.append(float(np.linalg.norm(np.array([a.x_ego,a.y_ego])-xy)));checks+=1
for k in [-.12,-.05,0.,.05,.12]:
    for q in [-2.,0.,2.]:
        for vq in [-.3,0.,.3]:
            before=Chart(k);after=Chart(k,shift=.5)
            tr=track(new,before,s=4.,q=q,vs=1.6,vq=vq)
            ds,angle=.08,.015
            xp,yp,*_=before.sq_to_ego_pose(4.+1.6*.02,q+vq*.02)
            translation=np.array([ds*math.sin(angle/2),ds*math.cos(angle/2)])
            rotation=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
            expected=rotation@(np.array([xp,yp])-translation)
            tr.predict(4.,after,previous_spine=before,ego_motion=(ds,angle))
            np.testing.assert_allclose([tr.x_ego,tr.y_ego],expected,rtol=1e-12,atol=1e-12);checks+=1
for q in [-2.,0.,2.]:
    chart=Chart();a=track(old,chart,q=q,vs=1.6,vq=.2);b=track(new,chart,q=q,vs=1.6,vq=.2)
    a.predict(4.,chart);b.predict(4.,chart,previous_spine=chart,ego_motion=(.08,0.))
    np.testing.assert_allclose([a.x_ego,a.y_ego,a.s,a.q],[b.x_ego,b.y_ego,b.s,b.q],atol=1e-12);checks+=1
before=Chart();after=Chart(shift=1.,clamp=True);tr=track(new,before,s=12.)
for _ in range(10):
    tr.predict(0.,after,previous_spine=before,ego_motion=(0.,0.));before=after
    np.testing.assert_allclose([tr.x_ego,tr.y_ego],[1.4,12.],atol=1e-12);checks+=1
# LocalRoadSpine uses replacement arrays: a shallow old-chart snapshot must remain immutable.
from copy import copy
p=SimpleNamespace(poly_coeffs=np.zeros(3),road_cov=1.)
sp=new.LocalRoadSpine();sp.step(0.,0.,p);prior=copy(sp)
expected=prior.sq_to_ego_pose(8.,1.)
p.poly_coeffs=np.array([.01,.2,1.]);sp.step(4.,10.,p)
np.testing.assert_allclose(prior.sq_to_ego_pose(8.,1.),expected,atol=0.);checks+=1
report={'passed_checks':checks,'original_map_only_position_errors_m':old_errors,'candidate_map_only_error_m':0.,'station_velocity_arc_cases':45,'straight_equivalence':'passed','clamped_projection_position_memory':'passed','old_chart_snapshot':'passed'}
print(json.dumps(report,indent=2))
(ROOT/'output/local_improvement_01/cartesian_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
