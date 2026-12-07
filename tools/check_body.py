"""B1: preserve observed body size when its ground footprint is frame-clipped."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'output/local_improvement_01/candidates/CAR-B1'))
from perception import ObstacleBox

def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
old=load('old_body_spine',ROOT/'output/local_improvement_01/baseline/odom_spine.py')
new=load('new_body_spine',ROOT/'output/local_improvement_01/candidates/CAR-B1/odom_spine.py')

def det(y=8.,x=0.,width=2.2,length=6.,cls=2,sb=0.,cb=1.):
    return ObstacleBox(y_near=y-length/2,y_far=y+length/2,q_min=x-width/2,q_max=x+width/2,q_center=x,width=width,area_px=100,x_near=x,cls_id=cls,score=.95,length=length,y_center=y,sin_beta=sb,cos_beta=cb)

def setup(module,initial,y=8.):
    sp=module.LocalRoadSpine();sp.step(0.,0.,SimpleNamespace(poly_coeffs=np.zeros(3),road_cov=1.))
    tr=module.SpineTrack(initial,y+1.2,initial.q_center,0.,0);tr.hits=20
    return sp,tr
checks=0
assert new._shape_frame_clipped(det(),2.5,12.);checks+=1
assert not new._shape_frame_clipped(det(y=20.),2.5,12.);checks+=1
for x in [-20.,20.]:assert new._shape_frame_clipped(det(y=10.,x=x),2.5,12.);checks+=1
assert new._shape_frame_clipped(det(y=-3.),2.5,12.);checks+=1
assert new._shape_frame_clipped(det(y=20.,sb=0.,cb=0.),2.5,12.);checks+=1
# Old size must be used: the shrunken raw box alone would fit the image.
assert not new._shape_frame_clipped(det(),2.2,6.)
assert new._shape_frame_clipped(det(),2.5,12.);checks+=1
initial=det(width=2.5,length=12.)
so,to=setup(old,initial);sn,tn=setup(new,initial)
for i in range(100):
    to.update(det(),9.2,0.,so,0.,i+1);tn.update(det(),9.2,0.,sn,0.,i+1)
assert tn.length==12. and tn.width==2.5 and to.length<6.1;checks+=1
for name in ['s','q','v_s','v_q','hits','missed','p_exist']:
    np.testing.assert_allclose(getattr(to,name),getattr(tn,name),rtol=0,atol=1e-12);checks+=1
np.testing.assert_array_equal(to.cls_probs,tn.cls_probs);checks+=1
# Full-image observations can correct an initially oversized body estimate.
so,to=setup(old,det(y=20.,width=2.5,length=12.),20.)
sn,tn=setup(new,det(y=20.,width=2.5,length=12.),20.)
for i in range(100):
    observation=det(y=20.)
    to.update(observation,21.2,0.,so,0.,i+1);tn.update(observation,21.2,0.,sn,0.,i+1)
np.testing.assert_allclose([to.width,to.length],[tn.width,tn.length],atol=0,rtol=0)
assert tn.length<6.1;checks+=1
# Clipping does not prevent larger same-class observations from updating size.
sp,tr=setup(new,det(width=2.2,length=6.));tr.update(det(y=5.,width=2.5,length=12.),6.2,0.,sp,0.,1)
assert tr.length>6. and tr.width>2.2;checks+=1
# Existing class-change partial protection is unchanged.
so,to=setup(old,initial);sn,tn=setup(new,initial)
small=det(y=4.,width=1.9,length=4.4,cls=1)
to.update(small,5.2,0.,so,0.,1);tn.update(small,5.2,0.,sn,0.,1)
np.testing.assert_array_equal(to.cls_probs,tn.cls_probs)
np.testing.assert_array_equal([to.width,to.length],[tn.width,tn.length]);checks+=1
report={'passed_checks':checks,'same_class_clipped_size_retained':True,'original_after_100_clipped_length':float(6.+6.*.94**100),'candidate_retained_length':12.,'full_image_oversize_correction_parity':True,'position_velocity_class_updates_unchanged':True,'growth_still_allowed':True,'existing_partial_class_protection_unchanged':True}
print(json.dumps(report,indent=2))
(ROOT/'output/local_improvement_01/body_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
