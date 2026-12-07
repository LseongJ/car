"""Independent Panda3D lens comparison of B1 ground-footprint clipping."""
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'output/local_improvement_01/candidates/CAR-B1'))
spec=importlib.util.spec_from_file_location('checked_body',ROOT/'output/local_improvement_01/candidates/CAR-B1/odom_spine.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
from panda3d.core import Camera,NodePath,PerspectiveLens,Point2,Point3
world=NodePath('world');camera=world.attachNewNode(Camera('camera'))
lens=PerspectiveLens();lens.setFov(80.,math.degrees(2*math.atan(math.tan(math.radians(40))*180/320)));camera.node().setLens(lens)
camera.setPos(0.,0.,1.5);camera.lookAt(0.,20.,1.5-20*math.tan(math.radians(8)))
checked=0
for yaw in [-1.2,-.6,-.2,0.,.2,.6,1.2]:
    for x in [-12.,-5.,0.,5.,12.]:
        for y in [2.,5.,10.,20.,30.]:
            for width,length in [(.8,2.),(2.,4.6),(2.5,12.)]:
                sb,cb=math.sin(yaw),math.cos(yaw);expected=False;border=False
                for u in [-width/2,width/2]:
                    for v in [-length/2,length/2]:
                        p=Point3(x+u*cb+v*sb,y-u*sb+v*cb,0.)
                        pc=camera.getRelativePoint(world,p);uv=Point2();visible=lens.project(pc,uv)
                        px=(float(uv.x)+1)*160;py=(1-float(uv.y))*90
                        expected|=pc.y<=0 or not(0<=px<320 and 20<=py<180)
                        border|=min(abs(px),abs(px-320),abs(py-20),abs(py-180))<1e-3
                det=SimpleNamespace(sin_beta=sb,cos_beta=cb,width=width,length=length,x_near=x,y_center=y)
                actual=m._shape_frame_clipped(det,width,length)
                if not border:
                    assert expected==actual,(yaw,x,y,width,length,expected,actual);checked+=1
report={'independent_panda_lens_cases':checked,'rotated_footprints':True,'left_right_near_far_cases':True,'passed':True}
print(json.dumps(report,indent=2));(ROOT/'output/local_improvement_01/body_projection_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
