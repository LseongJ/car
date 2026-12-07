"""Replay width updater inputs from independently split calibration maps."""
from collections import deque
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
old=load('old_road_perception',ROOT/'output/local_improvement_01/baseline/perception.py')
new=load('new_road_perception',ROOT/'output/local_improvement_01/candidates/CAR-BR1/perception.py')
def fresh(module):
    p=module.PerspectivePerception.__new__(module.PerspectivePerception)
    p._half_width_ema=4.3;p._hw_samples=[];p._hw_locked=False;p._frame_idx=0
    p._physical_half_width=4.3;p._physical_hw_samples=deque(maxlen=45)
    return p
files=sorted((ROOT/'output/local_improvement_01/width_calibration').glob('train_*.json'))+sorted((ROOT/'output/local_improvement_01/width_calibration').glob('validation_*.json'))
assert len(files)==32
frames=0
for file in files:
    data=json.loads(file.read_text(encoding='utf-8'));a,b=fresh(old),fresh(new);at100=None
    for row in data['rows']:
        a._frame_idx=b._frame_idx=row['frame']+1
        nn=float(np.clip(row['nn_half_width'],3.6,5.))
        visual=a._update_half_width(row['ipm_widths'],nn);physical=b._update_half_width(row['ipm_widths'],nn)
        np.testing.assert_allclose(b._half_width_ema,visual,rtol=0,atol=1e-12)
        assert 3.6<=physical<=5.
        if row['frame']==99:at100=physical
        if row['frame']>=99:assert physical==at100
        frames+=1
    np.testing.assert_allclose(at100,np.clip(data['nn_median'],3.6,5.),rtol=0,atol=1e-12)
    # Future corrupted/outlier head values cannot change the already locked width.
    b._frame_idx=999
    assert b._update_half_width([5.]*8,5.)==at100
report={'maps':len(files),'replayed_updates':frames,'visual_reconstruction_width_matches_original':True,'physical_width_matches_past_only_nn_median':True,'future_information_not_used':True,'physical_width_freezes_with_original_lock':True,'limits_3_6_to_5_0':True}
print(json.dumps(report,indent=2))
(ROOT/'output/local_improvement_01/road_width_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
