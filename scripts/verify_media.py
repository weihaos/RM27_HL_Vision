"""Check resolution, frame counts, decoded frame rate and drawing on source frames."""
from pathlib import Path
import cv2
import json
import numpy as np

import sys
out=Path(sys.argv[1] if len(sys.argv)>1 else 'results/final/media')
checks={}
for name in ('red-3','21_5m_B7'):
    v=cv2.VideoCapture(str(out/(name+'.mp4')))
    fps=v.get(5)
    count=0
    records=list(map(json.loads,(out/(name+'.jsonl')).read_text().splitlines()))
    while True:
        ok,a=v.read()
        if not ok:break
        assert a.shape==(720,1280,3)
        if count==0:
            p=records[count]['detections'][0]
            pts=np.array(p['quad'])
            x,y=np.int32(pts.mean(0))
            view=a[max(0,y-110):y+90,max(0,x-140):x+140]
            cv2.imwrite(str(out/(name+'_preview.png')),cv2.resize(view,None,fx=2,fy=2))
        count+=1
    v.release()
    source=Path('data' if name=='red-3' else 'data/official')/(name+'.mp4')
    v=cv2.VideoCapture(str(source))
    if count!=len(records) or count!=round(v.get(7)) or abs(fps-v.get(5))>.01:
        raise ValueError('video mismatch')
    v.release()
    checks[name]=dict(frames=count,fps=fps,resolution=[1280,720],detections=sum(len(g['detections']) for g in records))
(out/'verified.json').write_text(json.dumps(checks,indent=2))
