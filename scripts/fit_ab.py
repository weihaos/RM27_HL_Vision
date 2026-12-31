"""Supplementary A/B on 200 decoded frames without line/refine instrumentation."""
import time,sys,json,hashlib
from pathlib import Path
import cv2 as cv,numpy as np
sys.dont_write_bytecode=True
sys.path.insert(0,'../RM27_HL')
import armor
cv.setNumThreads(1)
path=Path('data/red-3.mp4')
assert hashlib.sha256(path.read_bytes()).hexdigest()=='88208f9c4357f9c739c32591a69263e5add09a7cd74a64ada615e3a67a3dc4dd'
v=cv.VideoCapture(str(path))
frames=[v.read()[1] for _ in range(200)]
v.release()
saved=cv.fitLine
rows=[]
for mode in ['L1','L2','L2','L1']:
    cv.fitLine=saved if mode=='L1' else lambda x,k,*args:saved(x,cv.DIST_L2,*args)
    ms=[]
    for i in range(500):
        image=frames[(i-300)%len(frames)]
        t=time.perf_counter_ns()
        armor.detect(image)
        delta=(time.perf_counter_ns()-t)/1e6
        if i>=300:ms.append(delta)
    rows.append(dict(mode=mode,warmup=300,n=200,mean=np.mean(ms),p50=np.median(ms),p95=np.percentile(ms,95),p99=np.percentile(ms,99),maximum=max(ms)))
cv.fitLine=saved
print(json.dumps(rows,indent=2))
