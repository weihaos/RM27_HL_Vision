"""Replay both Python fits on the same dev frames, with no writes to baseline."""
import sys,json,time
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,'../RM27_HL')
sys.path.insert(0,'tools')
import cv2 as cv, numpy as np, armor
from evaluate import evaluate

cv.setNumThreads(1)
fit=cv.fitLine
dst=Path('results/python_original')
results={}
for mode in ('L1','L2'):
    if mode=='L2':cv.fitLine=lambda a,d,*xs:fit(a,cv.DIST_L2,*xs)
    def infer(path,small=False,warmup=0):
        v=cv.VideoCapture(str(path))
        for _ in range(warmup):
            armor.detect(v.read()[1],small=small)
        if warmup:v.set(1,0)
        output=[];ms=[]
        while True:
            ok,a=v.read()
            if not ok:break
            t=time.perf_counter_ns()
            output.append(armor.detect(a,small=small))
            ms.append((time.perf_counter_ns()-t)/1e6)
        if len(ms)!=int(v.get(7)):raise ValueError('decode mismatch')
        v.release()
        return output,ms
    ps,t=infer('data/red-3.mp4',warmup=300)
    def stats(x):
        return dict(mean=np.mean(x),p50=np.median(x),p95=np.percentile(x,95),p99=np.percentile(x,99),max=max(x))
    results[mode]=dict(full=stats(t),first200=stats(t[:200]))
    rows=json.load(open('data/red-3.json'))
    results[mode]['red']=evaluate(('red-3',g,ps[g['frame']]) for g in rows)
    for small in (False,True):
        frames,_=infer('data/seq/dev_pack.avi',small)
        results[mode]['official_small' if small else 'official_default']=evaluate((k,g,p) for (k,g),p in zip(json.load(open('data/seq/dev_pack.json')),frames))
    print(mode,results[mode]['full'],flush=True)
    (dst/'compare.json').write_text(json.dumps(results,indent=2))
