"""Replay the supplied baseline unmodified (optional runtime L2 substitution)."""
import argparse, json, time, sys, pathlib, hashlib, collections
import numpy as np, cv2 as cv

p=argparse.ArgumentParser()
p.add_argument('--src', default='../RM27_HL')
p.add_argument('--video', default='data/red-3.mp4')
p.add_argument('--out',default='results/python_original')
args=p.parse_args()
sys.path.insert(0,args.src)
sys.dont_write_bytecode=True
import armor
assert hashlib.sha256(pathlib.Path(args.video).read_bytes()).hexdigest()=='88208f9c4357f9c739c32591a69263e5add09a7cd74a64ada615e3a67a3dc4dd'
out=pathlib.Path(args.out)
out.mkdir(exist_ok=True,parents=True)
cv.setNumThreads(1)
cap=cv.VideoCapture(args.video)
frames=[cap.read()[1] for _ in range(200)]
cap.release()
line=cv.fitLine
original=armor.refine_quad
def wrap(kind,fn):
    def timed(*args):
        tic=time.perf_counter_ns()
        ret=fn(*args)
        durations[kind]+=time.perf_counter_ns()-tic
        return ret
    return timed

def stats(times):
    x=np.array(times)*1e-6
    return dict(n=len(x),mean=x.mean(),p50=np.median(x),p95=np.percentile(x,95),p99=np.percentile(x,99),max=x.max(),fps=1000/x.mean())
results={}
for mode in ['L2','L1']:
    def fit(a,d,*args):
        return line(a,cv.DIST_L2,*args)
    cv.fitLine=line if mode=='L1' else fit
    durations=collections.Counter()
    armor.refine_quad=wrap('refine',original)
    saved=cv.fitLine
    cv.fitLine=wrap('fitLine',saved)
    times=[]
    for a in frames:
        t=time.perf_counter_ns()
        armor.detect(a)
        times.append(time.perf_counter_ns()-t)
    profile={k:v/sum(times) for k,v in durations.items()}
    armor.refine_quad=original
    cv.fitLine=saved
    ret=results[mode]=dict(first200=stats(times),profile=profile,rounds=[])
    print(mode,ret,flush=True)
    with (out/(mode+'.jsonl')).open('w') as f:
        decoder=cv.VideoCapture(args.video)
        while True:
            ok,a=decoder.read()
            if not ok:break
            print(json.dumps(dict(frame=int(decoder.get(1))-1,detections=armor.detect(a))),file=f)
        decoder.release()
    for r in range(3):
        times=[]
        for i in range(10300):
            a=frames[i%96]
            t=time.perf_counter_ns()
            armor.detect(a)
            dt=time.perf_counter_ns()-t
            if i>=300:times.append(dt)
        ret['rounds'].append(stats(times))
        print(mode,r,ret['rounds'][-1],flush=True)
        (out/'bench.json').write_text(json.dumps(results,indent=2))
