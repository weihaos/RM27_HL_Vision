"""Cache only development proposals. Recompute one-to-one scores after each gate."""
import json, itertools, argparse, csv, sys, subprocess, tempfile
from pathlib import Path
import cv2 as cv
import numpy as np
from evaluate import evaluate
from devset import pack

def subset(dst, use_corners):
    video=cv.VideoWriter(str(dst),cv.VideoWriter_fourcc(*'FFV1'),30,(1280,720))
    if not video.isOpened():raise RuntimeError('FFV1 unavailable')
    groups=[('red-3',Path('data/red-3.mp4'),json.loads(Path('data/red-3.json').read_text()))]
    source=[]
    for name,path,items in groups:
        cap=cv.VideoCapture(str(path));idx=-1
        for g in sorted(items,key=lambda g:g['frame']):
            if name=='red-3':
                while idx<g['frame']:
                    if not cap.grab():raise ValueError('missing frame')
                    idx+=1
                ok,a=cap.retrieve()
            else:
                cap.set(1,g['frame'])
                ok,a=cap.read()
            if not ok or a.shape[:2]!=(720,1280):raise ValueError(path)
            video.write(a)
            source.append((name,g))
        cap.release()
    for split,ref in [('dev',False),('wide',False)]+([('dev',True)] if use_corners else []):
        stem,labels=pack(split,ref)
        cap=cv.VideoCapture(str(stem.with_suffix('.avi')))
        for name,g in labels:
            ok,a=cap.read()
            if not ok:raise RuntimeError('truncated dev pack')
            video.write(a)
            source.append(('ref' if ref else name,g))
        cap.release()
    video.release()
    return source

def cache(exe,video,source,stride,threshold,path):
    subprocess.run([exe,video,path,'--threshold',str(threshold),'--stride',str(stride),
                    '--score','0','--rail','0','--margin','0'],check=True,stderr=subprocess.DEVNULL)
    rows=list(map(json.loads,path.read_text().splitlines()))
    if len(rows)!=len(source):raise ValueError('short decode')
    return [(name,g,r['detections']) for (name,g),r in zip(source,rows)],np.median([r['ms'] for r in rows[1:]])

def assess(rows,score,margin,rail):
    return evaluate((k,g,[p for p in ps if p['score']>=score and p['margin']>=margin and p['rail']>=rail])
                    for k,g,ps in rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--exe',default='build/rm27_video')
    p.add_argument('--out',type=Path,default=Path('results/search.csv'))
    p.add_argument('--corners-dev',action='store_true')
    args=p.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        real=Path(d)/'real.avi'
        targets=subset(real,args.corners_dev)
        syn=[('syn27',g) for g in json.loads(Path('data/syn27.json').read_text())]
        for step,th in itertools.product([2,4],[36,48,60,75]):
            a,ms=cache(args.exe,real,targets,step,th,Path(d)/'p.jsonl')
            b,_=cache(args.exe,'data/syn27.avi',syn,step,th,Path(d)/'s.jsonl')
            red=[r for r in a if r[0]!='ref']
            ext=[r for r in a if r[0]=='ref']
            for score,margin,rail in itertools.product([.51,.55,.60,.65,.70],[.025,.04,.065,.09],[.30,.38,.46]):
                r=assess(red,score,margin,rail)
                s=assess(b,score,margin,rail)
                e=assess(ext,score,margin,rail)
                err=e['mean_corner_px'] if e['mean_corner_px'] is not None else (10 if ext else 0)
                # Short replay latency only breaks close ties. All selected versions require a full benchmark.
                utility=r['f1']+.38*s['f1']-.018*(s['mean_corner_px'] or 10)-.012*ms
                if ext:utility+=.25*e['recall']-.015*err
                rows.append(dict(stride=step,threshold=th,score=score,margin=margin,rail=rail,
                            tp=r['tp'],fp=r['fp'],fn=r['fn'],real_dev_f1=r['f1'],synth_f1=s['f1'],
                            synth_px=s['mean_corner_px'],dev_refs=e['tp'],dev_px=e['mean_corner_px'],
                            quick_median_ms=ms,utility=utility))
    rows.sort(key=lambda x:-x['utility'])
    with args.out.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader();writer.writerows(rows)
    print('Dev configurations',len(rows),'best',rows[0])

if __name__=='__main__':main()
