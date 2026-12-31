"""One-to-one geometry first. Report strict and class-agnostic recall separately."""
from pathlib import Path
import json
import argparse
import numpy as np

def box(obj):
    if 'box' in obj:
        return np.asarray(obj['box'],float)
    q=np.asarray(obj['quad'],float)
    return np.r_[q.min(0),q.max(0)]

def iou(a,b):
    wh=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    f=wh.prod()
    return f/max(1e-9,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-f)

def evaluate(pairs):
    tp=fp=fn=ignored=matches=0
    errors=[]; corners=[]; overlap=[]; confusion={}
    for source,g,ps in pairs:
        objects=g['objects']
        truth=[box(o) for o in objects]
        used=set()
        for p in sorted(ps,key=lambda p:-p.get('score',p.get('ncc',0))):
            b=box(p)
            x,y=(b[:2]+b[2:])/2
            v,i=max(((iou(b,t),i) for i,t in enumerate(truth) if i not in used),default=(0,-1))
            if v>=.5:
                used.add(i)
                matches+=1
                overlap.append(v)
                o=objects[i]
                key=o['team']+'_'+o['label']+'->'+p['team']+'_'+p['label']
                confusion[key]=confusion.get(key,0)+1
                if p['team']==o['team'] and p['label']==o['label']:
                    tp+=1
                    if 'quad' in o:
                        corners.extend(np.linalg.norm(np.array(p['quad'])-o['quad'],axis=1))
                    continue
                fn+=1
                errors.append([source,g['frame'],'wrong',key,i])
            elif any(l<=x<=r and t<=y<=d for l,t,r,d in g.get('ignore',[])):
                ignored+=1
                continue
            else:
                errors.append([source,g['frame'],'FP',p['team'],p['label']])
            fp+=1
        for j in set(range(len(objects)))-used:
            fn+=1
            errors.append([source,g['frame'],'FN',j])
    div=lambda a,b:a/b if b else None
    return dict(tp=tp,fp=fp,fn=fn,ignored=ignored,localized=matches,
        precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),
        location_recall=div(matches,tp+fn),classification=div(tp,matches),
        mean_iou=div(sum(overlap),matches),corner_points=len(corners),
        mean_corner_px=div(sum(corners),len(corners)),confusion=confusion,errors=errors)

def load_pair(gt,pred):
    truth=json.loads(Path(gt).read_text())
    predictions={}
    with open(pred) as f:
        for row in map(json.loads,f):
            if row['frame'] in predictions:raise ValueError('Duplicate prediction frame')
            predictions[row['frame']]=row['detections']
    if len({g['frame'] for g in truth})!=len(truth):raise ValueError('Duplicate annotation')
    return [(Path(gt).stem,g,predictions[g['frame']]) for g in truth]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('gt',type=Path)
    p.add_argument('pred',type=Path)
    p.add_argument('-o',type=Path)
    args=p.parse_args()
    if args.gt.is_dir():
        files=sorted(args.gt.glob('*.json'))
        if not files:raise ValueError('No labels')
        pairs=[x for f in files for x in load_pair(f,args.pred/(f.stem+'.jsonl'))]
    else:pairs=load_pair(args.gt,args.pred)
    s=json.dumps(dict(frames=len(pairs),**evaluate(pairs)),indent=2)
    if args.o:args.o.write_text(s+'\n')
    else:print(s)
