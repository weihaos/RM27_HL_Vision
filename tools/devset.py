"""Lossless pack of fixed evaluation frames. Used for quality only, never for timing."""
from pathlib import Path
import json, subprocess, sys, argparse
import cv2
from evaluate import evaluate
from corners import samples

def pack(split,refs):
    manifest=json.loads(Path('configs/official_sources.json').read_text())
    names={d['name'] for d in manifest if d['split']==('dev' if split in ('wide','more') else split)}
    gt=[]
    if refs:
        for k,i,color,label,q in samples(split):
            gt.append([k,dict(frame=i,objects=[dict(team=color,label=label,quad=q.tolist())],
                           ignore=[[0,0,1280,720]])])
    else:
        folders={'dev':['dev','dev_extra'],'wide':['dev_wide'],'more':['dev_more'],'val':['val']}[split]
        for folder in folders:
            for f in sorted(Path('labels',folder).glob('*.json')):
                if f.stem not in names:raise ValueError('split mismatch')
                gt.extend([f.stem,g] for g in json.loads(f.read_text()))
    if not gt:raise ValueError('no data')
    stem=Path('data/seq')/(split+('_refs' if refs else '_pack'))
    stem.parent.mkdir(exist_ok=True)
    vpath=stem.with_suffix('.avi')
    jpath=stem.with_suffix('.json')
    gt.sort(key=lambda r:(r[0],r[1]['frame']))
    if not vpath.exists() or not jpath.exists() or json.loads(jpath.read_text())!=gt:
        v=cv2.VideoWriter(str(vpath),cv2.VideoWriter_fourcc(*'FFV1'),30,(1280,720))
        if not v.isOpened():raise RuntimeError('FFV1 not found')
        cap=None;key=None
        for k,g in gt:
            if key!=k:
                if cap:cap.release()
                cap=cv2.VideoCapture(f'data/official/{k}.mp4')
                key=k
                idx=-1
            while idx<g['frame']:
                if not cap.grab():raise ValueError('short decode '+k)
                idx+=1
            ok,a=cap.retrieve()
            if not ok or round(cap.get(1))!=g['frame']+1:raise ValueError(k)
            v.write(a)
        v.release();cap.release()
        jpath.write_text(json.dumps(gt))
    return stem,gt

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--split',choices=['val','dev','wide','more'],default='dev')
    p.add_argument('--refs',action='store_true')
    p.add_argument('--bayer',action='store_true')
    p.add_argument('--exe',default='build/rm27_video')
    a=p.parse_args()
    stem,gt=pack(a.split,a.refs)
    path=a.root/(stem.name+('_bayer' if a.bayer else '')+'.jsonl')
    a.root.mkdir(parents=True,exist_ok=True)
    subprocess.run([a.exe,stem.with_suffix('.avi'),path]+(['--bayer'] if a.bayer else []),check=True)
    rows=[r['detections'] for r in map(json.loads,path.open())]
    if len(rows)!=len(gt):raise ValueError('short decode')
    report=evaluate((k,g,x) for (k,g),x in zip(gt,rows))
    path.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print(stem,{k:v for k,v in report.items() if k not in ['confusion','errors']})
