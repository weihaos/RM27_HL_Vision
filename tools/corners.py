"""External, single-board, manual light-line check. No completeness assumption."""
from pathlib import Path
import argparse, json, hashlib, urllib.request
import numpy as np

PIN='85ca05a35d96cd8d2f800b4462d8783a9a62aba5'
URL=f'https://raw.githubusercontent.com/Navigator-Vision-Algorithm-Team/Armor-Detector-2027/{PIN}/tests/'
HASH={'corners':'c349281124a2c5b509b96dcc65aa1ad572ee2df7010ebd0695d5c00aa3255753',
      'videos':'089f3b5c03c270ac562b683f1d9fd62be37c5d08335fdbc7b5b0c23b1dbd804f'}
def external(key):
    file=Path('data/references')/(key+'.json')
    if not file.is_file():
        file.parent.mkdir(exist_ok=True,parents=True)
        blob=urllib.request.urlopen(URL+file.name,timeout=30).read()
        if hashlib.sha256(blob).hexdigest()!=HASH[key]:raise ValueError('wrong upstream revision')
        file.write_bytes(blob)
    if hashlib.sha256(file.read_bytes()).hexdigest()!=HASH[key]:raise ValueError('reference mismatch')
    return json.loads(file.read_text())

def samples(split):
    catalog=json.loads(Path('configs/official_sources.json').read_text())
    videos=external('videos')
    for idx,q in external('corners').items():
        number,j=(int(x) for x in idx.split('_'))
        path,n,step=videos[str(number)]
        row,=[s for s in catalog if s['member'].endswith('/'+path.replace(chr(92),'/'))]
        if row['split']!=split:continue
        stem=row['name']
        meta=json.loads((Path('data/official')/(stem+'.json')).read_text())
        if meta['copy']['nb_frames']!=n or meta['source']['nb_frames']!=n:
            raise ValueError('frame count mismatch '+stem)
        _,color,label,_=path.split(chr(92))
        yield stem,j*step,'red' if color=='红方' else 'blue',label[0],np.array(q)

def check(split,pred):
    results=[]
    for source,frame,team,label,q in samples(split):
        with (pred/(source+'.jsonl')).open() as f:
            record=next(r for r in map(json.loads,f) if r['frame']==frame)
        best=10.; distances=None
        for d in record['detections']:
            if d['team']!=team or d['label']!=label:continue
            e=np.array(d['quad'])-q
            dist=np.linalg.norm(e.mean(0))
            if dist<best:
                best=dist
                distances=np.linalg.norm(e,axis=1).tolist()
        results.append(dict(source=source,frame=frame,errors_px=distances))
    es=[x for s in results if s['errors_px'] for x in s['errors_px']]
    return dict(split=split,refs=len(results),matched=len(es)//4,
                mean_px=np.mean(es) if es else None,p95_px=np.percentile(es,95) if es else None,
                individual=results)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pred',type=Path)
    p.add_argument('--split',choices=['dev','val','test','all'],required=True)
    args=p.parse_args()
    splits=['dev','val','test'] if args.split=='all' else [args.split]
    results=[check(s,args.pred) for s in splits]
    es=[x for r in results for s in r['individual'] if s['errors_px'] for x in s['errors_px']]
    print(json.dumps(dict(matched=len(es)//4,refs=sum(r['refs'] for r in results),
                          mean_px=np.mean(es) if es else None,results=results),indent=2))
