"""Rebuild the development evaluations. Requires the supplied Python baseline."""
from pathlib import Path
import sys, json, cv2, numpy as np
sys.dont_write_bytecode=True
src=Path(sys.argv[1] if len(sys.argv)>1 else '../RM27_HL')
sys.path.insert(0,str(src))
import synthetic
cv2.setNumThreads(1)
root=Path('data')
root.mkdir(exist_ok=True)
annotations=[]
# Both historical subsets belong to a single development source.
for part in ['dev','test']:
    for g in json.loads((src/(part+'.json')).read_text()):
        annotations.append(dict(frame=g['frame'],ignore=g.get('ignore',[]),
            objects=[dict(team='red',label='3',box=b) for b in g['boxes']]))
(root/'red-3.json').write_text(json.dumps(annotations))
for seed,n in [(27,104),(2701,520)]:
    annotations=[]
    v=cv2.VideoWriter(str(root/f'syn{seed}.avi'),cv2.VideoWriter_fourcc(*'FFV1'),30,(180,162))
    if not v.isOpened():raise RuntimeError('Need FFV1')
    for i,(team,label,q,a) in enumerate(synthetic.scenes(n,seed)):
        v.write(a)
        annotations.append(dict(frame=i,objects=[dict(team=team,label=label,quad=q.tolist())] if label else []))
    v.release()
    (root/f'syn{seed}.json').write_text(json.dumps(annotations))
