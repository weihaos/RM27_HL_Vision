"""Summarize predictions without treating source identity as per-board truth."""
import json,collections,numpy as np
from pathlib import Path
import sys

def describe(file):
    counts=collections.Counter()
    ms=[]; active=0; empty=[]; by_count=collections.Counter()
    for g in map(json.loads,file.open()):
        if g['frame']!=len(ms):raise ValueError('discontinuous frame sequence')
        ps=g['detections']
        counts.update(d['team']+'_'+d['label'] for d in ps)
        by_count[len(ps)]+=1
        active+=bool(ps)
        if not ps:empty.append(g['frame'])
        ms.append(g['ms'])
    if not ms:raise ValueError(file)
    return dict(frames=len(ms),active=active,counts=counts,by_count=by_count,
                ms=np.percentile(ms,[50,95,99]).tolist(),first_empty=empty[:12])

if __name__=='__main__':
    root=Path(sys.argv[1]); print(json.dumps({f.stem:describe(f) for f in sorted(root.glob('*.jsonl'))},indent=2))
