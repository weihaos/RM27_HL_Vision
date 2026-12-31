"""Audit each recorded call and compare round and pooled percentiles to the CSV."""
import csv,json,sys,hashlib
from pathlib import Path
import numpy as np
from analyze import KEYS,STAGES

def audit(path):
    raw=path.with_suffix('.samples')
    def key(row):return tuple(row[k] for k in KEYS)
    with path.open() as f:
        rows={(key(r),r['round'],r['stage']):r for r in csv.DictReader(f)}
    cols=STAGES+['total','read','convert','offline_total']
    data={}
    with raw.open() as f:
        for r in csv.DictReader(f):
            k=key(r)
            stages=cols[:7] if r['mode']=='detect' else cols
            ix=int(r['round'])-1
            if k not in data:data[k]=[[],[],[]]
            batch=data[k][ix]
            if int(r['call'])!=len(batch):raise ValueError('out-of-order call')
            if r['mode']=='detect' and int(r['frame'])!=len(batch)%int(r['pool']):raise ValueError('frame discontinuity')
            if r['mode']=='offline' and r['video']=='data/red-3.mp4' and int(r['frame'])!=len(batch)%898:raise ValueError('bad offline frame')
            batch.append([float(r[c+'_ms']) for c in stages]+[int(r['boards'])])
    n=0
    for k,batches in data.items():
        x=np.array(batches,dtype=float)
        assert x.shape[:2]==(3,10000)
        n+=x.shape[0]*x.shape[1]
        for name,v in zip(['1','2','3','all'],[*x,x.reshape(-1,x.shape[-1])]):
            for j,c in enumerate(cols[:v.shape[1]-1]):
                m=rows.pop((k,name,c))
                assert int(m['boards'])==v[:,-1].sum() and int(m['calls'])==len(v)
                assert int(m['warmup'])==(900 if name=='all' else 300)
                z=v[:,j]
                actual=[z.mean(),*np.percentile(z,[50,95,99]),z.max()]
                expected=[float(m[a+'_ms']) for a in ('mean','p50','p95','p99','max')]
                if not np.allclose(expected,actual,rtol=0,atol=1.1e-9):
                    raise ValueError((k,c,expected,actual))
    assert not rows
    return dict(path=str(path),groups=len(data),calls=n,sha256=hashlib.sha256(raw.read_bytes()).hexdigest())
if __name__=='__main__':
    if len(sys.argv)<2:raise SystemExit('supply one or more CSV paths')
    print(json.dumps([audit(Path(p)) for p in sys.argv[1:]],indent=2))
