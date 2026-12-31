"""Apply the predeclared supplementary protocols. No test data is consulted."""
from pathlib import Path
import json,csv
def metric(i,stem):
    f=Path('results/seq')/i/(stem+'.json')
    if not f.exists(): f=Path('results')/i/f.name
    return json.loads(f.read_text())
def dev(i):
    rows=[metric(i,s) for s in ['red-3','dev_pack','wide_pack']]
    t,fp,fn=[sum(d[k] for d in rows) for k in ['tp','fp','fn']]
    return 2*t/(2*t+fp+fn)
def run(raw,ids):
    data=[]
    for key in ids:
        i=f'E{key:02d}'
        if not raw and (dev(i)<dev('E11') or metric(i,'dev_refs')['corner_points']<metric('E11','dev_refs')['corner_points']):continue
        v=metric(i,'val_pack_bayer' if raw else 'val_pack')
        color='bayer' if raw else 'bgr'
        with open(f'results/{i}/controlled_{color}.csv') as f:
            row,=[r for r in csv.DictReader(f) if r['round']=='all' and r['stage']=='total']
        ref={} if raw else metric(i,'val_refs')
        data.append(dict(id=i,f1=v['f1'],wrong=v['localized']-v['tp'],points=ref.get('corner_points',0),
                         val_px=ref.get('mean_corner_px'),p95=float(row['p95_ms'])))
    data.sort(key=lambda x:(-x['f1'],x['wrong'],-x['points'],x['val_px'] or 0,x['p95']))
    print(color,data[0]['id'])
    return data
result={'bayer':run(True,[11,12,13,15,16,17]),'bgr':run(False,[11,18,19,20])}
Path('results/supplementary_selection.json').write_text(json.dumps(result,indent=2))
