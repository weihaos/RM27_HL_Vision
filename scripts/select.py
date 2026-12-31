from pathlib import Path
import json, csv
table=[]
for key in ('E08','E10','E11'):
    folder=Path('results')/key
    val=json.loads((folder/'val_pack.json').read_text())
    dev=json.loads((folder/'dev_refs.json').read_text())
    p95=next(float(r['p95_ms']) for r in csv.DictReader((folder/'speed.csv').open())
             if r['round']=='all' and r['stage']=='total')
    table.append(dict(id=key,f1=val['f1'],wrong=val['localized']-val['tp'],
                      dev_px=dev['mean_corner_px'],p95=p95))
table.sort(key=lambda r:(-r['f1'],r['wrong'],r['dev_px'],r['p95']))
Path('results/selection.json').write_text(json.dumps(table,indent=2))
print(table[0]['id'])
