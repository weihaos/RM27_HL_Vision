"""Post-seal sensitivity check. Uses saved outputs only and never writes labels."""
import json,hashlib
from pathlib import Path
from evaluate import load_pair,evaluate
diff=Path('reports/qa_bgr/diff.json')
assert hashlib.sha256(diff.read_bytes()).hexdigest()=='600c746df7c3007b1d6bc515bb4548fe4c33f336973d44324ce71dc00c5534c2'
root=Path('results/bgr_holdout')
report={}
for key in ['E11','E20']:
    samples=[item for src in sorted(Path('labels/bgr_holdout').glob('*.json'))
             for item in load_pair(src,root/key/(src.stem+'.jsonl'))]
    assert evaluate(samples)['errors']==json.loads((root/(key+'.json')).read_text())['errors']
    for fix in json.loads(diff.read_text()):
        row,=[g for name,g,_ in samples if name==fix['video'] and g['frame']==fix['frame']]
        obj=row['objects'][fix['object_index']]
        if obj['box']!=fix['before']:raise ValueError('Unexpected change in sealed reference')
        obj['box']=fix['after']
    report[key]=evaluate(samples)
print(json.dumps(report,indent=2))
