"""Reapply independently audited development labels without changing predictions."""
from pathlib import Path
import sys,json
sys.path.insert(0,'tools')
from evaluate import evaluate
truth=[(f.stem,g) for f in sorted(Path('labels/dev_wide').glob('*.json')) for g in json.loads(f.read_text())]
for root in sorted(Path('results').glob('E*')):
    f=root/'wide_pack.jsonl'
    if not f.exists():continue
    ps=[r['detections'] for r in map(json.loads,f.read_text().splitlines())]
    assert len(ps)==len(truth)
    out=root/'wide_pack.json'
    if not (root/'wide_original.json').exists():
        (root/'wide_original.json').write_bytes(out.read_bytes())
    out.write_text(json.dumps(evaluate((s,g,b) for (s,g),b in zip(truth,ps)),indent=2))
