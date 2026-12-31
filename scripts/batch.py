"""Run complete, sequential video inference. The binary receives no external labels."""
import argparse, subprocess, json, hashlib
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('split',choices=['dev','val','test','all'])
p.add_argument('output',type=Path)
p.add_argument('--exe',type=Path,default=Path('build/rm27_video'))
p.add_argument('--bayer',action='store_true')
p.add_argument('--ids',type=int,nargs='+')
a=p.parse_args()
a.output.mkdir(exist_ok=True,parents=True)
config=json.loads(Path('configs/official_sources.json').read_text())
reserved={r['id'] for name in ('bgr','bayer')
          for r in json.loads(Path('configs',name+'_holdout','frames.json').read_text())}
digest=hashlib.sha256(a.exe.read_bytes()).hexdigest()
for row in config:
    if row['id'] in reserved:continue  # Supplements have separate sealed inputs.
    if a.split!='all' and row['split']!=a.split:continue
    if a.ids and row['id'] not in a.ids:continue
    stem=row['name']
    path=Path('data/official')/(stem+'.mp4')
    dest=a.output/(stem+'.jsonl')
    if hashlib.sha256(a.exe.read_bytes()).hexdigest()!=digest:raise ValueError('binary changed')
    print(stem,flush=True)
    subprocess.run([a.exe,path,dest]+(['--bayer'] if a.bayer else []),check=True)
    n=json.loads(path.with_suffix('.json').read_text())['copy']['nb_frames']
    if sum(1 for l in dest.open())!=n:raise ValueError('short decode')
(a.output/'binary.sha256').write_text(digest+'\n')
