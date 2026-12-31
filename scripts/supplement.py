"""Replay a separately sealed set once, after selecting the candidate on validation."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('format',choices=['bayer','bgr'])
p.add_argument('version')
p.add_argument('exe',type=Path)
p.add_argument('--source',type=Path)
a=p.parse_args()
stem=a.format+'_holdout'
src=a.source or Path('data')/stem
root=Path('results')/stem
folder=root/a.version
root.mkdir(parents=True,exist_ok=True)
if folder.exists():raise FileExistsError('Will not overwrite an evaluation')
subprocess.run(['sha256sum','--check','SHA256SUMS'],cwd=src,check=True)
folder.mkdir()
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
(folder/'hash.json').write_text(json.dumps({'binary':digest(a.exe),'manifest':digest(src/'SHA256SUMS')},indent=2))
for f in sorted((src/'videos').glob('*.avi')):
    subprocess.run([a.exe.resolve(),f,folder/(f.stem+'.jsonl')]+(['--bayer'] if a.format=='bayer' else []),check=True)
subprocess.run([sys.executable,'tools/evaluate.py',src/'labels',folder,'-o',folder.with_suffix('.json')],check=True)
