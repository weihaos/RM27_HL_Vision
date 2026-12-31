#!/usr/bin/env python3
"""Reproduce the frozen synthetic evaluation from a ZIP without invoking the detector."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive', type=Path)
    args = ap.parse_args()
    results = ROOT/'results/multi'
    manifest = (results/'holdout_manifest.json').read_bytes()
    run = (results/'holdout_run.json').read_bytes()
    expected = (results/'holdout_multitrack_metrics.json').read_bytes()
    hashes = json.loads(manifest)['files']
    hashes.update({k+'.jsonl':v for k,v in json.loads(run)['predictions'].items()})
    # Extract only known file names with checked digests into a throwaway directory.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(args.archive) as archive:
            for name, data in [('manifest.json',manifest),('run.json',run),
                               ('multitrack_metrics.json',expected)]:
                if archive.getinfo(name).file_size!=len(data) or archive.read(name)!=data:
                    ap.error(f'archived {name} differs from frozen record')
                (root/name).write_bytes(data)
            for name,digest in hashes.items():
                if Path(name).name!=name or archive.getinfo(name).file_size>64*1024*1024:
                    ap.error(f'unexpected file {name}')
                data = archive.read(name)
                if hashlib.sha256(data).hexdigest()!=digest:
                    ap.error(f'checksum mismatch: {name}')
                (root/name).write_bytes(data)
        subprocess.run([sys.executable,'-B',ROOT/'tools/multitrack_eval.py','--split','holdout',
                        '--dir',root,'--score-only'], check=True, stdout=subprocess.PIPE)
        actual = (root/'multitrack_metrics.json').read_bytes()
        if actual!=expected:
            ap.error('metrics differ from frozen report')
    score = json.loads(actual)['overall']
    print(json.dumps(dict(identical=True,sha256=hashlib.sha256(actual).hexdigest(),
                          precision=score['precision'],recall=score['recall'],f1=score['f1']),indent=2))


if __name__=='__main__':
    main()
