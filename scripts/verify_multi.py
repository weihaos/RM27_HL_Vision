#!/usr/bin/env python3
"""Build, run unit tests, and check a fresh development video replay. No holdout inference."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PYTHON = [sys.executable, '-B']


def run(*args, quiet=False):
    print('+', *args, flush=True)
    return subprocess.run(args, cwd=ROOT, check=True,
                          stdout=subprocess.PIPE if quiet else None, text=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check_outputs(folder, exe):
    """Cross-check the minimal output against full diagnostic mode and exported data."""
    video = folder/'crossing.avi'
    cfg = ROOT/'configs/pose_synthetic.yml'
    flags = ['--pose', cfg, '--second-radius-m', '0.25']
    minimal = folder/'single.jsonl'
    run(exe, video, minimal, '--multi-only', *flags)
    dest = folder/'export'
    run(*PYTHON, 'tools/pose_export.py', video, dest, '--multi', '--csv-only', '--exe', exe, *flags)
    full = [json.loads(x) for x in (folder/'crossing.jsonl').read_text().splitlines()]
    one = [json.loads(x) for x in minimal.read_text().splitlines()]
    primary = rows(dest/'RM27-multi.csv')
    others = rows(dest/'RM27-tracks.csv')
    require(len(full)==len(one)==len(primary)>0, 'nonconsecutive outputs')
    require(len(others)==sum(len(r['tracks']) for r in full), 'track CSV length mismatch')
    observed = iter(others)
    for i,(diag, output, row) in enumerate(zip(full, one, primary)):
        b = diag['body']
        require(output['frame']==i==int(row['frame']) and output['body']==b, 'primary mismatch')
        require(not {'primary','detections','tracks'}.intersection(output), 'multiple outputs')
        require(int(row['valid'])==int(b is not None), 'invalid validity flag')
        for key in ('pitch_deg','yaw_deg','distance_m'):
            require((float(row[key])==b[key]) if b else row[key]=='', 'stale or inconsistent data')
        for track in diag['tracks']:
            detail = next(observed)
            require(int(detail['frame'])==i and int(detail['track_id'])==track['track_id']
                    and [float(detail[f'radius_{j}_m']) for j in range(2)]==track['radii_m'],
                    'wrong ID, frame or radii in track CSV')
    return dict(primary_rows=len(primary), track_rows=len(others))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build', type=Path, default=ROOT/'build-verify')
    ap.add_argument('--output', type=Path, help='fresh output directory (default data/verify-*)')
    args = ap.parse_args()
    build = args.build.resolve()
    if args.output:
        folder = args.output.resolve()
        folder.mkdir(parents=True, exist_ok=False)
    else:
        (ROOT/'data').mkdir(exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix='verify-', dir=ROOT/'data'))
    exe = build/'rm27_video'
    run('cmake','-S',ROOT,'-B',build,'-DCMAKE_BUILD_TYPE=Release',
        '-DRM27_POSE=ON','-DRM27_TOOLS=ON','-DBUILD_TESTING=ON')
    run('cmake','--build',build,'--parallel','4')
    run('ctest','--test-dir',build,'--output-on-failure')
    os.environ['RM27_TEST_VIDEO_EXE'] = str(exe)
    run(*PYTHON,'-m','unittest','discover','-s','tests','-v')
    evaluator = [*PYTHON, 'tools/multitrack_eval.py','--split','dev','--dir',folder]
    run(*evaluator,'--prepare')
    run(*evaluator,'--run',exe,quiet=True)
    metrics = folder/'multitrack_metrics.json'
    first = metrics.read_bytes()
    run(*evaluator,'--score-only',quiet=True)
    require(metrics.read_bytes()==first, 're-scoring changed the report')
    report = json.loads(first)
    score = report['overall']
    counts = score['counts']
    require(all(counts[k]==0 for k in ('primary_inconsistent','primary_missing_with_tracks',
                                        'empty_outputs','hidden_outputs','switches_visible')),
            'association invariants failed')
    require(counts['primary_present']>0 and counts['primary_matched']==counts['primary_present'],
            'bad primary observations')
    # Development regression limits only. Not field-accuracy requirements.
    require(score['precision']>=.99 and score['recall']>=.95
            and score['all_matched']['center_m']['mae']<.04, 'synthetic development regression')
    summary = dict(split=report['split'], domain=report['domain'], status='pass',
                   binary_sha256=report['binary_sha256'], manifest_sha256=report['manifest_sha256'],
                   **check_outputs(folder,exe), precision=score['precision'], recall=score['recall'],
                   mean_center_error_m=score['all_matched']['center_m']['mae'])
    (folder/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2), folder)


if __name__ == '__main__':
    main()
