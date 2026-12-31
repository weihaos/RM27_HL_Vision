"""Offline synthetic multitrack evaluation, one source file per scene.

python3 -B tools/multitrack_eval.py --dir data/multi-dev --split dev --prepare
python3 -B tools/multitrack_eval.py --dir data/multi-dev --run build/rm27_video
python3 -B tools/multitrack_eval.py --dir data/multi-dev --score-only

For an independent test use --split holdout in a separate directory. Prepare
before freezing the executable. Neither truth nor physical radii are CLI inputs.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

import body_synth as base
from synthetic_stress import emit, PAD, PITCH

ROOT = Path(__file__).resolve().parents[1]
CALIB = ROOT/'configs/pose_synthetic.yml'
PATTERNS = ROOT/'configs/patterns.json'
SOURCES = [CALIB, PATTERNS, Path(__file__).resolve(), ROOT/'tools/body_synth.py',
           ROOT/'tools/synthetic_stress.py']
CASES = ('crossing', 'mixed')
GATE_M = .35
# Each clip starts and ends with 0.5 s of blank frames. Each pair lists the
# nearer car first, and each tuple contains its two alternating physical radii.
PROTOCOL = {
    'dev': (50, 6, 270308, {
        'crossing': [('red','3',.21,.28),('red','3',.30,.23)],
        'mixed': [('blue','1',.22,.27),('red','4',.29,.20)]}),
    'holdout': (72, 7, 270921, {
        'crossing': [('blue','4',.305,.215),('blue','4',.225,.285)],
        'mixed': [('red','7',.195,.275),('blue','3',.295,.235)]}),
}


def motion(split, case, j, t, seconds):
    """Smooth signed spin and opposite lateral motion, sampled in seconds."""
    s = 1-2*j
    u = 2*t/seconds-1
    if split=='dev':
        x = s*.98*u
        y = -.06 if case=='crossing' else -.045+.13*s
        z = 2.82+.91*j+.08*math.sin(t+.6*j)
        omega = s*(2.6+.75*j)
        theta = .59+1.02*j+omega*t
    else:
        x = -s*(1.09*math.sin(1.38*u)+.075*math.sin(2.7*t+j))
        y = -.04+.027*math.cos(1.8*t+.6*j)
        if case=='mixed':
            y -= .147*s
        z = 3.04+.96*j+.14*math.cos(1.26*t+.9*j)
        theta = -1.05+.86*j-s*(3.65*t+.9*math.sin(1.6*t+j))
        omega = -s*(3.65+1.44*math.cos(1.6*t+j))
    return np.array([x,y,z]),theta,omega


def geometry(center, theta, radii, camera):
    """Opaque chassis silhouette and a mask of its front-facing plate areas."""
    (w,h),K,D,dims = camera
    hull = []
    area = np.zeros((h,w),np.uint8)
    for j in range(4):
        a = theta + j*math.pi/2
        c,s = math.cos(a),math.sin(a)
        radial = np.array([s,0.,-c])
        pos = center+radii[j%2]*radial
        plane = np.array([[c,0,s],[0,1,0]])
        corners = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*(.5*dims)
        quad = cv.projectPoints(corners@plane+pos,np.zeros(3),np.zeros(3),K,D)[0]
        quad = np.rint(quad).astype(np.int32)
        hull.extend(quad)
        if pos@radial < -1e-6:
            cv.fillConvexPoly(area,quad,1)
    silhouette = cv.convexHull(np.array(hull))
    return silhouette,area


def render(folder, split, case):
    fps,seconds,seed,cases = PROTOCOL[split]
    rng = np.random.default_rng(seed+CASES.index(case))
    camera = base.geometry(CALIB)
    (width,height), K,D,dims = camera
    pix = np.indices((height,width),dtype=np.float32)[::-1].transpose(1,2,0).copy()
    rays = cv.undistortPoints(pix.reshape(-1,1,2),K,D).reshape(pix.shape)
    patterns = json.loads(PATTERNS.read_text())
    specs = cases[case]
    textures = [[emit(patterns[label],None,rng) for _ in range(4)]
                for team,label,*rs in specs]
    tex = np.array([[17*PITCH/dims[0],0,PAD+8.5*PITCH],
                    [0,15*PITCH/dims[1],PAD+7.5*PITCH],[0,0,1.]])
    video = folder/f'{case}.avi'
    writer = cv.VideoWriter(str(video),cv.VideoWriter_fourcc(*'FFV1'),fps,(width,height))
    if not writer.isOpened():
        raise RuntimeError('FFV1 encoder unavailable')
    records = []
    try:
        for i in range(fps*(seconds+1)):
            n = i-fps//2
            t = n/fps
            image = np.full((height,width,3),22,np.uint8)
            cars, masks = [], []
            if 0 <= n < seconds*fps:
                # Draw the distant car first. Only nearer opaque geometry can
                # cover its visible light-emitting surfaces.
                for j in (1,0):
                    team,label,*rs = specs[j]
                    p,theta,omega = motion(split,case,j,t,seconds)
                    hidden = ((j==0 and fps<=n<fps+3) or
                              (j==1 and (seconds-2)*fps<=n<(seconds-2)*fps+2*fps//3))
                    hull,mask = geometry(p,theta,rs,camera)
                    car = dict(uid=j,team=team,label=label,radii_m=rs,center_m=p.tolist(),
                               theta_rad=theta,omega_rad_s=omega,forced_hidden=hidden,
                               area_px=cv.countNonZero(mask))
                    cars.append(car)
                    if hidden:
                        mask.fill(0)
                    else:
                        cv.fillConvexPoly(image,hull,(18,18,18))
                        for old in masks:
                            cv.fillConvexPoly(old,hull,0)
                        buf = image if team=='red' else image[:,:,::-1]
                        for k,texture in enumerate(textures[j]):
                            base.RADIUS = rs[k%2]
                            gain = .98+.09*math.sin(2.1*t+.3*j)
                            base.render_board(buf,rays,texture*gain,tex,p,
                                              theta+k*math.pi/2,camera,rng)
                    masks.append(mask)
                for car,mask in zip(cars,masks):
                    car['visible_px'] = cv.countNonZero(mask)
            records.append(dict(frame=i,time_s=i/fps,cars=cars))
            writer.write(image)
    finally:
        writer.release()
    out = dict(domain='synthetic_only',split=split,case=case,fps=fps,
               seed=seed+CASES.index(case),frames=records)
    (folder/f'{case}.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(f'Rendered {case}: {len(records)} frames',flush=True)


def verify(folder, split, case):
    fps,seconds,_,_ = PROTOCOL[split]
    clip = json.loads((folder/f'{case}.json').read_text())
    cap = cv.VideoCapture(str(folder/f'{case}.avi'))
    if (clip['split']!=split or clip['fps']!=fps or cap.get(cv.CAP_PROP_FPS)!=fps
            or len(clip['frames'])!=fps*(seconds+1)):
        raise ValueError('Bad split, duration or frame rate')
    for i,g in enumerate(clip['frames']):
        ok,image = cap.read()
        present = fps//2 <= i < fps//2+fps*seconds
        if (not ok or image.shape!=(720,1280,3) or g['frame']!=i
                or len(g['cars'])!=2*int(present) or bool(image.max()>100)!=present):
            raise ValueError(f'Invalid frame {case}/{i}')
        for c in g['cars']:
            if (not 0<=c['visible_px']<=c['area_px'] or c['area_px']<=0
                    or (c['forced_hidden'] and c['visible_px'])):
                raise ValueError('Invalid visibility mask')
    if cap.read()[0]:
        raise ValueError('Extra frames')
    cap.release()


def matches(cars, tracks):
    """Exact maximum cardinality, then minimum 3D distance, for <=2 cars."""
    choices = []
    for c in cars:
        cand = [(-1,0.)]
        for i,b in enumerate(tracks):
            d = math.dist(c['center_m'],b['center_m'])
            if c['team']==b['team'] and c['label']==b['label'] and d<=GATE_M:
                cand.append((i,d))
        choices.append(cand)
    from itertools import product
    best, cost = {}, (0,0.)
    for pair in product(*choices):
        mapping = {c['uid']:i for c,(i,d) in zip(cars,pair) if i>=0}
        value = (-len(mapping),sum(d for i,d in pair))
        if value<cost and len(set(mapping.values()))==len(mapping):
            best,cost = mapping,value
    return best


def errors(c,b):
    a,b0 = sorted(c['radii_m'])
    x,y = sorted(b['radii_m'])
    px,py,pz = c['center_m']
    yaw = math.degrees(math.atan2(px,pz))
    pitch = math.degrees(math.atan2(-py,math.hypot(px,pz)))
    return dict(center_m=math.dist(c['center_m'],b['center_m']),
                radii_pair_m=(abs(a-x)+abs(b0-y))/2,
                small_radius_m=abs(a-x),large_radius_m=abs(b0-y),
                omega_rad_s=abs(c['omega_rad_s']-b['omega_rad_s']),
                yaw_deg=abs((b['yaw_deg']-yaw+180)%360-180),
                pitch_deg=abs(b['pitch_deg']-pitch))


def validate(row, frame):
    if row['frame']!=frame or 'body' not in row or not isinstance(row['tracks'],list):
        raise ValueError(f'Invalid schema or frame order at {frame}')
    seen,used = set(),set()
    for b in row['tracks']:
        ids = b['indices']
        vals = b['center_m']+b['radii_m']+[b[k] for k in ('omega_rad_s','yaw_deg','pitch_deg')]
        if (type(b['track_id']) is not int or b['track_id'] in seen
                or b['state'] not in ('tentative','tracking')
                or len(b['center_m'])!=3 or len(b['radii_m'])!=2
                or not all(math.isfinite(v) for v in vals)
                or not ids or len(set(ids))!=len(ids) or used.intersection(ids)
                or any(type(i) is not int or not 0<=i<len(row['detections']) for i in ids)):
            raise ValueError(f'Invalid track or reused observation at frame {frame}')
        seen.add(b['track_id'])
        used.update(ids)


def recovery(history):
    """Compare consecutive visibility runs, never borrowing a more distant ID."""
    from itertools import groupby
    runs = [list(rows) for _,rows in groupby(history,lambda p:p[1])]
    gaps = []
    for i,run in enumerate(runs):
        if run[0][1]=='visible':
            continue
        prev = [p for p in runs[i-1] if p[2] is not None] if i else []
        post = [p for p in runs[i+1] if p[2] is not None] if i+1<len(runs) else []
        gaps.append(dict(kind=run[0][1],frame=run[0][0],hidden_frames=len(run),
            before_id=prev[-1][2] if prev else None,after_id=post[0][2] if post else None,
            same_id=prev[-1][2]==post[0][2] if prev and post else None,
            frames_to_first_match=post[0][0]-run[-1][0]-1 if post else None))
    return gaps


def score(clip,pred):
    from collections import Counter
    rows = [json.loads(s) for s in pred.read_text().splitlines()]
    if len(rows)!=len(clip['frames']):
        raise ValueError('Missing or extra frames')
    totals = Counter()
    # Ensure zero-count failures and denominators are always explicit in JSON.
    for key in ('frames empty_frames empty_outputs visible hidden partial clear '
                'matched missed false_positive tracking matched_partial matched_clear '
                'switches_visible switches_including_returns hidden_outputs '
                'primary_present primary_matched primary_inconsistent '
                'primary_missing_with_tracks primary_truth_changes stable_eligible').split():
        totals[key] = 0
    history = {0:[],1:[]}
    ages,last,last_visible = Counter(),{},{}
    samples,failures = [],[]
    prev_main = None
    for g,row in zip(clip['frames'],rows):
        f = g['frame']
        validate(row,f)
        tracks,primary = row['tracks'],row['body']
        vis = [c for c in g['cars'] if c['visible_px']]
        hid = [c for c in g['cars'] if not c['visible_px']]
        assigned = matches(vis,tracks)
        surplus = [b for i,b in enumerate(tracks) if i not in assigned.values()]
        totals.update(frames=1,visible=len(vis),hidden=len(hid),
            matched=len(assigned),missed=len(vis)-len(assigned),
            false_positive=len(surplus),hidden_outputs=len(matches(hid,surplus)),
            empty_frames=int(not g['cars']),empty_outputs=0 if g['cars'] else len(tracks))
        main_uid = None
        if primary is None:
            totals['primary_missing_with_tracks'] += int(bool(tracks))
        else:
            totals['primary_present'] += 1
            totals['primary_inconsistent'] += int(primary not in tracks)
            main_uid = next((u for u,j in assigned.items() if tracks[j]==primary),None)
            totals['primary_matched'] += int(main_uid is not None)
        if main_uid is not None and prev_main is not None and prev_main!=main_uid:
            totals['primary_truth_changes'] += 1
        prev_main = main_uid
        missed,switched = [],[]
        for c in hid:
            u = c['uid']
            history[u].append((f,'forced' if c['forced_hidden'] else 'covered',None))
            ages[u] = 0
            last_visible.pop(u,None)
        for c in vis:
            u = c['uid']
            stable = ages[u]>=clip['fps']//2
            ages[u] += 1
            totals['stable_eligible'] += int(stable)
            kind = 'partial' if c['visible_px']<c['area_px'] else 'clear'
            totals[kind] += 1
            if u not in assigned:
                history[u].append((f,'visible',None))
                missed.append(u)
                continue
            b = tracks[assigned[u]]
            track = b['track_id']
            history[u].append((f,'visible',track))
            totals['matched_'+kind] += 1
            tracked = b['state']=='tracking'
            totals['tracking'] += int(tracked)
            if u in last and last[u]!=track:
                totals['switches_including_returns'] += 1
                switched.append(u)
            if u in last_visible and last_visible[u]!=track:
                totals['switches_visible'] += 1
            last[u] = last_visible[u] = track
            samples.append((stable and tracked,errors(c,b)))
        if missed or surplus or switched or (primary is not None and primary not in tracks):
            failures.append(dict(frame=f,missed_uid=missed,changed_uid=switched,
                                 surplus_ids=[t['track_id'] for t in surplus]))
    extra = dict(recovery={u:recovery(h) for u,h in history.items()},failures=failures)
    return totals,samples,extra


def summarize(counts,samples):
    def ratio(n,d):
        return n/d if d else None
    def stats(rows):
        metrics = dict(count=len(rows))
        for k in rows[0] if rows else ():
            v = np.array([r[k] for r in rows])
            metrics[k] = dict(mae=float(v.mean()),p50=float(np.median(v)),
                              p95=float(np.percentile(v,95)),max=float(v.max()))
        return metrics
    tp = counts['matched']
    fp,fn = counts['false_positive'],counts['missed']
    return dict(counts=counts,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                f1=ratio(2*tp,2*tp+fp+fn),all_matched=stats([r for ok,r in samples]),
                stable_tracking=stats([r for ok,r in samples if ok]))


def hashes(folder,split):
    return dict(split=split,sources={str(p.relative_to(ROOT)):base.sha(p) for p in SOURCES},
                files={p.name:base.sha(p) for case in CASES for ext in ('avi','json')
                       for p in [folder/f'{case}.{ext}']})


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def main():
    from collections import Counter
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,required=True)
    p.add_argument('--split',choices=PROTOCOL)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--run',type=Path)
    mode.add_argument('--score-only',action='store_true')
    args = p.parse_args()
    cv.setNumThreads(1)
    folder = args.dir.resolve()
    manifest = folder/'manifest.json'
    if args.prepare:
        if not args.split:
            p.error('Specify --split dev or --split holdout for preparation')
        folder.mkdir(parents=True,exist_ok=True)
        if manifest.exists():
            raise ValueError('Use a fresh directory to preserve the frozen fixture')
        for case in CASES:
            render(folder,args.split,case)
            verify(folder,args.split,case)
        write(manifest,hashes(folder,args.split))
        return
    frozen = json.loads(manifest.read_text())
    split = args.split or frozen['split']
    if frozen!=hashes(folder,split):
        raise ValueError('Manifest differs from frozen sources or input files')
    log = folder/'run.json'
    if args.run:
        exe = args.run.resolve()
        digest = base.sha(exe)
        flags = ['--multi','--radius-m','0.25','--second-radius-m','0.25']
        for case in CASES:
            subprocess.run([exe,folder/f'{case}.avi',folder/f'{case}.jsonl','--pose',
                            CALIB,*flags],check=True)
            if base.sha(exe)!=digest:
                raise ValueError('Executable changed during inference')
        write(log,dict(binary_sha256=digest,manifest_sha256=base.sha(manifest),flags=flags,
                       predictions={c:base.sha(folder/f'{c}.jsonl') for c in CASES}))
    report = json.loads(log.read_text())
    if report['manifest_sha256']!=base.sha(manifest):
        raise ValueError('Inputs changed after inference')
    report.update(domain='synthetic_only',split=split,gate_m=GATE_M,
                  warmup_s_per_visible_run=.5,cases={})
    totals,samples = Counter(),[]
    for case in CASES:
        pred = folder/f'{case}.jsonl'
        if report['predictions'][case]!=base.sha(pred):
            raise ValueError('Stored predictions changed')
        gt = json.loads((folder/f'{case}.json').read_text())
        counts,rows,extra = score(gt,pred)
        totals.update(counts)
        samples.extend(rows)
        report['cases'][case] = dict(**summarize(counts,rows),**extra)
    report['overall'] = summarize(totals,samples)
    write(folder/'multitrack_metrics.json',report)
    print(json.dumps(report['overall'],indent=2))


if __name__=='__main__':
    main()
