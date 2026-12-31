"""Offline, synthetic-only body observations. Run from the project root.

python3 tools/body_synth.py --dir data/body_synth --exe build-body/rm27_video
Use --generate-only to render once, --reuse to rerun inference, --score-only to
audit stored predictions. The executable receives no truth or plate indices.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import cv2 as cv
import numpy as np

FPS, SEED, RADIUS = 60, 270136, .25
WARM = FPS // 2   # fixed before inference, from scene start, never from first success
# Name, frames, velocity along X (m/s), signed angle rate (rad/s), visible.
SCENES = (
    ('static', 90, 0, 0, True),
    ('lateral', 120, .45, 0, True),
    ('spin_pos_2', 150, 0, 2, True),
    ('spin_neg_2', 150, 0, -2, True),
    ('spin_pos_6', 150, 0, 6, True),
    ('spin_neg_6', 150, 0, -6, True),
    ('short_gap', 3, 0, -6, False),
    ('short_return', 90, 0, -6, True),
    ('long_gap', 36, 0, -6, False),
    ('long_return', 90, 0, -6, True),
)


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
        return h.hexdigest()


def geometry(config):
    f = cv.FileStorage(str(config), cv.FILE_STORAGE_READ)
    if not f.isOpened():
        raise ValueError('Missing synthetic camera config')
    def seq(n):
        return np.array([n.at(i).real() for i in range(n.size())])
    size = tuple(int(f.getNode('image_'+k).real()) for k in ('width','height'))
    K = seq(f.getNode('camera_matrix')).reshape(3, 3)
    D = seq(f.getNode('distort_coeffs'))
    dims = seq(f.getNode('plate_sizes_m').getNode('all'))
    reference = f.getNode('reference_only').real()
    f.release()
    if size != (1280, 720) or reference != 1 or not np.allclose(dims, [.17, .15]):
        raise ValueError('Expected pose_synthetic.yml test fixture')
    return size, K, D, dims


def render_board(image, rays, texture, tex_from_m, center, theta, camera, rng):
    _, K, D, dims = camera
    s, c = math.sin(theta), math.cos(theta)
    radial = np.array([s, 0., -c])
    pos = center + RADIUS*radial
    # Visibility of the outward face of a convex body.
    if radial @ pos >= -1e-6:
        return False
    plane = np.column_stack(([c,0.,s], [0.,1.,0.], pos))
    corners = np.array([[-1,-1],[1,-1],[1,1],[-1,1]]) * (.5*dims)
    xyz = np.c_[corners, np.ones(4)] @ plane.T
    quad = cv.projectPoints(xyz, np.zeros(3), np.zeros(3), K, D)[0].reshape(4, 2)
    x, y, w, h = cv.boundingRect(quad.astype(np.float32))
    x, y, w, h = x-9, y-9, w+18, h+18
    if x<1 or y<1 or x+w>=image.shape[1] or y+h>=image.shape[0]:
        raise ValueError('Test fixture left the field of view')
    # Area-integrate at 3x linear resolution. Interpolate normalized rays with
    # a one-pixel margin, then intersect the rays with the actual moving plane.
    field = rays[y-1:y+h+1,x-1:x+w+1]
    fine = cv.resize(field,None,fx=3,fy=3,interpolation=cv.INTER_LINEAR)[3:-3,3:-3]
    coords = cv.perspectiveTransform(fine, tex_from_m @ np.linalg.inv(plane))
    light = cv.remap(texture,coords,None,cv.INTER_LINEAR)
    light = cv.resize(light,(w,h),interpolation=cv.INTER_AREA)
    light = .64*light + .68*cv.GaussianBlur(light,(7,7),.62)
    patch = image[y:y+h,x:x+w]
    glow = light[:,:,None] * np.float32([27,83,310])
    patch[:] = np.clip(patch + glow + rng.normal(0,1.5,patch.shape),0,255).astype(np.uint8)
    return True


def generate(config, video, truth):
    sys.path.insert(0,str(config.parent.parent/'tools'))
    from synthetic_stress import emit, PAD, PITCH
    patterns = json.loads((config.parent/'patterns.json').read_text())
    camera = geometry(config)
    (width,height), K,D,dims = camera
    pix = np.indices((height,width),dtype=np.float32)[::-1].transpose(1,2,0).copy()
    rays = cv.undistortPoints(pix.reshape(-1,1,2),K,D).reshape(pix.shape)
    rng = np.random.default_rng(SEED)
    # Four identical labels. The simulator's physical slot is never a reading.
    textures = [emit(patterns['3'],None,rng) for _ in range(4)]
    tex_from_m = np.array([[17*PITCH/dims[0],0,PAD+8.5*PITCH],
                           [0,15*PITCH/dims[1],PAD+7.5*PITCH],[0,0,1.]])
    writer = cv.VideoWriter(str(video),cv.VideoWriter_fourcc(*'FFV1'),FPS,(width,height))
    if not writer.isOpened():
        raise RuntimeError('FFV1 encoder unavailable')
    records = []
    x, theta = -.45, .56
    try:
        for scene,frames,vx,omega,visible in SCENES:
            for i in range(frames):
                center = np.array([x,-.1,3.])
                image = np.full((height,width,3),22,np.uint8)
                count = 0
                if visible:
                    for j,tex in enumerate(textures):
                        count += int(render_board(image,rays,tex,tex_from_m,center,
                                                  theta+j*math.pi/2,camera,rng))
                    if count not in (1,2):
                        raise ValueError('Unexpected number of projected faces')
                records.append(dict(frame=len(records),scene=scene,age=i,center_m=center.tolist(),
                                    omega_rad_s=omega,theta_rad=theta,visible_faces=count))
                writer.write(image)
                x += vx/FPS
                theta += omega/FPS
    finally:
        writer.release()
    cap = cv.VideoCapture(str(video))
    ok = (cap.isOpened() and int(cap.get(cv.CAP_PROP_FRAME_COUNT)) == len(records)
          and abs(cap.get(cv.CAP_PROP_FPS)-FPS) < .01)
    cap.release()
    if not ok:
        raise RuntimeError('Incomplete synthetic video')
    truth.write_text(json.dumps(dict(domain='synthetic_only',seed=SEED,fps=FPS,radius_m=RADIUS,
        size_m=dims.tolist(),calibration_sha256=sha(config),video_sha256=sha(video),frames=records))+'\n')


def errors(g,b):
    p = np.asarray(g['center_m'])
    x,y,z = p
    yaw = math.degrees(math.atan2(x,z))
    pitch = math.degrees(math.atan2(-y,math.hypot(x,z)))
    return dict(center_m=float(np.linalg.norm(b['center_m']-p)),
                distance_m=abs(b['distance_m']-float(np.linalg.norm(p))),
                yaw_deg=abs((b['yaw_deg']-yaw+180)%360-180),pitch_deg=abs(b['pitch_deg']-pitch),
                omega_rad_s=abs(b['omega_rad_s']-g['omega_rad_s']),radius_m=abs(b['radius_m']-RADIUS))


def metrics(samples):
    rows = [errors(g,b) for g,b in samples if g['age']>=WARM and g['visible_faces']
            and b and b['state']=='tracking']
    result = dict(stable_count=len(rows))
    if rows:
        for k in rows[0]:
            x = np.array([r[k] for r in rows])
            result[k] = dict(mae=float(x.mean()),p50=float(np.median(x)),
                             p95=float(np.percentile(x,95)),max=float(x.max()))
    return result


def score(truth,pred):
    rows = [json.loads(line) for line in pred.read_text().splitlines()]
    if len(rows)!=len(truth['frames']):
        raise ValueError('Missing or extra predictions')
    pairs = []
    for i,(g,r) in enumerate(zip(truth['frames'],rows)):
        if g['frame']!=i or r['frame']!=i or 'body' not in r:
            raise ValueError(f'Frame mismatch or missing body field at {i}')
        b = r['body']
        if b is not None:
            ids = b['indices']
            if (b['state'] not in ('tentative','tracking') or not ids or len(set(ids))!=len(ids)
                or any(not isinstance(k,int) or not 0<=k<len(r['detections']) for k in ids)):
                raise ValueError(f'Bad state or observation indices at {i}')
            if not all(math.isfinite(v) for v in errors(g,b).values()):
                raise ValueError(f'Non-finite pose at {i}')
        pairs.append((g,b))
    def summary(group):
        obs = [b for g,b in group if g['visible_faces']]
        outs = [b for b in obs if b]
        ids = [b['track_id'] for b in outs]
        tracked = sum(b['state']=='tracking' for b in outs)
        return dict(frames=len(group),visible=len(obs),output=len(outs),tracking=tracked,
            coverage=len(outs)/len(obs) if obs else None,
            tracking_coverage=tracked/len(obs) if obs else None,
            visible_two=sum(g['visible_faces']==2 for g,b in group),
            multiple_measurements=sum(len(b['indices'])>1 for b in outs),
            track_changes=sum(a!=b for a,b in zip(ids,ids[1:])),
            outputs_while_hidden=sum(b is not None and not g['visible_faces'] for g,b in group),
            stable_errors=metrics(group))
    report = {k:v for k,v in truth.items() if k!='frames'}
    report.update(warmup_frames_per_scene=WARM,overall=summary(pairs),scenes={},gaps={})
    for name,_,_,_,visible in SCENES:
        group = [(g,b) for g,b in pairs if g['scene']==name]
        report['scenes'][name] = summary(group)
        if visible:
            continue
        start, stop = group[0][0]['frame'], group[-1][0]['frame']+1
        previous = next(((g,b) for g,b in reversed(pairs[:start]) if b),None)
        later = [(g,b) for g,b in pairs[stop:] if g['scene']==name.replace('gap','return') and b]
        prior = previous[1]['track_id'] if previous else None
        first = later[0][1]['track_id'] if later else None
        report['gaps'][name] = dict(first_hidden_frame=start,hidden_frames=stop-start,
            before_id=prior,before_frame=previous[0]['frame'] if previous else None,
            after_id=first,same_id=first==prior if first is not None and prior is not None else None,
            frames_to_first_output=later[0][0]['frame']-stop if later else None,
            frames_to_tracking=next((g['frame']-stop for g,b in later if b['state']=='tracking'),None))
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--dir',type=Path,required=True)
    p.add_argument('--exe',type=Path,default=Path('build-body/rm27_video'))
    p.add_argument('--report',type=Path)
    mode = p.add_mutually_exclusive_group()
    for flag in ('--generate-only','--reuse','--score-only'):
        mode.add_argument(flag,action='store_true')
    a = p.parse_args()
    cv.setNumThreads(1)
    config = a.root.resolve()/'configs/pose_synthetic.yml'
    a.dir.mkdir(parents=True,exist_ok=True)
    video,truth,pred = (a.dir/s for s in ('body.avi','truth.json','predictions.jsonl'))
    if not (a.score_only or a.reuse):
        generate(config,video,truth)
    if not a.generate_only:
        gt = json.loads(truth.read_text())
        if gt['video_sha256']!=sha(video) or gt['calibration_sha256']!=sha(config):
            raise ValueError('Video or calibration changed')
        if not a.score_only:
            subprocess.run([a.exe.resolve(),video,pred,'--pose',config,'--body'],check=True)
        report = score(gt,pred)
        dst = a.report or a.dir/'metrics.json'
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(report['overall'],indent=2,allow_nan=False))
