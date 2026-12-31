"""Two independent synthetic holdouts. From the project root run
python3 -B tools/body_holdout.py --dir /tmp/holdout --prepare
python3 -B tools/body_holdout.py --dir /tmp/holdout --run build-body/rm27_video
python3 -B tools/body_holdout.py --dir /tmp/holdout --score-only
No radius override is passed. All four plates have identical symbols.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

import body_synth as scene
from synthetic_stress import emit, PAD, PITCH

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/pose_synthetic.yml'
PATTERNS = ROOT/'configs/patterns.json'
SOURCES = [CONFIG, PATTERNS, Path(__file__).resolve(), ROOT/'tools/body_synth.py',
           ROOT/'tools/synthetic_stress.py']
# fps, radius_m, seed, initial phase, direction
CASES = dict(A=(48, .21, 20270314, -1.04, 1), B=(90, .30, 20270926, 1.18, -1))


def setup(fps, radius):
    # Reuse the renderer and evaluator in an isolated process, one case at a time.
    scene.FPS, scene.RADIUS, scene.WARM = fps, radius, fps//2
    long_gap = fps*2//3
    scene.SCENES = (('sweep',4*fps,0,0,True), ('short_gap',3,0,0,False),
                    ('short_return',4*fps-3,0,0,True), ('long_gap',long_gap,0,0,False),
                    ('long_return',5*fps-long_gap,0,0,True))


def trajectory(t, phase, sign):
    # Continuous position, theta and signed angular rate. An analytic integral
    # avoids sampling-rate-dependent differentiation or numerical integration.
    center = np.array([.46*math.sin(.86*t+phase), -.08+.09*math.cos(.74*t-phase),
                       3.18+.42*math.sin(.63*t-.5*phase)])
    k = 2*math.pi/10.2
    omega = sign*(.65+4.1*math.cos(k*t+phase))
    theta = phase+sign*(.65*t+4.1/k*(math.sin(k*t+phase)-math.sin(phase)))
    return center, theta, omega


def render(folder, case):
    fps, radius, seed, phase, sign = CASES[case]
    setup(fps, radius)
    camera = scene.geometry(CONFIG)
    (width,height), K,D,dims = camera
    pix = np.indices((height,width),dtype=np.float32)[::-1].transpose(1,2,0).copy()
    rays = cv.undistortPoints(pix.reshape(-1,1,2),K,D).reshape(pix.shape)
    rng = np.random.default_rng(seed)
    pattern = json.loads(PATTERNS.read_text())['3']
    textures = [emit(pattern,None,rng) for _ in range(4)]
    tex = np.array([[17*PITCH/dims[0],0,PAD+8.5*PITCH],
                    [0,15*PITCH/dims[1],PAD+7.5*PITCH],[0,0,1.]])
    video = folder/f'{case}.avi'
    writer = cv.VideoWriter(str(video),cv.VideoWriter_fourcc(*'FFV1'),fps,(width,height))
    if not writer.isOpened():
        raise RuntimeError('FFV1 encoder unavailable')
    records = []
    try:
        for name,n,_,_,visible in scene.SCENES:
            for age in range(n):
                frame = len(records)
                t = frame/fps
                p,theta,omega = trajectory(t,phase,sign)
                image = np.full((height,width,3),22,np.uint8)
                faces = 0
                if visible:
                    gain = .95+.11*math.sin(2.1*t+phase)
                    for j,texture in enumerate(textures):
                        faces += int(scene.render_board(image,rays,texture*gain,tex,p,
                                    theta+j*math.pi/2,camera,rng))
                    if faces not in (1,2):
                        raise ValueError('Unexpected number of visible faces')
                records.append(dict(frame=frame,t_s=t,scene=name,age=age,center_m=p.tolist(),
                                    theta_rad=theta,omega_rad_s=omega,visible_faces=faces))
                writer.write(image)
    finally:
        writer.release()
    gt = dict(domain='synthetic_holdout_only',fps=fps,radius_m=radius,seed=seed,case=case,
              size_m=dims.tolist(),calibration_sha256=scene.sha(CONFIG),
              video_sha256=scene.sha(video),frames=records)
    (folder/f'{case}.json').write_text(json.dumps(gt,allow_nan=False)+'\n')
    with (folder/f'{case}.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow('frame t_s scene x_m y_m z_m radius_m theta_rad omega_rad_s wx_rad_s wy_rad_s wz_rad_s visible_faces'.split())
        for g in records:
            # Positive theta moves the near plate right. In right-handed camera
            # axes (X right, Y down, Z forward), its angular vector is -omega*Y.
            w.writerow([g['frame'],g['t_s'],g['scene'],*g['center_m'],radius,g['theta_rad'],
                        g['omega_rad_s'],0.,-g['omega_rad_s'],0.,g['visible_faces']])


def verify(folder, case):
    fps, radius, seed, phase, sign = CASES[case]
    gt = json.loads((folder/f'{case}.json').read_text())
    cap = cv.VideoCapture(str(folder/f'{case}.avi'))
    if cap.get(cv.CAP_PROP_FPS)!=fps or len(gt['frames'])!=13*fps:
        raise ValueError('Incorrect FPS or frame count')
    visible = 0
    for i,g in enumerate(gt['frames']):
        ok,img = cap.read()
        expected = not (4*fps<=i<4*fps+3 or 8*fps<=i<8*fps+2*fps//3)
        if (not ok or img.shape!=(720,1280,3) or bool(img.max()>100)!=expected or
            bool(g['visible_faces'])!=expected or g['frame']!=i):
            raise ValueError(f'Bad frame {case}/{i}')
        visible += int(expected)
        t,h = i/fps, 1e-5
        derived = (trajectory(t+h,phase,sign)[1]-trajectory(t-h,phase,sign)[1])/(2*h)
        if abs(derived-g['omega_rad_s'])>1e-7:
            raise ValueError('Angular velocity does not agree with theta')
    if cap.read()[0]:
        raise ValueError('Extra frames')
    cap.release()
    print(f'{case} {fps} fps, radius {radius} m, {visible}/{len(gt["frames"])} visible',flush=True)


def hashes(folder):
    return dict(sources={str(p.relative_to(ROOT)):scene.sha(p) for p in SOURCES},
                files={p.name:scene.sha(p) for case in CASES for ext in ('avi','json','csv')
                       for p in [folder/f'{case}.{ext}']})


def write(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir',type=Path,required=True)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument('--prepare',action='store_true')
    stage.add_argument('--run',type=Path)
    stage.add_argument('--score-only',action='store_true')
    args = parser.parse_args()
    folder = args.dir.resolve()
    manifest = folder/'manifest.json'
    cv.setNumThreads(1)
    if args.prepare:
        folder.mkdir(parents=True,exist_ok=True)
        if manifest.exists():
            raise ValueError('Use a fresh output directory for a new fixture')
        for case in CASES:
            render(folder,case)
            verify(folder,case)
        write(manifest,hashes(folder))
        return
    if hashes(folder)!=json.loads(manifest.read_text()):
        raise ValueError('Source, calibration, video or truth changed after preparation')
    if args.run:
        exe = args.run.resolve()
        digest = scene.sha(exe)
        for case in CASES:
            subprocess.run([exe,folder/f'{case}.avi',folder/f'{case}.jsonl',
                            '--pose',CONFIG,'--body'],check=True)
            if scene.sha(exe)!=digest:
                raise ValueError('Binary changed')
        write(folder/'run.json',dict(binary_sha256=digest,
              prediction_sha256={c:scene.sha(folder/f'{c}.jsonl') for c in CASES}))
    report = json.loads((folder/'run.json').read_text())
    report['manifest_sha256'] = scene.sha(manifest)
    report['radius_override'] = False
    report['cases'] = {}
    for case,params in CASES.items():
        setup(*params[:2])
        pred = folder/f'{case}.jsonl'
        if scene.sha(pred)!=report['prediction_sha256'][case]:
            raise ValueError('Predictions changed after inference')
        gt = json.loads((folder/f'{case}.json').read_text())
        result = scene.score(gt,pred)
        result['stable_eligible'] = sum(g['age']>=scene.WARM and g['visible_faces']>0
                                         for g in gt['frames'])
        report['cases'][case] = result
        print(case,result['overall'],result['gaps'])
    write(folder/'holdout_metrics.json',report)


if __name__=='__main__':
    main()
