"""Offline detector + calibrated pose regression on rendered synthetic rectangles."""
import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from evaluate import box, iou
from synthetic_stress import emit, PITCH, PAD, REF, SYMBOLS

W,H = 1280,720
K = np.array([[880.,0.,639.5],[0.,865.,359.5],[0.,0.,1.]])
D = np.array([-.12,.025,.0008,-.0005,.001])
MM = np.array([[-85,-75,0],[85,-75,0],[85,75,0],[-85,75,0]],float)

def render(root):
    rng=np.random.default_rng(20270106)
    patterns=json.loads(Path('configs/patterns.json').read_text())
    # Inverse the synthetic camera distortion only for the renderer.
    grid=np.indices((H,W),dtype=np.float32)[::-1].transpose(1,2,0).copy()
    inverse=cv.undistortPoints(grid.reshape(-1,1,2), K,D,P=K).reshape(H,W,2)
    clip=cv.VideoWriter(str(root/'panels.avi'),cv.VideoWriter_fourcc(*'FFV1'),30,(W,H))
    if not clip.isOpened():
        raise RuntimeError('FFV1 encoder unavailable')
    truth=[]
    for distance in (2,3,5):
        for angle in (0,35,65):
            for i in range(12):
                label=SYMBOLS[i%6]
                color='red' if i<6 else 'blue'
                yaw,pitch,roll=np.deg2rad(rng.uniform([-15,-9,-6],[15,9,6]))
                axes=cv.Rodrigues(np.array([0.,yaw,0.]))[0] @ cv.Rodrigues(np.array([pitch,0.,0.]))[0]
                t=axes[:,2]*distance
                R=axes @ cv.Rodrigues(np.array([0.,(-1)**i*np.deg2rad(angle),0.]))[0] @ cv.Rodrigues(np.array([0.,0.,roll]))[0]
                points=cv.projectPoints(MM*.001,R,t,K,None)[0].reshape(4,2)
                mat=cv.getPerspectiveTransform(REF*PITCH+PAD,points.astype('float32'))
                light=cv.warpPerspective(emit(patterns[label],None,rng),mat,(W,H))
                light=cv.remap(light,inverse,None,cv.INTER_LINEAR)
                light=cv.GaussianBlur(light,(5,5),.6)
                bgr=np.float32([25,88,310] if color=='red' else [310,108,28])
                clip.write(np.clip(12+light[:,:,None]*bgr,0,255).astype('uint8'))
                uv=cv.projectPoints(MM*.001,R,t,K,D)[0].reshape(4,2)
                truth.append(dict(team=color,label=label,distance=distance,tilt=angle,quad=uv.tolist(),
                                  t=t.tolist(), R=R.tolist(),yaw=np.rad2deg(yaw),pitch=np.rad2deg(pitch)))
    clip.release()
    (root/'truth.json').write_text(json.dumps(truth))
    return truth

def summary(g):
    counts=Counter()
    err=[]
    for truth,row in g:
        matches=[d for d in row['detections'] if (d['label'],d['team'])==(truth['label'],truth['team'])
                 and iou(box(d),box(truth))>=0.5]
        if len(matches)!=1:
            counts['missing_or_multiple_matches']+=1
            continue
        p=matches[0]['pose']
        counts[p['status']]+=1
        if not p['best']:continue
        best=p['best']
        t=best['position_m']
        R=np.array(best['R_camera_from_plate'])
        ang=best['bearing']
        if p['orientation_ambiguous']:counts['ambiguous_among_ok']+=1
        # Recover the nearest rotation after JSON decimal rounding.
        u,_,v=np.linalg.svd(R)
        dr=(u@v)@np.array(truth['R']).T
        err.append([abs(ang['yaw_deg']-truth['yaw']),abs(ang['pitch_deg']-truth['pitch']),
                    1000*abs(best['range_m']-truth['distance']),
                    1000*np.linalg.norm(np.subtract(t,truth['t'])),
                    np.rad2deg(np.arccos(np.clip((np.trace(dr)-1)/2,-1,1)))])
    fields=['abs_yaw_deg','abs_pitch_deg','abs_range_mm','position_mm','rotation_deg']
    result={'frames':len(g),'counts':dict(counts)}
    if err:
        result['conditional_errors']={k:dict(zip(['p50','p95'],np.percentile(v,[50,95])))
                                      for k,v in zip(fields,np.array(err).T)}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe',type=Path,default=Path('build-pose/rm27_video'))
    p.add_argument('--dir',type=Path,default=Path('data/pose_replay'))
    p.add_argument('--report',type=Path,default=Path('results/pose/replay.json'))
    a=p.parse_args()
    cv.setNumThreads(1)
    a.dir.mkdir(parents=True,exist_ok=True)
    gt=render(a.dir)
    report={'domain':'rendered_synthetic_170x150mm_only','seed':20270106}
    for mode in ('bgr','simulated_bayer'):
        pred=a.dir/(mode+'.jsonl')
        subprocess.run([a.exe.resolve(),a.dir/'panels.avi',pred,'--pose','configs/pose_synthetic.yml']
                       +(['--bayer'] if mode!='bgr' else []),check=True)
        rows=list(map(json.loads,pred.read_text().splitlines()))
        assert [r['frame'] for r in rows]==list(range(len(gt)))
        pairs=list(zip(gt,rows))
        report[mode]=dict(total=summary(pairs),by_distance={
            str(d):summary([p for p in pairs if p[0]['distance']==d]) for d in (2,3,5)})
    a.report.parent.mkdir(parents=True,exist_ok=True)
    a.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
