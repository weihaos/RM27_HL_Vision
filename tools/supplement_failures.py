"""Re-score archived supplemental predictions and show all final-version discrepancies.

Run in the project root. Never starts a detector. Keep derived frames local.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import cv2 as cv
import numpy as np

SETS = (
    ('bgr_holdout', 'E20', 'BGR8', 'e5457385f4daa7ed0f940cc9fbb420e4f6e30e8968da6a387f93066a57ea2887'),
    ('bayer_holdout', 'E17', 'Simulated RGGB', '6ae57fe077daa9c9a70d62203d4a7d02d44d8ce13705756192772e7c844249e2')
)
FN, FP, OK = (50,193,255), (180,111,255), (180,224,34)
WHITE, GREY = (243,247,250), (212,195,170)


def need(test, msg):
    if not test:
        raise ValueError(msg)


def box(p):
    q = np.array(p['quad'])
    need(q.shape == (4,2) and np.isfinite(q).all(), 'Bad prediction')
    return list(q.min(0)) + list(q.max(0))


def iou(a, b):
    l, t, r, d = a
    x, y, u, v = b
    s = max(0, min(r,u)-max(l,x)) * max(0, min(d,v)-max(t,y))
    return s / ((r-l)*(d-t)+(u-x)*(v-y)-s)


def score(gt, preds, tally, overlaps):
    remain = {i:o for i,o in enumerate(gt['objects'])}
    misses, false, matched = [], [], []
    tally.update(frames=1, truth=len(remain), uncertain=len(gt['ignore']))
    for p in sorted(preds, key=lambda x:-x['score']):
        b = box(p)
        x,y = (b[2]+b[0])/2, (b[3]+b[1])/2
        best, idx = max(((iou(b,o['box']),i) for i,o in remain.items()), default=(-1,-1))
        if best >= .50:
            item = remain.pop(idx)
            overlaps.append(best)
            tally.update(localized=1)
            if (p['team'],p['label']) == (item['team'],item['label']):
                matched.append(p)
            else:
                misses.append(item)
                false.append(p)
        elif any(left <= x <= right and top <= y <= bottom
                 for left,top,right,bottom in gt['ignore']):
            tally.update(ignored=1)
        else:
            false.append(p)
    misses += list(remain.values())
    tally.update(tp=len(matched), fp=len(false), fn=len(misses))
    return misses, false, matched


def text(frame, x, y, msg, scale=.65, color=WHITE):
    cv.putText(frame, msg, (x,y), cv.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv.LINE_AA)


def canvas(h):
    return np.full((h,1440,3), (35,25,18), np.uint8)


def row(im, title, misses, false, matched):
    r = canvas(332)
    text(r,24,32,title,.71)
    text(r,1194,32,f"{len(misses)} FN   /   {len(false)} FP",.69,GREY)
    coords = np.asarray([o['box'] for o in misses]+[box(p) for p in false+matched])
    l,t = coords[:,:2].min(0)
    u,b = coords[:,2:].max(0)
    zoom = min(686/(u-l+25), 258/(b-t+28))
    mat = np.float32([[zoom,0,343-(u+l)*zoom/2],[0,zoom,129-(t+b)*zoom/2]])

    def pt(xy):
        return tuple(np.rint(mat @ (*xy,1)).astype(int))

    crop = cv.warpAffine(im, mat, (686,258), flags=cv.INTER_NEAREST)
    r[53:311,24:710] = crop
    for o in misses:
        anchor = o['box']
        cv.rectangle(crop,pt(anchor[:2]),pt(anchor[2:]),FN,2,cv.LINE_AA)
    for items,color in ((false,FP),(matched,OK)):
        for p in items:
            q = np.array([pt(a) for a in p['quad']])
            cv.polylines(crop,[q],True,color,2,cv.LINE_AA)
    r[53:311,730:1416] = crop
    return r


def verify(root, dataset, latest, fmt, seal):
    src = root/'data'/dataset
    pred = root/'results'/dataset
    checks = (src/'SHA256SUMS').read_bytes()
    need(sha256(checks).hexdigest()==seal, 'Unexpected supplemental manifest')
    digests = {name:sha for sha,name in (s.split(maxsplit=1) for s in checks.decode().splitlines())}

    def data(name):
        path = src/name
        need(sha256(path.read_bytes()).hexdigest()==digests[name], f'Unexpected data {name}')
        return path

    versions = ('E11',latest)
    for v in versions:
        need(json.loads((pred/v/'hash.json').read_text())['manifest']==seal, 'Manifest mismatch')
    totals = {v:Counter(ignored=0) for v in versions}
    overlaps = {v:[] for v in versions}
    details = {v:[] for v in versions}
    cards = []
    for clip in json.loads(data('frames.json').read_text()):
        stem, frames = clip['name'], clip['frames']
        labels = json.loads(data(f'labels/{stem}.json').read_text())
        out = {v:list(map(json.loads,(pred/v/(stem+'.jsonl')).read_text().splitlines())) for v in versions}
        for rows in [frames,labels,*out.values()]:
            need([r['frame'] for r in rows]==list(range(10)), f'Unexpected frame ids {stem}')
        video = data(f'videos/{stem}.avi')
        need(clip['copy_sha256']==digests[f'videos/{stem}.avi'], 'Video mismatch')
        cap = cv.VideoCapture(str(video))
        try:
            for i,mapping in enumerate(frames):
                read, pic = cap.read()
                need(read and pic.shape==(720,1280,3), 'Missing image')
                need(sha256(pic.tobytes()).hexdigest()==mapping['bgr24_sha256'], 'Pixel mismatch')
                j = mapping['source_frame']
                for v in versions:
                    misses,false,hits = score(labels[i],out[v][i]['detections'],totals[v],overlaps[v])
                    if misses or false:
                        details[v].append(dict(source=stem,pack=i,original=j,fn=len(misses),fp=len(false)))
                        if v == latest:
                            title = f'{v}   {fmt}      {stem}      pack {i}     /     source {j}'
                            cards.append(row(pic,title,misses,false,hits))
            need(not cap.grab(), f'Extra frame in {stem}')
        finally:
            cap.release()
    result = {}
    for v,t in totals.items():
        tp, fp, fn = t['tp'],t['fp'],t['fn']
        stats = dict(t, precision=tp/(tp+fp), recall=tp/(tp+fn),
                     f1=2*tp/(2*tp+fp+fn), location_recall=t['localized']/t['truth'],
                     classification=tp/t['localized'], mean_iou=sum(overlaps[v])/t['localized'])
        stored = json.loads((pred/(v+'.json')).read_text())
        for key, val in stats.items():
            if key not in ('truth','uncertain'):
                need(abs(stored[key]-val)<1e-8, f'Mismatch in {dataset}/{v} {key}')
        result[v] = dict(stats, anomalies=details[v])
    return result,cards


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, default=Path('results/release/failures'))
    args = p.parse_args()
    cv.setNumThreads(1)
    head = canvas(136)
    text(head,24,39,'RM27   /   Supplementary checks   /   All discrepancies against sealed boxes',.92)
    text(head,24,79,'Left   Original BGR crop',.7,GREY)
    text(head,24,110,'Right   Same crop with overlays',.7,GREY)
    for x,color,word in [(590,FN,'FN   Sealed box'),(870,FP,'FP   Prediction'),(1150,OK,'TP   Prediction')]:
        cv.rectangle(head,(x,74),(x+24,98),color,2,cv.LINE_AA)
        text(head,x+39,94,word,.66)
    rows = [head]
    report = {}
    for info in SETS:
        report[info[0]],cards = verify(args.root,*info)
        rows.extend(cards)
    args.out.mkdir(parents=True,exist_ok=True)
    need(cv.imwrite(str(args.out/'supplement.png'),np.vstack(rows)),'Image write failed')
    (args.out/'supplement.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
