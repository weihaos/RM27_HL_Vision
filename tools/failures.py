"""Regenerate local inspection sheets for the frozen BGR audit. Do not redistribute sources."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2 as cv
import numpy as np

from audit_test import read_truth, metrics, box

WHITE = (250, 245, 240)
MUTED = (195, 184, 162)
GOLD = (72, 196, 255)
TEAL = (188, 225, 48)
PINK = (152, 120, 255)
DARK = (35, 25, 18)


def canvas(h, w):
    return np.full((h, w, 3), DARK, np.uint8)


def line(im, pos, msg, color=WHITE, scale=.57):
    cv.putText(im, msg, pos, cv.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv.LINE_AA)


def header(width, title, text):
    top = canvas(85, width)
    line(top, (18, 35), title, WHITE, .82)
    line(top, (18, 65), text, MUTED)
    return top


def grid(items, n, top):
    if not items:
        return top
    slots = list(items)
    while len(slots) % n:
        slots.append(canvas(*items[0].shape[:2]))
    return np.vstack([top] + [np.hstack(slots[i:i+n]) for i in range(0, len(slots), n)])


def area(im, b, width, height, zoom, x=None, y=None):
    l, t, r, d = b
    if x is None:
        x = (l+r)/2
    if y is None:
        y = (t+d)/2
    mat = np.float32([[zoom, 0, width/2-zoom*x], [0, zoom, height/2-zoom*y]])
    out = cv.warpAffine(im, mat, (width, height), flags=cv.INTER_NEAREST)

    def mapped(pt):
        return tuple(np.rint(mat @ (*pt, 1)).astype(int))

    return out, mapped


def frame_stream(path, expected, selected):
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(path)
    for i in range(expected):
        if not cap.grab():
            raise RuntimeError(f'Missing frame {i} in {path}')
        if i in selected:
            ok, a = cap.retrieve()
            if not ok or a.shape != (720,1280,3):
                raise RuntimeError('Missing pixels')
            yield i, a
    if cap.grab():
        raise RuntimeError('Unexpected extra frames')
    cap.release()


def misses(pairs, scanned, sources):
    todo = {}
    for stem, index, kind, obj, b in metrics(pairs)["errors"]:
        if kind != "FN":
            raise ValueError("Expected only missed detections in this frozen run")
        todo.setdefault(stem, {})[index] = b
    frames = {(s,t["frame"]):p for s,t,p in pairs}
    cards = []
    for stem, needed in todo.items():
        for i, a in frame_stream(sources/(stem+'.mp4'), scanned[stem], needed):
            b = needed[i]
            l,t,r,d = b
            preds = frames[(stem,i)]
            xs = [l, r] + [p[0] for pred in preds for p in pred['quad']]
            ys = [t, d] + [p[1] for pred in preds for p in pred['quad']]
            z = min(4, 405/(max(xs)-min(xs)+20), 160/(max(ys)-min(ys)+16))
            x, y = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
            wide, m = area(a,b,414,168,z,x,y)
            cv.rectangle(wide,m((l,t)),m((r,d)),GOLD,1,cv.LINE_AA)
            for p in preds:
                q = np.array([m(pt) for pt in p['quad']])
                cv.polylines(wide,[q],True,TEAL,2,cv.LINE_AA)
            tile,_ = area(a,b,152,168,min(152/(r-l+10),168/(d-t+10)))
            card = canvas(232,610)
            line(card,(15,31),f'{stem}    f{i:04d}    missed box {r-l} x {d-t} px')
            card[47:215,15:429] = wide
            card[47:215,443:595] = tile
            cards.append(card)
    return grid(cards,2,header(1220,'RM27   /   BGR   /   All missed panels in the blind sample',
        'Amber = missed annotation     Teal = predicted quad     Right inset = missed panel, enlarged without overlays'))


def legacy(path, predictions):
    rows = list(map(json.loads,predictions.read_text().splitlines()))
    needed = {r['frame']:r['detections'] for r in rows if r['detections']}
    if len(rows)!=687 or any(r['frame']!=i for i,r in enumerate(rows)):
        raise RuntimeError('Incomplete negative run')
    cards = []
    for i, a in frame_stream(path,len(rows),needed):
        for p in needed[i]:
            b = box(p)
            l,t,r,d = b
            z = min(4, 188/(r-l+38),125/(d-t+38))
            tile,m = area(a,b,222,134,z)
            q = np.array([m(pt) for pt in p['quad']])
            cv.polylines(tile,[q],True,PINK,1,cv.LINE_AA)
            card = canvas(184,240)
            line(card,(9,26),f"f{i}   {p['team']} {p['label']}   {p['score']:.2f}", WHITE, .49)
            card[39:173,9:231]=tile
            cards.append(card)
    top = header(1440,'RM27   /   Legacy light-bar stress check   /   All outputs',
      'Magenta = reported quad     Title = frame, predicted class and score     Independent of the 2027 plate sample')
    return grid(cards,6,top)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,default=Path('results/final/failures'))
    args = p.parse_args()
    root = args.root
    pred = root/'results/final'
    args.out.mkdir(exist_ok=True,parents=True)
    cv.setNumThreads(1)
    manifest = root/'configs/test_manifest.json'
    for row in json.loads(manifest.read_text()):
        mp4 = root/'data/official'/(row['stem']+'.mp4')
        if hashlib.sha256(mp4.read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError('Video differs from the sealed BGR reference '+row['stem'])
    pairs, scanned = read_truth(manifest,root/'labels/test',pred/'bgr')
    images = {
        'bgr_misses.png': misses(pairs,scanned,root/'data/official'),
        'legacy_outputs.png': legacy(root/'data/negative/legacy_bars.mp4',pred/'negative/legacy_bars.jsonl')
    }
    for name, im in images.items():
        if not cv.imwrite(str(args.out/name),im):
            raise OSError(name)


if __name__ == '__main__':
    main()
