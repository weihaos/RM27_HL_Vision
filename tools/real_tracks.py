"""Annotate visible vehicle envelopes and evaluate rm27_video --multi JSONL."""
import argparse
import json
import math
import tempfile
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def decode(s):
    def invalid(x):
        raise ValueError("invalid number " + x)
    return json.loads(s, object_pairs_hook=unique, parse_constant=invalid)


def integer(n):
    return type(n) is int and n >= 0


def coords(a, n):
    return isinstance(a, list) and len(a) == n and all(
        type(x) in (int, float) and math.isfinite(x) for x in a)


def category(o):
    require(isinstance(o, dict) and o.get('team') in ('red', 'blue') and
            o.get('label') in ('1', '3', '4', '7'), 'invalid team or vehicle label')
    return o['team'], o['label']


def validate_truth(rows):
    require(isinstance(rows, list) and rows, 'no labeled frames')
    frames, ids = {}, {}
    for row in rows:
        require(isinstance(row, dict) and set(row) == {'frame', 'objects'}, 'bad frame fields')
        k, objects = row['frame'], row['objects']
        require(integer(k) and k not in frames and isinstance(objects, list), 'bad or repeated frame')
        seen = set()
        for o in objects:
            cat = category(o)
            require(set(o) == {'id', 'box', 'team', 'label', 'occluded'}, 'bad object fields')
            i, box = o['id'], o['box']
            require(isinstance(i, str) and i.strip() == i and i and i not in seen, 'bad or duplicate ID')
            require(ids.setdefault(i, cat) == cat, 'changed team or label for ' + i)
            require(type(o['occluded']) is bool, 'missing occlusion flag')
            require(coords(box, 4) and 0 <= box[0] < box[2] and 0 <= box[1] < box[3], 'invalid box')
            seen.add(i)
        frames[k] = objects
    return frames


def predictions(row, ids):
    require(isinstance(row, dict) and integer(row.get('frame')), 'invalid frame')
    ds, tracks = row.get('detections'), row.get('tracks')
    require(isinstance(ds, list) and isinstance(tracks, list), 'need --multi with detections and tracks')
    used, seen, objects = set(), set(), []
    for t in tracks:
        cat = category(t)
        i, indices = t.get('track_id'), t.get('indices')
        require(integer(i) and i > 0 and i not in seen, 'bad or repeated track_id')
        require(ids.setdefault(i, cat) == cat, 'track changed team or label')
        require(t.get('state') in ('tracking', 'tentative'), 'track not measured')
        require(isinstance(indices, list) and 1 <= len(indices) <= 2, 'invalid indices')
        seen.add(i)
        points = []
        for j in indices:
            require(integer(j) and j < len(ds) and j not in used, 'invalid or reused index')
            used.add(j)
            d = ds[j]
            require(category(d) == cat and d.get('inferred') is False, 'incompatible detection')
            pose = d.get('pose')
            require(isinstance(pose, dict) and pose.get('status') == 'ok', 'invalid pose status')
            q = d.get('quad')
            require(isinstance(q, list) and len(q) == 4 and all(coords(p, 2) for p in q), 'invalid quad')
            for a, b, c in zip(q, q[1:] + q[:1], q[2:] + q[:2]):
                require((b[0]-a[0])*(c[1]-a[1]) > (b[1]-a[1])*(c[0]-a[0]), 'invalid quad order')
            points.extend(q)
        x, y = zip(*points)
        objects.append(dict(id=i, team=t['team'], label=t['label'], box=[min(x), min(y), max(x), max(y)]))
    return objects


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = sum((r[2]-r[0])*(r[3]-r[1]) for r in (a, b))
    return w*h / (area-w*h)


def match(gt, pred, threshold):
    # Hungarian assignment with one possible dummy per row. A real match is
    # worth more than the largest possible variation in total IoU.
    n, m = len(gt), len(pred)
    if not n or not m:
        return []
    costs = []
    for g in gt:
        row = []
        for p in pred:
            overlap = iou(g['box'], p['box'])
            good = category(g) == category(p) and overlap >= threshold
            row.append(-n-1-overlap if good else 1.)
        costs.append(row + [0.] * n)
    cols = n + m
    u, v = [0.] * (n+1), [0.] * (cols+1)
    owner, via = [0] * (cols+1), [0] * (cols+1)
    for i in range(1, n+1):
        owner[0], j = i, 0
        dist, used = [math.inf] * (cols+1), set()
        while owner[j]:
            used.add(j)
            r = owner[j]
            for k in range(1, cols+1):
                if k not in used:
                    cost = costs[r-1][k-1] - u[r] - v[k]
                    if cost < dist[k]:
                        dist[k], via[k] = cost, j
            delta, j = min((dist[k], k) for k in range(1, cols+1) if k not in used)
            for k in range(cols+1):
                if k in used:
                    u[owner[k]] += delta
                    v[k] -= delta
                else:
                    dist[k] -= delta
        while j:
            owner[j] = owner[via[j]]
            j = via[j]
    return [(gt[owner[j]-1], pred[j-1]) for j in range(1, m+1) if owner[j]]


def evaluate(truth, rows, threshold=.5):
    require(math.isfinite(threshold) and 0 < threshold <= 1, 'IoU must be in (0,1]')
    frames = validate_truth(truth)
    ids, last, errors = {}, {}, []
    tp = fp = fn = empty = false_empty = empty_fp = 0
    transitions = switches = gap_switches = partial = partial_tp = skipped = 0
    prev = -1
    for row in rows:
        pred = predictions(row, ids)
        k = row['frame']
        require(k > prev, 'prediction frames must increase')
        prev = k
        if k not in frames:
            skipped += 1
            continue
        gt = frames.pop(k)
        if not gt:
            empty += 1
            false_empty += bool(pred)
            empty_fp += len(pred)
        pairs = match(gt, pred, threshold)
        tp += len(pairs)
        fp += len(pred) - len(pairs)
        fn += len(gt) - len(pairs)
        partial += sum(g['occluded'] for g in gt)
        partial_tp += sum(g['occluded'] for g, _ in pairs)
        for g, p in pairs:
            i = g['id']
            if i in last:
                frame, old = last[i]
                adjacent = frame == k-1
                transitions += adjacent
                if old != p['id']:
                    switches += adjacent
                    gap_switches += not adjacent
                    errors.append(dict(frame=k, event='switch' if adjacent else 'gap_switch',
                                       id=i, before=old, after=p['id']))
            last[i] = k, p['id']
        for g in gt:
            if not any(a is g for a, _ in pairs):
                errors.append(dict(frame=k, event='fn', id=g['id']))
        for p in pred:
            if not any(b is p for _, b in pairs):
                errors.append(dict(frame=k, event='fp', track_id=p['id']))
    require(not frames, f'missing predictions on labeled frames {sorted(frames)[:10]}')
    def ratio(n, d):
        return n/d if d else None
    return dict(iou=threshold, labeled_frames=len(truth), ignored_frames=skipped,
                tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                f1=ratio(2*tp, 2*tp+fp+fn), occluded=partial, occluded_recall=ratio(partial_tp, partial),
                adjacent_matches=transitions, id_switches=switches, gap_id_changes=gap_switches,
                empty_frames=empty, empty_fp=empty_fp, empty_false_frames=false_empty,
                empty_false_rate=ratio(false_empty, empty), errors=errors)


def annotate(video, path, step):
    import cv2
    require(step > 0, 'step must be positive')
    require(path.resolve()!=Path(video).resolve(), 'truth and video must differ')
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = decode(path.read_text()) if path.exists() else []
    known = validate_truth(saved) if path.exists() else {}
    cap = cv2.VideoCapture(str(video))
    require(cap.isOpened(), 'cannot open video')
    k = -1
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            k += 1
            if k % step or k in known:
                continue
            objects = []
            while True:
                preview = image.copy()
                for o in objects:
                    box = o['box']
                    cv2.rectangle(preview, tuple(box[:2]), tuple(box[2:]), (0, 255, 0), 2)
                cv2.imshow('vehicles', preview)
                print(k, 'A add / U undo / S save / E empty / N skip / Q quit', flush=True)
                key = chr(cv2.waitKey(0) & 255).lower()
                if key == 'q':
                    return
                if key == 'n':
                    break
                if key == 'u' and objects:
                    objects.pop()
                if key == 'a':
                    x, y, w, h = map(int, cv2.selectROI('vehicles', image, False, False))
                    if w and h:
                        args = input('id team label occluded (e.g. A red 3 0)> ').split()
                        if len(args) != 4 or args[3] not in ('0', '1'):
                            print('invalid fields')
                            continue
                        o = dict(id=args[0], team=args[1], label=args[2],
                                 occluded=args[3] == '1', box=[x, y, x+w, y+h])
                        try:
                            validate_truth(saved + [dict(frame=k, objects=objects+[o])])
                        except ValueError as e:
                            print(e)
                            continue
                        objects.append(o)
                if (key == 's' and objects) or (key == 'e' and not objects):
                    saved.append(dict(frame=k, objects=objects))
                    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as out:
                        out.write(json.dumps(sorted(saved, key=lambda r: r['frame']), indent=2)+'\n')
                    Path(out.name).replace(path)
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    a = sub.add_parser('annotate')
    a.add_argument('video')
    a.add_argument('truth', type=Path)
    a.add_argument('--step', type=int, default=1)
    e = sub.add_parser('evaluate')
    e.add_argument('truth', type=Path)
    e.add_argument('predictions', type=Path)
    e.add_argument('--iou', type=float, default=.5)
    args = parser.parse_args()
    try:
        if args.action == 'annotate':
            annotate(args.video, args.truth, args.step)
        else:
            with args.predictions.open() as f:
                result = evaluate(decode(args.truth.read_text()), map(decode, f), args.iou)
            print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
