"""Independent audit of frozen test predictions. Uses the Python standard library only.

python3 tools/audit_test.py <manifest.json> <test-ground-truth-dir> <frozen-prediction-dir>
Prints a JSON report to stdout. Input predictions must include every source frame.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def read_truth(manifest, root, pred):
    rows = json.loads(manifest.read_text())
    samples = []
    scanned = {}
    for row in rows:
        stem = row["stem"]
        labels = (root / (stem + ".json")).read_bytes()
        if hashlib.sha256(labels).hexdigest() != row["labels_sha256"]:
            raise ValueError("Unsealed ground truth for " + stem)
        truth = {r["frame"]: r for r in json.loads(labels)}
        expected = [24 + (2*i+1) * (row["total"]-24) // 20 for i in range(10)]
        if list(truth) != expected or list(truth) != row["frames"]:
            raise ValueError("Sample mismatch for " + stem)
        count = 0
        with (pred / (stem + ".jsonl")).open() as f:
            for line in f:
                ps = json.loads(line)
                if ps["frame"] != count:
                    raise ValueError(f"{stem} expected sequential frame {count}")
                if count in truth:
                    samples.append((stem, truth[count], ps["detections"]))
                count += 1
        if count != row["total"]:
            raise ValueError(f"{stem} incomplete predictions {count}")
        scanned[stem] = count
    if len(samples) != 80 or len(scanned) != 8:
        raise ValueError("Test split must contain eight sources and 80 labelled frames")
    return samples, scanned


def iou(a, b):
    inter = 1
    for i in (0, 1):
        inter *= max(0, min(a[i+2], b[i+2]) - max(a[i], b[i]))
    areas = sum((t[2]-t[0]) * (t[3]-t[1]) for t in (a, b))
    return inter / (areas - inter)


def box(det):
    q = det["quad"]
    if len(q) != 4 or not all(len(p) == 2 and all(map(math.isfinite, p)) for p in q):
        raise ValueError("Malformed quadrilateral")
    xs, ys = zip(*q)
    return [min(xs), min(ys), max(xs), max(ys)]


def metrics(samples, cutoff=.50, include_uncertain=False):
    by_source = {}
    buckets = {}
    errors = []
    for stem, gt, preds in samples:
        counts = by_source.setdefault(stem, Counter())
        counts["frames"] += 1
        counts["uncertain"] += len(gt["ignore"])
        objects = list(gt["objects"])
        if include_uncertain:
            # This sensitivity check assumes all ambiguous side strips are valid panels.
            objects.extend({**objects[0], "box": b} for b in gt["ignore"])
        seen, correct = set(), set()
        counts["truth"] += len(objects)
        for obj in sorted(preds, key=lambda p: -p.get("score", p.get("ncc", 0))):
            b = box(obj)
            values = [(iou(b, v["box"]), i) for i, v in enumerate(objects) if i not in seen]
            overlap, idx = max(values, default=(0., -1))
            cx, cy = (b[0] + b[2])/2, (b[1] + b[3])/2
            if overlap >= cutoff:
                seen.add(idx)
                counts["localized"] += 1
                expected = objects[idx]
                if (obj["team"], obj["label"]) == (expected["team"], expected["label"]):
                    counts["tp"] += 1
                    correct.add(idx)
                else:
                    counts["wrong"] += 1
                    counts["fp"] += 1
                    errors.append([stem, gt["frame"], "wrong", idx, obj["team"], obj["label"]])
            elif not include_uncertain and any(l <= cx <= r and t <= cy <= d
                                                for l, t, r, d in gt["ignore"]):
                counts["ignored"] += 1
            else:
                counts["fp"] += 1
                errors.append([stem, gt["frame"], "FP", b, obj["team"], obj["label"]])
        for idx, obj in enumerate(objects):
            l,t,r,d = obj["box"]
            # Axis-aligned box aspect is descriptive only, not a physical yaw angle.
            bucket = "width < 0.5 height" if 2*(r-l) < d-t else "width >= 0.5 height"
            bucket_counts = buckets.setdefault(bucket, Counter())
            bucket_counts["truth"] += 1
            bucket_counts["tp"] += int(idx in correct)
            if idx not in correct:
                counts["fn"] += 1
                if idx not in seen:
                    errors.append([stem, gt["frame"], "FN", idx, obj["box"]])
    total = sum(by_source.values(), Counter())
    tp, n, located, fp = total["tp"], total["truth"], total["localized"], total["fp"]
    ratios = dict(precision=tp/(tp+fp) if tp+fp else None, recall=tp/n,
                  classification=tp/located if located else None,
                  f1=2*tp/(n+tp+fp), location_recall=located/n)
    return dict(total=total, ratios=ratios, by_source=by_source, aspect=buckets, errors=errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "truth", "predictions"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    samples, scanned = read_truth(args.manifest, args.truth, args.predictions)
    report = dict(frames_in_jsonl=scanned, primary=metrics(samples),
                  sensitivity_iou={str(k): metrics(samples, k)["ratios"] for k in (.4, .6)},
                  sensitivity_including_uncertain=metrics(samples, include_uncertain=True)["ratios"])
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
