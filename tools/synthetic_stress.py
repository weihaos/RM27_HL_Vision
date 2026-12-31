"""Repeatable synthetic-only stress cases. Run from the project root.

python3 tools/synthetic_stress.py
build/rm27_video data/stress/stress.avi results/stress.jsonl
python3 tools/synthetic_stress.py --pred results/stress.jsonl --report results/stress.json

Each of the nine positive groups has 12 images with two separate boards.
Every (color, symbol) pair occurs twice per group. A tenth group contains
only distractors. Images are independent scenes, not a physical video track.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

W, H = 1280, 720
SEED = 270127
GROUPS = ('reference', 'near', 'far', 'motion', 'dark', 'bright', 'occluded',
          'glare', 'oblique', 'negative')
SYMBOLS = ('1', '3', '4', '7', 'base', 'outpost')
PITCH = 12
PAD = 24
# LED centers are at integer-pitch spacing. No arbitrary outer housing offset.
REF = np.float32([[0, 0], [17, 0], [17, 15], [0, 15]])
XYZ = np.column_stack((REF - [8.5, 7.5], np.zeros(4)))


def project(center, height, angles):
    """Pinhole projection of the luminous centerline intersections, TL TR BR BL."""
    yaw, tilt, roll = np.radians(angles)
    cy, ct, cr = np.cos([yaw, tilt, roll])
    sy, st, sr = np.sin([yaw, tilt, roll])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    p = XYZ @ (rz @ rx @ ry).T
    # Centered local camera with f = 650 pixels. The requested size is nominal.
    return np.float32(center + 650 * p[:, :2] / (p[:, 2:] + 650 * 15 / height))


def emit(pattern, blocked, rng):
    texture = np.zeros((2 * PAD + 15 * PITCH + 1, 2 * PAD + 17 * PITCH + 1), np.float32)
    for y, row in enumerate(pattern):
        for x, bit in enumerate(row):
            if bit != '1' or x == blocked:
                continue
            p = (PAD + x * PITCH, PAD + y * PITCH)
            cv.circle(texture, p, 4, float(rng.uniform(.88, 1.12)), -1)
    return cv.GaussianBlur(texture, (13, 13), 2.1)


def add_board(img, pattern, team, group, j, k, rng):
    u = rng.uniform
    low, high = {'near': (82, 118), 'far': (14, 23)}.get(group, (37, 64))
    height = u(low, high)
    yaw = u(-27, 27) if group != 'oblique' else u(55, 70) * (-1 if k else 1)
    angles = [yaw, u(-12, 12), u(-10, 10)]
    center = np.array([u(185, 465) + 630 * k, u(210, 510)])
    q = project(center, height, angles)
    blocked = (0 if (j + k) % 2 else 17) if group == 'occluded' else None
    texture = emit(pattern, blocked, rng)
    x, y, w, h = cv.boundingRect(q)
    x -= 20
    y -= 20
    w += 40
    h += 40
    assert x >= 0 and x + w <= W and y >= 0 and y + h <= H
    patch = img[y:y+h, x:x+w]
    local = np.float32(q - (x, y))
    housing = (local - local.mean(0)) * 1.18 + local.mean(0)
    cv.fillConvexPoly(patch, np.rint(housing).astype(np.int32), (14, 17, 21))
    # 3x sampling followed by area integration. Pixel centers use the
    # half-pixel convention, preserving projected centerline coordinates.
    dst = (local + .5) * 3 - .5
    transform = cv.getPerspectiveTransform(REF * PITCH + PAD, dst)
    fine = cv.warpPerspective(texture, transform, (3*w, 3*h))
    light = cv.resize(fine, (w, h), interpolation=cv.INTER_AREA)
    glow = cv.GaussianBlur(light, (7, 7), .62)
    light = light * .64 + glow * .68
    gain = {'dark': .47, 'bright': 2.85}.get(group, 1.)
    color = np.float32([27, 83, 310] if team == 'red' else [310, 112, 39])
    radiance = np.float32(patch) + light[:, :, None] * color * gain
    if group == 'glare':
        xx, yy = local.mean(0) + u(-.3, .3, size=2) * height
        ry, rx = np.ogrid[:h, :w]
        g = np.exp(-((rx - xx)**2 + (ry - yy)**2) / (2 * (.115 * height)**2))
        radiance += 340 * g[:, :, None]
    blur = (7, 11, 15)[j % 3] if group == 'motion' else 1
    if blur > 1:
        radiance = cv.blur(radiance, (blur, 1))
    patch[:] = np.clip(radiance + rng.normal(0, 2, radiance.shape), 0, 255).astype('uint8')
    return dict(quad=q.tolist(), nominal_height_px=height, yaw_deg=yaw,
                motion_width_px=blur, signal_gain=gain, missing_column=blocked)


def background(rng, negative):
    """Unrelated bars, signs, open frames and reflections outside target boxes."""
    grid = rng.integers(18, 85, (7, 11), dtype=np.uint8)
    img = cv.cvtColor(cv.resize(grid, (W, H), interpolation=cv.INTER_LINEAR), cv.COLOR_GRAY2BGR)
    for i in range(28 if negative else 12):
        x = int(rng.integers(45, W-45))
        y = int(rng.integers(50, H-50) if negative else rng.integers(40, 89) + 590*(i % 2))
        color = ((36, 45, 230), (230, 84, 38), (192, 208, 223))[i % 3]
        kind = (i // 3) % 3
        if kind == 0:
            cv.rectangle(img, (x-22, y-18), (x+22, y+18), color, 3, cv.LINE_AA)
            cv.drawMarker(img, (x, y), color, cv.MARKER_CROSS, 16, 3, cv.LINE_AA)
        elif kind == 1:
            cv.line(img, (x-7, y-24), (x+7, y+24), color, 4, cv.LINE_AA)
        else:
            cv.ellipse(img, (x, y), (23, 9), 15, 0, 360, color, 4, cv.LINE_AA)
    return img


def generate(root, out, seed):
    patterns = json.loads((root / 'configs/patterns.json').read_text())
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    path = out / 'stress.avi'
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*'FFV1'), 30, (W, H))
    if not writer.isOpened():
        raise RuntimeError('FFV1 encoder unavailable')
    try:
        for group in GROUPS:
            for j in range(12):
                img = background(rng, group == 'negative')
                objects = []
                if group != 'negative':
                    # Alternate the positions of the two teams.
                    for k in range(2):
                        team = ('red', 'blue')[(j // 3 + k) % 2]
                        variant = (j + (3 if team == 'blue' else 0)) % 6
                        label = SYMBOLS[variant]
                        obj = add_board(img, patterns[label], team, group, j, k, rng)
                        objects.append(dict(team=team, label=label, **obj))
                rows.append(dict(frame=len(rows), group=group, objects=objects, seed=seed))
                writer.write(img)
    finally:
        writer.release()
    cap = cv.VideoCapture(str(path))
    try:
        if not cap.isOpened() or int(cap.get(cv.CAP_PROP_FRAME_COUNT)) != len(rows):
            raise RuntimeError('Incomplete stress clip')
    finally:
        cap.release()
    (out / 'stress.json').write_text(json.dumps(rows, indent=2) + '\n')
    print(f'Synthetic only. {path}, {len(rows)} frames, {sum(len(g["objects"]) for g in rows)} boards.')


def score(root, out, pred):
    sys.path.insert(0, str(root / 'tools'))
    from evaluate import evaluate, load_pair
    pairs = load_pair(out / 'stress.json', pred)
    def stats(items):
        counts = [len(g['objects']) for _, g, _ in items]
        return dict(frames=len(items), boards=sum(counts),
                    negative_frames_with_fp=sum(bool(p) and not g['objects'] for _, g, p in items),
                    **evaluate(items))
    subsets = {name: stats([row for row in pairs if row[1]['group'] == name]) for name in GROUPS}
    return dict(domain='synthetic_only', seed=pairs[0][1]['seed'], total=stats(pairs), groups=subsets)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('data/stress'))
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--pred', type=Path, help='Evaluate an existing JSONL without regenerating the data')
    p.add_argument('--report', type=Path)
    args = p.parse_args()
    cv.setNumThreads(1)
    if args.pred:
        output = json.dumps(score(Path.cwd(), args.dir, args.pred), indent=2, allow_nan=False) + '\n'
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(output)
        else:
            print(output, end='')
    elif args.report:
        p.error('--report needs --pred')
    else:
        generate(Path.cwd(), args.dir, args.seed)
