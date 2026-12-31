"""Render frame-aligned chassis model estimates. No detection, interpolation or tracking."""
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from pose_canvas import BG, DIM, GOLD, MINT, PANEL, QUIET, RULE, WHITE, Canvas, highlight, put


def annotated(rgb, quads, center, label=False):
    """Draw associated image points and the projected center in the same pixel space."""
    for quad in quads:
        highlight(rgb, quad, 0, primary=True)
    x, y = np.rint(center).astype(int)
    h, w = rgb.shape[:2]
    visible = 0 <= x < w and 0 <= y < h
    if visible:
        dark = tuple(bytes.fromhex(BG[1:]))
        gold = tuple(bytes.fromhex(GOLD[1:]))
        radius = 10 if label else 7
        cv.circle(rgb, (x, y), radius, dark, 5, cv.LINE_AA)
        cv.circle(rgb, (x, y), radius, gold, 2, cv.LINE_AA)
        cv.circle(rgb, (x, y), radius//2+1, dark, -1, cv.LINE_AA)
        cv.circle(rgb, (x, y), radius//2, gold, -1, cv.LINE_AA)
    im = Image.fromarray(rgb)
    if not label:
        return im
    if not visible:
        draw = ImageDraw.Draw(im)
        draw.rectangle((10, 10, 144, 46), fill=BG)
        put(im, 77, 28, '中心在画外', 20, GOLD, 'title', 'center')
        return im
    # Keep the label outside the observed plates whenever there is room.
    top = min([y] + [round(q[:, 1].min()) for q in quads])
    bottom = max([y] + [round(q[:, 1].max()) for q in quads])
    above = top > 70 or top > h-1-bottom
    ty = max(20, top-50) if above else min(h-20, bottom+50)
    tx = min(max(57, x), w-58)
    draw = ImageDraw.Draw(im)
    start = (int(x), int(y)+(-12 if above else 12))
    draw.line([start, (tx, ty)], fill=BG, width=5)
    draw.line([start, (tx, ty)], fill=GOLD, width=2)
    draw.rounded_rectangle((tx-51, ty-17, tx+51, ty+17), radius=6, fill=BG, outline=GOLD)
    put(im, tx, ty, '车身中心', 20, GOLD, 'title', 'center')
    return im


def detail(rgb, quads, center):
    """Crop around all current measurements, with padding for single-plate frames."""
    pts = np.vstack([center, *quads])
    mid = (pts.min(axis=0)+pts.max(axis=0))/2
    span = np.ptp(pts, axis=0)
    height = max((np.ptp(q[:, 1]) for q in quads), default=0.)
    zoom = min(242/max(span[0], 1), 138/max(span[1], 2.4*height, 1))
    offset = np.array([135.5, 83.5])-mid*zoom
    matrix = np.column_stack((np.eye(2)*zoom, offset))
    patch = cv.warpAffine(rgb, matrix, (272, 168), flags=cv.INTER_CUBIC,
                          borderValue=tuple(bytes.fromhex(BG[1:])))
    return annotated(patch, [q*zoom+offset for q in quads], center*zoom+offset)


def panel(im, body, inset):
    draw = ImageDraw.Draw(im)
    draw.rectangle((1280, 90, 1599, 809), fill=PANEL)
    if body:
        label = str(body['label'])
        name = {'base': '基地', 'outpost': '前哨站'}.get(label, label+' 号')
        team = {'red': '红方', 'blue': '蓝方'}[body['team']]
        put(im, 1304, 123, team+' '+name, 25, WHITE, 'title', width=156)
        tracking = body['state'] == 'tracking'
        draw.rounded_rectangle((1474, 106, 1576, 140), radius=6,
                               fill='#123831' if tracking else '#382d20')
        put(im, 1525, 123, '跟踪中' if tracking else '待确认', 19,
            MINT if tracking else GOLD, 'title', 'center')
        im.paste(inset, (1304, 156))
        put(im, 1304, 350, f"关联 {len(body['indices'])} 块装甲板", 19, QUIET)
        put(im, 1576, 350, f"ID {body['track_id']}", 18, QUIET, 'mono', 'right', 104)
    else:
        put(im, 1304, 123, '车身中心', 25, QUIET, 'title')
        draw.rectangle((1304, 156, 1575, 323), fill=BG, outline=RULE)
        put(im, 1440, 240, '本帧无有效观测', 26, QUIET, 'title', 'center')
    for y in (376, 522, 724):
        draw.line((1304, y, 1576, y), fill=RULE)
    for y, key, name in ((417, 'pitch', '俯仰角'), (482, 'yaw', '偏航角')):
        put(im, 1304, y-12, name, 20, WHITE)
        put(im, 1304, y+14, key.title(), 17, QUIET, 'display')
        value = f"{body[key+'_deg']:+.2f}°" if body else '–'
        put(im, 1576, y, value, 39, MINT if body else DIM, 'value', 'right', 187)
    for i, name in enumerate(('距离', 'X', 'Y', 'Z')):
        y = 559 + i*44
        put(im, 1304, y, name+'  /  m', 20, QUIET, 'cn' if not i else 'display')
        value = '–'
        if body:
            value = f"{body['center_m'][i-1]:+.3f}" if i else f"{body['distance_m']:.3f}"
        put(im, 1576, y, value, 29 if i else 34, WHITE if body else DIM, 'value', 'right', 175)
    put(im, 1304, 754, '估计角速度', 19, WHITE)
    put(im, 1304, 782, 'rad/s', 17, QUIET, 'display')
    omega = body['omega_rad_s'] if body else None
    put(im, 1576, 767, f'{omega:+.2f}' if omega is not None else '–', 32,
        GOLD if omega is not None else DIM, 'value', 'right', 166)


def fleet_overlay(view, frame, factors):
    """Use original detector indices. Label measured centers only."""
    h, w = view.shape[:2]
    im = Image.fromarray(view)
    draw = ImageDraw.Draw(im)
    main = frame['body']['track_id']
    placed = []
    for b in sorted(frame['tracks'], key=lambda b: b['track_id'] != main):
        primary = b['track_id'] == main
        ink = GOLD if primary else '#7abaff'
        quads = [(np.asarray(frame['detections'][i]['quad'])+.5)*factors-.5 for i in b['indices']]
        for q in quads:
            points = [tuple(p) for p in q.tolist()]
            draw.line(points+[points[0]], fill=ink, width=2)
        x, y = np.rint((np.array(b['center_px'])+.5)*factors-.5).astype(int).tolist()
        if not (0 <= x < w and 0 <= y < h):
            continue
        mid = min(max(x,65),w-66)
        top = min(y, round(min(q[:,1].min() for q in quads)))
        bottom = max(y, round(max(q[:,1].max() for q in quads)))
        candidates = [top-48, bottom+48, top-97, bottom+97]
        if not primary:
            candidates[0], candidates[1] = candidates[1], candidates[0]
        ty = next((r for r in candidates if 20 <= r < h-20 and
                   all(abs(a-mid)>130 or abs(r-b)>42 for a,b in placed)), min(max(y,20),h-21))
        placed.append((mid,ty))
        draw.line([(x,y), (mid,ty)], fill=BG, width=5)
        draw.line([(x,y), (mid,ty)], fill=ink, width=2)
        draw.ellipse((x-8,y-8,x+8,y+8),fill=BG,outline=ink,width=2)
        draw.ellipse((x-3,y-3,x+3,y+3),fill=ink)
        draw.rounded_rectangle((mid-61,ty-18,mid+61,ty+18),radius=6,fill=BG,outline=ink)
        put(im, mid, ty, ('主车  ' if primary else '')+f"ID {b['track_id']}", 19,
            ink, 'title', 'center', width=113)
    return im


class BodyCanvas(Canvas):
    def __init__(self, fps, total, note='', credit=''):
        super().__init__(fps, total, True, note, credit, primary=True)
        draw = ImageDraw.Draw(self.base)
        draw.rectangle((200, 0, 711, 89), fill=BG)
        put(self.base, 216, 44, '整车中心定位', 32, WHITE, 'title')
        put(self.base, 446, 46, 'EKF   /   离线回放', 20, QUIET)
        draw.rectangle((414, 826, 548, 882), fill=BG)
        put(self.base, 430, 851, '中心视线角', 20, WHITE, 'title')

    def render(self, bgr, frame, rows=None):
        im = self.base.copy()
        rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min(1280/w, 720/h)
        sw, sh = max(1, round(w*scale)), max(1, round(h*scale))
        view = cv.resize(rgb, (sw, sh)) if (sw, sh) != (w, h) else rgb
        body = frame['body']
        inset = None
        if body is not None:
            detections = frame['detections']
            indices = body['indices']
            if not indices or any(not 0 <= i < len(detections) for i in indices):
                raise ValueError(f"bad association index at frame {frame['frame']}")
            quads = [np.asarray(detections[i]['quad'], dtype=float) for i in indices]
            center = np.asarray(body['center_px'], dtype=float)
            inset = detail(rgb, quads, center)
            factors = np.array([sw/w, sh/h])
            if 'tracks' in frame:
                view = fleet_overlay(view, frame, factors)
            else:
                view = annotated(view, [(q+.5)*factors-.5 for q in quads],
                                 (center+.5)*factors-.5, label=True)
            if not body['reference_only']:
                ImageDraw.Draw(im).rectangle((1459, 28, 1570, 62), fill='#382d20')
                put(im, 1515, 45, '模型估算', 21, GOLD, 'title', 'center')
        else:
            view = Image.fromarray(view)
        im.paste(view, ((1280-sw)//2, 90+(720-sh)//2))
        if 'tracks' in frame:
            draw = ImageDraw.Draw(im)
            draw.rectangle((200, 0, 711, 89), fill=BG)
            put(im, 216, 44, '多车跟踪', 32, WHITE, 'title')
            put(im, 387, 45, f"本帧 {len(frame['tracks'])} 辆", 22, MINT, 'title')
            put(im, 540, 45, f"遮挡保留 {frame['coasting_count']}", 20, QUIET)
            if body:
                r0,r1 = body['radii_m']
                x,y = (1280-sw)//2+22, 90+(720-sh)//2+22
                draw.rounded_rectangle((x,y,x+345,y+45), radius=8, fill=BG, outline=RULE)
                put(im, x+14, y+22, '主车半径', 19, GOLD, 'title')
                put(im, x+110, y+22, f"{r0:.3f} / {r1:.3f} m", 21, WHITE, 'mono')
        panel(im, body, inset)
        n = frame['frame']
        sec = n/self.fps
        put(im, 1302, 851, f'{int(sec//60):02d}:{sec%60:05.2f}', 22, MINT, 'mono')
        put(im, 1576, 851, f'F {n:04d}', 22, WHITE, 'value', 'right')
        ImageDraw.Draw(im).rectangle((0, 893, max(0, round(1600*(n+1)/self.total)-1), 899),
                                     fill=MINT)
        return im
