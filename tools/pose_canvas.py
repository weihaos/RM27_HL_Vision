"""Presentation layer only. No detection, smoothing or tracking."""
from functools import lru_cache

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG, PANEL, RULE = '#08121d', '#0e1c2a', '#293c4d'
WHITE, QUIET, DIM = '#f2f7fc', '#b3c6d6', '#748ca1'
MINT, GOLD = '#56f1ce', '#ffc474'
STATUS = {'high_residual': '重投影误差大', 'inferred': '补边未解算', 'invalid_quad': '角点无效',
          'too_small': '目标过小', 'no_solution': '无有效解', 'bearing_only': '仅视线角'}


@lru_cache(maxsize=40)
def font(size, face):
    family = {'cn': 'NotoSansCJK-Medium.ttc', 'title': 'NotoSansCJK-Bold.ttc',
              'display': 'DejaVuSans-Bold.ttf', 'value': 'DejaVuSansMono-Bold.ttf',
              'mono': 'DejaVuSansMono.ttf'}[face]
    return ImageFont.truetype(family, size, index=2 if family.endswith('.ttc') else 0)


@lru_cache(maxsize=900)
def glyph(text, size, face, color):
    f = font(size, face)
    l, t, r, b = f.getbbox(text)
    buf = Image.new('RGBA', (r-l, b-t))
    ImageDraw.Draw(buf).text((-l, -t), text, fill=color, font=f)
    return buf


def put(im, x, y, text, size, color=WHITE, face='cn', align='left', width=0):
    layer = glyph(text, size, face, color)
    if width and layer.width > width:
        layer = layer.resize((width, round(layer.height*width/layer.width)), Image.LANCZOS)
    if align == 'right':
        x -= layer.width
    if align == 'center':
        x -= layer.width//2
    im.paste(layer, (x, y-layer.height//2), layer)


def crop(image, quad):
    x, y, w, h = cv.boundingRect(quad.astype(np.float32))
    # Same-frame enlarged patch, no perspective correction.
    scale = max(.12, w/96, h/80)
    patch = cv.getRectSubPix(image, (round(120*scale), round(100*scale)), (x+w/2, y+h/2))
    return Image.fromarray(cv.resize(patch, (120, 100), interpolation=cv.INTER_CUBIC))


def board_panel(im, idx, row, image, quad):
    top = 90 + idx*360
    accent = (MINT, GOLD)[idx] if row else DIM
    draw = ImageDraw.Draw(im)
    draw.rectangle((1280, top, 1599, top+359), fill=PANEL if row else '#0b1824')
    draw.rectangle((1302, top+18, 1333, top+49), fill=accent)
    put(im, 1318, top+34, 'AB'[idx], 21, BG, 'display', 'center')
    if row:
        label = row['label']
        name = {'base': '基地', 'outpost': '前哨站'}.get(label, label+' 号')
        put(im, 1345, top+34, ('红方 ' if row['team'] == 'red' else '蓝方 ')+name, 21, WHITE, 'title')
        state = STATUS.get(row['status'], '朝向双解' if row['orientation_ambiguous'] else '已解算')
        put(im, 1577, top+34, state, 16, QUIET if row['status']=='ok' else GOLD, align='right')
        im.paste(crop(image, quad), (1302, top+68))
    else:
        put(im, 1345, top+34, '本帧无读数', 19, DIM)
        draw.rectangle((1302, top+68, 1421, top+167), outline=RULE)
        put(im, 1362, top+118, '–', 23, DIM, 'mono', 'center')
    data = row or {}
    ink = WHITE if row else DIM
    put(im, 1506, top+91, '距离  /  m', 19, QUIET if row else DIM, align='center')
    put(im, 1506, top+136, f"{data['distance_m']:.3f}" if 'distance_m' in data else '–',
        39, accent, 'value', 'center', 138)
    for i, key in enumerate(('x_m', 'y_m', 'z_m')):
        x = 1341+i*99
        put(im, x, top+202, key[0].upper()+' / m', 16, QUIET if row else DIM, 'display', 'center')
        value = f"{data[key]:+.3f}" if key in data else '–'
        put(im, x, top+236, value, 23, ink, 'value', 'center', 97)
    draw.line((1302, top+265, 1577, top+265), fill=RULE)
    for x, key in [(1364, 'pitch'), (1516, 'yaw')]:
        put(im, x, top+290, key.title(), 18, QUIET if row else DIM, 'display', 'center')
        value = f"{data[key+'_deg']:+.2f}°" if key+'_deg' in data else '–'
        put(im, x, top+327, value, 29, ink, 'value', 'center', 132)


def highlight(view, q, index, primary=False):
    points = q.round().astype(np.int32)
    rgb = bytes.fromhex((MINT, GOLD)[index][1:])
    color = tuple(rgb)
    cv.polylines(view, [points], True, (9, 20, 26), 4, cv.LINE_AA)
    cv.polylines(view, [points], True, color, 2, cv.LINE_AA)
    for point in points:
        cv.circle(view, point, 3, color, -1, cv.LINE_AA)
    if primary:
        return
    x, y = points[0]
    sign = -1 if x > 59 else 1
    dx = x+sign*34
    dy = y-35 if y > 55 else y+35
    cv.line(view, (x, y), (dx, dy), color, 2, cv.LINE_AA)
    cv.rectangle(view, (dx-14, dy-14), (dx+14, dy+14), color, -1)
    cv.putText(view, 'AB'[index], (dx-8, dy+8), cv.FONT_HERSHEY_SIMPLEX, .72, (4, 13, 25), 2, cv.LINE_AA)


def primary_panel(im, row, image, quad, count):
    """Display only the supplied observation, never the previous frame's reading."""
    draw = ImageDraw.Draw(im)
    draw.rectangle((1280, 90, 1599, 809), fill=PANEL)
    accent = MINT if row else DIM
    draw.rectangle((1304, 113, 1309, 139), fill=accent)
    put(im, 1324, 126, '主装甲板', 25, WHITE, 'title')
    put(im, 1576, 126, f'本帧候选 {count} 块', 18, QUIET, align='right', width=136)
    if row:
        # Uniform zoom of the unmarked source frame. Keep the plate's perspective.
        x, y, w, h = cv.boundingRect(quad.astype(np.float32))
        scale = max(w / 224, h / 144)
        patch = cv.getRectSubPix(image, (round(272*scale), round(184*scale)),
                                 (x+(w-1)/2, y+(h-1)/2))
        im.paste(Image.fromarray(cv.resize(patch, (272, 184), interpolation=cv.INTER_CUBIC)),
                 (1304, 162))
        label = row['label']
        name = {'base': '基地', 'outpost': '前哨站'}.get(label, label+' 号')
        put(im, 1304, 381, ('红方 ' if row['team'] == 'red' else '蓝方 ')+name,
            24, WHITE, 'title', width=145)
        ambiguous = bool(int(row['orientation_ambiguous']))
        state = STATUS.get(row['status'], '朝向双解' if ambiguous else '已解算')
        warn = ambiguous or row['status'] != 'ok'
        draw.rounded_rectangle((1460, 363, 1576, 399), radius=6, fill='#382d20' if warn else RULE)
        put(im, 1518, 381, state, 19, GOLD if warn else WHITE, align='center', width=106)
    else:
        draw.rectangle((1304, 162, 1575, 345), fill=BG, outline=RULE)
        put(im, 1440, 254, '本帧无有效观测', 26, QUIET, 'title', 'center')
    data = row or {}
    draw.line((1304, 416, 1576, 416), fill=RULE)
    for y, key, name in [(462, 'pitch', '俯仰角'), (536, 'yaw', '偏航角')]:
        put(im, 1304, y-12, name, 20, WHITE)
        put(im, 1304, y+15, key.title(), 17, QUIET, 'display')
        angle = data.get(key+'_deg')
        value = f'{float(angle):+.2f}°' if angle is not None and angle != '' else '–'
        put(im, 1576, y, value, 39, accent, 'value', 'right', 187)
    draw.line((1304, 582, 1576, 582), fill=RULE)
    for i, key in enumerate(('distance_m', 'x_m', 'y_m', 'z_m')):
        y = 624 + 48*i
        name = '距离' if not i else key[0].upper()
        put(im, 1304, y, name+'  /  m', 20, QUIET, 'cn' if not i else 'display')
        number = data.get(key)
        value = '–'
        if number is not None and number != '':
            value = f'{float(number):+.3f}' if i else f'{float(number):.3f}'
        put(im, 1576, y, value, 29 if i else 34, WHITE if row else DIM, 'value', 'right', 175)


class Canvas:
    def __init__(self, fps, total, reference, note, credit, primary=False):
        self.primary = primary
        self.fps, self.total = fps, total
        im = self.base = Image.new('RGB', (1600, 900), BG)
        draw = ImageDraw.Draw(im)
        draw.rectangle((0, 0, 8, 89), fill=MINT)
        put(im, 33, 45, 'RM27', 42, MINT, 'display')
        draw.line((189, 23, 189, 66), fill=RULE, width=2)
        put(im, 216, 44, '点阵装甲板定位', 32, WHITE, 'title')
        put(im, 478, 47, 'C++  /  OpenCV', 20, QUIET, 'mono')
        if note:
            put(im, 1427, 45, note, 21, QUIET, align='right', width=700)
        draw.rounded_rectangle((1451, 24, 1578, 66), radius=6, fill='#382d20' if reference else RULE)
        put(im, 1515, 45, '参考估算' if reference else '离线回放', 21, GOLD if reference else WHITE, 'title', 'center')
        put(im, 32, 851, '相机坐标系', 20, WHITE, 'title')
        put(im, 156, 851, 'X 向右    Y 向下    Z 向前', 20, QUIET)
        draw.line((404, 838, 404, 865), fill=RULE, width=2)
        put(im, 430, 851, '板中心视线', 20, WHITE, 'title')
        put(im, 554, 851, 'Pitch 向上为正    Yaw 向右为正', 20, QUIET)
        if credit:
            put(im, 1252, 851, '视频源   '+credit, 18, QUIET, align='right', width=350)
        draw.rectangle((0, 893, 1599, 899), fill=RULE)

    def render(self, bgr, frame, rows):
        im = self.base.copy()
        rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min(1280/w, 720/h)
        sw, sh = max(1, round(w*scale)), max(1, round(h*scale))
        view = cv.resize(rgb, (sw, sh)) if (sw, sh) != (w, h) else rgb.copy()
        for i in range(1 if self.primary else 2):
            row = rows[i] if i < len(rows) else None
            q = None
            if row:
                q = np.array(frame['detections'][int(row['detection_index'])]['quad'])
                highlight(view, (q+.5)*[sw/w, sh/h]-.5, i, self.primary)
            if self.primary:
                primary_panel(im, row, rgb, q, len(frame['detections']))
            else:
                board_panel(im, i, row, rgb, q)
        im.paste(Image.fromarray(view), ((1280-sw)//2, 90+(720-sh)//2))
        n = frame['frame']
        draw = ImageDraw.Draw(im)
        if not self.primary:
            draw.line((1280, 450, 1599, 450), fill=RULE, width=2)
        draw.rectangle((0, 893, round(1600*(n+1)/self.total)-1, 899), fill=MINT)
        sec = n/self.fps
        put(im, 1302, 851, f'{int(sec//60):02d}:{sec%60:05.2f}', 22, MINT, 'mono')
        put(im, 1576, 851, f'F {n:04d}', 22, WHITE, 'value', 'right')
        if not self.primary and len(rows)>2:
            draw.rectangle((34, 119, 228, 157), fill=BG)
            put(im, 48, 138, f'显示 2 / {len(rows)} 块', 20)
        return im
