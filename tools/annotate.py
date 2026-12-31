"""Annotate RM27 plates without looking at predictions. GUI controls in reports/data.md."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import cv2 as cv
import numpy as np

LABELS = dict(zip('1347bo', ('1', '3', '4', '7', 'base', 'outpost')))
TEAMS = ('red', 'blue')
TITLE = 'RM27 labels'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(rows, width, height, count):
    """Validate non-overlapping frame keys and clockwise quads in y-down pixels."""
    def points(value, shape):
        pts = np.asarray(value, np.float32)
        require(pts.shape == shape and np.isfinite(pts).all(), 'invalid coordinates')
        pts = pts.reshape(-1, 2)
        require((pts >= 0).all() and (pts <= [width, height]).all(), 'point outside frame')
        return pts

    def box(value):
        p, q = points(value, (4,))
        require((p < q).all(), 'invalid box')

    seen = set()
    for row in rows:
        i = row['frame']
        require(type(i) is int and 0 <= i < count and i not in seen, f'invalid or repeated frame {i}')
        seen.add(i)
        for obj in row['objects']:
            require(obj['label'] in LABELS.values() and obj['team'] in TEAMS, 'invalid class')
            require(('box' in obj) ^ ('quad' in obj), 'provide one of box, quad')
            if 'box' in obj:
                box(obj['box'])
            else:
                p = points(obj['quad'], (4, 2))
                require(cv.isContourConvex(p) and cv.contourArea(p, oriented=True) > 0,
                        'quad must be convex in TL TR BR BL order')
                require(p[:2, 1].sum() < p[2:, 1].sum() and p[[0, 3], 0].sum() < p[1:3, 0].sum(),
                        'begin at upper left')
        for rect in row.get('ignore', []):
            box(rect)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for raw in iter(lambda: f.read(1024**2), b''):
            h.update(raw)
    return h.hexdigest()


def write(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


class Editor:
    def __init__(self, args):
        self.path = args.output
        require(self.path.suffix == '.json' and self.path.resolve() != args.video.resolve(), 'choose a JSON output')
        self.source = str(args.video)
        self.next_frame = 0
        self.cap = cv.VideoCapture(self.source)
        require(self.cap.isOpened(), 'unreadable source')
        self.size = np.array([int(self.cap.get(k)) for k in (cv.CAP_PROP_FRAME_WIDTH, cv.CAP_PROP_FRAME_HEIGHT)])
        self.count = int(self.cap.get(cv.CAP_PROP_FRAME_COUNT))
        self.meta = self.path.parent / '.sources' / self.path.name
        self.info = dict(video=args.video.name, sha256=digest(args.video), size=self.size.tolist(),
                         frames=self.count, corner_definition='visible light rail intersections TL TR BR BL',
                         annotation='manual visual estimate, not calibrated physical corners')
        if self.meta.exists():
            require(json.loads(self.meta.read_text())['sha256'] == self.info['sha256'], 'source video mismatch')
        rows = json.loads(self.path.read_text()) if self.path.exists() else []
        validate(rows, *self.size, self.count)
        self.saved = {r['frame']: r for r in rows}
        self.scale0 = min(1., 1280 / self.size[0], 720 / self.size[1])
        self.window = np.rint(self.scale0 * self.size).astype(int)
        self.origin = np.zeros(2)
        self.scale = self.scale0
        self.step = args.step
        self.team, self.label = args.team, args.label
        self.ignore, self.drag = False, None
        self.load(args.frame)

    def load(self, i):
        require(0 <= i < self.count, 'frame out of range')
        # Long-GOP seeking can silently return another frame with the
        # requested index. Decode in sequence, restarting for a backward step.
        if i < self.next_frame:
            self.cap.release()
            self.cap = cv.VideoCapture(self.source)
            self.next_frame = 0
        while self.next_frame < i:
            require(self.cap.grab(), f'truncated video at {self.next_frame}')
            self.next_frame += 1
        ok, self.frame = self.cap.read()
        require(ok and round(self.cap.get(cv.CAP_PROP_POS_FRAMES)) == i + 1, f'seek failed {i}')
        self.next_frame = i + 1
        self.i, self.active, self.history, self.changed = i, [], [], False
        self.row = deepcopy(self.saved.get(i, dict(frame=i, objects=[], ignore=[])))
        self.row.setdefault('ignore', [])
        self.status = 'saved' if i in self.saved else 'unreviewed'
        self.repaint = True

    def save(self):
        if self.active:
            self.status = 'finish or undo partial shape'
            return
        validate([self.row], *self.size, self.count)
        self.saved[self.i] = deepcopy(self.row)
        self.meta.parent.mkdir(exist_ok=True, parents=True)
        write(self.meta, self.info)
        write(self.path, [self.saved[i] for i in sorted(self.saved)])
        self.changed = False
        self.status = 'saved' if self.row['objects'] else 'saved empty / ignore only'

    def click(self, p):
        self.active.append(np.round(p, 3).tolist())
        if len(self.active) < (2 if self.ignore else 4):
            return
        row = deepcopy(self.row)
        if self.ignore:
            a, b = self.active
            row['ignore'].append(np.r_[np.minimum(a, b), np.maximum(a, b)].tolist())
        else:
            row['objects'].append(dict(team=self.team, label=self.label, quad=self.active))
        try:
            validate([row], *self.size, self.count)
        except ValueError as exc:
            self.active.pop()
            self.status = str(exc)
            return
        self.history.append(self.row)
        self.row, self.active, self.changed, self.status = row, [], True, 'unsaved'

    def mouse(self, event, x, y, flags, _):
        if event == cv.EVENT_MBUTTONUP:
            self.drag = None
        if y >= self.window[1]:
            return
        screen = np.array([x, y], dtype=float)
        point = screen / self.scale + self.origin
        if event == cv.EVENT_LBUTTONDOWN:
            self.click(np.clip(point, 0, self.size - 1))
        elif event == cv.EVENT_RBUTTONDOWN:
            self.key('u')
        elif event == cv.EVENT_MOUSEWHEEL:
            delta = (flags >> 16) & 0xffff
            self.scale = np.clip(self.scale * (1.5 if 0 < delta < 32768 else 1/1.5), self.scale0, 32.)
            self.origin = point - screen / self.scale
        elif event == cv.EVENT_MBUTTONDOWN:
            self.drag = point
        elif self.drag is not None:
            self.origin = self.drag - screen / self.scale
        else:
            return
        self.origin = np.clip(self.origin, 0, np.maximum(0, self.size - self.window / self.scale))
        self.repaint = True

    def key(self, k):
        self.repaint = True
        if k == 's':
            self.save()
        elif k == 'u':
            if self.active:
                self.active.pop()
            elif self.history:
                self.row = self.history.pop()
                self.changed, self.status = True, 'unsaved'
        elif k == 'x':
            collection = 'ignore' if self.ignore else 'objects'
            if not self.active and self.row[collection]:
                self.history.append(deepcopy(self.row))
                self.row[collection].pop()
                self.changed, self.status = True, 'unsaved'
        elif k == 'i' and not self.active:
            self.ignore = not self.ignore
        elif k == 't' and not self.active:
            self.team = TEAMS[1 - TEAMS.index(self.team)]
        elif k in LABELS and not self.active:
            self.label = LABELS[k]
        elif k == 'r':
            self.load(self.i)
        elif k in ('a', 'd', 'q', '\x1b'):
            if self.changed or self.active:
                self.status = 'S saves labels    R discards edits'
            elif k in ('q', '\x1b'):
                return False
            else:
                nxt = self.i + (self.step if k == 'd' else -self.step)
                if 0 <= nxt < self.count:
                    self.load(nxt)
        return True

    def draw(self):
        def screen(pts):
            return np.rint((np.asarray(pts) - self.origin) * self.scale).astype(np.int32)

        mat = np.column_stack((np.eye(2) * self.scale, -self.origin * self.scale))
        view = cv.warpAffine(self.frame, mat, tuple(self.window),
                             flags=cv.INTER_NEAREST if self.scale > 1 else cv.INTER_LINEAR)
        for obj in self.row['objects']:
            color = (95, 95, 255) if obj['team'] == 'red' else (255, 210, 70)
            if 'quad' in obj:
                p = screen(obj['quad'])
                cv.polylines(view, [p], True, color, 1, cv.LINE_AA)
                cv.circle(view, p[0], 3, (255, 255, 255), 1)
            else:
                p = screen(np.reshape(obj['box'], (2, 2)))
                cv.rectangle(view, *p, color, 1)
            cv.putText(view, obj['team'] + ' ' + obj['label'], tuple(p[0] - [0, 5]), 0, .55, color, 1)
        for box in self.row['ignore']:
            cv.rectangle(view, *screen(np.reshape(box, (2, 2))), (0, 220, 255), 1)
        if self.active:
            p = screen(self.active)
            cv.polylines(view, [p], False, (0, 255, 100), 1)
            for point in p:
                cv.circle(view, point, 3, (0, 255, 100), 1)
        mode = 'IGNORE' if self.ignore else f'{self.team} {self.label}'
        status = f'#{self.i} / {self.count - 1}   {self.scale:.1f}x    {mode}   {len(self.active)} clicks    {self.status}'
        help_text = 'TL TR BR BL | T team | 1347BO label | I ignore | U undo | X delete | S save | A D prev next | R reset | Q exit'
        view = cv.copyMakeBorder(view, 0, 62, 0, 0, cv.BORDER_CONSTANT)
        for j, line in enumerate([status, help_text]):
            cv.putText(view, line, (8, self.window[1] + 23 + 27*j), 0, .55, (220, 245, 250), 1, cv.LINE_AA)
        cv.imshow(TITLE, view)
        self.repaint = False

    def run(self):
        cv.namedWindow(TITLE, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(TITLE, self.mouse)
        while cv.getWindowProperty(TITLE, cv.WND_PROP_VISIBLE) > 0:
            if self.repaint:
                self.draw()
            key = cv.waitKey(20)
            if key >= 0 and not self.key(chr(key & 255).lower()):
                break
        cv.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--frame', type=int, default=0)
    p.add_argument('--step', type=int, default=1)
    p.add_argument('--team', choices=TEAMS, default='red')
    p.add_argument('--label', choices=LABELS.values(), default='1')
    p.add_argument('--check', action='store_true', help='Only validate existing annotations without displaying a GUI')
    args = p.parse_args()
    if args.step <= 0 or (args.check and not args.output.exists()):
        p.error('positive step and (for --check) existing JSON file required')
    editor = Editor(args)
    if args.check:
        print(f'{len(editor.saved)} reviewed frames')
    else:
        editor.run()
    editor.cap.release()


if __name__ == '__main__':
    main()
