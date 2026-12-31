"""Download and letterbox a legacy light-bar clip for a separate false-positive stress check.

Source and MIT notice are in EXTRA_NEGATIVE_LICENSE.txt. No source frames ship in git.
Run from the project root with python3 tools/extra_negative.py.
"""

import argparse
import hashlib
from pathlib import Path
import tempfile
import urllib.request

import cv2 as cv

SOURCE = ('https://raw.githubusercontent.com/zy-2006-08/27zm_zy_20260826/'
          '2c42540f49dc5a38057a987f953d9f08ef480d49/assets/demo/demo.avi')
DIGEST = '20d518e69b917a7d50d4548c628e69083a57aa3c7fb40582aa9e353f569a9d45'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--avi', type=Path, help='existing original AVI, same SHA-256')
    p.add_argument('--dir', type=Path, default=Path('data/negative'))
    args = p.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    target = args.dir / 'legacy_bars.mp4'
    if target.exists():
        raise FileExistsError(target)
    cv.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=args.dir) as work:
        raw = args.avi or (Path(work) / 'demo.avi')
        if args.avi is None:
            with urllib.request.urlopen(SOURCE, timeout=100) as f:
                raw.write_bytes(f.read(62652417))
        if hashlib.sha256(raw.read_bytes()).hexdigest() != DIGEST:
            raise ValueError('Unexpected source file')
        temp = Path(work) / 'copy.mp4'
        cap = cv.VideoCapture(str(raw))
        writer = cv.VideoWriter(str(temp), cv.VideoWriter_fourcc(*'mp4v'), 30, (1280, 720))
        if not (cap.isOpened() and writer.isOpened()):
            raise OSError('OpenCV video backend failed to open')
        # Original MJPEG AVI has no valid frame count. Decode until EOF.
        n = 0
        while True:
            ok, a = cap.read()
            if not ok:
                break
            if a.shape != (1080, 1440, 3):
                raise ValueError('Unexpected frame size')
            thumb = cv.resize(a, (960, 720), interpolation=cv.INTER_AREA)
            writer.write(cv.copyMakeBorder(thumb, 0, 0, 160, 160, cv.BORDER_CONSTANT))
            n += 1
        cap.release()
        writer.release()
        cap = cv.VideoCapture(str(temp))
        actual = 0
        while cap.grab():
            actual += 1
        cap.release()
        if n != 687 or actual != n:
            raise ValueError(f'Expected 687 decodable frames, got {n} from source and {actual} in output')
        temp.replace(target)
    print(target, n, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
