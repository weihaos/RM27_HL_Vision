"""Estimate rail spacings from RMU 2027 V1.1.0 Appendix 3. Not metrology."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2 as cv
import numpy as np


PDF_SHA256 = "95b3d3c5d426871b8d48a32109ddae11df0bf7279a14ebbc2064606afbaccb0b"
OUTER_MM = np.array([141., 136.])  # Fig. 3-16, including the top protrusions.


def envelope(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    # These particular JPEGs use black or white backgrounds.
    mask = gray > 4 if gray[0, 0] < 128 else gray < 185
    contours, _ = cv.findContours(mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    return cv.boundingRect(max(contours, key=cv.contourArea))


def rail_span(signal):
    # Work on frontal appendix photographs only. Exclude the corner bevels
    # and the interior glyph, then find the intensity centroid around each peak.
    h, w = signal.shape
    profile = signal[round(.26*h):round(.74*h)].sum(axis=0)
    centers = []
    for start, stop in ((.075, .175), (.825, .925)):
        band = np.arange(round(start*w), round(stop*w))
        peak = band[np.argmax(profile[band])]
        radius = round(.023*w)
        use = np.arange(peak-radius, peak+radius+1)
        centers.append(np.average(use, weights=profile[use]))
    return centers[1] - centers[0]


def detect(exe, image, work, pixel_scale=(1., 1.)):
    # Use a lossless frame to keep the C++ and Python pixel inputs identical.
    src, out = work/'frame.png', work/'frame.jsonl'
    if not cv.imwrite(str(src), image):
        raise RuntimeError("cannot write temporary frame")
    subprocess.run([exe, src, out], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    detections = json.loads(out.read_text())['detections']
    if len(detections) != 1 or detections[0]['inferred']:
        raise ValueError("expected one complete outline")
    det = detections[0]
    quad = np.array(det['quad']) * pixel_scale
    edges = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    return det['team'], det['label'], (edges[:2]+edges[2:])/2


def measure(pdf, exe, work):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError("expected the RMUC 2027 robot specification V1.1.0 (20261230)")
    subprocess.run(['pdfimages', '-f', '95', '-l', '100', '-j', pdf, work/'fig'], check=True)
    photos = sorted(work.glob('fig-*.jpg'))
    if len(photos) != 12:
        raise ValueError("expected 12 JPEGs from Appendix 3")
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['figure', 'team', 'label', 'outer_w_px', 'outer_h_px',
                     'profile_w_mm', 'profile_h_mm', 'native_w_mm', 'native_h_mm',
                     'resized320_w_mm', 'resized320_h_mm'])
    rows = []
    for fig, path in enumerate(photos, start=3):
        image = cv.imread(str(path))
        x, y, w, h = envelope(image)
        mm_per_px = OUTER_MM / [w, h]
        b, g, r = cv.split(image[y:y+h, x:x+w].astype(np.float64))
        signal = np.abs(r-b) * g**2
        profile = mm_per_px * [rail_span(signal), rail_span(signal.T)]
        team, label, edges = detect(exe, image, work)
        ih, iw = image.shape[:2]
        sh = round(320*ih/iw)
        small = cv.resize(image, (320, sh), interpolation=cv.INTER_AREA)
        top = (720-sh)//2
        bg = 0 if image[0, 0].mean() < 128 else 255
        frame = cv.copyMakeBorder(small, top, 720-sh-top, 480, 480, cv.BORDER_CONSTANT, value=(bg,)*3)
        t, l, scaled = detect(exe, frame, work, (iw/320, ih/sh))
        if (team, label) != (t, l):
            raise ValueError(f"Fig. {fig} changed label on downsampling")
        row = np.r_[profile, edges * mm_per_px, scaled * mm_per_px]
        rows.append(row)
        writer.writerow([fig, team, label, w, h, *[f'{v:.3f}' for v in row]])
    for fn in (np.mean, np.median, np.min, np.max):
        print(fn.__name__, np.round(fn(rows, axis=0), 3), file=sys.stderr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf', type=Path)
    parser.add_argument('--exe', type=Path, default=Path('build-pose/rm27_video'))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        measure(args.pdf, args.exe.resolve(), Path(tmp))
