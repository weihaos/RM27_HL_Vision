"""Run the C++ solver once, then export a plate or vehicle estimate and a silent H.264 replay."""
import argparse
import csv
from contextlib import ExitStack
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile

import cv2 as cv

FIELDS = ('frame', 'time_s', 'detection_index', 'slot', 'team', 'label', 'status',
          'reference_only', 'orientation_ambiguous', 'x_m', 'y_m', 'z_m', 'distance_m',
          'pitch_deg', 'yaw_deg')


def priority(d):
    q = d['quad']
    area2 = abs(sum(a[0]*b[1] - a[1]*b[0] for a, b in zip(q, q[1:]+q[:1])))
    return d['pose']['status'] == 'ok', area2


def readings(frame, fps):
    """Return display order without changing the JSON detection index."""
    ds = frame['detections']
    for rank, i in enumerate(sorted(range(len(ds)), key=lambda j: priority(ds[j]), reverse=True)):
        d = ds[i]
        p = d['pose']
        best = p['best'] if p['status'] == 'ok' else None
        angles = best['bearing'] if best else p['ray'] if p['status'] == 'bearing_only' else None
        row = dict(frame=frame['frame'], time_s=f"{frame['frame']/fps:.6f}",
                   detection_index=i, slot='AB'[rank] if rank < 2 else '',
                   team=d['team'], label=d['label'], status=p['status'],
                   reference_only=int(p['reference_only']),
                   orientation_ambiguous=int(p['orientation_ambiguous']))
        if best:
            row.update(zip(('x_m', 'y_m', 'z_m'), best['position_m']))
            row['distance_m'] = best['range_m']
        if angles:
            row.update(pitch_deg=angles['pitch_deg'], yaw_deg=angles['yaw_deg'])
        yield row


PRIMARY_FIELDS = ('valid',) + tuple(k for k in FIELDS if k != 'slot')


def primary_reading(item, fps, reference):
    """Flatten only the C++ decision. Keep a timestamped row when no plate qualified."""
    if 'primary' not in item:
        raise ValueError('rebuild rm27_video with primary selection support')
    p = item['primary']
    row = dict(frame=item['frame'], time_s=f"{item['frame']/fps:.6f}",
               reference_only=int(reference), valid=int(p is not None))
    if p is None:
        return dict(row, status='no_observation')
    if p['reference_only'] != reference:
        raise ValueError('inconsistent pose provenance')
    for key in ('detection_index', 'team', 'label', 'status', 'pitch_deg', 'yaw_deg'):
        row[key] = p[key]
    row['orientation_ambiguous'] = int(p['orientation_ambiguous'])
    if p['position_m'] is not None:
        row.update(zip(('x_m','y_m','z_m'), p['position_m']))
        row['distance_m'] = p['distance_m']
    return row


BODY_FIELDS = ('valid', 'frame', 'time_s', 'track_id', 'team', 'label', 'state',
               'reference_only', 'observations', 'x_m', 'y_m', 'z_m', 'distance_m',
               'pitch_deg', 'yaw_deg', 'omega_rad_s', 'radius_m', 'vx_m_s', 'vy_m_s', 'vz_m_s',
               'radius_0_m', 'radius_1_m')


def body_reading(item, reference):
    b = item['body']
    row = dict(frame=item['frame'], time_s=item['time_s'], state=item['body_state'],
               valid=int(b is not None), reference_only=int(reference), observations=0)
    if b is None:
        return row
    if not b['indices'] or b['reference_only'] != reference:
        raise ValueError('inconsistent body observation')
    row.update(zip(('x_m','y_m','z_m'), b['center_m']))
    row.update(zip(('vx_m_s','vy_m_s','vz_m_s'), b['velocity_m_s']))
    row['observations'] = len(b['indices'])
    row['radius_0_m'], row['radius_1_m'] = b.get('radii_m', (b['radius_m'],)*2)
    for k in ('track_id','team','label','distance_m','pitch_deg','yaw_deg','omega_rad_s','radius_m'):
        row[k] = b[k]
    return row


def convert(args, work):
    raw = work/'predictions.jsonl'
    cmd = [args.exe, args.source, raw, '--pose', args.pose, '--team', args.team]
    if args.body:
        cmd.append('--multi' if args.multi else '--body')
        if args.second_radius_m is not None:
            cmd.extend(['--second-radius-m', str(args.second_radius_m)])
        if args.radius_m is not None:
            cmd.extend(['--radius-m', str(args.radius_m)])
    subprocess.run(cmd, check=True)
    src = cv.VideoCapture(str(args.source))
    fps = src.get(cv.CAP_PROP_FPS)
    if not src.isOpened() or not fps > 0:
        raise ValueError("cannot determine input frame rate")
    with raw.open() as stream:
        total = sum(1 for _ in stream)
    single = not args.all_boards
    mode = 'multi' if args.multi else 'body' if args.body else 'primary' if single else 'pose'
    stem = 'RM27-'+mode
    outputs = [work/(mode+'.jsonl') if single else raw, work/(stem+'.csv')]
    cfg = cv.FileStorage(str(args.pose), cv.FILE_STORAGE_READ)
    reference = bool(cfg.getNode("reference_only").real())
    cfg.release()
    enc = None
    if not args.csv_only:
        if args.body:
            from body_canvas import BodyCanvas
            canvas = BodyCanvas(fps, total, args.note, args.credit)
        else:
            from pose_canvas import Canvas
            canvas = Canvas(fps, total, reference, args.note, args.credit, primary=single)
        outputs.append(work/(stem+'.mp4'))
        enc = subprocess.Popen([
            'ffmpeg', '-v', 'error', '-nostdin', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', '1600x900', '-r', str(Fraction(fps).limit_denominator(100000)),
            '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', outputs[-1]], stdin=subprocess.PIPE)
    try:
        with ExitStack() as files:
            stream = files.enter_context(raw.open())
            stream_out = files.enter_context(outputs[1].open('w', newline=''))
            if single:
                summary_out = files.enter_context(outputs[0].open('w'))
            columns = BODY_FIELDS if args.body else PRIMARY_FIELDS if single else FIELDS
            table = csv.DictWriter(stream_out, fieldnames=columns)
            table.writeheader()
            if args.multi:
                outputs.append(work/'RM27-tracks.csv')
                detail_out = files.enter_context(outputs[-1].open('w', newline=''))
                tracks = csv.DictWriter(detail_out, fieldnames=BODY_FIELDS)
                tracks.writeheader()
            for idx, line in enumerate(stream):
                item = json.loads(line)
                if item['frame'] != idx:
                    raise ValueError(f'nonconsecutive detector frame {idx}')
                if single:
                    row = body_reading(item, reference) if args.body else primary_reading(item, fps, reference)
                    if args.multi:
                        if bool(item['tracks']) != bool(row['valid']) or (
                                row['valid'] and item['body'] not in item['tracks']):
                            raise ValueError('inconsistent primary vehicle')
                        for track in item['tracks']:
                            tracks.writerow(body_reading(dict(item, body=track, body_state=track['state']),
                                                         reference))
                    table.writerow(row)
                    rows = [row] if row['valid'] else []
                    summary = {k: v for k, v in item.items() if k != 'detections'}
                    if args.body:
                        summary.pop('primary')
                    summary_out.write(json.dumps(summary, separators=(',', ':'))+'\n')
                else:
                    rows = list(readings(item, fps))
                    table.writerows(rows)
                if enc:
                    ok, image = src.read()
                    if not ok:
                        raise ValueError(f'could not decode frame {idx}')
                    enc.stdin.write(canvas.render(image, item, rows).tobytes())
            if enc and src.grab():
                raise ValueError('more video frames than detector outputs')
    finally:
        src.release()
        if enc:
            try:
                enc.stdin.close()
            finally:
                enc.wait()
    if enc and enc.returncode:
        raise RuntimeError(f'ffmpeg failed with exit code {enc.returncode}')
    for path in outputs:
        path.replace(args.output/path.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('output', type=Path, help='destination directory')
    ap.add_argument('--exe', type=Path, default=Path('build-release/rm27_video'))
    ap.add_argument('--pose', type=Path, required=True)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument('--body', action='store_true', help='estimate the center of a four-panel vehicle')
    modes.add_argument('--multi', action='store_true', help='associate multiple vehicles with one primary')
    ap.add_argument('--second-radius-m', type=float, help='enable alternating radii with this second prior')
    ap.add_argument('--radius-m', type=float, help='initial panel ring radius in metres for --body')
    modes.add_argument('--all-boards', action='store_true', help='diagnostic CSV and A/B display')
    ap.add_argument('--team', choices=('red','blue','both'), default='both')
    ap.add_argument('--note', default='', help='short calibration note for the video')
    ap.add_argument('--credit', default='', help='video source name')
    ap.add_argument('--csv-only', action='store_true', help='export JSONL and CSV without rendering')
    args = ap.parse_args()
    args.body = args.body or args.multi
    if (args.radius_m is not None or args.second_radius_m is not None) and not args.body:
        ap.error('radius parameters require --body or --multi')
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ['RM27-pose.mp4', 'RM27-pose.csv', 'predictions.jsonl',
                 'RM27-multi.mp4', 'RM27-multi.csv', 'multi.jsonl', 'RM27-tracks.csv',
                 'RM27-body.mp4', 'RM27-body.csv', 'body.jsonl',
                 'RM27-primary.mp4', 'RM27-primary.csv', 'primary.jsonl']:
        dest = args.output/name
        if dest.exists() and any(dest.samefile(src) for src in (args.source, args.pose, args.exe)):
            ap.error(f'output would replace an input: {dest}')
    cv.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        convert(args, Path(tmp))


if __name__ == '__main__':
    main()
