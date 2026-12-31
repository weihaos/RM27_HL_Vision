"""Fetch only the selected RMU27 research footage. No credentials or ZIP extraction to arbitrary paths."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import time
from urllib.parse import quote
from urllib.request import Request, urlopen
import zlib

BASE = Path(__file__).resolve().parents[1]
ARCHIVE = "https://hz-rm-bbs-web-prod.oss-cn-hangzhou.aliyuncs.com/upload/39696/d6ece5ff7b074ba69a902fd5429feed8/" + quote("新装甲板视频素材-无声音.zip")
SIZE = 9571920823
INDEX = BASE / 'configs/official_sources.json'


def block(start, size):
    end = start + size - 1
    for attempt in range(5):
        try:
            req = Request(ARCHIVE, headers={"Range": f"bytes={start}-{end}"})
            with urlopen(req, timeout=60) as r:
                if r.status != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                    raise ValueError("Range or archive size mismatch")
                raw = r.read(size + 1)
                if len(raw) != size:
                    raise IOError("short range")
                return raw
        except (OSError, TimeoutError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(src, path):
    offset, size = src['offset'], src['compressed_bytes']
    part = path.with_suffix('.deflate')
    hdr = block(offset, 1024)
    fn, extra = struct.unpack_from('<HH', hdr, 26)
    if hdr[:4] != b'PK\x03\x04' or hdr[8:10] != b'\x08\x00' or hdr[30:30+fn] != src['member'].encode():
        raise ValueError('Source ZIP member changed')
    data = offset + 30 + fn + extra
    pos = part.stat().st_size if part.exists() else 0
    t = time.monotonic()
    with part.open('ab') as f:
        for start in range(pos, size, 8*1024**2):
            f.write(block(data + start, min(size - start, 8*1024**2)))
            print(f'{path.stem} {f.tell()/size:.1%} {(f.tell()-pos)/1e6/(time.monotonic()-t):.2f}MB/s', flush=True)
    out = path.with_suffix('.unpacked')
    decoder, crc = zlib.decompressobj(-15), 0
    with part.open('rb') as f, out.open('wb') as g:
        for raw in iter(lambda: f.read(1024**2), b''):
            chunk = decoder.decompress(raw, src['bytes'] - g.tell() + 1)
            if len(chunk) + g.tell() > src['bytes']:
                raise ValueError('Overflow')
            crc = zlib.crc32(chunk, crc)
            g.write(chunk)
        if not decoder.eof or g.tell() != src['bytes'] or f'{crc:08x}' != src['crc32']:
            raise ValueError(f'CRC or length failure, inspect {part}')
    out.replace(path)
    part.unlink()


def probe(path):
    cmd = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
           'stream=nb_frames,width,height,avg_frame_rate,codec_name', '-of', 'json', str(path)]
    stream = json.loads(subprocess.check_output(cmd))['streams'][0]
    return {**stream, 'nb_frames': int(stream['nb_frames']), 'sha256': sha(path)}


def write_json(path, value):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def verify_raw(path, item):
    crc = 0
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            crc = zlib.crc32(chunk, crc)
    if path.stat().st_size != item['bytes'] or f'{crc:08x}' != item['crc32']:
        raise ValueError(f'Raw file differs from official ZIP entry {path}')


def convert(raw, video, decoder_name):
    stage = video.with_suffix('.partial.mp4')
    decoder = {'cpu': ['-threads', '6'], 'nvdec': ['-hwaccel', 'cuda'],
               'vaapi': ['-hwaccel', 'vaapi', '-hwaccel_device', '/dev/dri/renderD128']}[decoder_name]
    scale = ('format=yuv420p,' if decoder_name != 'cpu' else '') + 'scale=1280:720:flags=area'
    # Keep all source frames and their original order. Do not force constant frame rate.
    subprocess.run([
        'ffmpeg', '-y', '-loglevel', 'error', *decoder, '-i', str(raw),
        '-an', '-filter_threads', '2', '-vf', scale, '-vsync', '0',
        '-c:v', 'libx264', '-threads', '3', '-preset', 'veryfast', '-crf', '12', str(stage)
    ], check=True)
    stage.replace(video)


def record(src, raw, video):
    a, b = probe(raw), probe(video)
    if a['nb_frames'] < 1 or a['nb_frames'] != b['nb_frames'] or (b['width'], b['height']) != (1280, 720):
        raise ValueError(f'Size or frame count mismatch {video}')
    return {**src, 'source': a, 'copy': b}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sel = p.add_mutually_exclusive_group(required=True)
    sel.add_argument('--ids', type=int, nargs='+', help='ZIP member indices, e.g. 21 11')
    sel.add_argument('--split', choices=['dev', 'val', 'test', 'all'])
    p.add_argument('--out', type=Path, default=BASE / 'data/official')
    p.add_argument('--check', action='store_true', help='Verify local H.264 copies or 4K-only originals without downloading')
    p.add_argument('--keep-raw', action='store_true')
    p.add_argument('--raw-dir', type=Path, help='directory with existing originals; default OUT/raw')
    backend = p.add_mutually_exclusive_group()
    backend.add_argument('--nvdec', action='store_const', const='nvdec', dest='decoder', default='cpu')
    backend.add_argument('--vaapi', action='store_const', const='vaapi', dest='decoder')
    args = p.parse_args()
    catalog = json.loads(INDEX.read_text())
    if args.ids:
        ids = set(args.ids)
        if ids - {entry['id'] for entry in catalog}:
            p.error('unknown source ID')
    else:
        ids = {entry['id'] for entry in catalog if args.split in ('all', entry['split'])}
    if not args.check and (not shutil.which('ffmpeg') or not shutil.which('ffprobe')):
        p.error('ffmpeg and ffprobe with HEVC decoding and libx264 encoding required')
    args.out.mkdir(exist_ok=True, parents=True)
    work = args.out / '.download'
    work.mkdir(exist_ok=True)
    originals = args.raw_dir or args.out / 'raw'
    for item in catalog:
        if item['id'] not in ids:
            continue
        video = args.out / (item['name'] + '.mp4')
        metadata = video.with_suffix('.json')
        raw = originals / video.name
        local = raw.is_file()
        if metadata.exists() and video.exists():
            saved = json.loads(metadata.read_text())
            if saved['copy']['sha256'] != sha(video) or any(saved[k] != v for k, v in item.items()):
                raise ValueError(f'Checksum or membership mismatch {video}')
            print(f'Verified {video}')
            continue
        if args.check and local and not video.exists() and not metadata.exists():
            verify_raw(raw, item)
            print(f'Verified source only {raw}')
            continue
        if args.check:
            raise FileNotFoundError(f'No complete record for {video}')
        # Never overwrite existing footage lacking a matching provenance record.
        if video.exists() or metadata.exists():
            raise FileExistsError(f'Incomplete pair, please inspect {video} and {metadata}')
        if local:
            verify_raw(raw, item)
        else:
            raw = work / video.name
            if raw.exists():
                verify_raw(raw, item)
            else:
                fetch(item, raw)
        convert(raw, video, args.decoder)
        row = record(item, raw, video)
        row['hevc_decoder'] = args.decoder
        write_json(metadata, row)
        if not local:
            if args.keep_raw:
                originals.mkdir(parents=True, exist_ok=True)
                shutil.move(str(raw), originals / raw.name)
            else:
                raw.unlink()
        print(f'Prepared {video}: {row["copy"]["nb_frames"]} frames', flush=True)


if __name__ == '__main__':
    main()
