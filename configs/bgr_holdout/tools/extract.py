"""Fixed whole-source supplement, evaluated only after locking software and predictions policy."""
from pathlib import Path
import argparse, hashlib, json, subprocess
import cv2 as cv
import numpy as np

IDS=(45,54,62,68,69)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):
            h.update(block)
    return h.hexdigest()


def fixed_indices(n):
    # floor of the continuous bin center in [24, N). Zero-based decoded frame index.
    return [24+(2*k+1)*(n-24)//20 for k in range(10)]


def extract(row,source,output,vaapi):
    ref=row['source']
    if ref['sha256'] != digest(source):
        raise ValueError(f'Original video checksum mismatch {source}')
    w,h=ref['width'],ref['height']
    indices=fixed_indices(ref['nb_frames'])
    select='select='+'+'.join('eq(n\\,%d)'%i for i in indices)
    decoder=['-threads','5']
    if vaapi:
        decoder=['-threads','2','-hwaccel','vaapi','-hwaccel_device','/dev/dri/renderD128','-hwaccel_output_format','vaapi']
        select+=',hwdownload,format=p010le,format=yuv420p10le'
    command=['ffmpeg','-nostdin','-v','error',*decoder,'-i',str(source),'-an','-filter_threads','1',
             '-vf',select+',format=bgr24','-vsync','0','-threads','1','-f','rawvideo','-']
    stage=output.with_suffix('.pending.avi')
    if output.exists():
        raise FileExistsError(output)
    written=[]
    size=w*h*3
    writer=cv.VideoWriter(str(stage),cv.VideoWriter_fourcc(*'FFV1'),1.,(1280,720))
    if not writer.isOpened():raise ValueError('Missing FFV1 encoder')
    with subprocess.Popen(command,stdout=subprocess.PIPE) as proc:
        try:
            for i,n in enumerate(indices):
                block=proc.stdout.read(size)
                if len(block)!=size:raise ValueError(f'{source} missing frame {n}')
                source_frame=np.frombuffer(block,np.uint8).reshape(h,w,3)
                resized=cv.resize(source_frame,(1280,720),interpolation=cv.INTER_AREA)
                written.append(dict(frame=i,source_frame=n,bgr24_sha256=hashlib.sha256(resized).hexdigest()))
                writer.write(resized)
            if proc.stdout.read(1) or proc.wait()!=0:
                raise IOError('Unexpected extra frame or decoder error')
        finally:
            writer.release()
            if proc.poll() is None:
                proc.terminate()
    cap=cv.VideoCapture(str(stage))
    for idx in written:
        ok,f=cap.read()
        if not ok or hashlib.sha256(f).hexdigest()!=idx['bgr24_sha256']:
            raise IOError('Lossless verification failed')
    if cap.read()[0]:raise ValueError('Unexpected frames')
    cap.release()
    stage.replace(output)
    return dict(id=row['id'],name=row['name'],member=row['member'],original=ref,
                original_split=row['split'],split='bgr_holdout',prior_access=row['prior_access'],
                decoder='vaapi' if vaapi else 'cpu',copy_sha256=digest(output),frames=written)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--catalog',type=Path,required=True)
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--vaapi',action='store_true')
    args=parser.parse_args()
    cv.setNumThreads(1)
    rows={r['id']:r for r in json.loads(args.catalog.read_text())}
    (args.output/'videos').mkdir(exist_ok=True,parents=True)
    manifest=[]
    for i in IDS:
        row=rows[i]
        src=args.raw/(row['name']+'.mp4')
        out=args.output/'videos'/(row['name']+'.avi')
        print('Extracting',src,flush=True)
        # This recording cannot be decoded reliably on this host's VAAPI driver.
        use_hw=args.vaapi and i != 45
        try:
            result=extract(row,src,out,use_hw)
        except (ValueError, IOError):
            if not use_hw or out.exists():
                raise
            print('Re-decoding from first frame in software',flush=True)
            result=extract(row,src,out,False)
        manifest.append(result)
        print('Verified',out,flush=True)
        (args.output/'frames.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    main()
