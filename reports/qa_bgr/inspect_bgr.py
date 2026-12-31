from pathlib import Path
import json,hashlib
import cv2 as cv
import numpy as np
cv.setNumThreads(1)
folder=Path(__file__).resolve().parent
src=folder.parent/'bgr_holdout'
if not src.exists():src=folder.parents[1]/'data'/'bgr_holdout'
manifest=json.loads((src/'frames.json').read_text())
counts=[]
for vid in manifest:
    cap=cv.VideoCapture(str(src/'videos'/(vid['name']+'.avi')))
    labels=json.loads((src/'labels'/(vid['name']+'.json')).read_text())
    tiles=[]
    assert len(vid['frames'])==len(labels)==10
    for i,(row,gt) in enumerate(zip(vid['frames'],labels)):
        ok,frame=cap.read()
        assert ok and frame.shape==(720,1280,3)
        assert hashlib.sha256(frame).hexdigest()==row['bgr24_sha256']
        assert row['frame']==gt['frame']==i
        boxes=[('obj'+str(k),v['box']) for k,v in enumerate(gt['objects'])]
        boxes.extend(('ign'+str(k),v) for k,v in enumerate(gt['ignore']))
        img=cv.resize(frame,None,fx=3,fy=3,interpolation=cv.INTER_NEAREST)
        for typ,box in boxes:
            x,y,r,b=[3*m+1 for m in box]
            color=(30,255,90) if typ.startswith('obj') else (20,215,250)
            for a in [x,r]:
                for j in range(y,b,6):
                    cv.line(img,(a,j),(a,j+3),color,1)
            for a in [y,b]:
                for j in range(x,r,6):
                    cv.line(img,(j,a),(j+3,a),color,1)
            for a,d in [(x,-1),(r,1)]:
                for c,e in [(y,-1),(b,1)]:
                    cv.line(img,(a+d*3,c),(a+d*16,c),color,1)
                    cv.line(img,(a,c+e*3),(a,c+e*16),color,1)
        cx=(min(b[0] for _,b in boxes)+max(b[2] for _,b in boxes))//2
        cy=(min(b[1] for _,b in boxes)+max(b[3] for _,b in boxes))//2
        x0=min(max(cx-128,0),1280-256)*3
        y0=min(max(cy-48,0),720-96)*3
        roi=img[y0:y0+288,x0:x0+768,:]
        tile=cv.copyMakeBorder(roi,32,0,0,0,cv.BORDER_CONSTANT)
        st=f"{vid['id']}-{i}  src {row['source_frame']}      "+'    '.join(f"{kind} {box}" for kind,box in boxes)
        cv.putText(tile,st,(5,22),0,.56,(255,255,255),1,cv.LINE_AA)
        tiles.append(tile)
    assert not cap.read()[0]
    cap.release()
    cv.imwrite(str(folder/f"{vid['id']}.png"),np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,10,2)]))
    counts.append((vid['name'],sum(len(r['objects']) for r in labels),sum(len(r['ignore']) for r in labels)))
print(counts)
# Visual review identified a common x offset in frame index 3 of recording 45.
recording='45_3m_R1'
row=json.loads((src/'labels'/(recording+'.json')).read_text())[3]
cap=cv.VideoCapture(str(src/'videos'/(recording+'.avi')))
for _ in range(4):
    ok,frame=cap.read();assert ok
cap.release()
ref=next(v for v in manifest if v['name']==recording)['frames'][3]
assert hashlib.sha256(frame).hexdigest()==ref['bgr24_sha256']
left,top,right,bottom=950,500,1190,600
factor=5
changes=[]
for k,obj in enumerate(row['objects']):
    x,y,r,b=obj['box']
    changes.append(dict(video=recording,frame=3,source_frame=ref['source_frame'],object_index=k,before=obj['box'],after=[x-20,y,r-20,b],delta=[-20,0,-20,0]))
(folder/'diff.json').write_text(json.dumps(changes,indent=2)+'\n')
detail=[]
for title,key,col in [('Original image with coordinates',None,None),('Sealed annotations','before',(35,255,90)),('Proposed shift 20 px left','after',(255,250,30))]:
    raw=frame[top:bottom,left:right]
    tile=cv.resize(raw,None,fx=factor,fy=factor,interpolation=cv.INTER_NEAREST)
    tile=cv.copyMakeBorder(tile,60,12,52,5,cv.BORDER_CONSTANT)
    def px(x): return (x-left)*factor+54
    def py(y): return (y-top)*factor+62
    cv.putText(tile,f'45_3m_R1   frame 3   source 714      {title}',(56,21),0,.67,(255,255,255),1,cv.LINE_AA)
    for x in range(left,right,10):
        cv.putText(tile,str(x),(px(x)-18,47),0,.46,(255,255,255),1,cv.LINE_AA)
        cv.line(tile,(px(x),51),(px(x),59),(255,255,255),1)
    for y in range(top,bottom,10):
        cv.putText(tile,str(y),(5,py(y)+4),0,.47,(255,255,255),1,cv.LINE_AA)
        cv.line(tile,(40,py(y)),(50,py(y)),(255,255,255),1)
    if key:
        for change in changes:
            x,y,r,b=change[key]
            cv.rectangle(tile,(px(x),py(y)),(px(r),py(b)),col,1)
            cv.putText(tile,str(change[key]),(px(x)-22,py(y)-12),0,.51,col,1,cv.LINE_AA)
    detail.append(tile)
cv.imwrite(str(folder/'45_3_evidence.png'),np.vstack(detail))
