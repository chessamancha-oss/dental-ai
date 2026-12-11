"""Full-frame, flip-fusion and overlapping-tile inference in original pixel coordinates."""
import os
from pathlib import Path
import cv2,numpy as np
from metrics import ROOT,ious
os.environ['YOLO_CONFIG_DIR']=str(ROOT/'.ultralytics')
from ultralytics import YOLO

VARIANTS=[{'name':'full768','size':768,'mode':'full'}, {'name':'full1024','size':1024,'mode':'full'},
 {'name':'flip768','size':768,'mode':'flip'}, {'name':'flip1024','size':1024,'mode':'flip'},
 {'name':'tiles768','size':768,'mode':'tiles'}, {'name':'tiles1024','size':1024,'mode':'tiles'}]
POST=[{'name':'nms50','iou':.5,'nested':None},{'name':'nms30','iou':.3,'nested':None},
      {'name':'nms50_nested80','iou':.5,'nested':.8}]

def unflip(box,w):
    x1,y1,x2,y2=box;return [w-x2,y1,w-x1,y2]
def suppress(pred,threshold=.5,nested=None):
    ranked=sorted(pred,key=lambda p:-p['score']);kept=[]
    for p in ranked:
        if kept:
            if ious([p['xyxy']],[q['xyxy'] for q in kept]).max()>threshold:continue
            if nested is not None and ious([p['xyxy']],[q['xyxy'] for q in kept],mode='ios').max()>nested:continue
        kept.append(p)
        if len(kept)==100:break
    return kept
def fuse(sources,overlap=.55):
    """At most one detection per source in a cluster; unmatched scores penalized."""
    tagged=sorted([(i,p) for i,source in enumerate(sources) for p in source],key=lambda z:-z[1]['score']);clusters=[]
    for source,p in tagged:
        eligible=[(float(ious([p['xyxy']],[c['xyxy']])[0,0]),i) for i,c in enumerate(clusters) if source not in c['sources']]
        score,idx=max(eligible,default=(0,-1))
        if score>=overlap:
            c=clusters[idx];c['members'].append(p);c['sources'].add(source)
            weights=np.array([b['score'] for b in c['members']]);c['xyxy']=np.average([b['xyxy'] for b in c['members']],axis=0,weights=weights).tolist()
        else:clusters.append({'sources':{source},'members':[p],'xyxy':p['xyxy']})
    return [{'xyxy':c['xyxy'],'score':float(sum(b['score'] for b in c['members'])/len(sources))} for c in clusters]
def infer(model,img,size):
    r=model.predict(img,imgsz=size,rect=False,conf=.001,iou=.7,max_det=100,device='cpu',verbose=False)[0]
    return [{'xyxy':b,'score':float(s)} for b,s in zip(r.boxes.xyxy.tolist(),r.boxes.conf.tolist())]
def predict_image(model,img,variant):
    h,w=img.shape[:2];size=variant['size'];mode=variant['mode']
    if mode=='full':return infer(model,img,size)
    if mode=='flip':
        normal=infer(model,img,size);flipped=infer(model,np.ascontiguousarray(img[:,::-1]),size)
        for p in flipped:p['xyxy']=unflip(p['xyxy'],w)
        return fuse([normal,flipped])
    if mode=='tiles':
        width=int(np.ceil(w*.6));lefts=[0,w-width];out=[]
        for x in lefts:
            for p in infer(model,np.ascontiguousarray(img[:,x:x+width]),size):
                x1,y1,x2,y2=p['xyxy'];p['xyxy']=[x1+x,y1,x2+x,y2];out.append(p)
        return out
    raise ValueError(mode)
def predict(weights,split,variant,ids=None,transform=None):
    import torch
    torch.set_num_threads(2)
    model=YOLO(str(weights));root=ROOT/'data/images'/split
    paths=[root/k for k in ids] if ids is not None else sorted(root.glob('*.png'))
    out={}
    for path in paths:
        image=cv2.imread(str(path));assert image is not None
        if transform:image=transform(image)
        out[path.name]=predict_image(model,image,variant)
    return out
def postprocess(pred,config):return {k:suppress(v,config['iou'],config['nested']) for k,v in pred.items()}
