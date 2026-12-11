#!/usr/bin/env python3
"""Run the locked Version 4.1 adult permanent-tooth caries detector locally."""
import argparse,copy,json,sys,time
from pathlib import Path

import cv2

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from metrics import sha
from predictor import YOLO,predict_image,postprocess,fuse

EXTENSIONS={'.png','.jpg','.jpeg','.tif','.tiff','.bmp'}

def load_system():
    lock=json.loads((ROOT/'selection_locked.json').read_text())
    selected=copy.deepcopy(lock['selected'])
    models=[]
    for component in selected['components']:
        # The directory was renamed after evaluation. Resolve each immutable model by
        # its run name, then verify the original locked SHA-256 before using it.
        weights=ROOT/'runs'/component['model']/'weights/best.pt'
        if not weights.exists():raise FileNotFoundError(f'Missing model: {weights}')
        if sha(weights)!=component['weights_sha256']:raise RuntimeError(f'Model hash mismatch: {weights}')
        models.append((YOLO(str(weights)),component))
    return selected,models

def predict(models,selected,image):
    sources=[]
    for model,component in models:
        raw=predict_image(model,image,component['variant'])
        sources.append(postprocess({'image':raw},component['post'])['image'])
    if len(sources)==1:return sources[0]
    combined=fuse(sources)
    return postprocess({'image':combined},selected['fusion_post'])['image']

def render(image,predictions,threshold,max_highlights):
    shown=sorted((p for p in predictions if p['score']>=threshold),key=lambda p:-p['score'])[:max_highlights]
    result=image.copy();h,w=result.shape[:2]
    for p in shown:
        x1,y1,x2,y2=[int(round(v)) for v in p['xyxy']]
        x1=max(0,min(x1,w-1));x2=max(0,min(x2,w-1));y1=max(0,min(y1,h-1));y2=max(0,min(y2,h-1))
        overlay=result.copy();cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,0,255),-1)
        result=cv2.addWeighted(overlay,.18,result,.82,0);cv2.rectangle(result,(x1,y1),(x2,y2),(0,0,230),2)
        label=f"research suspicion {p['score']:.2f}";cv2.putText(result,label,(x1,max(18,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255),1,cv2.LINE_AA)
    banner='RESEARCH ONLY - NOT A DIAGNOSIS'
    cv2.rectangle(result,(0,0),(w,27),(0,0,0),-1);cv2.putText(result,banner,(8,19),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
    return result,shown

def paths(value):
    p=Path(value).expanduser().resolve()
    if p.is_file():return [p]
    if p.is_dir():return sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() in EXTENSIONS)
    raise FileNotFoundError(p)

def main():
    parser=argparse.ArgumentParser(description='Locked V4.1 adult permanent-dentition bitewing caries research detector')
    parser.add_argument('--input',required=True,help='One image or a folder of images')
    parser.add_argument('--output',help='New output folder (default: outputs/run_TIMESTAMP)')
    parser.add_argument('--threshold',choices=['precision','balanced'],default='precision',help='precision=.37 (cleaner) or balanced=.16 (more sensitive)')
    parser.add_argument('--max-highlights',type=int,default=3)
    args=parser.parse_args();inputs=paths(args.input)
    if not inputs:raise RuntimeError('No supported images found.')
    if args.max_highlights<1:raise ValueError('--max-highlights must be at least 1')
    out=Path(args.output).expanduser().resolve() if args.output else ROOT/'outputs'/time.strftime('run_%Y%m%d_%H%M%S')
    if out.exists():raise FileExistsError(f'Output already exists; choose a new folder: {out}')
    out.mkdir(parents=True)
    selected,models=load_system();point=selected['operating_points']['balanced' if args.threshold=='balanced' else 'precision_at_least_80']
    threshold=point['threshold'];records=[]
    print(f'Loaded locked two-model V4.1 system; threshold={threshold:.2f}',flush=True)
    for source in inputs:
        image=cv2.imread(str(source));
        if image is None:raise RuntimeError(f'Could not read image: {source}')
        predictions=predict(models,selected,image);annotated,shown=render(image,predictions,threshold,args.max_highlights)
        destination=out/f'{source.stem}_v41.png';cv2.imwrite(str(destination),annotated)
        records.append({'input':str(source),'output':str(destination),'threshold':threshold,'highlight_count':len(shown),'displayed_predictions':shown})
        print(f'{source.name}: {len(shown)} highlighted region(s) -> {destination.name}',flush=True)
    (out/'predictions.json').write_text(json.dumps({'research_only':True,'not_for_diagnosis':True,'model':selected['name'],'records':records},indent=2)+'\n')
    print(f'Finished. Results: {out}')

if __name__=='__main__':main()
