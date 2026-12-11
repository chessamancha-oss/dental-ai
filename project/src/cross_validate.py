"""Conditional three-fold stability check; not nested/unbiased model-selection CV."""
import os,json,shutil
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold
from metrics import ROOT,save,sha,detection,image_metrics,map_metrics
os.environ['YOLO_CONFIG_DIR']=str(ROOT/'.ultralytics')
from ultralytics import YOLO
from train_suite import RUNS
from predictor import predict,postprocess,fuse

def main():
    selection=json.loads((ROOT/'selection_locked.json').read_text())['selected']
    dest=ROOT/'cross_validation';dest.mkdir(exist_ok=False)
    frame=pd.read_csv(ROOT/'data/manifest.csv');frame=frame[frame.split=='train'].reset_index(drop=True)
    ann=json.loads((ROOT/'data/all_annotators.json').read_text())['E0'];allpred={};plans=[]
    for fold,(tr,va) in enumerate(StratifiedKFold(3,shuffle=True,random_state=91).split(frame,frame.has_caries),1):
        foldroot=dest/f'fold{fold}';foldroot.mkdir()
        trainids=frame.iloc[tr].case_id.tolist();valids=frame.iloc[va].case_id.tolist();assert not set(trainids)&set(valids)
        for k in trainids:
            for kind,name in [('images',k),('labels',k.replace('.png','.txt'))]:
                out=foldroot/kind/'train'/name;out.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(ROOT/'data'/kind/'train'/name,out)
        yaml=foldroot/'dataset.yaml';yaml.write_text(f'path: {foldroot}\ntrain: images/train\nval: {ROOT}/data/images/val\nnames:\n  0: suspected_caries\n')
        sources=[]
        for component in selection['components']:
            name=component['model']
            if name=='baseline':
                config=dict(model='yolo11n.pt',imgsz=768,batch=4,lr0=.001)
                history=ROOT.parent/'version4_adult_bitewing_20260904/results/yolo11n/results.csv'
            else:
                config=next(c for c in RUNS if c['name']==name);history=ROOT/'runs'/name/'results.csv'
            csv=pd.read_csv(history);csv.columns=csv.columns.str.strip()
            epochs=int(csv.loc[csv['metrics/mAP50-95(B)'].idxmax(),'epoch'])
            plan={'fold':fold,'component':name,'epochs':epochs,'train_ids':trainids,'oof_ids':valids,
                  'selection':'Fixed epoch count from main development validation; use LAST weights, never select against OOF labels.'}
            plans.append(plan);save(dest/'plan.json',plans)
            print(f'CV fold {fold} {name}: fixed {epochs} epochs, 40 training images',flush=True)
            net=YOLO(str(ROOT/'models'/config['model']))
            net.train(data=str(yaml),epochs=epochs,imgsz=config['imgsz'],batch=config['batch'],device='mps',workers=0,
                seed=91+fold,deterministic=True,patience=0,optimizer='AdamW',lr0=config['lr0'],single_cls=True,
                project=str(foldroot),name=name,exist_ok=False,plots=False,val=False,
                hsv_h=0.,hsv_s=0.,hsv_v=.1,degrees=5.,translate=.05,scale=.2,fliplr=.5,flipud=0.,
                mosaic=0.,mixup=0.,copy_paste=0.,amp=False,cache=False,verbose=False)
            weights=foldroot/name/'weights/last.pt';assert weights.exists()
            pred=postprocess(predict(weights,'train',component['variant'],ids=valids),component['post'])
            save(foldroot/f'{name}_oof_predictions.json',{'weights_sha256':sha(weights),'predictions':pred});sources.append(pred)
        pred=sources[0] if len(sources)==1 else postprocess({k:fuse([s[k] for s in sources]) for k in valids},selection['fusion_post'])
        allpred.update(pred);ref={k:ann[k] for k in valids};threshold=selection['operating_points']['balanced']['threshold']
        save(foldroot/'metrics.json',{'detection':detection(pred,ref,threshold),'image_flags':image_metrics(pred,ref,threshold),**map_metrics(pred,ref)})
        save(dest/'oof_predictions.json',allpred)
    assert set(allpred)==set(frame.case_id)
    ref={k:ann[k] for k in frame.case_id}
    save(dest/'metrics.json',{'caveat':'Conditional recipe stability only: main model selection saw training data. Not nested CV, not patient-grouped.',
        'detection':detection(allpred,ref,threshold),'image_flags':image_metrics(allpred,ref,threshold),**map_metrics(allpred,ref)})
    print('CROSS VALIDATION COMPLETE',flush=True)
if __name__=='__main__':main()
