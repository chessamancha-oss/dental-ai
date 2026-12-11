"""Eight validation-only transfer-feature classifier candidates; CPU feature extraction."""
from pathlib import Path
import json
import joblib
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torchvision.models import resnet18,ResNet18_Weights
from torchvision.transforms import Compose,Resize,ToTensor,Normalize
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from metrics import ROOT,save,sha,classification

def extract(frame):
    torch.set_num_threads(2)
    net=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1);net.fc=torch.nn.Identity();net.eval()
    tf=Compose([Resize((384,384)),ToTensor(),Normalize([.485,.456,.406],[.229,.224,.225])])
    output=[]
    with torch.inference_mode():
        for r in frame.itertuples():
            im=Image.open(ROOT/'data/images'/r.split/r.case_id).convert('RGB');w,h=im.size
            ims=[im]+[im.crop((x,y,min(w,x+w//2),min(h,y+h//2))) for y in [0,h//2] for x in [0,w//2]]
            features=net(torch.stack([tf(i) for i in ims])).numpy();output.append(features)
    return np.stack(output)
def model(c):return make_pipeline(StandardScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=3000,solver='liblinear',random_state=42))
def representation(features,name):return features[:,0] if name=='global' else features.reshape(len(features),-1)
def main():
    out=ROOT/'classifiers';out.mkdir(exist_ok=False)
    frame=pd.read_csv(ROOT/'data/manifest.csv');dev=frame[frame.split!='test'].copy();features=extract(dev)
    np.savez_compressed(out/'development_features.npz',features=features,case_ids=dev.case_id.to_numpy(dtype=str))
    train=(dev.split=='train').to_numpy();val=(dev.split=='val').to_numpy();y=dev.has_caries.to_numpy()
    candidates=[];models={}
    for rep in ('global','global_plus_tiles'):
        x=representation(features,rep)
        for c in (.001,.01,.1,1.):
            m=model(c);m.fit(x[train],y[train]);s=m.predict_proba(x[val])[:,1]
            rows=[classification(y[val],s,t) for t in np.arange(.05,.951,.01)]
            best=max(rows,key=lambda r:(r['balanced_accuracy'],r['f1'] or 0,-abs(r['threshold']-.5)))
            name=f'{rep}_C{c}';candidates.append({'name':name,'representation':rep,'C':c,'validation':best});models[name]=m
    selected=max(candidates,key=lambda r:(r['validation']['balanced_accuracy'],r['validation']['f1'] or 0,-r['C']))
    save(out/'selection_locked.json',{'selected':selected,'candidates':candidates,'manifest_sha256':sha(ROOT/'data/manifest.csv'),
        'selection_data':'train fit / validation metrics only; no test features loaded before this lock'})
    joblib.dump({'model':models[selected['name']],'selected':selected},out/'selected.joblib')
    # Three-fold conditional stability check within the 60 training images only.
    x=representation(features,selected['representation'])[train];yt=y[train];oof=np.zeros(len(yt))
    for tr,va in StratifiedKFold(3,shuffle=True,random_state=91).split(x,yt):
        m=model(selected['C']);m.fit(x[tr],yt[tr]);oof[va]=m.predict_proba(x[va])[:,1]
    save(out/'conditional_cv.json',classification(yt,oof,selected['validation']['threshold']))
    pd.DataFrame({'case_id':dev[train].case_id,'y':yt,'score':oof}).to_csv(out/'conditional_cv_predictions.csv',index=False)
    print(json.dumps(selected,indent=2),flush=True)

def evaluate_locked():
    out=ROOT/'classifiers';artifact=joblib.load(out/'selected.joblib');selected=artifact['selected'];m=artifact['model']
    dest=out/'reused_holdout_metrics.json'
    if dest.exists():raise FileExistsError(dest)
    frame=pd.read_csv(ROOT/'data/manifest.csv');test=frame[frame.split=='test'];x=representation(extract(test),selected['representation'])
    scores=m.predict_proba(x)[:,1];result=classification(test.has_caries,scores,selected['validation']['threshold'])
    save(dest,result);pd.DataFrame({'case_id':test.case_id,'y':test.has_caries,'score':scores}).to_csv(out/'reused_holdout_predictions.csv',index=False)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    import sys
    if '--evaluate-locked' in sys.argv:evaluate_locked()
    else:main()
