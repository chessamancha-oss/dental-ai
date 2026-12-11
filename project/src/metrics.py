"""Research metrics with explicit denominators and one-to-one lesion matching."""
from pathlib import Path
import json,hashlib
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
ROOT=Path(__file__).resolve().parents[1]

def save(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def divide(a,b):return float(a/b) if b else None
def classification(y,s,t):
    y=np.asarray(y,int);s=np.asarray(s);p=s>=t
    tn=int(((y==0)&~p).sum());fp=int(((y==0)&p).sum());fn=int(((y==1)&~p).sum());tp=int(((y==1)&p).sum())
    r=divide(tp,tp+fn);sp=divide(tn,tn+fp)
    return dict(n=len(y),threshold=float(t),positives=int(y.sum()),negatives=int((y==0).sum()),
      sensitivity=r,specificity=sp,precision=divide(tp,tp+fp),f1=divide(2*tp,2*tp+fp+fn),
      balanced_accuracy=(r+sp)/2 if r is not None and sp is not None else None,accuracy=divide(tp+tn,len(y)),
      confusion_matrix=[[tn,fp],[fn,tp]],roc_auc=float(roc_auc_score(y,s)) if len(set(y))==2 else None,
      average_precision=float(average_precision_score(y,s)) if y.sum() else None,
      brier_uncalibrated=float(brier_score_loss(y,s)))
def ious(a,b,mode='iou'):
    a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    aa=np.maximum(0,a[:,2:]-a[:,:2]).prod(1);bb=np.maximum(0,b[:,2:]-b[:,:2]).prod(1)
    denom=aa[:,None]+bb[None,:]-inter if mode=='iou' else np.minimum(aa[:,None],bb[None,:])
    return np.divide(inter,denom,out=np.zeros_like(inter),where=denom>0)
def match_trace(pred,ref,overlap=.5):
    pred=sorted(pred,key=lambda p:-p['score']); scores=np.array([p['score'] for p in pred]);tp=np.zeros(len(pred),bool)
    matrix=ious([p['xyxy'] for p in pred],ref);available=np.ones(len(ref),bool)
    for i in range(len(pred)):
        if not available.any():break
        row=np.where(available,matrix[i],-1.);j=int(row.argmax())
        if row[j]>=overlap:tp[i]=True;available[j]=False
    return scores,tp,len(ref)
def counts(pred,ref,t):
    rows=[]
    for k in sorted(ref):
        scores,tp,n=match_trace(pred[k],ref[k]);mask=scores>=t
        true=int(tp[mask].sum());rows.append([true,int(mask.sum())-true,n-true])
    return np.asarray(rows,int)
def from_counts(c):
    tp,fp,fn=map(int,np.asarray(c).sum(0));n=len(c)
    return dict(images=n,tp=tp,fp=fp,fn=fn,reference_boxes=tp+fn,precision=divide(tp,tp+fp),recall=divide(tp,tp+fn),
        f1=divide(2*tp,2*tp+fp+fn),false_positives_per_image=divide(fp,n))
def detection(pred,ref,t):return {'threshold':float(t),'iou':.5,**from_counts(counts(pred,ref,t))}
def ap(pred,ref,overlap):
    traces=[match_trace(pred[k],ref[k],overlap) for k in sorted(ref)];total=sum(z[2] for z in traces)
    if not total:return None
    score=np.concatenate([z[0] for z in traces]);true=np.concatenate([z[1] for z in traces])
    if not len(score):return 0.
    true=true[np.argsort(-score,kind='stable')];tp=np.cumsum(true);fp=np.cumsum(~true)
    recall=tp/total;precision=tp/(tp+fp);precision=np.maximum.accumulate(precision[::-1])[::-1]
    idx=np.searchsorted(recall,np.linspace(0,1,101),side='left')
    return float(np.where(idx<len(precision),np.append(precision,0)[np.minimum(idx,len(precision))],0).mean())
def map_metrics(pred,ref):
    vals=[ap(pred,ref,float(t)) for t in np.linspace(.5,.95,10)]
    return {'AP50_101point':vals[0],'mAP50_95_101point':float(np.mean(vals)) if vals[0] is not None else None,
            'AP_by_IoU':dict(zip([f'{t:.2f}' for t in np.linspace(.5,.95,10)],vals))}
def operating_points(pred,ref):
    traces=[match_trace(pred[k],ref[k]) for k in sorted(ref)];rows=[]
    for t in np.arange(.01,.951,.01):
        c=[]
        for s,tp,n in traces:
            mask=s>=t;true=int(tp[mask].sum());c.append([true,int(mask.sum())-true,n-true])
        rows.append({'threshold':float(round(t,2)),'iou':.5,**from_counts(c)})
    best=max(rows,key=lambda r:(r['f1'] or 0,r['precision'] or 0,r['threshold']))
    recall=[r for r in rows if (r['recall'] or 0)>=.8];precision=[r for r in rows if (r['precision'] or 0)>=.8]
    return {'balanced':best,'recall_at_least_80':max(recall,key=lambda r:(r['precision'] or 0,r['threshold'])) if recall else None,
            'precision_at_least_80':max(precision,key=lambda r:(r['recall'] or 0,r['threshold'])) if precision else None},rows
def image_metrics(pred,ref,t):
    ids=sorted(ref);y=[int(bool(ref[k])) for k in ids];s=[max([p['score'] for p in pred[k]],default=0.) for k in ids]
    return classification(y,s,t)
