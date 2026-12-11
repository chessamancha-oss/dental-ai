"""Bounded validation-only inference search. Never opens test images."""
import argparse,json,time
import pandas as pd
from metrics import ROOT,save,sha,operating_points,map_metrics
from predictor import VARIANTS,POST,predict,postprocess,fuse

MODELS={'baseline':ROOT/'models/v4_baseline.pt',**{n:ROOT/'runs'/n/'weights/best.pt' for n in ['n768_long','n1024','s768']}}
def references(split='val',reader='E0'):
    frame=pd.read_csv(ROOT/'data/manifest.csv');ids=frame.loc[frame.split==split,'case_id']
    ann=json.loads((ROOT/'data/all_annotators.json').read_text())[reader]
    return {k:ann[k] for k in ids}
def rank(row):
    m=row['operating_points']['balanced']
    return (m['f1'] or 0,row['ap']['AP50_101point'] or 0,m['precision'] or 0,-len(row['components']),-row['complexity'])
def raw_validation(name,variant):
    out=ROOT/'validation'/name;out.mkdir(parents=True,exist_ok=True)
    cache=out/f"{variant['name']}.json";weights=MODELS[name]
    if cache.exists():
        data=json.loads(cache.read_text());assert data['weights_sha256']==sha(weights)
        return data['predictions']
    pred=predict(weights,'val',variant)
    save(cache,{'weights_sha256':sha(weights),'variant':variant,'predictions':pred})
    return pred
def evaluate_model(name):
    out=ROOT/'validation'/name;ref=references()
    if name!='baseline':assert (ROOT/'runs'/name/'completed.json').exists(),f'{name} not completed'
    rows=[]
    for variant in VARIANTS:
        raw=raw_validation(name,variant)
        for post in POST:
            pred=postprocess(raw,post);points,curve=operating_points(pred,ref)
            component={'model':name,'weights':str(MODELS[name]),'weights_sha256':sha(MODELS[name]),'variant':variant,'post':post}
            rows.append({'name':f"{name}_{variant['name']}_{post['name']}",'components':[component],
                'complexity':variant['size']*(1 if variant['mode']=='full' else 2)*(2 if name=='s768' else 1),
                'operating_points':points,'ap':map_metrics(pred,ref)})
        print(f'Validated {name} {variant["name"]}',flush=True)
    save(out/'candidates.json',rows);print(json.dumps(max(rows,key=rank),indent=2),flush=True)
def component_prediction(component,split='val',transform=None):
    assert sha(component['weights'])==component['weights_sha256']
    raw=raw_validation(component['model'],component['variant']) if split=='val' and transform is None else predict(component['weights'],split,component['variant'],transform=transform)
    return postprocess(raw,component['post'])
def composite_prediction(config,split='val',transform=None):
    sources=[component_prediction(c,split,transform) for c in config['components']]
    if len(sources)==1:return sources[0]
    return postprocess({k:fuse([s[k] for s in sources]) for k in sources[0]},config['fusion_post'])
def select():
    dest=ROOT/'selection_locked.json'
    if dest.exists():raise FileExistsError('Selection is already locked; do not reselect using holdout results.')
    rows=[];best=[]
    for name in MODELS:
        candidates=json.loads((ROOT/'validation'/name/'candidates.json').read_text());rows.extend(candidates);best.append(max(candidates,key=rank))
    # Exactly one pair: best two independently trained models by validation rank.
    top=sorted(best,key=rank,reverse=True)[:2];ref=references()
    for post in POST:
        config={'name':'fusion_'+top[0]['name']+'__'+top[1]['name']+'__'+post['name'],
            'components':top[0]['components']+top[1]['components'],'fusion_post':post,
            'complexity':sum(r['complexity'] for r in top)}
        pred=composite_prediction(config);points,curve=operating_points(pred,ref)
        config.update(operating_points=points,ap=map_metrics(pred,ref))
        # Protocol only permits fusion if it strictly improves validation F1.
        config['eligible']=points['balanced']['f1']>top[0]['operating_points']['balanced']['f1']
        rows.append(config)
    selected=max([r for r in rows if r.get('eligible',True)],key=rank)
    save(ROOT/'validation/all_candidates.json',rows)
    save(dest,{'selected':selected,'candidate_count':len(rows),'locked_unix':time.time(),
        'manifest_sha256':sha(ROOT/'data/manifest.csv'),'protocol_sha256':sha(ROOT/'PROTOCOL.md'),
        'selection_rule':'validation lesion F1 at IoU 0.50; then AP50, precision, lower complexity',
        'test_status':'No new detector test predictions loaded or evaluated before this lock; prior V4 test results already known.'})
    print(json.dumps(selected,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=list(MODELS));p.add_argument('--select',action='store_true');a=p.parse_args()
    if a.model:evaluate_model(a.model)
    if a.select:select()
