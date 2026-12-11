"""Run a bounded development-only detector suite; log each independent run."""
from pathlib import Path
import os,json,hashlib,argparse,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
os.environ['YOLO_CONFIG_DIR']=str(ROOT/'.ultralytics')
os.environ['PYTHONDONTWRITEBYTECODE']='1'

RUNS=[
    {'name':'n768_long','model':'yolo11n.pt','imgsz':768,'epochs':80,'batch':4,'lr0':.001},
    {'name':'n1024','model':'yolo11n.pt','imgsz':1024,'epochs':80,'batch':2,'lr0':.001},
    {'name':'s768','model':'yolo11s.pt','imgsz':768,'epochs':60,'batch':2,'lr0':.0005},
]

def train(config):
    import torch
    from ultralytics import YOLO
    weights=ROOT/'models'/config['model']
    if not weights.exists():
        if config['model']=='yolo11n.pt':
            import shutil
            shutil.copy2(ROOT.parent/'version4_adult_caries/yolo11n.pt',weights)
        else:
            # Official Ultralytics generic COCO pretrained model, licensed AGPL-3.0/enterprise.
            from ultralytics.utils.downloads import attempt_download_asset
            resolved=Path(attempt_download_asset(str(weights)))
            assert resolved.exists()
    dest=ROOT/'runs'/config['name']
    if dest.exists():raise FileExistsError(dest)
    model=YOLO(str(weights));model.train(data=str(ROOT/'data/development.yaml'),
        epochs=config['epochs'],imgsz=config['imgsz'],batch=config['batch'],
        device='mps' if torch.backends.mps.is_available() else 'cpu',workers=0,
        seed=42,deterministic=True,patience=20,optimizer='AdamW',lr0=config['lr0'],
        single_cls=True,project=str(ROOT/'runs'),name=config['name'],exist_ok=False,
        plots=True,hsv_h=0.,hsv_s=0.,hsv_v=.1,degrees=5.,translate=.05,scale=.2,
        fliplr=.5,flipud=0.,mosaic=0.,mixup=0.,copy_paste=0.,amp=False,cache=False,verbose=False)
    (dest/'completed.json').write_text(json.dumps(config,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--one',choices=[c['name'] for c in RUNS]);a=p.parse_args()
    if a.one:train(next(c for c in RUNS if c['name']==a.one));return
    logdir=ROOT/'logs';logdir.mkdir(exist_ok=True)
    manifest=ROOT/'reports/training_suite.json'
    if manifest.exists():raise FileExistsError('Suite already started; inspect logs before continuing individual runs.')
    status={'plan':RUNS,'started':time.time(),'runs':[]};manifest.write_text(json.dumps(status,indent=2))
    for config in RUNS:
        print(f'START {config["name"]}',flush=True)
        with (logdir/f'{config["name"]}.log').open('x') as log:
            result=subprocess.run([sys.executable,'-B',__file__,'--one',config['name']],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
        status['runs'].append({'name':config['name'],'returncode':result.returncode,'finished':time.time()})
        manifest.write_text(json.dumps(status,indent=2));print(f'FINISHED {config["name"]}: exit {result.returncode}',flush=True)
    status['completed']=time.time();manifest.write_text(json.dumps(status,indent=2))
    assert all(r['returncode']==0 for r in status['runs']),'One or more training runs failed: see logs.'

if __name__=='__main__':main()
