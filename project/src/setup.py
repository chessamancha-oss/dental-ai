from pathlib import Path
import shutil,json,hashlib,importlib.util
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'version4_adult_bitewing_20260904'

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    out=ROOT/'data';out.mkdir(exist_ok=False)
    spec=importlib.util.spec_from_file_location('prior_audit',OLD/'src/audit_prior.py'); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    mod.ROOT=ROOT;rows=mod.collect()
    (ROOT/'reports').mkdir(exist_ok=True)
    (ROOT/'reports/prior_inventory.json').write_text(json.dumps(rows,indent=2))
    src=OLD/'data/processed';manifest=pd.read_csv(src/'manifest.csv')
    shutil.copy2(src/'manifest.csv',out/'manifest.csv');shutil.copy2(src/'all_annotators.json',out/'all_annotators.json')
    for r in manifest.itertuples():
        for kind,filename in [('images',r.case_id),('labels',str(Path(r.case_id).with_suffix('.txt')))]:
            dest=out/kind/r.split/filename;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src/kind/r.split/filename,dest)
        assert sha(out/'images'/r.split/r.case_id)==r.sha256
    (out/'dataset.yaml').write_text(f'path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: suspected_caries\n')
    # Development YAML has no held-out test path.
    (out/'development.yaml').write_text(f'path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: suspected_caries\n')
    (ROOT/'models').mkdir(exist_ok=True);shutil.copy2(OLD/'results/yolo11n/weights/best.pt',ROOT/'models/v4_baseline.pt')
    (ROOT/'.ultralytics').mkdir(exist_ok=True)
    meta={'original_version':str(OLD),'manifest_sha256':sha(out/'manifest.csv'),'reference':'E0',
          'source':'https://data.mendeley.com/datasets/4fbdxs7s7w/1','license':'CC BY-NC 3.0',
          'preserved_prior_files':len(rows),'prior_baseline_sha256':sha(ROOT/'models/v4_baseline.pt')}
    (out/'provenance.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))

if __name__=='__main__':main()
