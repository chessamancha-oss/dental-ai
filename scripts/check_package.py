"""Verify demo provenance, locked weights, and matching artifacts without inference."""
import csv, hashlib, json, sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
def require(condition, message):
    if not condition:
        raise RuntimeError(message)
checks = []
lock = json.loads((ROOT/'project/selection_locked.json').read_text())
for c in lock['selected']['components']:
    p = ROOT/'project/runs'/c['model']/'weights/best.pt'
    require(sha(p) == c['weights_sha256'], f'Locked model mismatch: {p}')
checks.append('Both selected model hashes match the immutable lock.')
manifest = json.loads((ROOT/'docs/demo_manifest.json').read_text())['cases']
names = {c['case_id'] for c in manifest}
require(len(names) == 5, 'Expected five unique cases.')
for folder in ['inputs', 'actual']:
    require({p.name for p in (ROOT/folder).glob('*.png')} == names, f'{folder} case mismatch')
ann = json.loads((ROOT/'project/data/all_annotators.json').read_text())['E0']
for c in manifest:
    name = c['case_id']
    require(sha(ROOT/'inputs'/name) == c['input_sha256'], f'Input changed: {name}')
    require(sha(ROOT/'inputs'/name) == sha(ROOT/c['source']), f'Source mismatch: {name}')
    require(c['reference_boxes_xyxy'] == ann[name], f'Reference mismatch: {name}')
    require(len(ann[name]) == c['reference_box_count'], f'Reference count mismatch: {name}')
    original = cv2.imread(str(ROOT/'inputs'/name))
    actual = cv2.imread(str(ROOT/'actual'/name))
    require(actual.shape[:2] == (original.shape[0]+58, original.shape[1]), f'Reference dimensions: {name}')
    # All changed pixels must be within the annotated rectangles, label areas, or caption.
    allowed = np.zeros(original.shape[:2], np.uint8)
    for index, box in enumerate(ann[name], 1):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        (tw, th), _ = cv2.getTextSize(f'E0 ref {index}', cv2.FONT_HERSHEY_SIMPLEX, .45, 1)
        ty = max(th+5, y1-5)
        cv2.rectangle(allowed, (x1-4, y1-4), (x2+4, y2+4), 255, -1)
        cv2.rectangle(allowed, (x1-3, ty-th-6), (x1+tw+7, ty+6), 255, -1)
    changed = np.any(actual[58:] != original, axis=2)
    require(not np.any(changed & (allowed == 0)), f'Pixels changed outside reference overlays: {name}')
checks.append('Five inputs are byte-identical to saved sources; all E0 coordinates/counts match.')
checks.append('Reference image dimensions and untouched pixel areas verified, including the zero-box case.')
run_name = (ROOT/'output/LATEST.txt').read_text().strip()
require(Path(run_name).name == run_name, 'Invalid latest run name')
run = ROOT/'output'/run_name
records = json.loads((run/'predictions.json').read_text())['records']
require(len(records) == 5 and {Path(r['input']).name for r in records} == names, 'Prediction case mismatch')
for rec in records:
    path = run/Path(rec['output']).name
    img = cv2.imread(str(path))
    require(img is not None, f'Unreadable prediction: {path}')
    require(len(rec['displayed_predictions']) == rec['highlight_count'] <= 3, f'Prediction count: {path}')
    require(all(p['score'] >= rec['threshold'] for p in rec['displayed_predictions']), f'Threshold violation: {path}')
    source = cv2.imread(str(ROOT/'inputs'/Path(rec['input']).name))
    require(source.shape == img.shape, f'Prediction dimensions: {path}')
for name in ['comparison.html', 'comparison.png']:
    require((run/name).is_file(), f'Missing comparison artifact: {name}')
checks.append('Fresh predictions have the same five cases, valid images, and correct display thresholds/cap.')
# Optional complete copy audit; this reads about 5.8 GB, without changing project files.
if '--full-inventory' in sys.argv:
    count = 0
    for row in csv.DictReader((ROOT/'docs/source_inventory.csv').open()):
        p = ROOT/row['destination']
        if row['kind'] == 'file':
            require(sha(p) == row['sha256'], f'Copied file changed: {p}')
            count += 1
        else:
            require(p.is_symlink() and str(p.readlink()) == row['link_target'], f'Archive link changed: {p}')
    checks.append(f'Full source inventory checked: {count} copied regular files and all archived links.')
report = {'status': 'PASS', 'latest_run': run_name, 'checks': checks,
          'existing_project_tests': 'See docs/test_results.txt: 49 tests passed.',
          'legacy_archive_links': '600 pre-existing broken links, documented separately; not used by active v4.1.'}
(ROOT/'docs/demo_verification.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
