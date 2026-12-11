"""Render only saved E0 expert boxes; never infer or invent reference labels."""
import json
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / 'docs/demo_manifest.json').read_text())
for case in manifest['cases']:
    image = cv2.imread(str(ROOT / 'inputs' / case['case_id']))
    if image is None:
        raise RuntimeError(case['case_id'])
    for index, box in enumerate(case['reference_boxes_xyxy'], 1):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 160, 0), 2)
        label = f'E0 ref {index}'
        # Dark backing keeps reference IDs readable on the radiograph.
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)
        ty = max(th + 5, y1 - 5)
        cv2.rectangle(image, (x1, ty-th-3), (x1+tw+4, ty+3), (0, 0, 0), -1)
        cv2.putText(image, label, (x1+2, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    .45, (255, 190, 40), 1, cv2.LINE_AA)
    # Add a caption outside the source pixels, preserving the full image area.
    h, w = image.shape[:2]
    result = cv2.copyMakeBorder(image, 58, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
    count = case['reference_box_count']
    cv2.putText(result, f"{case['case_id']} | E0 expert reference: {count} box(es)",
                (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 190, 40), 1, cv2.LINE_AA)
    subtitle = 'Dataset annotations for research comparison | Not a diagnosis'
    if count == 0:
        subtitle = 'No E0 boxes supplied for this case | Not a diagnosis'
    cv2.putText(result, subtitle, (12, 46), cv2.FONT_HERSHEY_SIMPLEX,
                .49, (235, 235, 235), 1, cv2.LINE_AA)
    destination = ROOT / 'actual' / case['case_id']
    if not cv2.imwrite(str(destination), result):
        raise RuntimeError(destination)
print('Saved five E0 reference images in actual/.')
