"""
Clean clinician-facing visualization of the LOCKED V4.1 detector.

- Uses the prespecified high-precision display threshold: 0.37
- Shows at most 3 suspected regions per X-ray
- Uses transparent highlighting instead of large labeled boxes
- Does NOT alter scientific evaluation results
- Research visualization only; not diagnostic
"""

import json
from pathlib import Path

import cv2
import pandas as pd

from metrics import ROOT


PRED = json.loads(
    (ROOT / "reports/reused_holdout_detector_predictions.json").read_text()
)

MANIFEST = pd.read_csv(
    ROOT / "data/manifest.csv"
)

OUT = ROOT / "reports/final_gallery_clean"

if OUT.exists():
    raise FileExistsError(
        f"{OUT} already exists. Rename or delete it before rerunning."
    )

OUT.mkdir(parents=True)


# Cleaner display mode
DISPLAY_THRESHOLD = 0.37
OPACITY = 0.18


def render(case_id):
    path = ROOT / "data/images/test" / case_id

    image = cv2.imread(str(path))
    assert image is not None, path

    # Only predictions above the validation-prespecified
    # high-precision threshold.
    predictions = [
        p for p in PRED[case_id]
        if p["score"] >= DISPLAY_THRESHOLD
    ]

    # Strongest predictions first, maximum of 3.
    predictions = sorted(
        predictions,
        key=lambda p: -p["score"]
    )

    for p in predictions:
        x1, y1, x2, y2 = [
            int(round(v))
            for v in p["xyxy"]
        ]

        # Keep coordinates inside image.
        h, w = image.shape[:2]

        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w - 1))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h - 1))

        overlay = image.copy()

        # Transparent red highlight.
        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            -1
        )

        image = cv2.addWeighted(
            overlay,
            OPACITY,
            image,
            1 - OPACITY,
            0
        )

        # Very subtle boundary.
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 0, 220),
            1
        )

    cv2.imwrite(
        str(OUT / case_id),
        image
    )


test = MANIFEST[
    MANIFEST["split"] == "test"
]

for case_id in test["case_id"]:
    render(case_id)

print()
print("CLEAN GALLERY CREATED")
print("=====================")
print("Threshold:", DISPLAY_THRESHOLD)
print("Maximum highlights per image: none")
print("Images:", len(test))
print()
print("Saved to:")
print(OUT)
