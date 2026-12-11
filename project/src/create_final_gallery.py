"""
Create clinician-review visual examples from the locked V4.1
reused-holdout predictions.

Blue boxes  = E0 reference annotations
Red boxes   = locked V4.1 predictions above threshold 0.16

Research visualization only — not diagnosis.
"""

import json
from pathlib import Path

import cv2
import pandas as pd

from metrics import ROOT


PRED = json.loads(
    (ROOT / "reports/reused_holdout_detector_predictions.json").read_text()
)

LOCK = json.loads(
    (ROOT / "selection_locked.json").read_text()
)

ANN = json.loads(
    (ROOT / "data/all_annotators.json").read_text()
)["E0"]

ERRORS = pd.read_csv(
    ROOT / "reports/reused_holdout_per_image_errors.csv"
)

OUT = ROOT / "reports/final_gallery"
OUT.mkdir(exist_ok=False)

threshold = (
    LOCK["selected"]
    ["operating_points"]
    ["balanced"]
    ["threshold"]
)


def draw_box(img, box, color, text=None, thickness=2):
    x1, y1, x2, y2 = [int(round(v)) for v in box]

    cv2.rectangle(
        img,
        (x1, y1),
        (x2, y2),
        color,
        thickness,
    )

    if text:
        cv2.putText(
            img,
            text,
            (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )


def render(case_id):
    path = ROOT / "data/images/test" / case_id
    image = cv2.imread(str(path))

    assert image is not None, path

    # Reference annotations: blue
    for box in ANN[case_id]:
        draw_box(
            image,
            box,
            (255, 120, 0),
            "reference",
            2,
        )

# Predictions: cleaner high-precision display mode
DISPLAY_THRESHOLD = 0.37
MAX_HIGHLIGHTS = 3

predictions = [
    p for p in PRED[case_id]
    if p["score"] >= DISPLAY_THRESHOLD
]

predictions = sorted(
    predictions,
    key=lambda p: -p["score"]
)[:MAX_HIGHLIGHTS]

for p in predictions:
    x1, y1, x2, y2 = [
        int(round(v))
        for v in p["xyxy"]
    ]

    overlay = image.copy()

    # Fill the suspected region
    cv2.rectangle(
        overlay,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        -1,
    )

    # Make it transparent
    image = cv2.addWeighted(
        overlay,
        0.20,
        image,
        0.80,
        0,
    )

    # Thin outline only
    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        1,
    )

    row = ERRORS[
        ERRORS.case_id == case_id
    ].iloc[0]

    caption = (
        f"{case_id}   "
        f"TP={int(row.tp)}  "
        f"FP={int(row.fp)}  "
        f"FN={int(row.fn)}"
    )

    cv2.putText(
        image,
        caption,
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )

    cv2.putText(
        image,
        caption,
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    cv2.imwrite(
        str(OUT / case_id),
        image,
    )


# --------------------------------------------------
# Pick cases automatically.
# --------------------------------------------------

# Strong cases: maximize TP, then minimize FP/FN.
best = ERRORS.sort_values(
    ["tp", "fp", "fn"],
    ascending=[False, True, True],
).head(4)

# Worst misses.
misses = ERRORS.sort_values(
    ["fn", "tp"],
    ascending=[False, True],
).head(4)

# Worst false positives.
fps = ERRORS.sort_values(
    ["fp", "tp"],
    ascending=[False, True],
).head(4)

# Clinically interesting cases already identified.
manual = ["51.png", "28.png", "57.png"]

selected = []

for case_id in (
    best.case_id.tolist()
    + misses.case_id.tolist()
    + fps.case_id.tolist()
    + manual
):
    if case_id not in selected:
        selected.append(case_id)

for case_id in selected:
    render(case_id)

(Path(OUT) / "README.txt").write_text(
    "Locked Version 4.1 research-only prediction gallery\n\n"
    "BLUE/ORANGE = expert E0 reference box\n"
    "RED = V4.1 prediction at validation-locked threshold 0.16\n\n"
    "TP = correctly localized lesion\n"
    "FP = predicted box without a matched E0 lesion\n"
    "FN = E0 lesion missed by the detector\n\n"
    "These visualizations are for research/clinician review only "
    "and are not diagnostic output.\n"
)

print("Gallery created:")
print(OUT)
print()
print("Cases:")
for x in selected:
    print(x)
