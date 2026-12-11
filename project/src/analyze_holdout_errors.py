"""
Locked V4.1 reused-holdout lesion-size and error analysis.

Size thresholds are derived from TRAIN + VALIDATION E0 annotations only.
The reused holdout does not define the bins.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import ROOT, ious, save


PRED_PATH = ROOT / "reports/reused_holdout_detector_predictions.json"
LOCK_PATH = ROOT / "selection_locked.json"
OUT_JSON = ROOT / "reports/reused_holdout_error_analysis.json"
OUT_CSV = ROOT / "reports/reused_holdout_per_image_errors.csv"


def relative_area(box, width, height):
    x1, y1, x2, y2 = box
    area = max(0, x2 - x1) * max(0, y2 - y1)
    return area / (width * height)


def greedy_matches(predictions, references, threshold, overlap=0.5):
    """
    Returns:
      matched_ref_indices
      tp count
      fp count
      fn count
    """
    pred = [
        p for p in predictions
        if p["score"] >= threshold
    ]
    pred = sorted(pred, key=lambda p: -p["score"])

    available = set(range(len(references)))
    matched_refs = set()

    for p in pred:
        if not available:
            break

        indices = sorted(available)

        matrix = ious(
            [p["xyxy"]],
            [references[j] for j in indices]
        )[0]

        best_pos = int(np.argmax(matrix))
        best_ref = indices[best_pos]

        if matrix[best_pos] >= overlap:
            matched_refs.add(best_ref)
            available.remove(best_ref)

    tp = len(matched_refs)
    fp = len(pred) - tp
    fn = len(references) - tp

    return matched_refs, tp, fp, fn


def main():
    if OUT_JSON.exists() or OUT_CSV.exists():
        raise FileExistsError(
            "Error-analysis output already exists; "
            "do not silently overwrite it."
        )

    manifest = pd.read_csv(ROOT / "data/manifest.csv")
    annotators = json.loads(
        (ROOT / "data/all_annotators.json").read_text()
    )

    ref = annotators["E0"]

    lock = json.loads(LOCK_PATH.read_text())
    threshold = (
        lock["selected"]
        ["operating_points"]
        ["balanced"]
        ["threshold"]
    )

    predictions = json.loads(PRED_PATH.read_text())

    # --------------------------------------------------
    # Derive lesion-size cutoffs from DEVELOPMENT only.
    # --------------------------------------------------
    dev = manifest[
        manifest["split"].isin(["train", "val"])
    ]

    development_areas = []

    for row in dev.itertuples():
        for box in ref[row.case_id]:
            development_areas.append(
                relative_area(
                    box,
                    row.width,
                    row.height,
                )
            )

    q1, q2 = np.quantile(
        development_areas,
        [1/3, 2/3]
    )

    def size_bin(area):
        if area <= q1:
            return "small"
        if area <= q2:
            return "medium"
        return "large"

    # --------------------------------------------------
    # Evaluate reused holdout.
    # --------------------------------------------------
    test = manifest[manifest["split"] == "test"]

    size_stats = {
        "small": {"total": 0, "detected": 0},
        "medium": {"total": 0, "detected": 0},
        "large": {"total": 0, "detected": 0},
    }

    per_image = []

    for row in test.itertuples():
        refs = ref[row.case_id]
        pred = predictions[row.case_id]

        matched, tp, fp, fn = greedy_matches(
            pred,
            refs,
            threshold,
        )

        lesion_rows = []

        for i, box in enumerate(refs):
            area = relative_area(
                box,
                row.width,
                row.height,
            )

            label = size_bin(area)
            detected = i in matched

            size_stats[label]["total"] += 1
            size_stats[label]["detected"] += int(detected)

            lesion_rows.append(
                {
                    "size": label,
                    "relative_area": area,
                    "detected": detected,
                }
            )

        per_image.append(
            {
                "case_id": row.case_id,
                "reference_boxes": len(refs),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "lesions": lesion_rows,
            }
        )

    for label in size_stats:
        total = size_stats[label]["total"]
        detected = size_stats[label]["detected"]

        size_stats[label]["recall"] = (
            detected / total if total else None
        )

    # Ranked cases for clinician review.
    worst_misses = sorted(
        per_image,
        key=lambda r: (
            -r["fn"],
            -r["reference_boxes"],
            -r["fp"],
        ),
    )

    worst_false_positives = sorted(
        per_image,
        key=lambda r: (
            -r["fp"],
            -r["fn"],
        ),
    )

    result = {
        "status": (
            "Exploratory reused-holdout error analysis; "
            "not independent clinical validation."
        ),
        "threshold": threshold,
        "iou_match": 0.5,
        "size_definition": {
            "basis": (
                "E0 lesion relative box area from train + "
                "validation images only"
            ),
            "small_max_relative_area": float(q1),
            "medium_max_relative_area": float(q2),
        },
        "lesion_size_performance": size_stats,
        "worst_missed_cases": worst_misses[:10],
        "worst_false_positive_cases": worst_false_positives[:10],
    }

    save(OUT_JSON, result)

    pd.DataFrame(
        [
            {
                "case_id": r["case_id"],
                "reference_boxes": r["reference_boxes"],
                "tp": r["tp"],
                "fp": r["fp"],
                "fn": r["fn"],
            }
            for r in per_image
        ]
    ).to_csv(
        OUT_CSV,
        index=False,
    )

    print("========================================")
    print("V4.1 HOLDOUT ERROR ANALYSIS")
    print("========================================")

    print("\nDevelopment-derived size cutoffs:")
    print("Small <=", q1)
    print("Medium <=", q2)

    print("\nLesion-size performance:")
    print(json.dumps(size_stats, indent=2))

    print("\nWorst missed-lesion cases:")
    for r in worst_misses[:10]:
        print(
            r["case_id"],
            "TP =", r["tp"],
            "FP =", r["fp"],
            "FN =", r["fn"],
        )

    print("\nWorst false-positive cases:")
    for r in worst_false_positives[:10]:
        print(
            r["case_id"],
            "TP =", r["tp"],
            "FP =", r["fp"],
            "FN =", r["fn"],
        )

    print("\nSaved:")
    print(OUT_JSON)
    print(OUT_CSV)


if __name__ == "__main__":
    main()
