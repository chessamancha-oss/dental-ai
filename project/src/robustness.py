"""
Prespecified robustness evaluation of the LOCKED V4.1 detector
on the reused holdout.

No retraining, threshold tuning, or model selection.
All image transformations preserve original image dimensions.
"""

import json

import cv2
import numpy as np

from metrics import ROOT, save, detection, map_metrics, image_metrics
from select_detector import composite_prediction, references


LOCK_PATH = ROOT / "selection_locked.json"
OUT_PATH = ROOT / "reports" / "reused_holdout_robustness.json"


def darker(image):
    return np.clip(
        image.astype(np.float32) * 0.80,
        0,
        255,
    ).astype(np.uint8)


def brighter(image):
    return np.clip(
        image.astype(np.float32) * 1.20,
        0,
        255,
    ).astype(np.uint8)


def blur(image):
    return cv2.GaussianBlur(
        image,
        (5, 5),
        1.2,
    )


def jpeg50(image):
    ok, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 50],
    )

    assert ok

    decoded = cv2.imdecode(
        encoded,
        cv2.IMREAD_COLOR,
    )

    assert decoded is not None
    assert decoded.shape == image.shape

    return decoded


def half_resolution(image):
    """
    Downsample to 50% then resize back to original dimensions.
    This removes spatial detail while keeping prediction coordinates
    in the original image coordinate system.
    """
    h, w = image.shape[:2]

    small = cv2.resize(
        image,
        (max(1, w // 2), max(1, h // 2)),
        interpolation=cv2.INTER_AREA,
    )

    restored = cv2.resize(
        small,
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )

    return restored


TRANSFORMS = {
    "darker_80pct": darker,
    "brighter_120pct": brighter,
    "gaussian_blur": blur,
    "jpeg_quality_50": jpeg50,
    "half_resolution": half_resolution,
}


def main():
    if OUT_PATH.exists():
        raise FileExistsError(
            f"{OUT_PATH} already exists. "
            "Do not silently overwrite robustness results."
        )

    lock = json.loads(LOCK_PATH.read_text())
    selected = lock["selected"]

    threshold = (
        selected["operating_points"]
        ["balanced"]
        ["threshold"]
    )

    ref = references(
        split="test",
        reader="E0",
    )

    results = {}

    print("Locked threshold:", threshold)
    print()

    for name, transform in TRANSFORMS.items():

        print("=" * 60)
        print(name)
        print("=" * 60)

        pred = composite_prediction(
            selected,
            split="test",
            transform=transform,
        )

        lesion = detection(
            pred,
            ref,
            threshold,
        )

        ap = map_metrics(
            pred,
            ref,
        )

        image_level = image_metrics(
            pred,
            ref,
            threshold,
        )

        results[name] = {
            "lesion_detection": lesion,
            "average_precision": ap,
            "detector_image_level": image_level,
        }

        print(
            "Lesion:",
            "precision =", lesion["precision"],
            "recall =", lesion["recall"],
            "F1 =", lesion["f1"],
            "FP/image =", lesion["false_positives_per_image"],
        )

        print(
            "AP50 =",
            ap["AP50_101point"],
            "mAP50-95 =",
            ap["mAP50_95_101point"],
        )

        print(
            "Image level:",
            "sensitivity =", image_level["sensitivity"],
            "specificity =", image_level["specificity"],
            "balanced accuracy =", image_level["balanced_accuracy"],
        )

        print()

    output = {
        "status": (
            "Prespecified perturbation analysis on reused holdout. "
            "No retraining or holdout-driven parameter changes."
        ),
        "threshold_from_validation": threshold,
        "selected_system": selected["name"],
        "perturbations": results,
    }

    save(
        OUT_PATH,
        output,
    )

    print("Saved:")
    print(OUT_PATH)


if __name__ == "__main__":
    main()
