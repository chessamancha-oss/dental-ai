"""
One-shot evaluation of the LOCKED V4.1 detector on the reused holdout.

Important:
- No model selection occurs here.
- No threshold tuning occurs here.
- No post-processing tuning occurs here.
- Expert E0 is the reference reader.
- The holdout was viewed in prior V4 work, so results are exploratory,
  not a fresh independent clinical test.
"""

import json
from pathlib import Path

import pandas as pd

from metrics import (
    ROOT,
    save,
    sha,
    detection,
    map_metrics,
    image_metrics,
    match_trace,
)
from select_detector import composite_prediction, references


LOCK_PATH = ROOT / "selection_locked.json"

REPORT_PATH = ROOT / "reports" / "reused_holdout_detector.json"
PREDICTIONS_PATH = ROOT / "reports" / "reused_holdout_detector_predictions.json"
PER_IMAGE_PATH = ROOT / "reports" / "reused_holdout_detector_per_image.json"


def per_image_metrics(pred, ref, threshold):
    rows = []

    for case_id in sorted(ref):
        scores, matched, n_ref = match_trace(
            pred[case_id],
            ref[case_id],
            overlap=0.5,
        )

        mask = scores >= threshold

        tp = int(matched[mask].sum())
        predicted = int(mask.sum())
        fp = predicted - tp
        fn = n_ref - tp

        rows.append(
            {
                "case_id": case_id,
                "reference_boxes": int(n_ref),
                "predicted_boxes_at_threshold": predicted,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    return rows


def main():
    # One-shot protection.
    for path in [REPORT_PATH, PREDICTIONS_PATH, PER_IMAGE_PATH]:
        if path.exists():
            raise FileExistsError(
                f"{path} already exists. "
                "Do not overwrite or re-run holdout evaluation."
            )

    if not LOCK_PATH.exists():
        raise FileNotFoundError(
            "selection_locked.json is missing. "
            "Detector must be locked before holdout evaluation."
        )

    lock = json.loads(LOCK_PATH.read_text())

    # Verify that the data manifest and experimental protocol have
    # not changed since detector selection was locked.
    current_manifest_hash = sha(ROOT / "data" / "manifest.csv")
    current_protocol_hash = sha(ROOT / "PROTOCOL.md")

    assert current_manifest_hash == lock["manifest_sha256"], (
        "Manifest changed after detector selection."
    )

    assert current_protocol_hash == lock["protocol_sha256"], (
        "Protocol changed after detector selection."
    )

    selected = lock["selected"]

    # Verify exact checkpoint files.
    for component in selected["components"]:
        weight_path = Path(component["weights"])

        assert weight_path.exists(), (
            f"Missing locked checkpoint: {weight_path}"
        )

        assert sha(weight_path) == component["weights_sha256"], (
            f"Checkpoint hash changed: {weight_path}"
        )

    # Confirm exactly 20 prespecified reused-holdout images.
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv")
    test = manifest[manifest["split"] == "test"].copy()

    assert len(test) == 20, (
        f"Expected 20 reused-holdout images, found {len(test)}"
    )

    test_ids = set(test["case_id"].astype(str))

    # E0 is the prespecified expert reference.
    ref = references(split="test", reader="E0")

    assert set(ref) == test_ids, (
        "E0 reference IDs do not exactly match reused-holdout IDs."
    )

    print("Locked detector:")
    print(selected["name"])
    print()
    print("Generating reused-holdout predictions...")
    print("No model or threshold changes are permitted after this point.")
    print()

    # Use exactly the selected fusion/inference configuration.
    pred = composite_prediction(
        selected,
        split="test",
    )

    assert set(pred) == set(ref), (
        "Prediction IDs do not match holdout reference IDs."
    )

    balanced_threshold = selected["operating_points"]["balanced"]["threshold"]

    precision_point = selected["operating_points"].get(
        "precision_at_least_80"
    )

    precision_threshold = (
        precision_point["threshold"]
        if precision_point is not None
        else None
    )

    # Primary prespecified operating point.
    lesion_balanced = detection(
        pred,
        ref,
        balanced_threshold,
    )

    # Secondary prespecified high-precision operating point.
    lesion_precision = (
        detection(pred, ref, precision_threshold)
        if precision_threshold is not None
        else None
    )

    # Threshold-independent ranking/localization metrics.
    ap_metrics = map_metrics(pred, ref)

    # This is NOT the separate image classifier.
    # It asks only whether the detector produces >=1 box over threshold.
    detector_image_level = image_metrics(
        pred,
        ref,
        balanced_threshold,
    )

    per_image = per_image_metrics(
        pred,
        ref,
        balanced_threshold,
    )

    result = {
        "evaluation_status": (
            "Reused-holdout exploratory evaluation. "
            "These 20 images were previously viewed during V4 work; "
            "this is not a fresh independent clinical test."
        ),
        "reference_reader": "E0",
        "holdout_images": len(test),
        "locked_selection_sha256": sha(LOCK_PATH),
        "manifest_sha256": current_manifest_hash,
        "protocol_sha256": current_protocol_hash,
        "selected_system": selected["name"],
        "balanced_threshold_from_validation": balanced_threshold,
        "precision_prioritized_threshold_from_validation": precision_threshold,
        "lesion_detection_balanced": lesion_balanced,
        "lesion_detection_precision_prioritized": lesion_precision,
        "average_precision": ap_metrics,
        "detector_image_level_flag_balanced": detector_image_level,
    }

    save(PREDICTIONS_PATH, pred)
    save(PER_IMAGE_PATH, per_image)
    save(REPORT_PATH, result)

    print("========================================")
    print("REUSED HOLDOUT — LOCKED V4.1 DETECTOR")
    print("========================================")
    print(json.dumps(result, indent=2))

    print()
    print("Saved:")
    print(REPORT_PATH)
    print(PREDICTIONS_PATH)
    print(PER_IMAGE_PATH)


if __name__ == "__main__":
    main()
