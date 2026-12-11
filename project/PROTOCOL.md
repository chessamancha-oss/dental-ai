# Version 4.1 improvement protocol - locked before new results

Created 2026-09-04. Scope remains one-class caries on the public permanent-tooth bitewing release. No mixed dentition or clinic data. Preserve every earlier version.

## Evidence limitations

The previous 20-image test set has already been viewed. It remains excluded from model fitting, feature/model selection, thresholds, post-processing selection and early stopping. New test comparisons are **reused-holdout exploratory results**, not a fresh independent test. No model can be declared clinical-grade from this small source. Patient IDs and individual ages are unavailable. A verified external patient-grouped cohort and adjudicated labels remain necessary.

## Prespecified development experiments

- Same 60 training / 20 validation / 20 reused holdout images and expert E0 reference as V4.
- Retain the existing 40-epoch YOLO11n as a comparator.
- YOLO11n at 768 pixels, up to 80 epochs.
- YOLO11n at 1024 pixels, up to 80 epochs (small-lesion resolution).
- YOLO11s at 768 pixels, up to 60 epochs (model capacity).
- AdamW, seed 42, conservative train-only augmentation; early stopping by validation mAP50-95, patience 20. Model runs are immutable and the exact environment/configuration is saved.
- Frozen ImageNet ResNet18 features: global pooled features and a global-plus-four-tile representation. Balanced logistic regression with C in [0.001, 0.01, 0.1, 1]. Model/threshold selection on validation balanced accuracy, then F1. No test-driven feature changes.
- Inference candidates on validation only: square 768/1024 letterboxing, horizontal-flip test-time augmentation, overlapping half-width tiling, and score-ordered IoU/nested-box suppression. A bounded grid and deterministic tie-breaking are recorded in code before any holdout evaluation. Two-model fusion is eligible only if it improves validation lesion F1.
- Primary detector selection: validation lesion F1 at IoU 0.5, then validation AP50, then precision, then lower complexity. Threshold chosen using validation only. Also report sensitivity-prioritized and precision-prioritized validation operating points; do not claim a universal clinical threshold.
- Lock one selected system and all inference settings before new holdout evaluation. Do not choose another system in response to its holdout score.

## Testing after selection

- Classification: sensitivity, specificity, precision, F1, balanced accuracy, accuracy, ROC AUC, average precision, confusion matrices, uncalibrated Brier score and confidence intervals.
- Detection: precision, recall, F1, AP50, AP50-95, false positives per image, one-to-one box matching, lesion-size analysis and reference-reader sensitivity. Keep image-level detector flags separate from lesion localization.
- Paired image bootstrap against V4, with confidence intervals and explicit small-sample caveats.
- Robustness: brightness changes, blur, JPEG compression and reduced image resolution. No retraining based on holdout perturbations.
- Three-fold out-of-fold stress test of the selected training recipe within the 60 training images, with a fixed epoch budget selected beforehand from the development run. Do not tune thresholds on the out-of-fold predictions. This is a conditional recipe stability check, not fully nested independent validation.
- Tests cover coordinate conversion, flip/tile reconstruction, box matching, empty outputs, immutable splits and checkpoint hashes, selection/holdout isolation and report recomputation.

No guaranteed score target. Accuracy, precision and recall can trade off. No automatic clinical deployment or promotion is permitted. If validation-selected changes perform worse on the reused holdout, retain that result transparently rather than shopping for a better test score.
