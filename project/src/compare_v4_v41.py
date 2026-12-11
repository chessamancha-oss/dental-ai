"""
Paired reused-holdout comparison of the prespecified V4 baseline
against the locked V4.1 detector.

No model, threshold, or post-processing selection occurs here.
"""

import json
from pathlib import Path

import numpy as np

from metrics import (
    ROOT,
    save,
    sha,
    detection,
    map_metrics,
    counts,
    from_counts,
)
from select_detector import (
    composite_prediction,
    references,
    rank,
)


LOCK = ROOT / "selection_locked.json"

V41_PRED_PATH = (
    ROOT / "reports" / "reused_holdout_detector_predictions.json"
)

OUT = ROOT / "reports" / "v4_vs_v41_reused_holdout.json"
BASELINE_PRED_OUT = (
    ROOT / "reports" / "v4_baseline_reused_holdout_predictions.json"
)


def percentile_ci(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return None

    return [
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    ]


def metric_value(metric, name):
    value = metric.get(name)
    return np.nan if value is None else float(value)


def main():
    if OUT.exists():
        raise FileExistsError(
            f"{OUT} already exists. "
            "Do not overwrite the paired holdout comparison."
        )

    if not LOCK.exists():
        raise FileNotFoundError("selection_locked.json missing")

    if not V41_PRED_PATH.exists():
        raise FileNotFoundError(
            "Locked V4.1 holdout predictions are missing."
        )

    lock = json.loads(LOCK.read_text())
    selected = lock["selected"]

    ref = references(split="test", reader="E0")

    # ---------------------------------------------------------
    # Define the old V4 comparator using VALIDATION ONLY.
    # This was already evaluated before the V4.1 holdout run.
    # ---------------------------------------------------------
    candidates_path = (
        ROOT / "validation" / "baseline" / "candidates.json"
    )

    baseline_candidates = json.loads(candidates_path.read_text())

    baseline = max(
        baseline_candidates,
        key=rank,
    )

    baseline_threshold = (
        baseline["operating_points"]["balanced"]["threshold"]
    )

    print("Baseline comparator:")
    print(baseline["name"])
    print("Validation-selected threshold:", baseline_threshold)
    print()

    # Verify baseline checkpoint hash before inference.
    for component in baseline["components"]:
        p = Path(component["weights"])

        assert p.exists(), f"Missing baseline checkpoint: {p}"
        assert sha(p) == component["weights_sha256"], (
            f"Baseline checkpoint changed: {p}"
        )

    # ---------------------------------------------------------
    # Predict old V4 baseline on reused holdout.
    # ---------------------------------------------------------
    baseline_pred = composite_prediction(
        baseline,
        split="test",
    )

    save(BASELINE_PRED_OUT, baseline_pred)

    # Load already-frozen V4.1 predictions.
    v41_pred = json.loads(V41_PRED_PATH.read_text())

    assert set(ref) == set(baseline_pred) == set(v41_pred)

    v41_threshold = (
        selected["operating_points"]["balanced"]["threshold"]
    )

    # ---------------------------------------------------------
    # Full holdout results
    # ---------------------------------------------------------
    v4_detection = detection(
        baseline_pred,
        ref,
        baseline_threshold,
    )

    v41_detection = detection(
        v41_pred,
        ref,
        v41_threshold,
    )

    v4_ap = map_metrics(baseline_pred, ref)
    v41_ap = map_metrics(v41_pred, ref)

    # ---------------------------------------------------------
    # Paired image bootstrap
    # ---------------------------------------------------------
    ids = sorted(ref)

    v4_counts = counts(
        baseline_pred,
        ref,
        baseline_threshold,
    )

    v41_counts = counts(
        v41_pred,
        ref,
        v41_threshold,
    )

    assert len(v4_counts) == len(ids)
    assert len(v41_counts) == len(ids)

    rng = np.random.default_rng(42)
    n_boot = 5000

    metric_names = [
        "precision",
        "recall",
        "f1",
        "false_positives_per_image",
    ]

    boot_v4 = {m: [] for m in metric_names}
    boot_v41 = {m: [] for m in metric_names}
    boot_delta = {m: [] for m in metric_names}

    for _ in range(n_boot):
        idx = rng.integers(0, len(ids), len(ids))

        m4 = from_counts(v4_counts[idx])
        m41 = from_counts(v41_counts[idx])

        for name in metric_names:
            a = metric_value(m4, name)
            b = metric_value(m41, name)

            boot_v4[name].append(a)
            boot_v41[name].append(b)
            boot_delta[name].append(b - a)

    bootstrap = {}

    for name in metric_names:
        bootstrap[name] = {
            "v4_95_ci": percentile_ci(boot_v4[name]),
            "v41_95_ci": percentile_ci(boot_v41[name]),
            "delta_v41_minus_v4": (
                metric_value(v41_detection, name)
                - metric_value(v4_detection, name)
            ),
            "delta_95_ci": percentile_ci(boot_delta[name]),
        }

    result = {
        "status": (
            "Paired exploratory comparison on the reused 20-image "
            "holdout. Not an independent clinical validation cohort."
        ),
        "reference_reader": "E0",
        "images": len(ids),
        "v4_comparator": {
            "candidate": baseline["name"],
            "threshold_selected_on_validation": baseline_threshold,
            "detection": v4_detection,
            "average_precision": v4_ap,
        },
        "v4_1_locked": {
            "candidate": selected["name"],
            "threshold_selected_on_validation": v41_threshold,
            "detection": v41_detection,
            "average_precision": v41_ap,
        },
        "paired_image_bootstrap": {
            "replicates": n_boot,
            "seed": 42,
            "metrics": bootstrap,
        },
    }

    save(OUT, result)

    print("========================================")
    print("V4 vs V4.1 — REUSED HOLDOUT")
    print("========================================")

    print()
    print("V4:")
    print(json.dumps(v4_detection, indent=2))

    print()
    print("V4.1:")
    print(json.dumps(v41_detection, indent=2))

    print()
    print("AP50:")
    print("V4   :", v4_ap["AP50_101point"])
    print("V4.1 :", v41_ap["AP50_101point"])

    print()
    print("mAP50-95:")
    print("V4   :", v4_ap["mAP50_95_101point"])
    print("V4.1 :", v41_ap["mAP50_95_101point"])

    print()
    print("Paired bootstrap:")
    print(json.dumps(bootstrap, indent=2))

    print()
    print("Saved:")
    print(OUT)


if __name__ == "__main__":
    main()
