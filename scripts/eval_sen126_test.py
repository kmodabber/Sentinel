"""SEN-126: score the published package once on the test split at the chosen
alert threshold and write per-class + headline metrics for the v1.1 report.

The alert rule matches SEN-FR-18 / threshold_sweep.py `_metrics_at`:
a flow becomes an alert iff `predicted_class in ATTACK_LABELS AND
confidence >= threshold`. Flows below the threshold or predicted BENIGN
are counted as BENIGN for per-class scoring.

Run from the repo root (venv activated):
    python scripts/eval_sen126_test.py --package models/sentinel-lgbm-noport-v1 --threshold 0.93

Outputs `results/sen-126/test_eval_<threshold>.json` with per-class
precision / recall / F1 / support, macro-F1, attack recall, benign FPR,
and 12x12 confusion matrix.
"""

from __future__ import annotations

# ruff: noqa: I001 — lightgbm must stay before pandas; see dev_model.py.
import lightgbm  # noqa: F401

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from sentinel_features.features import ATTACK_LABELS, BENIGN, LABELS
from sentinel_ml.eval_template import get_code_commit

DATA_DIR = Path("data") / "processed"
OUT_DIR = Path("results") / "sen-126"


def apply_alert_rule(
    predicted_class: np.ndarray,
    confidence: np.ndarray,
    threshold: float,
    attack_labels: list[str] = ATTACK_LABELS,
    benign: str = BENIGN,
) -> np.ndarray:
    """Map raw (predicted_class, confidence) pairs to the alert-rule label.

    A flow is an alert iff its predicted class is in `attack_labels` and
    `confidence >= threshold`. Non-alerts are labelled benign.
    """
    is_attack_pred = np.isin(predicted_class, attack_labels)
    fires = is_attack_pred & (confidence >= threshold)
    out = np.where(fires, predicted_class, benign)
    return out


def score_test(package_path: Path, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Score test.parquet through the sensor's score() path (same as val)."""
    # Reuse threshold_sweep's nfstream Windows stub — must run before
    # importing sensor.package, which imports nfstream at module load.
    from sentinel_ml.threshold_sweep import _stub_nfstream_on_windows

    _stub_nfstream_on_windows()
    from sensor.package import load_package, score  # noqa: E402, WPS433

    package = load_package(package_path)
    test_df = pd.read_parquet(data_dir / "test.parquet")
    X = test_df[package["features"]].copy()
    detections = score(package, X)
    detections["label"] = test_df["label"].values
    return detections


def compute_metrics(detections: pd.DataFrame, threshold: float) -> dict:
    labels_true = detections["label"].to_numpy()
    preds_raw = detections["predicted_class"].to_numpy()
    conf = detections["confidence"].to_numpy()
    preds_alert = apply_alert_rule(preds_raw, conf, threshold)

    all_labels = list(LABELS)
    report = classification_report(
        labels_true, preds_alert, labels=all_labels, output_dict=True, zero_division=0
    )
    per_class = {
        c: {
            "precision": round(report[c]["precision"], 4),
            "recall": round(report[c]["recall"], 4),
            "f1-score": round(report[c]["f1-score"], 4),
            "support": int(report[c]["support"]),
        }
        for c in all_labels
    }

    macro_f1 = float(
        f1_score(
            labels_true,
            preds_alert,
            labels=all_labels,
            average="macro",
            zero_division=0,
        )
    )
    present_labels = [c for c in all_labels if c in set(pd.unique(labels_true))]
    macro_f1_present = float(
        f1_score(
            labels_true,
            preds_alert,
            labels=present_labels,
            average="macro",
            zero_division=0,
        )
    )

    is_attack_true = labels_true != BENIGN
    is_benign_true = ~is_attack_true
    is_alert = np.isin(preds_alert, ATTACK_LABELS)
    attack_recall = float((is_alert & is_attack_true).sum() / is_attack_true.sum())
    benign_fpr = float((is_alert & is_benign_true).sum() / is_benign_true.sum())

    cm = confusion_matrix(labels_true, preds_alert, labels=all_labels).tolist()

    # Macro-F1 across non-rare classes (SEN-NFR-05): exclude "Rare attack".
    non_rare = [c for c in all_labels if c != "Rare attack"]
    macro_f1_non_rare = float(
        f1_score(
            labels_true, preds_alert, labels=non_rare, average="macro", zero_division=0
        )
    )

    return {
        "threshold": round(threshold, 4),
        "alert_rule": "predicted_class in ATTACK_LABELS AND confidence >= threshold; below-threshold flows counted as BENIGN",
        "n_test_rows": int(len(detections)),
        "macro_f1": round(macro_f1, 4),
        "macro_f1_present_labels": round(macro_f1_present, 4),
        "macro_f1_non_rare": round(macro_f1_non_rare, 4),
        "attack_recall": round(attack_recall, 4),
        "benign_fpr": round(benign_fpr, 6),
        "per_class": per_class,
        "confusion_matrix": {"labels": all_labels, "matrix": cm},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--threshold", type=float, required=True, help="Alert threshold in [0, 1]"
    )
    args = parser.parse_args()

    print(f"[sen-126] scoring test through {args.package}...", flush=True)
    detections = score_test(args.package, args.data_dir)
    print(f"[sen-126] scored {len(detections):,} test rows", flush=True)

    metrics = compute_metrics(detections, args.threshold)
    metrics["package"] = str(args.package)
    metrics["code_commit"] = get_code_commit()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.threshold:.2f}".replace(".", "p")
    out = args.out_dir / f"test_eval_{tag}.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(
        f"[sen-126] threshold={metrics['threshold']} "
        f"macro_f1={metrics['macro_f1']} attack_recall={metrics['attack_recall']} "
        f"benign_fpr={metrics['benign_fpr']} -> {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
