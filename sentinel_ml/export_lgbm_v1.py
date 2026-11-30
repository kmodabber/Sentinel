"""SEN-FR-11 / SEN-68: publish the chosen 12-class LightGBM as a C1 package.

Trains LightGBM without dst_port on data/processed using the val-selected
hyperparameters from results/eval_lightgbm_multiclass.json (seed 42), writes
models/sentinel-lgbm-noport-v1/ (gitignored), then replaces thresholds.json
with the val-only SEN-134 sweep.

Run from the repo root:
    python -m sentinel_ml.export_lgbm_v1
"""

from __future__ import annotations

# ruff: noqa: I001 — lightgbm must stay before pandas; see dev_model.py.
import lightgbm  # noqa: F401

import json
import shutil
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from sentinel_features.features import ATTACK_LABELS, BENIGN, FEATURES, LABELS
from sentinel_features.nfstream_settings import SETTINGS
from sentinel_ml.ensemble import default_lgbm
from sentinel_ml.eval_template import get_code_commit, prep_xy
from sentinel_ml.threshold_sweep import (
    recommend_global,
    recommend_per_class,
    score_val,
    sweep,
    write_outputs,
)
from sentinel_ml.wrappers import StringClassLGBM, drop_dst_port

VERSION = "sentinel-lgbm-noport-v1"
OUT_DIR = Path("models") / VERSION
DATA_DIR = Path("data") / "processed"
SWEEP_DIR = Path("results") / "sen-134" / VERSION
SEED = 42
# Selected on val only (results/eval_lightgbm_multiclass.json, dst_port=false).
LGBM_PARAMS = {
    "n_estimators": 100,
    "num_leaves": 127,
    "learning_rate": 0.1,
    "reg_lambda": 10.0,
    "max_delta_step": 2.0,
    "min_child_samples": 20,
    "min_child_weight": 1.0,
    "subsample_for_bin": 200_000,
    "random_state": SEED,
}
# Recorded in docs/eval/eval_report_v1.md for lightgbm_multiclass_noport.
WANDB_RUN_ID = "xwewtupk"
WANDB_URL = f"https://forge.coreweave.com/wandb/wcs-sentinel/Sentinel/runs/{WANDB_RUN_ID}"
# Placeholder until the val sweep overwrites thresholds.json.
PLACEHOLDER_THRESHOLD = 0.80


def build_preprocess() -> Pipeline:
    """Drop dst_port inside the sensor's preprocess.transform call."""
    return Pipeline(steps=[
        ("drop_dst_port", FunctionTransformer(drop_dst_port, validate=False)),
    ])


def _benign_fpr(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> float:
    """1 - recall of the benign class, matching the eval report."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    benign_idx = labels.index(BENIGN)
    support = float(cm[benign_idx].sum())
    if support <= 0:
        return float("nan")
    return float(1.0 - cm[benign_idx, benign_idx] / support)


def _write_card(path: Path, **fields: str) -> None:
    path.write_text(
        "\n".join([
            f"# {fields['version']}",
            "",
            "12-class LightGBM package for the sensor (SEN-FR-11 / SEN-68). "
            "`dst_port` is dropped at score time. Test rows were not used to choose "
            "hyperparameters or the alert threshold.",
            "",
            f"- Built: {fields['date']}",
            f"- Data version: {fields['data_version']}",
            f"- Code commit: `{fields['code_commit']}`",
            f"- Seed: {fields['seed']}",
            f"- Train / val / test rows: {fields['train_rows']} / {fields['val_rows']} / {fields['test_rows']}",
            "- Model: `StringClassLGBM` around `LGBMClassifier`, 55 numeric features "
            "(56-name sensor list with `dst_port` removed by `preprocess.joblib`)",
            f"- Hyperparameters (val macro-F1 search): `{fields['params']}`",
            f"- Test macro-F1: {fields['test_macro_f1']}",
            f"- Test benign FPR: {fields['test_benign_fpr']}",
            f"- Recommended alert threshold (val only, SEN-134): {fields['threshold']}",
            f"- W&B run (`lightgbm_multiclass_noport` in eval report v1): [{WANDB_RUN_ID}]({WANDB_URL})",
            "",
        ]),
        encoding="utf-8",
    )


def export_package(data_dir: Path = DATA_DIR, out_dir: Path = OUT_DIR) -> Path:
    """Fit the selected model and write the eight C1 files."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")
    card = json.loads((data_dir / "data_card.json").read_text())
    data_version = card.get("version", "nfs2023te-v1")

    X_tr, y_tr, _ = prep_xy(train_df, use_port=False, task="multiclass")
    X_va, y_va, _ = prep_xy(val_df, use_port=False, task="multiclass")
    X_te, y_te, _ = prep_xy(test_df, use_port=False, task="multiclass")
    y_tr_arr, y_va_arr, y_te_arr = map(np.asarray, (y_tr, y_va, y_te))

    expected = [name for name in FEATURES if name != "dst_port"]
    if list(X_tr.columns) != expected:
        raise RuntimeError(f"unexpected train columns: {list(X_tr.columns)}")

    base = default_lgbm(task="multiclass", random_state=SEED, n_estimators=LGBM_PARAMS["n_estimators"])
    base.set_params(**{k: v for k, v in LGBM_PARAMS.items() if k != "random_state"})
    model = StringClassLGBM(base)
    print(f"[export] fitting on {len(X_tr):,} rows, {X_tr.shape[1]} features", flush=True)
    model.fit(X_tr, y_tr_arr)

    labels = list(LABELS)
    preds_te = model.predict(X_te)
    preds_va = model.predict(X_va)
    test_macro = float(f1_score(y_te_arr, preds_te, average="macro", zero_division=0))
    val_macro = float(f1_score(y_va_arr, preds_va, average="macro", zero_division=0))
    test_fpr = _benign_fpr(y_te_arr, preds_te, labels)
    if test_macro >= 0.999:
        raise RuntimeError(f"test macro-F1 {test_macro:.4f} looks like leakage; not writing the package")

    joblib.dump(model, out_dir / "model.joblib")
    joblib.dump(build_preprocess(), out_dir / "preprocess.joblib")
    files = {
        "features.json": {
            "version": VERSION,
            "features": [{"name": name, "type": "number"} for name in FEATURES],
        },
        "labels.json": {"classes": LABELS, "attack": ATTACK_LABELS},
        "nfstream_settings.json": SETTINGS,
        "thresholds.json": {label: PLACEHOLDER_THRESHOLD for label in ATTACK_LABELS},
        "metrics.json": {
            "package": VERSION,
            "data_version": data_version,
            "seed": SEED,
            "code_commit": get_code_commit(),
            "n_features_used": int(X_tr.shape[1]),
            "train_rows": int(len(X_tr)),
            "val_rows": int(len(X_va)),
            "test_rows": int(len(X_te)),
            "val_macro_f1": round(val_macro, 4),
            "test_macro_f1": round(test_macro, 4),
            "test_benign_fpr": round(test_fpr, 4),
            "lgbm_params": LGBM_PARAMS,
            "wandb_run": WANDB_URL,
            "test_used_for_tuning": False,
        },
    }
    for name, content in files.items():
        (out_dir / name).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")

    _write_card(
        out_dir / "MODEL_CARD.md",
        version=VERSION,
        date=date.today().isoformat(),
        data_version=data_version,
        code_commit=get_code_commit(),
        seed=str(SEED),
        train_rows=f"{len(X_tr):,}",
        val_rows=f"{len(X_va):,}",
        test_rows=f"{len(X_te):,}",
        params=", ".join(f"{k}={v}" for k, v in LGBM_PARAMS.items()),
        test_macro_f1=f"{test_macro:.4f}",
        test_benign_fpr=f"{test_fpr:.4f}",
        threshold="pending val sweep",
    )
    print(
        f"[export] wrote {out_dir} | val macro-F1={val_macro:.4f} "
        f"test macro-F1={test_macro:.4f} test benign FPR={test_fpr:.4f}",
        flush=True,
    )
    return out_dir


def apply_val_thresholds(package_dir: Path, data_dir: Path = DATA_DIR) -> dict:
    """Run the SEN-134 val sweep and copy thresholds.json into the package."""
    detections = score_val(package_dir, data_dir)
    rows = sweep(detections)
    recommendation = recommend_global(rows)
    per_class = recommend_per_class(rows, recommendation["threshold"])
    write_outputs(rows, recommendation, per_class, SWEEP_DIR)
    shutil.copyfile(SWEEP_DIR / "thresholds.json", package_dir / "thresholds.json")

    metrics_path = package_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["alert_threshold"] = recommendation["threshold"]
    metrics["alert_threshold_meets_targets"] = recommendation["meets_targets"]
    metrics["threshold_split"] = "val"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    _write_card(
        package_dir / "MODEL_CARD.md",
        version=VERSION,
        date=date.today().isoformat(),
        data_version=metrics["data_version"],
        code_commit=metrics["code_commit"],
        seed=str(metrics["seed"]),
        train_rows=f"{metrics['train_rows']:,}",
        val_rows=f"{metrics['val_rows']:,}",
        test_rows=f"{metrics['test_rows']:,}",
        params=", ".join(f"{k}={v}" for k, v in metrics["lgbm_params"].items()),
        test_macro_f1=f"{metrics['test_macro_f1']:.4f}",
        test_benign_fpr=f"{metrics['test_benign_fpr']:.4f}",
        threshold=(
            f"{recommendation['threshold']} "
            f"(meets val targets={recommendation['meets_targets']})"
        ),
    )
    print(
        f"[export] threshold {recommendation['threshold']} "
        f"meets_targets={recommendation['meets_targets']}",
        flush=True,
    )
    return recommendation


def main() -> None:
    folder = export_package()
    apply_val_thresholds(folder)


if __name__ == "__main__":
    main()
