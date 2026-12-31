"""SEN-126 extras: with-dst_port baseline and unseen-rows evaluation.

Writes `results/sen-126/extra_eval_0p93.json` with two blocks:

- `with_port`: a 12-class LightGBM trained on train.parquet with dst_port
  (56 numeric features, seed 42, val-tuned params from
  `results/eval_lightgbm_multiclass.json` — num_leaves 63), scored on the
  test split at both argmax and threshold 0.93. Not published as a package;
  this is for the §4 comparison only.
- `unseen_rows`: `sentinel-lgbm-noport-v1` scored at threshold 0.93 on the
  subset of test rows with no exact feature twin in train (55 features, no
  dst_port). Reuses `sentinel_ml.eval_template.find_train_twins`.

Run from the repo root (venv activated):
    WANDB_MODE=disabled PYTHONPATH=. python scripts/eval_sen126_extra.py \\
        --package models/sentinel-lgbm-noport-v1

Training with-port on the full 1.88M-row train.parquet takes several
minutes; nothing is tuned on test.
"""

from __future__ import annotations

# ruff: noqa: I001 — lightgbm must stay before pandas; see dev_model.py.
import lightgbm  # noqa: F401

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel_features.features import FEATURES
from sentinel_ml.ensemble import default_lgbm
from sentinel_ml.eval_template import find_train_twins, get_code_commit, prep_xy
from sentinel_ml.wrappers import StringClassLGBM

DATA_DIR = Path("data") / "processed"
OUT_DIR = Path("results") / "sen-126"
SEED = 42
# Val-tuned with-dst_port params (dst_port=true entry in
# results/eval_lightgbm_multiclass.json). Matches the exporter pattern.
LGBM_PARAMS_PORT = {
    "n_estimators": 100,
    "num_leaves": 63,
    "learning_rate": 0.1,
    "reg_lambda": 10.0,
    "max_delta_step": 2.0,
    "min_child_samples": 20,
    "min_child_weight": 1.0,
    "subsample_for_bin": 200_000,
    "random_state": SEED,
}


def _load_compute_metrics():
    """Import compute_metrics from scripts/eval_sen126_test.py by path.

    The sibling script is not a package module, so we can't import it
    the normal way; use importlib to keep both scripts standalone.
    """
    sibling = Path(__file__).resolve().parent / "eval_sen126_test.py"
    spec = importlib.util.spec_from_file_location("eval_sen126_test", sibling)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("eval_sen126_test", mod)
    spec.loader.exec_module(mod)
    return mod.compute_metrics


def unseen_mask(X_train: pd.DataFrame, X_test: pd.DataFrame) -> np.ndarray:
    """Boolean mask over X_test: True where no exact feature twin in X_train.

    Uses the same hashing logic as `sentinel_ml.eval_template.find_train_twins`
    but returns the negation of its feature_twin_mask directly, as a plain
    numpy array.
    """
    twins = find_train_twins(X_train, X_test)
    return ~twins["feature_twin_mask"]


def train_with_port(
    train_df: pd.DataFrame, data_dir: Path = DATA_DIR
) -> tuple[StringClassLGBM, list[str]]:
    """Fit the 12-class LightGBM on train.parquet WITH dst_port.

    Returns the fitted estimator and the column order it was trained on.
    """
    X_tr, y_tr, _ = prep_xy(train_df, use_port=True, task="multiclass")
    y_tr_arr = np.asarray(y_tr)
    expected = list(FEATURES)
    if list(X_tr.columns) != expected:
        raise RuntimeError(f"unexpected train columns: {list(X_tr.columns)}")
    base = default_lgbm(
        task="multiclass", random_state=SEED, n_estimators=LGBM_PARAMS_PORT["n_estimators"]
    )
    base.set_params(**{k: v for k, v in LGBM_PARAMS_PORT.items() if k != "random_state"})
    model = StringClassLGBM(base)
    print(
        f"[sen-126/extra] training with-port on {len(X_tr):,} rows x {X_tr.shape[1]} features",
        flush=True,
    )
    model.fit(X_tr, y_tr_arr)
    return model, expected


def score_with_port(
    model: StringClassLGBM, test_df: pd.DataFrame, feature_cols: list[str]
) -> pd.DataFrame:
    """Score test.parquet through the with-port model, returning the
    sensor-style detection frame (predicted_class, confidence, label)."""
    X_te = test_df[feature_cols].select_dtypes("number")
    if list(X_te.columns) != feature_cols:
        raise RuntimeError(f"test column mismatch: {list(X_te.columns)} vs {feature_cols}")
    proba = model.predict_proba(X_te)
    classes = model.classes_
    out = pd.DataFrame(
        {
            "predicted_class": classes[proba.argmax(axis=1)],
            "confidence": proba.max(axis=1),
            "model_version": "sen-126-with-port-untracked",
            "label": test_df["label"].values,
        },
        index=test_df.index,
    )
    return out


def _run_with_port(data_dir: Path, compute_metrics) -> dict:
    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")
    model, cols = train_with_port(train_df, data_dir)
    detections = score_with_port(model, test_df, cols)
    print(f"[sen-126/extra] with-port scored {len(detections):,} test rows", flush=True)
    return {
        "n_features": len(cols),
        "params": LGBM_PARAMS_PORT,
        "argmax": compute_metrics(detections, threshold=0.0),
        "at_0p93": compute_metrics(detections, threshold=0.93),
    }


def _run_unseen(package_path: Path, data_dir: Path, compute_metrics) -> dict:
    # Import the shipped scorer the same way eval_sen126_test does
    # (needs the Windows nfstream stub first).
    from sentinel_ml.threshold_sweep import _stub_nfstream_on_windows

    _stub_nfstream_on_windows()
    from sensor.package import load_package, score  # noqa: E402

    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    # Twin mask uses the SAME feature columns the shipped package sees:
    # the 55 numeric features (dst_port excluded). Match prep_xy(..., use_port=False).
    X_tr, _, _ = prep_xy(train_df, use_port=False, task="multiclass")
    X_te, _, _ = prep_xy(test_df, use_port=False, task="multiclass")
    mask_unseen = unseen_mask(X_tr, X_te)
    n_unseen = int(mask_unseen.sum())
    print(
        f"[sen-126/extra] unseen rows: {n_unseen:,} / {len(test_df):,} "
        f"({100.0 * n_unseen / len(test_df):.2f}%)",
        flush=True,
    )

    package = load_package(package_path)
    X_score = test_df[package["features"]].copy()
    detections = score(package, X_score)
    detections["label"] = test_df["label"].values
    detections_unseen = detections[mask_unseen].reset_index(drop=True)

    metrics = compute_metrics(detections_unseen, threshold=0.93)
    return {
        "n_train_rows": int(len(X_tr)),
        "n_test_rows": int(len(X_te)),
        "n_unseen_rows": n_unseen,
        "pct_unseen_rows": round(100.0 * n_unseen / len(X_te), 2),
        "at_0p93_unseen": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    compute_metrics = _load_compute_metrics()
    out = {
        "code_commit": get_code_commit(),
        "with_port": _run_with_port(args.data_dir, compute_metrics),
        "unseen_rows": _run_unseen(args.package, args.data_dir, compute_metrics),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "extra_eval_0p93.json"
    out_path.write_text(json.dumps(out, indent=2))
    wp = out["with_port"]
    un = out["unseen_rows"]["at_0p93_unseen"]
    print(
        f"[sen-126/extra] with-port argmax macro_f1={wp['argmax']['macro_f1']} "
        f"non_rare={wp['argmax']['macro_f1_non_rare']} | @0.93 macro_f1={wp['at_0p93']['macro_f1']} "
        f"non_rare={wp['at_0p93']['macro_f1_non_rare']} ar={wp['at_0p93']['attack_recall']} "
        f"fpr={wp['at_0p93']['benign_fpr']}",
        flush=True,
    )
    print(
        f"[sen-126/extra] unseen@0.93 rows={out['unseen_rows']['n_unseen_rows']} "
        f"macro_f1={un['macro_f1']} non_rare={un['macro_f1_non_rare']} "
        f"ar={un['attack_recall']} fpr={un['benign_fpr']}",
        flush=True,
    )
    print(f"[sen-126/extra] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
