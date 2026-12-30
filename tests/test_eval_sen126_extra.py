"""SEN-126 extras: tests for the twin-mask helper used by the unseen-row eval."""

from __future__ import annotations

# ruff: noqa: I001 — lightgbm must stay before pandas; see dev_model.py.
import lightgbm  # noqa: F401

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "eval_sen126_extra.py"
_spec = importlib.util.spec_from_file_location("eval_sen126_extra", _SCRIPT)
_mod = importlib.util.module_from_spec(_spec)
sys.modules["eval_sen126_extra"] = _mod
_spec.loader.exec_module(_mod)
unseen_mask = _mod.unseen_mask


def test_unseen_mask_flags_only_rows_without_feature_twin():
    X_train = pd.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]})
    X_test = pd.DataFrame(
        {
            "a": [1, 2, 99, 3],
            "b": [10, 20, 99, 30],
        }
    )
    mask = unseen_mask(X_train, X_test)
    assert mask.dtype == np.bool_
    assert list(mask) == [False, False, True, False]


def test_unseen_mask_all_true_when_train_is_empty():
    X_train = pd.DataFrame({"a": [], "b": []}, dtype=float)
    X_test = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    mask = unseen_mask(X_train, X_test)
    assert list(mask) == [True, True]


def test_unseen_mask_all_false_when_test_is_subset_of_train():
    X_train = pd.DataFrame({"a": [1, 2, 3, 4], "b": [5, 6, 7, 8]})
    X_test = pd.DataFrame({"a": [2, 4], "b": [6, 8]})
    mask = unseen_mask(X_train, X_test)
    assert list(mask) == [False, False]
