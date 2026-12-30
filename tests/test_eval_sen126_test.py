"""SEN-126 tests: the alert-rule mapping used by the v1.1 test eval."""

from __future__ import annotations

# ruff: noqa: I001 — lightgbm must stay before pandas; see dev_model.py.
import lightgbm  # noqa: F401

import importlib.util
import sys
from pathlib import Path

import numpy as np

from sentinel_features.features import ATTACK_LABELS, BENIGN

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "eval_sen126_test.py"
_spec = importlib.util.spec_from_file_location("eval_sen126_test", _SCRIPT)
_mod = importlib.util.module_from_spec(_spec)
sys.modules["eval_sen126_test"] = _mod
_spec.loader.exec_module(_mod)
apply_alert_rule = _mod.apply_alert_rule


def test_above_threshold_attack_class_fires():
    preds = np.array(["DDoS", "Bot"])
    conf = np.array([0.95, 0.99])
    out = apply_alert_rule(preds, conf, threshold=0.93)
    assert list(out) == ["DDoS", "Bot"]


def test_below_threshold_mapped_to_benign():
    preds = np.array(["DDoS", "Bot"])
    conf = np.array([0.92, 0.50])
    out = apply_alert_rule(preds, conf, threshold=0.93)
    assert list(out) == [BENIGN, BENIGN]


def test_benign_prediction_never_fires_even_at_high_confidence():
    preds = np.array([BENIGN])
    conf = np.array([0.999])
    out = apply_alert_rule(preds, conf, threshold=0.93)
    assert list(out) == [BENIGN]


def test_boundary_at_exactly_threshold_fires():
    # Rule is `conf >= threshold`.
    preds = np.array(["DDoS"])
    conf = np.array([0.93])
    out = apply_alert_rule(preds, conf, threshold=0.93)
    assert list(out) == ["DDoS"]


def test_unknown_predicted_class_does_not_fire():
    preds = np.array(["mystery"])
    conf = np.array([0.99])
    out = apply_alert_rule(preds, conf, threshold=0.93, attack_labels=ATTACK_LABELS)
    assert list(out) == [BENIGN]
