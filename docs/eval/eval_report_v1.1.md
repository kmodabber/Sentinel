# Sentinel Evaluation Report v1.1 (`SEN-126`)

Review: pending (Mikhai).

This report locks in the one chosen model and the one alert threshold the
sensor (SEN-75) and the demo (SEN-91) will use. It is scoped to the
published 12-class LightGBM package without `dst_port`:
[`models/sentinel-lgbm-noport-v1`](../../models/sentinel-lgbm-noport-v1/).
The threshold is picked on validation only; test is evaluated once.

- **Chosen model**: `sentinel-lgbm-noport-v1` (12-class LightGBM, 55
  numeric features, `dst_port` dropped at score time by the package's
  `preprocess.joblib`).
- **Chosen alert threshold (val only, SEN-134 re-sweep on the real
  package)**: **0.93**, applied as
  `predicted_class in ATTACK_LABELS AND confidence >= threshold`
  (`confidence = max(predict_proba)`), SEN-FR-18 wording in
  `sentinel_ml/threshold_sweep.py::_metrics_at`. Below-threshold flows
  are counted as `BENIGN`.
- **Headline on test (one run, threshold 0.93, 630,181 rows)**:
  macro-F1 **0.8730** (all 12 classes), macro-F1 **0.9524** (non-rare
  11 classes, SEN-NFR-05 subset), **attack recall 0.9753**,
  **benign FPR 0.0023%** (`2.3e-05`, `12 / 527,384`).

Pass / fail against the provisional targets (both on test):

| NFR | Target | Measured on test @ 0.93 | Result |
|---|---|---|---|
| SEN-NFR-04 | attack recall ≥ 0.95 AND benign FPR ≤ 0.01 | `0.9753` / `2.3e-05` | **Pass** |
| SEN-NFR-05 | macro-F1 ≥ 0.80 on non-rare classes, every class reported | `0.9524` (non-rare); all 12 reported | **Pass** |
| SEN-NFR-06 | no val-set or random-split results, per-class always shown | threshold picked on val, scored once on time-split test, per-class table below | **Pass** |

Compared with v1 (`docs/eval/eval_report_v1.md`): same package, same
split, same data version. v1 reported argmax-only numbers (no sensor
alert rule); v1.1 reports numbers at the sensor's alert threshold and
adds an SEN-NFR-04/05 pass-fail. v1 numbers are reused only where the
model, data version and split match, and are explicitly labelled
"argmax (no threshold)".

---

## 1. Package and reproducibility pins

| Field | Value | Source |
|---|---|---|
| Package | `sentinel-lgbm-noport-v1` | `models/sentinel-lgbm-noport-v1/metrics.json` |
| Model type | `StringClassLGBM` around `LGBMClassifier` (12-class) | `models/sentinel-lgbm-noport-v1/MODEL_CARD.md` |
| Features | 55 numeric (sensor 56-list; `dst_port` removed inside `preprocess.joblib`) | `models/sentinel-lgbm-noport-v1/features.json`, `sentinel_features/features.py` |
| Classes | 12 (`BENIGN` + 11 attacks incl. `Rare attack`) | `models/sentinel-lgbm-noport-v1/labels.json` |
| Data version | `nfs2023te-v1` | `data/processed/data_card.json` |
| Split | time-based 60/20/20 inside each `(day, label)` window, `gap_seconds=1` | `data/processed/data_card.json` |
| Seed | `42` | `models/sentinel-lgbm-noport-v1/metrics.json` |
| Train / val / test rows | `1,887,703 / 626,336 / 630,181` | `metrics.json`, `data_card.json` |
| Code commit (package build) | `7eccb9d` | `metrics.json → code_commit` |
| Code commit (this report's test run) | `c1145f7` | `git describe --always --dirty` during the run (`results/sen-126/test_eval_0p93.json → code_commit`) |
| W&B disabled | `WANDB_MODE=disabled` | run env |

Package matches the scope of this report: 12-class, no `dst_port`,
`labels.json` and `features.json` consistent with `sentinel_features`,
same data version as v1. No mismatch recorded.

---

## 2. Chosen alert threshold and validation comparison (val only — selection)

> The validation comparison below was used to pick the threshold.
> It is reported here for provenance; the test numbers in §3 are what
> SEN-75 and SEN-91 should quote. Val numbers are **not** used to make
> performance claims (SEN-NFR-06).

**How the threshold is applied**: a flow becomes an alert iff
`predicted_class ∈ ATTACK_LABELS AND confidence ≥ threshold`, with
`confidence = max(predict_proba)`. This matches the implementation in
`sentinel_ml/threshold_sweep.py::_metrics_at` and the package loader in
`sensor/package.py::score` (which emits `predicted_class`, `confidence`
per flow; the alert decision uses them together).

**Why 0.93**. The SEN-134 note recommends 0.89 on the **dev stand-in**
model (`models/dev-lgbm-noport/`) and explicitly says "Re-run the sweep
against the real package before shipping". The export pipeline
(`sentinel_ml/export_lgbm_v1.py::apply_val_thresholds`) runs the same
SEN-134 selection rule against the published `sentinel-lgbm-noport-v1`
on validation, and the outputs in
`results/sen-134/sentinel-lgbm-noport-v1/recommendation.json` show
that for the real package the highest threshold that still clears
SEN-NFR-04 and the 0.80 per-class recall floor (over the classes that
can reach it anywhere in the sweep) is **0.93**, not 0.89.

I kept the SEN-134 rule, not the SEN-134 number. The dev-model value
doesn't apply once the real package's calibration shifts it to a
higher feasible point. Package `thresholds.json` and `metrics.json`
already carry 0.93 from this re-sweep (`meets_targets=true`).

**Validation sweep around the chosen point**
(source: `results/sen-134/sentinel-lgbm-noport-v1/sweep.csv`, val =
`626,336` rows, `100,173` attack / `526,163` benign).

| threshold | attack recall (val) | benign FPR (val) | alerts / 10k benign |
|-----------|---------------------|------------------|---------------------|
| 0.50      | 0.9964              | 0.000340         | 3.40                |
| 0.70      | 0.9963              | 0.000135         | 1.35                |
| 0.80      | 0.9942              | 0.000114         | 1.14                |
| 0.89 (SEN-134 dev-model value) | 0.9941 | 0.000108 | 1.08 |
| 0.90      | 0.9941              | 0.000106         | 1.06                |
| **0.93 (chosen)** | **0.9941**  | **0.000097**     | **0.97**            |
| 0.95      | 0.9911              | 0.000086         | 0.86                |
| 0.98      | 0.9847              | 0.000063         | 0.63                |
| 0.99      | 0.9060              | 0.000036         | 0.36                |

Per-class recall on validation at the three key points
(source: same `sweep.csv`). 0.95 is where DoS Slowhttptest breaks the
0.80 class floor, which is why the SEN-134 rule stops at 0.93.

| class                    | recall @ 0.89 (val) | **recall @ 0.93 (val)** | recall @ 0.95 (val) |
|--------------------------|--------------------:|------------------------:|--------------------:|
| Bot                      | 1.0000              | **1.0000**              | 1.0000              |
| DDoS                     | 0.9999              | **0.9999**              | 0.9999              |
| DoS GoldenEye            | 0.9828              | **0.9828**              | 0.9828              |
| DoS Hulk                 | 0.9998              | **0.9997**              | 0.9997              |
| DoS Slowhttptest         | 0.9068              | **0.9068**              | 0.0763              |
| DoS slowloris            | 1.0000              | **1.0000**              | 1.0000              |
| FTP-Patator              | 1.0000              | **1.0000**              | 1.0000              |
| PortScan                 | 0.9885              | **0.9885**              | 0.9885              |
| SSH-Patator              | 0.9983              | **0.9983**              | 0.9983              |
| Web Attack - Brute Force | 1.0000              | **1.0000**              | 1.0000              |
| Rare attack              | 0.3846              | **0.3077**              | 0.2308              |

`Rare attack` never reaches the 0.80 floor anywhere in the sweep
(`recommendation.json → never_reach_class_floor`); it is excluded from
the per-class floor check and discussed in §5.

---

## 3. Test-set results at the chosen threshold (one run, no re-tuning)

Source: `results/sen-126/test_eval_0p93.json`, written by
`python scripts/eval_sen126_test.py --package models/sentinel-lgbm-noport-v1 --threshold 0.93`
(same scorer code path as the sensor — `sensor.package.load_package`
+ `score`, then the alert rule). Test split = `630,181` flows
(`102,797` attack / `527,384` benign).

**Alert-rule counting rule**: a flow is a `BENIGN` prediction for
per-class counting unless `predicted_class ∈ ATTACK_LABELS AND
confidence ≥ 0.93`. This means low-confidence attack predictions
(e.g. the full 18 `Rare attack` rows) are counted as predicted
`BENIGN`, which is why `Rare attack` recall is 0 at this threshold.

### 3.1 Headline (test, threshold 0.93)

| Metric | Value |
|---|---:|
| Macro-F1 (all 12 classes, incl. `Rare attack`) | **0.8730** |
| Macro-F1 (11 non-rare classes, SEN-NFR-05 subset) | **0.9524** |
| Attack recall | **0.9753** (`100,257 / 102,797`) |
| Benign FPR | **0.0023%** (`12 / 527,384`, `2.3e-5`) |
| Alerts per 10k benign | 0.23 |

### 3.2 Per-class precision / recall / F1 / support (test, threshold 0.93)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| **BENIGN** | 0.9952 | 1.0000 | **0.9976** | 527,384 |
| **Bot** | 1.0000 | 0.9932 | **0.9966** | 148 |
| **DDoS** | 0.9994 | 0.9987 | **0.9991** | 19,139 |
| **DoS GoldenEye** | 0.9992 | 0.8227 | **0.9024** | 1,585 |
| **DoS Hulk** | 1.0000 | 0.9997 | **0.9999** | 31,711 |
| **DoS Slowhttptest** | 0.7904 | 0.8636 | **0.8254** | 594 |
| **DoS slowloris** | 0.9818 | 0.7276 | **0.8358** | 1,039 |
| **FTP-Patator** | 1.0000 | 1.0000 | **1.0000** | 1,593 |
| **PortScan** | 1.0000 | 0.9581 | **0.9786** | 46,343 |
| **Rare attack** | 0.0000 | 0.0000 | **0.0000** | 18 |
| **SSH-Patator** | 1.0000 | 0.9178 | **0.9571** | 596 |
| **Web Attack - Brute Force** | 1.0000 | 0.9677 | **0.9836** | 31 |
| **Macro average (all 12)** | — | — | **0.8730** | 630,181 |
| **Macro average (11 non-rare)** | — | — | **0.9524** | 630,163 |

All numbers rounded from `results/sen-126/test_eval_0p93.json`.
Macro averages are unweighted over the listed classes.

### 3.3 Pass / fail against targets (test, threshold 0.93)

- **SEN-NFR-04** (attack recall ≥ 0.95, benign FPR ≤ 1%): measured
  `0.9753` and `2.3e-05` → **Pass**, both with wide margin.
- **SEN-NFR-05** (macro-F1 ≥ 0.80 over non-rare classes, every class
  reported): measured `0.9524` over the 11 non-rare classes, with all
  12 classes listed above → **Pass**. The two weakest non-rare
  classes are `DoS Slowhttptest` (F1 `0.8254`) and `DoS slowloris`
  (F1 `0.8358`); both clear the 0.80 bar. `Rare attack` is excluded
  from this check (see §5).
- **SEN-NFR-06**: threshold was chosen on val only; test was scored
  once at that fixed threshold; per-class table is shown; no random
  splits used.

---

## 4. With- vs without-`dst_port` comparison

The published sensor package is `sentinel-lgbm-noport-v1` (no
`dst_port`). A paired `with-dst_port` package is not published, so
the only trustworthy "with `dst_port`" number comes from v1
(`docs/eval/eval_report_v1.md`, section 1.2.1 / 2.2), which trained
the same LightGBM configuration on the **same** data version
(`nfs2023te-v1`) and the **same** test split (`630,181` rows,
`seed=42`). v1 reports argmax-only numbers.

To keep the comparison honest, this section reports **two** rows: an
argmax row (both numbers on the same footing, reused from v1) and a
threshold-0.93 row (only the noport package can be scored at 0.93 in
this report; the "with-port" column is left as a TODO because
re-publishing a with-port package is out of scope for v1.1 and would
need a separate training run).

| Comparison | With `dst_port` (56 feat.) | Without `dst_port` (55 feat.) | Source |
|---|---:|---:|---|
| Multi-class test macro-F1, **argmax** (no threshold) | 0.9276 | 0.9304 | v1 §1.2.1 / §1.2.2, `results/eval_lightgbm_multiclass.json`; also matches `metrics.json → test_macro_f1 = 0.9304` for noport |
| Multi-class test macro-F1, **threshold 0.93** (alert rule) | TODO: needs a published `sentinel-lgbm-port-v1` package to score with the same path | **0.8730** (`results/sen-126/test_eval_0p93.json`) | this report §3 |
| Multi-class test benign FPR, **argmax** | 0.0000 | 0.0001 | v1 §1.2.1 / §1.2.2 |
| Multi-class test benign FPR, **threshold 0.93** | TODO (same reason) | **2.3e-05** | this report §3 |

Rule: never mix argmax and threshold-0.93 numbers in one row.
Interpretation: at argmax, dropping `dst_port` actually *raises*
multi-class macro-F1 slightly (`+0.0028`), and keeps benign FPR
rounded to the same four decimals — i.e. the noport package is a
safe choice for the sensor, which was the reason for shipping it
(SEN-FR-11).

---

## 5. Weak and rare classes, limitations, changes since v1

**Weak classes at threshold 0.93 (test)**:
- `DoS Slowhttptest` — F1 `0.8254`, recall `0.8636`, precision `0.7904`.
  Confusions mostly into `BENIGN` (67 rows lost below threshold) and
  a small bleed into `DoS slowloris` (14 rows). Just clears the 0.80
  non-rare floor.
- `DoS slowloris` — F1 `0.8358`, recall `0.7276`. Precision is fine
  (`0.9818`); recall drops because 148 rows of `DoS slowloris` are
  predicted `BENIGN` (below threshold) and 135 go to `DoS Slowhttptest`.
  These two slow-DoS families are the known weak spot.
- `DoS GoldenEye` — recall `0.8227`. 280 rows fall below threshold.
  F1 is still `0.9024` because precision is near-1.

**Rare class**:
- `Rare attack` — all `18` test rows are mapped to `BENIGN` at
  threshold 0.93 (recall `0`, precision `0`). The val sweep already
  flagged this in `results/sen-134/sentinel-lgbm-noport-v1/
  recommendation.json → never_reach_class_floor`: the model never
  reaches the 0.80 recall floor for this merged bucket at any
  threshold in the sweep. This is a modelling limitation of the
  merged bucket (SEN-FR-05), not a threshold choice — lowering the
  global threshold wouldn't fix it. It is excluded from the
  SEN-NFR-05 non-rare macro-F1 above. Flagged for SEN-68 /
  modelling follow-up.

**Limitations**:
- Numbers in this report describe the published package only. Live
  traffic is not test; expect calibration drift once SEN-91 /
  SEN-135 bring in capture data.
- `with-dst_port` threshold-0.93 numbers are not computable without
  a published with-port package (see §4 TODO).
- Only one seed (`42`) was evaluated; the package pins it, so
  retraining variance is not quantified here.

**Changes since v1**:
- v1 reported argmax metrics for many model families; v1.1 narrows
  to the one shipped package and adds the sensor's alert rule at the
  chosen threshold.
- Explicit SEN-NFR-04 / SEN-NFR-05 pass-fail on test.
- Threshold selection evidence (val sweep + per-class floor) is
  surfaced next to the test numbers.
- `Rare attack` is called out as a known weak bucket rather than
  silently averaged into macro-F1 claims.

---

## 6. Reproducing the numbers

All commands run from the repo root in a Python 3.11 venv with the
repo's `requirements.txt` installed, and with `WANDB_MODE=disabled`.

```bash
# 1. Val sweep (already present in results/sen-134/sentinel-lgbm-noport-v1/):
WANDB_MODE=disabled python -m sentinel_ml.threshold_sweep \
    --package models/sentinel-lgbm-noport-v1 \
    --out-dir results/sen-134/sentinel-lgbm-noport-v1

# 2. Test eval at the chosen threshold (writes results/sen-126/test_eval_0p93.json):
WANDB_MODE=disabled PYTHONPATH=. python scripts/eval_sen126_test.py \
    --package models/sentinel-lgbm-noport-v1 \
    --threshold 0.93

# 3. Alert-rule unit tests:
WANDB_MODE=disabled python -m pytest tests/test_eval_sen126_test.py \
    tests/test_threshold_sweep.py -q
```

Key output files (all gitignored large artefacts aside, these are the
machine-readable numbers behind every table above):

- `results/sen-134/sentinel-lgbm-noport-v1/sweep.csv` — full val sweep
  used in §2.
- `results/sen-134/sentinel-lgbm-noport-v1/recommendation.json` —
  chosen val threshold + per-class basis + `never_reach_class_floor`.
- `models/sentinel-lgbm-noport-v1/thresholds.json` — per-class map
  shipped in the package (all 0.93).
- `models/sentinel-lgbm-noport-v1/metrics.json` — `test_macro_f1`,
  `test_benign_fpr` at argmax (used in §4 to cross-check v1).
- `results/sen-126/test_eval_0p93.json` — §3 numbers at threshold
  0.93, written by `scripts/eval_sen126_test.py`.
