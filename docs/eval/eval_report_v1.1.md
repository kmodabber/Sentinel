# Sentinel Evaluation Report v1.1 (`SEN-126`)

Review: pending (Mikhai).

This report locks in the one chosen model and the one alert threshold the
sensor (SEN-75) and the real-world comparison (SEN-91) will use. It is
scoped to the published 12-class LightGBM package without `dst_port`:
`models/sentinel-lgbm-noport-v1/` (gitignored; rebuild with
`python -m sentinel_ml.export_lgbm_v1`). The threshold is picked on
validation only; test is evaluated once at that fixed threshold.

- **Chosen model**: `sentinel-lgbm-noport-v1` (12-class LightGBM, 55
  numeric features, `dst_port` dropped at score time by the package's
  `preprocess.joblib`).
- **Chosen alert threshold (val only, SEN-134 re-sweep on the real
  package)**: **0.93**, applied as
  `predicted_class in ATTACK_LABELS AND confidence >= threshold`
  (`confidence = max(predict_proba)`), SEN-FR-18 wording in
  `sentinel_ml/threshold_sweep.py::_metrics_at`. Below-threshold flows
  are counted as `BENIGN`. The sensor does not apply this threshold
  yet — `sensor/package.py::score` emits `predicted_class` and
  `confidence` but the alert decision is hard-wired off until SEN-75
  wires it up.
- **Headline on test (one run, threshold 0.93, 630,181 rows)**:
  macro-F1 **0.8730** (all 12 classes), macro-F1 **0.9524** (non-rare
  11 classes, SEN-NFR-05 subset), **attack recall 0.9753**,
  **benign FPR 0.0023%** (`2.3e-05`, `12 / 527,384`).

Pass / fail against the provisional targets (all on test). SEN-NFR-04
is stated for a binary attack / benign model; we apply it to the
12-class model by counting any attack-class alert as a detection.

| NFR | Target | Measured on test @ 0.93 | Result |
|---|---|---|---|
| SEN-NFR-04 | attack recall ≥ 0.95 AND benign FPR ≤ 0.01 (any attack alert counts as a detection) | `0.9753` / `2.3e-05` | **Pass** |
| SEN-NFR-05 | macro-F1 ≥ 0.80 on non-rare classes, every class reported | `0.9524` (non-rare); all 12 reported | **Pass** |
| SEN-NFR-06 | no val-set or random-split results, per-class always shown | threshold picked on val, scored once on time-split test, per-class table below | **Pass** |

Compared with v1 (`docs/eval/eval_report_v1.md`): same settings,
retrained (v1 did not publish the package; the exporter run captured
in `models/sentinel-lgbm-noport-v1/metrics.json → code_commit =
7eccb9d` fits the same validation-tuned LightGBM config on the same
data version and split, then runs the SEN-134 val sweep to set the
threshold). v1 reported argmax-only numbers (no sensor alert rule);
v1.1 reports numbers at the sensor's alert threshold and adds an
SEN-NFR-04 / SEN-NFR-05 pass-fail. v1 numbers are reused only where
the model, data version and split match, and are explicitly labelled
"argmax (no threshold)".

---

## 1. Package and reproducibility pins

| Field | Value | Source |
|---|---|---|
| Package | `sentinel-lgbm-noport-v1` | `models/sentinel-lgbm-noport-v1/metrics.json` (gitignored) |
| Model type | `StringClassLGBM` around `LGBMClassifier` (12-class) | `models/sentinel-lgbm-noport-v1/MODEL_CARD.md` |
| Features | 55 numeric (sensor 56-list; `dst_port` removed inside `preprocess.joblib`) | `models/sentinel-lgbm-noport-v1/features.json`, `sentinel_features/features.py` |
| Classes | 12 (`BENIGN` + 11 attacks incl. `Rare attack`) | `models/sentinel-lgbm-noport-v1/labels.json` |
| Data version | `nfs2023te-v1` | `data/processed/data_card.json` |
| Split | time-based 60/20/20 inside each `(day, label)` window, `gap_seconds=1` | `data/processed/data_card.json` |
| Seed | `42` | `models/sentinel-lgbm-noport-v1/metrics.json` |
| Train / val / test rows | `1,887,703 / 626,336 / 630,181` | `metrics.json`, `data_card.json` |
| Code commit (package build) | `7eccb9d` | `metrics.json → code_commit` |
| Code commit (this report's test run) | see `code_commit` in `results/sen-126/test_eval_0p93.json` (generated locally, not committed — recreate with the §6 commands) | `git describe --always --dirty` during the run |
| Python | 3.12 (matches CI) | repo CI config |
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
`sentinel_ml/threshold_sweep.py::_metrics_at`. `sensor/package.py::score`
emits `predicted_class` and `confidence`; the alert decision (and the
`is_alert` flag) is a no-op today — SEN-75 is where it gets wired up.

**Why 0.93**. The SEN-134 note recommends 0.89 on the **dev stand-in**
model (`models/dev-lgbm-noport/`) and explicitly says "Re-run the sweep
against the real package before shipping". The export pipeline
(`sentinel_ml/export_lgbm_v1.py::apply_val_thresholds`) runs the same
SEN-134 selection rule against the published `sentinel-lgbm-noport-v1`
on validation, and the outputs in
`results/sen-134/sentinel-lgbm-noport-v1/recommendation.json`
(generated locally, not committed — recreate with the §6 commands)
show that for the real package the highest threshold that still clears
SEN-NFR-04 and the 0.80 per-class recall floor (over the classes that
can reach it anywhere in the sweep) is **0.93**, not 0.89.

I kept the SEN-134 rule, not the SEN-134 number. The dev-model value
doesn't apply once the real package's calibration shifts it to a
higher feasible point. Package `thresholds.json` and `metrics.json`
already carry 0.93 from this re-sweep (`meets_targets=true`).

**Validation sweep around the chosen point**
(source: `results/sen-134/sentinel-lgbm-noport-v1/sweep.csv`,
generated locally, not committed; val = `626,336` rows,
`100,173` attack / `526,163` benign).

| threshold | attack recall (val) | benign FPR (val) | alerts / 10k benign |
|-----------|---------------------|------------------|---------------------|
| 0.50      | 0.9964              | 0.000340         | 3.40                |
| 0.70      | 0.9963              | 0.000135         | 1.35                |
| 0.80      | 0.9942              | 0.000114         | 1.14                |
| 0.89 (SEN-134 dev-model value) | 0.9941 | 0.000108 | 1.08 |
| 0.90      | 0.9941              | 0.000106         | 1.06                |
| **0.93 (chosen)** | **0.9941**  | **0.000097**     | **0.97**            |
| 0.94      | 0.9911              | 0.000087         | 0.87                |
| 0.95      | 0.9911              | 0.000086         | 0.86                |
| 0.98      | 0.9847              | 0.000063         | 0.63                |
| 0.99      | 0.9060              | 0.000036         | 0.36                |

Per-class recall on validation at the key points
(source: same `sweep.csv`). **0.94 is where DoS Slowhttptest collapses**
(val recall `0.9068` → `0.0763`), which is why the SEN-134 rule stops
at 0.93.

| class                    | recall @ 0.89 (val) | **recall @ 0.93 (val)** | recall @ 0.94 (val) |
|--------------------------|--------------------:|------------------------:|--------------------:|
| Bot                      | 1.0000              | **1.0000**              | 1.0000              |
| DDoS                     | 0.9999              | **0.9999**              | 0.9999              |
| DoS GoldenEye            | 0.9828              | **0.9828**              | 0.9828              |
| DoS Hulk                 | 0.9998              | **0.9997**              | 0.9997              |
| DoS Slowhttptest         | 0.9068              | **0.9068**              | **0.0763**          |
| DoS slowloris            | 1.0000              | **1.0000**              | 1.0000              |
| FTP-Patator              | 1.0000              | **1.0000**              | 1.0000              |
| PortScan                 | 0.9885              | **0.9885**              | 0.9885              |
| SSH-Patator              | 0.9983              | **0.9983**              | 0.9983              |
| Web Attack - Brute Force | 1.0000              | **1.0000**              | 1.0000              |
| Rare attack              | 0.3846              | **0.3077**              | 0.3077              |

`Rare attack` never reaches the 0.80 floor anywhere in the sweep
(`recommendation.json → never_reach_class_floor`); it is excluded from
the per-class floor check and discussed in §5.

**Risk**: 0.93 is the last threshold step before DoS Slowhttptest
collapses. Moving from 0.89 to 0.93 only avoids about 6 false alerts
across 526,163 benign validation flows (val benign FPR drops from
`0.000108 → 0.000097`), i.e. the gain in false-alarm rate is tiny
while the cliff to 0.94 is severe. We keep 0.93 because the SEN-134
rule picks the highest feasible threshold, but if production FPR is
already comfortable, 0.89 is a safer fallback.

---

## 3. Test-set results at the chosen threshold (one run, no re-tuning)

Source: `results/sen-126/test_eval_0p93.json` (generated locally, not
committed — recreate with the §6 commands), written by
`scripts/eval_sen126_test.py`. The scorer runs the same code path as
the sensor (`sensor.package.load_package` + `score`), then applies
the alert rule. Test split = `630,181` flows (`102,797` attack /
`527,384` benign).

**Alert-rule counting rule**: a flow counts as `BENIGN` for per-class
scoring unless `predicted_class ∈ ATTACK_LABELS AND confidence ≥ 0.93`.
Two distinct ways a true-attack row ends up counted as `BENIGN`:
(a) the model's argmax prediction is `BENIGN` outright, or
(b) the argmax is an attack class but `confidence < 0.93`.
§3.4 splits these two cases for the weak classes using the argmax
confusion matrix (`results/sen-126/test_eval_0p00.json`, same scorer
with `--threshold 0.0`; generated locally, not committed).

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

- **SEN-NFR-04** (attack recall ≥ 0.95, benign FPR ≤ 1%; applied to
  the 12-class model by counting any attack-class alert as a
  detection): measured `0.9753` / `2.3e-05` → **Pass**.
- **SEN-NFR-05** (macro-F1 ≥ 0.80 over non-rare classes, every class
  reported): measured `0.9524` over the 11 non-rare classes, with all
  12 classes listed above → **Pass**. The two weakest non-rare
  classes are `DoS Slowhttptest` (F1 `0.8254`) and `DoS slowloris`
  (F1 `0.8358`); both clear the 0.80 bar.
- **SEN-NFR-06**: threshold was chosen on val only; test was scored
  once at that fixed threshold; per-class table is shown; no random
  splits used.

### 3.4 Weak classes — predicted-BENIGN outright vs below-threshold

Computed by diffing the argmax (`test_eval_0p00.json`) and 0.93
(`test_eval_0p93.json`) confusion matrices (both locally generated).

| Class | True rows mapped to BENIGN @ 0.93 | — of which predicted BENIGN outright (argmax) | — of which argmax attack but conf < 0.93 |
|---|---:|---:|---:|
| DoS GoldenEye   | 280 | 89 | 191 |
| DoS Slowhttptest |  67 | 16 |  51 |
| DoS slowloris   | 148 | 14 | 134 |
| Rare attack     |  18 | 10 |   8 |

For slowloris and GoldenEye most of the lost recall at 0.93 comes
from attack-class predictions that didn't clear the threshold; for
Slowhttptest a non-trivial share (24%) was already a BENIGN argmax
before any threshold was applied.

---

## 4. With- vs without-`dst_port` comparison

The published sensor package is `sentinel-lgbm-noport-v1` (no
`dst_port`). For the comparison I trained a paired with-`dst_port`
12-class LightGBM on train.parquet with 56 numeric features, seed 42,
using the dst_port=true entry from
`results/eval_lightgbm_multiclass.json` (`num_leaves=63`). It is not
published as a package. The noport package uses its own
validation-tuned settings (`num_leaves=127`). Both models are then
scored once on the test split; the with-port model's numbers come
from `results/sen-126/extra_eval_0p93.json` (generated locally, not
committed — recreate with the §6 commands) via
`scripts/eval_sen126_extra.py`.

Rows are grouped so argmax and threshold-0.93 numbers are never
compared across columns.

| Metric | With `dst_port` (56 feat., `num_leaves=63`) | Without `dst_port` (55 feat., `num_leaves=127`) | Source |
|---|---:|---:|---|
| Multi-class test macro-F1, **argmax** (no threshold) | 0.9252 | 0.9304 | with-port: this report §4 (local extras JSON); noport: v1 §1.2.2 and `metrics.json → test_macro_f1` |
| Multi-class test macro-F1 — **non-rare**, argmax | 0.9695 | 0.9695 | same |
| Multi-class test benign FPR, **argmax** | 0.0000 | 0.0001 | with-port: local extras JSON; noport: v1 §1.2.2 |
| Multi-class test macro-F1, **threshold 0.93** | **0.8818** | **0.8730** | with-port: local extras JSON; noport: §3 |
| Multi-class test macro-F1 — **non-rare**, **threshold 0.93** | **0.9619** | 0.9524 | same |
| Multi-class test attack recall, **threshold 0.93** | 0.9790 | 0.9753 | same |
| Multi-class test benign FPR, **threshold 0.93** | 2.3e-05 | 2.3e-05 | same |

Interpretation:

- At argmax, the all-12 macro-F1 of the noport model is 0.0052 higher
  than with-port. That gap comes entirely from the 18 `Rare attack`
  rows: the noport model gets 6 of them (F1 `0.5`) while the with-port
  model gets 7 of them with precision `0.5` (F1 `0.4375`). On the 11
  non-rare classes both argmax configurations are identical at
  macro-F1 `0.9695`, and at argmax the with-port model actually has a
  lower benign FPR (`4.7e-05` vs `7e-05` for noport in this re-score).
  Note v1 reported `0.9276` for the with-port argmax macro-F1; this
  retrain gives `0.9252`, with the difference again landing in the
  18-row `Rare attack` class (F1 `0.4667` in v1, `0.4375` here) —
  non-rare macro-F1 is `~0.9695` in both.
- At threshold 0.93, with-port is slightly better on every headline
  number (macro-F1 `+0.0088` all-12, non-rare `+0.0095`, attack recall
  `+0.0037`, same benign FPR). `DoS GoldenEye` benefits the most
  (recall `0.9647` with port vs `0.8227` without), then `DoS slowloris`
  (`0.7603` vs `0.7276`) and `DoS Slowhttptest` (`0.8822` vs `0.8636`).
- We still ship the noport package. The reason is not a numeric
  advantage on this benchmark — it is that we don't want the sensor to
  rely on port numbers in production traffic, where the port
  distribution won't match CIC-IDS. The threshold-0.93 gap (< 1 F1
  point) is the price we accept for that.

---

## 5. Weak and rare classes, limitations, changes since v1

**Weak classes at threshold 0.93 (test)**:
- `DoS Slowhttptest` — F1 `0.8254`, recall `0.8636`, precision
  `0.7904`. Of its 594 true rows, 67 end up counted as `BENIGN`
  (16 predicted `BENIGN` outright at argmax, 51 predicted an attack
  class but below the 0.93 threshold); 14 more leak into
  `DoS slowloris`. Just clears the 0.80 non-rare floor.
- `DoS slowloris` — F1 `0.8358`, recall `0.7276`. 148 of 1,039 true
  rows are counted as `BENIGN` (14 predicted `BENIGN` outright, 134
  below threshold), and 135 leak into `DoS Slowhttptest`. These two
  slow-DoS families are the known weak spot.
- `DoS GoldenEye` — recall `0.8227`. 280 of 1,585 true rows counted
  as `BENIGN` (89 predicted `BENIGN` outright, 191 below threshold).
  F1 is still `0.9024` because precision is near-1.

**Rare class**:
- `Rare attack` — all 18 test rows are counted as `BENIGN` at
  threshold 0.93 (recall `0`, F1 `0`). This is largely a threshold
  effect, not only a learning limitation: at argmax the model already
  catches only 6 of 18 (F1 `0.50`, precision `1.0`), and threshold
  0.93 removes all 6 of those (none of them clears the 0.93
  confidence bar). That drop accounts for most of the macro-F1
  slide from `0.9304` (argmax, all 12) to `0.8730` (@0.93, all 12):
  losing the Rare attack F1 column alone contributes `(0.50 - 0.00)
  / 12 ≈ 0.042` of the `0.057` gap. Even at argmax the class is
  weak (F1 `0.50` on 18 rows), so the merged bucket itself is a
  modelling limitation (SEN-FR-05) that lowering the threshold
  wouldn't fully fix. It is excluded from the SEN-NFR-05 non-rare
  macro-F1 above. Flagged for SEN-68 / modelling follow-up.

**Limitations**:
- Numbers in this report describe the published package only. Live
  traffic is not test; expect calibration drift once SEN-91 /
  SEN-135 bring in capture data.
- Only one seed (`42`) was evaluated; the package pins it, so
  retraining variance is not quantified here.
- About **57%** of test rows have an exact feature twin in train
  (noport feature columns; v1 §4 reports `268,304` unseen rows =
  `~42.6%` without-port, equivalently `~57.4%` twins). This run
  measures the unseen subset at `268,294 / 630,181 = 42.57%`
  (`results/sen-126/extra_eval_0p93.json → unseen_rows`, locally
  generated), close enough to v1. On this harder subset the
  noport package at threshold 0.93 still clears SEN-NFR-04:
  macro-F1 (non-rare) **0.8988**, attack recall **0.9883**, benign
  FPR **5e-05**. The biggest drop versus the full test is
  `DoS slowloris` recall collapsing from `0.7276` → **`0.4599`**
  (524 unseen rows), with precision staying at `1.0`. Headline
  macro-F1 drops because `PortScan` has only 143 unseen rows
  (recall `0.5315`, F1 `0.6941`) and `DoS Slowhttptest` falls to
  F1 `0.6916` on 285 unseen rows. In short: the sensor's two known
  weak classes get noticeably weaker on genuinely new feature
  vectors, which is worth watching once live capture data arrives.

**Changes since v1**:
- v1 reported argmax metrics for many model families; v1.1 narrows
  to the one shipped package and adds the sensor's alert rule at the
  chosen threshold.
- Explicit SEN-NFR-04 / SEN-NFR-05 pass-fail on test.
- Threshold selection evidence (val sweep + per-class floor) is
  surfaced next to the test numbers, including the 0.94 cliff on
  DoS Slowhttptest.
- With-vs-without `dst_port` is now reported both at argmax and at
  threshold 0.93. The with-port numbers come from a new training run
  in this report; only the noport argmax numbers are reused from v1.
- `Rare attack` is called out as a known weak bucket, with the share
  of the macro-F1 drop attributable to the threshold made explicit.

---

## 6. Reproducing the numbers

All commands run from the repo root in a Python **3.12** venv
(matches CI) with the repo's `requirements.txt` installed, and with
`WANDB_MODE=disabled`. Every file under `results/sen-126/` and
`results/sen-134/sentinel-lgbm-noport-v1/` referenced above is
generated locally by these commands and is not committed to the repo
(both paths are gitignored); likewise `models/sentinel-lgbm-noport-v1/`
is gitignored and is rebuilt by the exporter.

```bash
# 0. (Re)build the published package itself (gitignored output):
WANDB_MODE=disabled python -m sentinel_ml.export_lgbm_v1

# 1. Val sweep (writes results/sen-134/sentinel-lgbm-noport-v1/):
WANDB_MODE=disabled python -m sentinel_ml.threshold_sweep \
    --package models/sentinel-lgbm-noport-v1 \
    --out-dir results/sen-134/sentinel-lgbm-noport-v1

# 2. Test eval at the chosen threshold (writes results/sen-126/test_eval_0p93.json):
WANDB_MODE=disabled PYTHONPATH=. python scripts/eval_sen126_test.py \
    --package models/sentinel-lgbm-noport-v1 \
    --threshold 0.93

# 2b. Argmax test eval (for §3.4 predicted-BENIGN vs below-threshold split):
WANDB_MODE=disabled PYTHONPATH=. python scripts/eval_sen126_test.py \
    --package models/sentinel-lgbm-noport-v1 \
    --threshold 0.0

# 3. §4 with-port + §5 unseen-rows extras (writes results/sen-126/extra_eval_0p93.json):
WANDB_MODE=disabled PYTHONPATH=. python scripts/eval_sen126_extra.py \
    --package models/sentinel-lgbm-noport-v1

# 4. Unit tests for the helpers added in this report:
WANDB_MODE=disabled python -m pytest \
    tests/test_eval_sen126_test.py \
    tests/test_eval_sen126_extra.py \
    tests/test_threshold_sweep.py -q
```

Machine-readable sources for every number in this report (all
locally generated by the commands above, none committed):

- `results/sen-134/sentinel-lgbm-noport-v1/sweep.csv` — full val
  sweep used in §2.
- `results/sen-134/sentinel-lgbm-noport-v1/recommendation.json` —
  chosen val threshold + per-class basis + `never_reach_class_floor`.
- `models/sentinel-lgbm-noport-v1/thresholds.json` — per-class map
  shipped in the package (all 0.93).
- `models/sentinel-lgbm-noport-v1/metrics.json` — `test_macro_f1`,
  `test_benign_fpr` at argmax (used in §4 to cross-check v1).
- `results/sen-126/test_eval_0p93.json` — §3 numbers at threshold
  0.93.
- `results/sen-126/test_eval_0p00.json` — argmax CM used for §3.4
  (`--threshold 0.0` is argmax in this scorer because confidence is
  always ≥ 0).
- `results/sen-126/extra_eval_0p93.json` — §4 with-port numbers and
  §5 unseen-rows numbers.
