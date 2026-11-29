# SEN-135: Demo slice results

## Purpose

SEN-135 runs every slice in `demo/slice.csv` through the real sensor code
path (`sensor.pcap_flows` for flow building, `sensor.package.score()` for
scoring) and the team model package, then reports a HIT / PARTIAL / MISS
per slice with alert counts, class mix, median confidence and the SEN-122
single-packet RST/FIN count. The point is to catch regressions between the
offline eval numbers and what the sensor + packaged model actually produce
on captured traffic, using the SEN-134 recommended threshold (0.89 by
default; see `docs/eval/sen-134-threshold.md`).

Related: UC-1 and the Stage 3 gate. Exercises SEN-FR-11 (package loads),
SEN-FR-16 (sensor flows match the package) and SEN-FR-18 (confidence
threshold).

## How to run

Needs Linux or WSL with `nfstream==6.6.0` (the sensor pins it); on bare
Windows `sensor.package.load_package()` refuses to import. From the repo
root:

```
python -m demo.check_slices --package models/<package-folder> \
    --slices ~/sentinel-slices --threshold 0.89
```

Writes:

- `results/sen-135/summary.csv` — one row per slice
- `results/sen-135/summary.md` — Markdown results table with header +
  totals
- `results/sen-135/<slice>.json` — full per-slice detail incl. SHAP sample

## Results

To be filled from `results/sen-135/summary.md` after the run on the real
package.

## Caveats

- "Other alerts" are flows outside the labelled attacker<->victim pair
  and are possible false alarms, not confirmed FPs — the slice captures
  are not pure, especially the firewall-off PortScan.
- The single-packet RST/FIN column is informational only. SEN-122 is
  tracked separately: training dropped these flows, the sensor does not,
  so we report the count here instead of filtering.
- "Rare attack" slices cannot be a clean HIT because those classes are
  merged into one bucket in training; see `docs/eval/sen-134-threshold.md`
  for the list and the per-class recall story.
- Tuning / threshold decisions belong in SEN-134, not here. This ticket
  only reports what the real package produces at the chosen threshold.
