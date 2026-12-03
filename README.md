# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
[`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

`main.py` reads a directory of vibration-signal cases (one JSON line per
`.in` file: `timestamps` and `values`) and writes one JSON line per
`.out` file with the classification and, for a change, the estimated
onset time. It is deterministic, standard-library only, and runs a
~29,400-reading case in about 0.3 s (cap 1.2 s per case).

## Labels

- `sustained_rise` — the level keeps rising after the onset
- `step_stable` — the level jumps to a new stable level
- `spike_recovery` — a temporary elevation that returns near the baseline
- `no_change` — no confirmed change (drift, transients, glitches,
  recurring operating levels and restarts are not changes)
- `insufficient_data` — fewer than 15 active readings, an active span
  under 14 days, or a clear departure only at the very end with 2–5
  elevated readings (rule C)

## How it works

1. **Floor detection.** Inactive periods log near-constant low readings.
   The log-amplitudes are split at the largest clear gap, accepted only
   when the low cluster is much lower than the rest and either
   interleaves with it in time or is overwhelmingly lower — so a genuine
   pre-step baseline is never mistaken for floor.
2. **Operating levels.** A low recurring level is excluded from the
   trend fit (it would flip the bin medians) but still counts as active
   for the counting rules.
3. **Glitch removal and binning.** Isolated sensor glitches are flagged
   against their neighbours; readings are binned (~3 per bin) with a
   bimodal-aware level, then smoothed with a time-aware running median
   plus a low-outlier repair pass.
4. **Trend fit.** A piecewise-linear fit (1–4 segments, BIC-style)
   gives the baseline, peak and departure. A single segment is drift,
   not a change.
5. **Onset.** A discontinuous two-line kink fit, an abrupt-jump
   override for steps (largest sustained jump between adjacent
   readings, gap-aware), and a monotone rise-shape profile fit for
   rises (linear / accelerating / slowing / two-stage shapes) are
   combined: the shape fit locates a rise onset, the kink fit is kept
   when the shape fit lands well before it (large pre-onset drift).
6. **Confirmation.** The onset must leave ≥6 pre-onset readings
   spanning ≥10 days and ≥7 post-onset readings spanning ≥14 days on
   the full active set; a change must also show a real level offset or
   slope change at the kink, so slow drift is not reported as a step.
   Spikes are recognised by a peak well above the end level with a
   recovery stretch afterwards.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

## Local validation

- Kit checker on the 8 public examples: **8/8**
- Synthetic hidden-like sets (34 cases each, reconstructed from the
  kit rules): seed 20261129 **33/34**, seed 20261130 **29/34**,
  seed 20261201 **30/34**
- Large case (~29,437 readings): ~0.33 s
