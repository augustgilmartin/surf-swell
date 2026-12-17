# F7 first runs (6 Dec 2026)

Buoys 51101, 46026, 46042 (NDBC spectra), pooled. Train 2015, validate 2016 (test 2017 untouched). One seed, 40 epochs, CPU. Score: fair CRPS of band Hs in m, averaged over the 6 swell bands (8–25 s). EMOS is the mean of the three per-station EMOS scores from `results/baselines/`.

| Lead | Raw GEFS-Wave | EMOS | F7, Gaussian head | **F7, CRPS generator** | F7 vs EMOS |
|---|---|---|---|---|---|
| 0–23 h | 0.131 | 0.093 | 0.094 | **0.089** | −4.6% |
| 24–71 h | 0.132 | 0.095 | 0.095 | **0.090** | −5.1% |
| 72–119 h | 0.134 | 0.103 | 0.108 | 0.103 | 0.0% |
| 120–168 h | 0.139 | **0.116** | 0.129 | 0.125 | +7.8% (worse) |

Reading:
- The generator beats raw NOAA by 32% at short leads and 10% at 5–7 days, and beats EMOS out to 3 days.
- The CRPS generator beats the Gaussian head at every lead (3–5%), the first generator-family ablation.
- It loses to EMOS beyond 5 days: likely overfitting with one training year and ~200k parameters; EMOS has 4 parameters per band and lead.
- Caveat: F7 sees 24 h of buoy history and EMOS does not, so part of the short-lead gain may be the history. The `--no-history` ablation separates the two.

## Ablation: no buoy history

| Lead | EMOS | F7 generator, no history | F7 generator, with history |
|---|---|---|---|
| 0–23 h | 0.093 | 0.092 (−1.0%) | 0.089 (−4.6%) |
| 24–71 h | 0.095 | 0.093 (−2.1%) | 0.090 (−5.1%) |
| 72–119 h | 0.103 | 0.104 (+0.7%) | 0.103 (0.0%) |
| 120–168 h | 0.116 | 0.124 (+6.7%) | 0.125 (+7.8%) |

Without buoy history the generator is only 1–2% better than EMOS to 3 days; the history input is worth about 3 more points at short leads and nothing beyond 3 days. One seed each, so differences of ~1% are within noise until 3 seeds are run.

Next: 3 seeds; `--no-history`, `--no-time-mixer`, bin-weight ablations; train on 2015 + 2016 and validate on a held-out part, or add buoys, to fix the long-lead gap.

Reproduce: `python -m src.models.train_f7 --aligned data/aligned/51101.npz data/aligned/46026.npz data/aligned/46042.npz --train 2015 --val 2016 --epochs 40 --seed 0 [--head gaussian]`.
