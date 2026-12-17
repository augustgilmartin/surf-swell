# F5 kill test: predictability of GEFS-Wave revisions

Control member, 102480 train / 101080 test samples (40 stations), train 2012, test 2013. Revision = band Hs at lead L minus band Hs from the cycle issued floor(L/24) days later (0-21 h old).

| Lead (h) | Band (s) | Revision SD (m) | Band Hs mean (m) | R² baseline (lead-mean) | R² ridge | Gain |
|---|---|---|---|---|---|---|
| 24 | 12-14 | 0.000 | 0.58 | -inf | -inf | +nan |
| 24 | 14-17 | 0.000 | 0.62 | -inf | -inf | +nan |
| 24 | 17-21 | 0.000 | 0.35 | -inf | -inf | +nan |
| 48 | 12-14 | 0.028 | 0.58 | -0.001 | -0.013 | -0.012 |
| 48 | 14-17 | 0.022 | 0.62 | -0.003 | -0.034 | -0.031 |
| 48 | 17-21 | 0.014 | 0.35 | -0.001 | -0.022 | -0.021 |
| 72 | 12-14 | 0.052 | 0.58 | -0.000 | -0.043 | -0.043 |
| 72 | 14-17 | 0.056 | 0.61 | -0.000 | -0.029 | -0.029 |
| 72 | 17-21 | 0.041 | 0.35 | -0.000 | -0.001 | -0.000 |
| 96 | 12-14 | 0.082 | 0.58 | -0.002 | -0.010 | -0.008 |
| 96 | 14-17 | 0.083 | 0.61 | -0.000 | -0.097 | -0.097 |
| 96 | 17-21 | 0.068 | 0.34 | -0.005 | -0.055 | -0.050 |
| 120 | 12-14 | 0.128 | 0.58 | -0.004 | 0.002 | +0.006 |
| 120 | 14-17 | 0.131 | 0.61 | -0.000 | -0.046 | -0.046 |
| 120 | 17-21 | 0.099 | 0.34 | -0.009 | -0.118 | -0.109 |
| 144 | 12-14 | 0.151 | 0.57 | -0.004 | 0.006 | +0.010 |
| 144 | 14-17 | 0.173 | 0.61 | -0.000 | -0.042 | -0.042 |
| 144 | 17-21 | 0.126 | 0.34 | -0.008 | -0.212 | -0.203 |
| 168 | 12-14 | 0.179 | 0.57 | -0.001 | 0.015 | +0.016 |
| 168 | 14-17 | 0.213 | 0.60 | -0.001 | -0.057 | -0.055 |
| 168 | 17-21 | 0.179 | 0.33 | -0.009 | -0.009 | -0.001 |

**Mean R² gain over the lead-mean baseline at leads ≥ 72 h: -0.043. Threshold +0.02. Verdict: KILL (F5 dropped).**

Caveat: the reforecast has no wave data assimilation, so this pseudo-truth cannot contain the observed early-arrival bias; a pass means revisions carry forcing-driven, predictable error, not that F5 will transfer to buoys.

## Robustness check (6 Dec)

The table above uses ridge λ = 0.01. The verdict does not depend on λ: mean R² gain at leads ≥ 72 h is −0.043 (λ = 0.01), +0.014 (λ = 1), +0.010 (λ = 10), +0.002 (λ = 100), all under the +0.02 threshold. In-sample R² at 168 h is only 0.14–0.17, so there is little signal to find, not just overfitting.

**Revision SD is exactly 0 at lead 24 h.** The day d+1 cycle's analysis is the day d cycle's 24 h forecast, which confirms that the reforecast has no wave data assimilation.

**Decision:** F5 is dropped as the stretch goal. Revisions behave close to a martingale: unpredictable from issue-time features beyond the lead-mean. The stretch slot goes to F2 (per-event time warp) only if the oracle timing budget shows timing is ≥ 10% of the error; otherwise the time-shift module stays an ablation inside F7. Reproduce: `python -m src.data.gefs_extract --start 2012-01-01 --end 2013-12-31 --members c00 --out data/gefs` then `python -m src.experiments.f5_revision_killtest --gefs data/gefs`.
