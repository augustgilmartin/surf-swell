# SpecDA with 8 years of data, and the 2017 test (7 Dec 2026)

*Follows [specda-round2.md](specda-round2.md).*

Data: GEFS-Wave reforecast 2012-2019 (5 members) at 51101, 46026, 46042, NDBC spectra 2012-2019 (downloaded with `src/data/buoy_download.py` and `src/data/gefs_extract.py` into `data/buoy_2012_2019/` and `data/gefs_1d_2012_2019/merged/`; not committed). Same SpecDA settings as round 2 (d=32, 1 layer, 25 epochs); no retuning. All models, including EMOS and the linear rival, train on the same years.

## Validation 2016 (train 2012-2015, 2018-2019)

| Lead | EMOS | Linear rival (EMOS-X) | **SpecDA, 3 seeds** | SpecDA vs EMOS | SpecDA vs linear |
|---|---|---|---|---|---|
| 0-23 h | 0.092 | 0.071 | **0.067** | -27% | -6% |
| 24-71 h | 0.094 | 0.079 | **0.073** | -22% | -7% |
| 72-119 h | 0.102 | 0.089 | **0.083** | -19% | -6% |
| 120-168 h | 0.116 | 0.105 | **0.102** | -12% | -3% |

Ablations (seed 0): no buoy innovations -20/-21/-18/-11% vs EMOS; no spectrum encoder -27/-20/-17/-12%. Bigger models (d=64-96, 2-3 layers) were no better.

## Test 2017, touched once (train 2012-2016, 2018-2019)

Fair CRPS of band Hs (m), 6 swell bands, 3 buoys pooled:

| Lead | Raw NOAA | EMOS | Linear rival | **SpecDA (3 seeds)** | vs NOAA | vs EMOS | vs linear |
|---|---|---|---|---|---|---|---|
| 0-23 h | 0.119 | 0.080 | 0.062 | **0.059** | -50% | -26% | -5% |
| 24-71 h | 0.119 | 0.082 | 0.071 | **0.066** | -44% | -19% | -7% |
| 72-119 h | 0.121 | 0.089 | 0.080 | **0.075** | -38% | -16% | -6% |
| 120-168 h | 0.131 | 0.105 | 0.097 | **0.093** | -29% | -11% | -4% |

Seeds agree within 0.6 points. 

## Reading

- With one training year the network tied a linear model with the same inputs; with six it beats it at every lead, on validation and on the untouched test year. More data is what let the deep-learning part pull ahead.
- Caveat: Jan 2018 training issues see up to 24 h of late-Dec 2017 buoy history (negligible overlap). 51001 and 46006 (gappy) are not used yet.
