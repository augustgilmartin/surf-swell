# Buoy graph network and dispersion physics loss (7 Dec 2026)

*Code: `src/models/specda_graph.py`, `src/experiments/x3_upstream_check.py`.*

**Setup.** Same 8-year data and settings as [specda-8yr.md](specda-8yr.md), now with all 5 NDBC buoys as graph nodes (51001 and 46006 are gappy; missing buoys are masked). Scored on 51101, 46026, 46042 as before.
- **Graph:** each buoy's last-24 h forecast errors are passed to the others by attention with a learned bias for each buoy pair.
- **Physics loss:** a storm's error should keep the same relative size along its dispersion line (long periods arrive first; the delay between bands assumes a 4,000 km source). Weight 0.1.

## 2017 test (train 2012-2016, 2018-2019), 3 seeds, fair CRPS of band Hs (m)

| Lead | EMOS | Linear EMOS-X | SpecDA | + graph | + physics loss | + both |
|---|---|---|---|---|---|---|
| 0-23 h | 0.080 | 0.062 | 0.059 | 0.059 | 0.059 | 0.059 |
| 24-71 h | 0.082 | 0.071 | 0.066 | 0.066 | 0.067 | 0.067 |
| 72-119 h | 0.089 | 0.080 | 0.075 | 0.075 | 0.075 | 0.075 |
| 120-168 h | 0.105 | 0.097 | 0.093 | 0.093 | 0.093 | 0.093 |
| Dispersion inconsistency of the correction | | | 0.045 | 0.048 | **0.017** | **0.018** |

(SpecDA here is the 5-node model with the graph off. It matches the 3-buoy SpecDA to within 0.001.) No addition changes accuracy by more than 1%. The physics loss makes the corrections 2.7x more consistent with dispersion at a cost of 0.3-1% CRPS.

## Why the graph doesn't help: upstream check

The test is a ridge regression of the downstream buoy's log error, using its own errors and the forecast state, with and without the upstream buoy's errors. Validation is on 2016. Columns are leads 0-23 / 24-71 / 72-119 / 120-168 h.

| Downstream <- upstream | R² gain |
|---|---|
| 46026 (SF) <- 46006 (1,270 km offshore) | +0.028 / +0.029 / +0.012 / +0.011 |
| 46042 (Monterey) <- 46006 | +0.012 / +0.013 / -0.008 / -0.012 |
| 51101 <- 51001 | ≤ 0 everywhere |
| 46026 <- 46042, 46042 <- 51101, 46026 <- 51101 | ≈ 0 or negative |

Only 46006 is truly upstream, and its signal is small, physically sensible (it is gone after about 2 days, matching a 1-2 day travel time) and available only 43% of the time. The other pairs are neighbours or not on the swell path. A buoy graph needs buoys spread along the great-circle paths (for example the Aleutians, the Gulf of Alaska or the South Pacific), which this network lacks. This is a clean negative result for the report.
