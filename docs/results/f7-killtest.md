# F7 kill test: cross-band structure

Train 2015, validate 2016; leads every 12 h from 0 to 168 h; 6 swell bands (8–25 s).

| Station | VS: ECC vs random (% better) | ES: ECC vs random (% better) | CRPS: multi-band vs per-band EMOS (% better) |
|---|---|---|---|
| 51101 | +1.0 | +1.5 | +1.6 |
| 46026 | +1.5 | +1.6 | +8.2 |
| 46042 | +1.5 | +1.6 | +4.5 |

**Mean: variogram +1.3%, energy +1.6%, multi-band CRPS +4.7%. Rule: kill if both the dependence gain and the multi-band gain are under 1%. Verdict: PASS (F7 stays the target).**
