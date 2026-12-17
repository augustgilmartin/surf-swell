# Extra analysis from saved results (no retraining)

Two checks on claims from the final deck, done after Deep Learning Day using only files already in the repo.

## 1. Is the learned 1.5 h time warp real, or a convention artifact?

**Short answer:** timestamp conventions alone can explain tens of minutes, not 1.5 h. But the way the warp is built makes 1.5 h the point where it smooths the forecast most. So the learned value is also what a model would choose just to smooth NOAA's forecast toward the 3-hour-averaged buoy target. The evidence does not show that NOAA's swell arrives 1.5 h early. We have not run the tests that would separate the two explanations (listed below).

**What the code does (established from the source).**

- *Forecast valid time.* `gefs_extract.py` sets lead 0 to the first time in each GEFS-Wave file and every lead to that time plus 3 h steps (`lead_h = times - times[0]`). `align.py` then uses valid = issue + lead. WAVEWATCH III point spectra are instantaneous, so each forecast value belongs to an exact clock time.
- *Buoy time.* `buoy_download.py` keeps the NDBC record time as written (YY MM DD hh [mm]) with no adjustment. In the saved files (`data/buoy/ndbc_*.npz`) the records are hourly. For 2012 to 2017 every record is stamped on the hour. The :40 stamps start mid-2018 at 51101 and 46026 and in late 2019 at 46042. NDBC says wave times are rounded to the nearest hour for 40-minute acquisition systems ([NDBC](https://www.ndbc.noaa.gov/acq.shtml)). So a pre-2018 stamp can be off from the middle of the sampling period by up to roughly 30 to 40 min. The files do not say in which direction.
- *Averaging window.* `obs_at` averages every record within plus or minus 90 min of the valid time, both ends included. With hourly :00 records that is the records at V-60, V and V+60 min, so the window is centred. On 2017 (the test year) the mean stamp offset inside the window is 0.1 min at all three buoys, with 3 records in 97 to 99% of windows. In the 2018-2019 training years with :40 stamps, the window holds V-80, V-20 and V+40 min, a mean offset of -20 min.
- *Sign of tau.* In `specda_gen.py`, the warped EMOS mean at lead l takes its value from lead l - tau, with tau in 3 h steps and bounded to plus or minus 2 steps. Positive tau moves NOAA's signal later, which the figure script labels "NOAA early". There is one tau per issue and band, constant across all leads.

**The arithmetic.**

- Conventions: the window is centred on 2017, and stamp rounding can move a record by up to about 0.5 to 0.7 h. A pure timestamp offset of that size would show up as tau of about 0.15 to 0.25 steps, not 0.42 to 0.52 steps (1.25 to 1.57 h). So conventions alone cannot produce the learned shift.
- Smoothing: the warp uses linear interpolation between neighbouring 3 h leads. A shift of tau steps with fractional part w gives the weights (1 - w, w) on two adjacent leads. That is the strongest smoothing the warp can produce at w = 0.5, which is exactly 1.5 h. The buoy target is itself smoothed: it is a 3-hour average of three hourly records, each a 20 to 40 min average. NOAA's forecast is instantaneous. A model trained with CRPS gains from smoothing a sharp forecast toward a smoothed target. Through this module it can only smooth by also shifting, and the gain is largest near half a step. The learned shifts sit at 0.42 to 0.52 steps in every band, which fits that explanation.
- Two more signs point the same way. The shift is nearly the same at every period (1.25 to 1.57 h). Real timing errors from swell propagation would be expected to grow with distance and differ by period. It also barely varies between forecast issues (standard deviation about 0.4 to 0.7 h, against a ±6 h range it could use). A fixed processing effect fits better than an event-by-event arrival correction.
- What sets the sign is not established. It could be a small real timing bias or the stamp conventions above.

**Tests that would settle it** (they need the aligned data, which is not in the repo):

1. Replace the warp with a symmetric smoother (weights w, 1 - 2w, w over three leads, no shift) and compare CRPS with the warp model.
2. Restrict tau to whole 3 h steps.
3. Rebuild the buoy target from the single nearest record instead of the ±90 min mean and retrain.
4. Run 3 seeds. The current result is 1 seed, 15 epochs.

**Suggested wording:** "The time warp settles at about a 1.5 h shift at every period and improves CRPS by about 1%. That is half of the 3 h lead step, where linear interpolation smooths the forecast most, so it may reflect smoothing toward the averaged buoy target rather than a real timing error. We have not tested this yet."

## 2. Do the SAE features fire in the order real swells arrive?

**Yes, and the delay matches.** The long-period feature 97 peaks 15 to 18 h before the swell-height feature 36 at each buoy. Observed 21-25 s swell peaks 12 to 18 h before 14-17 s swell at the same buoys. Pooled over all three buoys, both delays are 18 h. NOAA's own forecast shows the same ordering (15 to 30 h by buoy, 18 h pooled). So the network represents long-period and mid-period swell separately, with the right delay between them, but the ordering is already present in its NOAA input. This does not show that the network learned swell propagation itself. That matches the probe result: an injected pulse keeps NOAA's timing.

**Method.** We used `results/sae/sae_2017.npz` (SAE activations `Z`, observed and NOAA band heights, 3 buoys, 348 daily issues each). For each buoy we built one continuous 3-hourly 2017 series by stitching leads 0 to 21 h of consecutive daily issues. We then took log band height and feature activation, subtracted a 7-day running mean, and found the lag of peak cross-correlation (3 h resolution). Script: `src/experiments/sae_arrival_lag.py`. Output: `results/sae/arrival_lag.json`, `figures/sae_arrival_lag.png`.

| Buoy | Feature 97 before feature 36 | Buoy 21-25 s before 14-17 s | NOAA 21-25 s before 14-17 s | Feature 97 vs buoy 21-25 s | Feature 36 vs buoy 14-17 s |
|---|---|---|---|---|---|
| 51101 NW Hawaii | 15 h (r = 0.72) | 12 h (0.37) | 15 h (0.53) | 0 h (0.77) | 3 h (0.47) |
| 46026 San Francisco | 18 h (0.67) | 18 h (0.37) | 27 h (0.29) | -3 h (0.63) | 0 h (0.46) |
| 46042 Monterey | 18 h (0.61) | 18 h (0.39) | 30 h (0.31) | -3 h (0.67) | 0 h (0.52) |
| Pooled | 18 h (0.64) | 18 h (0.35) | 18 h (0.36) | | |

Feature 97 lines up with the observed 21-25 s band within 3 h, and feature 36 lines up with the observed 14-17 s band within 3 h. Feature 255 ("long-period onset") is clear only at 51101, where it peaks 3 h before the 17-21 s band (r = 0.51). At the two California buoys its correlations are at most 0.14, so we do not lean on it.

**Caveats.** One SAE on one SpecDA seed. Only leads 0 to 21 h are used, so buoy history is part of the input. Lags are on a 3 h grid, and the cross-correlation peaks are broad (see figure).

**Suggested wording:** "A sparse autoencoder finds a long-period feature that fires about 18 h before a swell-height feature, the same delay as long-period swell arriving before mid-period swell at the buoys (2017, 3 buoys)."
