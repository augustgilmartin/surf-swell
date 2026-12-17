# Results summary

This file collects the numbers cited in the README and the writeup. Every value below was recomputed from the saved files in `results/` unless marked otherwise. CRPS is the fair CRPS of band significant wave height (m), averaged over 6 swell bands (8-10, 10-12, 12-14, 14-17, 17-21, 21-25 s), pooled over buoys 51101 (NW Hawaii), 46026 (San Francisco) and 46042 (Monterey). Lower is better. Lead buckets are 0-23 h, 24-71 h, 72-119 h and 120-168 h. Percentages are relative changes in CRPS (negative means our model has lower error).

## Which model produced which number

- **SpecDA** (`src/models/specda.py`) is the main model. It reads NOAA's 5-member ensemble mean and spread spectrum (25 frequency bins) at every lead, plus the last 24 h of buoy innovations, and outputs corrections to frozen per-station EMOS Gaussian parameters for 6 band heights. It is a small transformer over leads (d=32, 1 layer) trained with the closed-form Gaussian CRPS. All headline CRPS numbers on the 2017 test are SpecDA, 3 seeds.
- **The chance-of-good-groundswell results** come from SpecDA's Gaussian outputs (seed 0 predictions), turned into probabilities by Monte Carlo with the bands sampled independently. They are not from the generator.
- **SpecDA-Gen** (`src/models/specda_gen.py`) adds the learned time warp and noise injection on the same encoder. It has 1 seed and 15 epochs on the 2017 test. It is about 1% better than SpecDA, and the time warp is worth about 1.1 to 1.4% over the same generator without it.
- **Note on the presentation:** the Deep Learning Day slides presented the generative time-warp model as the main model. The headline results come from SpecDA; the time warp and noise injection are a tested variant. All models predict 6 band heights, not the full 25-bin spectrum.

## Headline table

| Metric | Model | Compared with | Split | Seeds | Value | Source |
|---|---|---|---|---|---|---|
| CRPS | SpecDA | EMOS | 2017 test | 3 | -26.3 / -19.1 / -15.8 / -11.5% | `results/specda8_test/val_2017_s{0,1,2}.json` |
| CRPS | SpecDA | Linear rival (EMOS-X, a linear subset of SpecDA's inputs) | 2017 test | 3 | -4.9 / -6.9 / -6.1 / -3.6% | same, plus `results/specda8_test/linear_rival_*.json` |
| CRPS | SpecDA | Raw NOAA GEFS-Wave | 2017 test | 3 | -50.5 / -44.2 / -38.3 / -28.8% | NOAA values only hard-coded in `src/experiments/make_figures_v2.py` (0.119, 0.119, 0.121, 0.131) |
| CRPS (m) | SpecDA | n/a | 2017 test | 3 | 0.0590 / 0.0664 / 0.0747 / 0.0933 (seed range at most 0.0006) | as above |
| CRPS (m) | EMOS | n/a | 2017 test | n/a | 0.0800 / 0.0821 / 0.0887 / 0.1054 | as above |
| CRPS (m) | Linear rival | n/a | 2017 test | n/a | 0.0620 / 0.0714 / 0.0795 / 0.0968 | as above |
| Brier score, P(groundswell 12-25 s at least 1 m) | SpecDA (Gaussian, MC) | NOAA (fraction of 5 members) | 2017 test | 1 | -51.6 / -47.5 / -43.3 / -32.0% | `results/surf_quality_2017.json` |
| Same | SpecDA | EMOS | 2017 test | 1 | -17.4 / -11.8 / -9.0 / -5.1% | same |
| CRPS | SpecDA-Gen with time warp | SpecDA-Gen without | 2017 test | 1 | -1.4 / -1.3 / -1.2 / -1.1% | `results/specda_gen/gen_{shift,noshift}.json` |
| CRPS | SpecDA-Gen with time warp | SpecDA (3-seed mean) | 2017 test | 1 vs 3 | -1.2 / -1.1 / -1.5 / -1.3% | same |

Per buoy on 2017, SpecDA vs EMOS (3-seed mean): 51101 -25.8 / -15.1 / -12.3 / -8.4%; 46026 -27.3 / -22.9 / -19.2 / -14.4%; 46042 -26.0 / -19.9 / -16.4 / -11.9%.

## Experiments

**Baselines (2016 validation, train 2015).** `results/baselines/` holds raw GEFS-Wave, climatology, persistence, bias correction and EMOS for each buoy, band and lead. EMOS beats raw NOAA by 21 to 34% at 51101 and 14 to 27% at 46026 and 46042. EMOS is the strongest baseline and is what every model is compared with.

**F5 kill test (GEFS revisions).** Could a network predict how NOAA's forecast will be revised? Mean R² gain at leads of 72 h and up was -0.043 (ridge λ=0.01) and at most +0.014 for other λ, below the +0.02 threshold, so F5 was dropped. Revisions at 24 h are exactly zero, which confirms the reforecast assimilates no wave data. Source: `docs/results/f5-killtest.md`. The saved file is the markdown table only.

**F7 (first deep model, 2016 validation, train 2015, 1 seed).** This was a DeepSets-plus-transformer generator over ensemble members. The CRPS-trained generator beat EMOS by 4.6% and 5.1% at 0-71 h, tied at 72-119 h and was 7.8% worse at 5-7 days. It beat the Gaussian head at every lead. Without buoy history it was only 1 to 2% better than EMOS at short leads. Source: `results/f7/*.json`. The F7 kill test (cross-band structure) passed with a +4.7% multi-band CRPS gain (`docs/results/f7-killtest.md`, no JSON).

**Round 2 kill tests and SpecDA with 1 training year (2016 validation, train 2015, 3 seeds).** Adding buoy innovations and whole-spectrum context to EMOS as linear covariates both passed (`results/specda/x1_killtests.log`, `results/x1_killtests.json`). SpecDA was -20.8 / -16.1 / -13.1 / -7.9% vs EMOS. The linear rival was -22.1 / -14.5 / -11.4 / -7.4%. So with one year the network was 1.6% worse than the linear model at 0-23 h and 0.5 to 1.8% better at longer leads. On the reverse split (train 2016, validate 2015, seed 0) SpecDA was -14.4 / -10.3 / -8.5 / -4.3% vs EMOS and the linear rival was better at every lead (-19.9 / -10.8 / -9.0 / -5.9%). Sources: `results/specda/val_2016_main.json`, `runs_main.log`, `runs_ablation_reverse.log`, `linear_rival_*.json`.

**SpecDA with 6 training years (2016 validation, train 2012-2015 and 2018-2019).** SpecDA was -27.3 / -22.1 / -18.6 / -12.3% vs EMOS and -5.9 / -7.3 / -6.5 / -3.4% vs the linear rival. The doc says 3 seeds, but only seeds 1 and 2 are saved (`results/specda8/val_2016_s1.json`, `_s2.json`), so these are 2-seed means. Ablations with seed 0: without buoy innovations -20.4 / -21.0 / -17.8 / -11.2%, and without the spectrum encoder -26.6 / -20.1 / -16.8 / -11.9% (`results/specda8/runs.log`). So the innovations matter most at day 0, and the spectrum adds 1 to 2 points at longer leads.

**SpecDA on the 2017 test (train 2012-2016 and 2018-2019, touched once, 3 seeds).** See the headline table. SpecDA beats EMOS, the linear rival and raw NOAA at every lead out to 7 days, at every buoy. Caveat: January 2018 training issues can see up to 24 h of late-December 2017 buoy history.

**Data scaling.** Only two training sizes were tested, 1 year and 6 years. The network roughly ties the linear model with 1 year (worse at day 0 and slightly better after that on 2016, worse on the 2015 reverse split) and beats it by 3 to 7% with 6 years. `figures/v2_data_scaling.png` plots differences in percentage points from hard-coded numbers in `make_figures_v2.py`: 1 year +1.3 / -1.6 / -1.7 / -0.5 and 6 years -4.5 / -6.1 / -5.5 / -2.9. The ratio-based numbers in this paragraph are the more exact ones.

**Buoy graph network and dispersion physics loss (2017 test, 3 seeds, 5-buoy model).** Attention between buoys changed CRPS by -0.34% to +0.08% against the same 5-buoy model without it (2017, 3 seeds); on 2016 (1 seed) it was 0.4% to 1.1% worse. The physics loss cut dispersion inconsistency from 0.045 to 0.017 (2.7 times more consistent) at a cost of 0.3 to 1.0% CRPS. The upstream check shows only 46006 carries useful upstream signal (R² gain +0.028 at 0-23 h for SF, gone after about 2 days), and it is available 43% of the time. Sources: `results/specda_graph/*.json`, `test2017_runs.log`, `upstream_check.log`.

**SpecDA-Gen: time warp and noise injection (2017 test, 1 seed, 15 epochs).** With the warp CRPS was 0.0582 / 0.0657 / 0.0736 / 0.0921, and without it 0.0591 / 0.0666 / 0.0744 / 0.0931. The learned shift in `figures/v4_generator.png` is 1.25 to 1.57 h per band (NOAA early), with a standard deviation across issues of about 0.4 to 0.7 h. The prediction file the figure was made from (`results/specda_gen/pred_gen_shift.npz`) is gitignored and not in the repo. Timestamp conventions cannot produce a shift this large (see [extra-analysis.md](extra-analysis.md)). The more likely cause is smoothing: a 1.5 h shift is half of one 3 h lead step, the strongest blend of neighbouring leads the linear-interpolation warp can make, and the buoy target is a 3-hour average. Without the warp the generator ties SpecDA, so the warp is where the 1% gain comes from.

**Chance of good groundswell (2017 test, SpecDA seed 0).** The event is combined 12-25 s height of at least 1 m at the buoy. It happens 28.9% of the time. Brier scores: NOAA 0.091 / 0.091 / 0.094 / 0.109, EMOS 0.053 / 0.054 / 0.059 / 0.078 and SpecDA 0.044 / 0.048 / 0.053 / 0.074. NOAA is overconfident: when 4 of its 5 runs say yes (probability 0.8), the event happens 40.6% of the time (n=1,946), and when all 5 say yes it happens 81.2% of the time. SpecDA's reliability curve is closest to the diagonal. Source: `results/surf_quality_2017.json`.

**Brier decomposition (2017, pooled over leads, from the saved reliability bins).** Reliability (lower is better) / resolution (higher is better): NOAA 0.0207 / 0.1289, EMOS 0.0019 / 0.1440, SpecDA 0.0010 / 0.1486; uncertainty 0.2053. NOAA's problem is calibration. SpecDA's binned Brier score is 0.0055 below EMOS's, 0.0046 of it from resolution. Source: `results/surf_quality_2017_brier_decomposition.json` (`python -m src.experiments.brier_decomposition`).

**Where the gain comes from (2017, SpecDA seed 0).** `figures/v3_gain_heatmap.png` shows SpecDA vs EMOS by band and day. The 17-21 s and 21-25 s bands gain 22 to 39% at every day. The 8-14 s bands gain 5 to 23%. The prediction file it was made from is gitignored.

**Wind check (preliminary).** `figures/wind_good_surf_prelim.png` uses NDBC buoy wind in 2017 and a hand rule for OK wind (under 5 m/s, or within 60 degrees of offshore for an assumed beach). It shows onshore or strong wind spoiling 52% of good-swell times at NW Hawaii and at San Francisco, and 10% at Monterey (wind present only 38% of the year there). It also shows a wind-climatology filter cutting the good-surf Brier score from 0.135 to 0.077. No script or data file for this analysis is in the repo. Because the analysis cannot be reproduced, the writeup and final slides leave it out.

**Synthetic-swell probe (2017, SpecDA seed 0).** Probe A adds a clean swell pulse to NOAA's input at 24, 72 or 120 h. SpecDA's peak stays at NOAA's timing in every band and pulse time. Only the 21-25 s pulse moves by 3 h, which is one lead step, and the same move appears in EMOS. Probe B makes the buoy history show swell already arriving. SpecDA raises its forecast. For 9-15.5 s the response halves in 9 to 12 h and falls below 10% by 30 to 42 h. For 19-23 s the response is smaller and lasts longer (half-life 15 to 24 h). Source: `results/swell_probe/probe.npz`. Note that `*.npz` is in `.gitignore`, so this file and `results/sae/sae_2017.npz` were force-added.

**Sparse autoencoder (2017, SpecDA transformer activations).** A TopK SAE (256 features, k=8) explains 92.5% of activation variance, and all 256 features are alive. Feature 97 tracks NOAA's peak period (r=0.46) and long-period height (r=0.74 with 19 s height). Feature 36 tracks swell height (r=0.43 overall, 0.62 at 15 s). Feature 255 tracks long-period swell onset at 51101 only (r=0.51 there, at most 0.14 at the California buoys). Feature 97 peaks about 18 h before feature 36, matching the observed gap between 21-25 s and 14-17 s arrivals, but NOAA's forecast has the same ordering (see [extra-analysis.md](extra-analysis.md), `results/sae/arrival_lag.json`). Sources: `results/sae/summary.json`, `named_features.json`.

**Generative heads (noise injection, flow matching, conditional VAE) and CDIP station transfer.** Code is in `src/models/specda_gen_heads.py`, `specda_gen_run.py`, `specda_gen_transfer.py` and `specda_gen_report.py`. These were implementation checks only: forward and backward passes, sampling and scoring on a single forecast issue (1 March 2015). No multi-year or multi-seed results exist yet.

The linear rival (`src/experiments/x2_linear_rival.py`) adds these covariates to EMOS: the band's own log-mean, its square and log-spread, the other five bands' log-means, the spectral peak frequency, and the band's own latest and 24-hour-mean buoy error. It does not see the full 25-bin spectrum, other bands' buoy errors or the hour-by-hour history, so the gap to SpecDA mixes nonlinearity with extra inputs.

For the time-warp and SAE follow-up analysis see [extra-analysis.md](extra-analysis.md).
