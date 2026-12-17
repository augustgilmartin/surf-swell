# Forecasting good surf with deep learning

Sayid Achilov and August Gilmartin. Final project for CSCI 2470 (Deep Learning), Brown University, Fall 2026.

## Summary

SpecDA corrects NOAA's GEFS-Wave ensemble swell forecasts using the last 24 hours of buoy spectra. A small CNN reads the forecast spectrum at each lead, a transformer links the 57 forecast leads (0 to 168 h, every 3 h), and the network outputs corrections to a per-station EMOS Gaussian forecast for six swell-band heights (8 to 25 s). It is trained with the closed-form Gaussian CRPS. We train on 2012-2016 and 2018-2019 and test once on the held-out year 2017 at three NDBC buoys (51101 NW Hawaii, 46026 San Francisco, 46042 Monterey), with 3 seeds.

## Results (2017 test)

CRPS of band wave height, pooled over the three buoys and six bands. Lower is better. Percentages are SpecDA's change in CRPS relative to each baseline, by forecast lead. Numbers come from [docs/results/SUMMARY.md](docs/results/SUMMARY.md).

| Compared with | 0-23 h | 24-71 h | 72-119 h | 120-168 h | Seeds |
|---|---|---|---|---|---|
| Raw NOAA GEFS-Wave | -50.5% | -44.2% | -38.3% | -28.8% | 3 |
| EMOS (standard statistical correction) | -26.3% | -19.1% | -15.8% | -11.5% | 3 |
| Linear rival (linear model on a subset of SpecDA's inputs) | -4.9% | -6.9% | -6.1% | -3.6% | 3 |

| CRPS (m) | 0-23 h | 24-71 h | 72-119 h | 120-168 h |
|---|---|---|---|---|
| SpecDA | 0.0590 | 0.0664 | 0.0747 | 0.0933 |
| Linear rival | 0.0620 | 0.0714 | 0.0795 | 0.0968 |
| EMOS | 0.0800 | 0.0821 | 0.0887 | 0.1054 |

Chance of good groundswell (combined 12-25 s height of at least 1 m at the buoy), Brier score change for SpecDA, 1 seed:

| Compared with | 0-23 h | 24-71 h | 72-119 h | 120-168 h |
|---|---|---|---|---|
| NOAA (fraction of 5 ensemble members) | -51.6% | -47.5% | -43.3% | -32.0% |
| EMOS | -17.4% | -11.8% | -9.0% | -5.1% |

NOAA's ensemble over-forecasts the event: when 4 of its 5 members forecast it, it happens 40.6% of the time. A Brier decomposition (`src/experiments/brier_decomposition.py`) shows NOAA's problem is calibration, while SpecDA's gain over EMOS comes from resolution.

Other findings:

- **SpecDA-Gen** adds a learned time warp and noise injection to the same encoder. On 2017 (1 seed) it is about 1% better than SpecDA, and the time warp is worth 1.1 to 1.4% of that.
- **Negative results:** attention between buoys changed CRPS by -0.34% to +0.08% on 2017, and a dispersion physics loss made forecasts 2.7 times more physically consistent at a cost of 0.3 to 1.0% CRPS.
- **Interpretability:** a synthetic-swell probe shows SpecDA keeps NOAA's arrival timing and trusts a swell seen at the buoy for about a day. A sparse autoencoder on the transformer activations finds features that track long-period and mid-period swell, firing about 18 h apart as real swells do; NOAA's input already has that ordering, so this is not evidence of learned propagation.

## Repository layout

```
src/
  data/          GEFS-Wave extraction, buoy download, forecast/buoy alignment
  baselines/     raw NOAA, climatology, persistence, bias correction, EMOS
  eval/          proper scores (CRPS, Brier) for ensemble and Gaussian forecasts
  models/
    specda.py            main model (--arch linear: matched-input linear baseline, specda_linear.py)
    specda_gen.py        SpecDA-Gen: time warp + noise injection
    specda_graph.py      buoy graph and dispersion physics loss variant
    specda_gen_heads.py  noise, flow-matching and CVAE heads (+ _run, _transfer, _report)
    f7_generator.py      earlier ensemble-member generator (F7) and train_f7.py
  experiments/   feasibility tests, linear rival, surf-quality probability, swell probe,
                 sparse autoencoder, Brier decomposition, bootstrap CIs, and the figure scripts
scripts/         run_final_experiments.sh: follow-up experiments (needs the aligned data)
tests/           smoke tests on synthetic data (no real data needed)
results/         saved metrics (JSON, logs) for every experiment
figures/         figures used in the slides
docs/results/    per-experiment write-ups and SUMMARY.md
docs/decisions/  research-direction decision record
slides/          final presentation (PDF, PPTX, builder)
```

## Setup

```sh
pip install -r requirements.txt
```

Tested with Python 3.13 on CPU.

## Data

- Forecasts: NOAA GEFS-Wave reforecast (5 members), from the NOAA GEFS bucket on AWS Open Data.
- Observations: NDBC buoy wave spectra for 51101, 46026 and 46042, 2012-2019.

Raw and aligned data are not committed (`data/` is in `.gitignore`). [docs/REPRODUCE.md](docs/REPRODUCE.md) lists every step from download to results and figures.

## Quick check

The smoke tests build each model on synthetic tensors and run a training step, so they work without the data:

```sh
pytest tests/
```

## Reproducing results

See [docs/REPRODUCE.md](docs/REPRODUCE.md) for the full pipeline and the command behind each result and figure. Its last section covers follow-up experiments that are written and tested but not yet run: a linear baseline with exactly SpecDA's inputs, block-bootstrap confidence intervals over test days, and a control separating the time warp's smoothing from timing correction (`bash scripts/run_final_experiments.sh`).

## Results documents

- [docs/results/SUMMARY.md](docs/results/SUMMARY.md): every reported number with its source file
- [docs/results/specda-8yr.md](docs/results/specda-8yr.md): SpecDA on 2012-2019 and the 2017 test
- [docs/results/specda-round2.md](docs/results/specda-round2.md): one-year SpecDA and input tests
- [docs/results/specda-graph-phys.md](docs/results/specda-graph-phys.md): graph network and physics loss
- [docs/results/specda-gen.md](docs/results/specda-gen.md): generative heads and CDIP station transfer (implementation checks only)
- [docs/results/extra-analysis.md](docs/results/extra-analysis.md): what the learned time warp and SAE features do and do not show
- [docs/results/f7-first-runs.md](docs/results/f7-first-runs.md), [f7-killtest.md](docs/results/f7-killtest.md), [f5-killtest.md](docs/results/f5-killtest.md): earlier directions

## Slides

- Slides (final, corrected): [slides/surf_swell_final.pdf](slides/surf_swell_final.pdf)
- Slides as presented on Deep Learning Day: [slides/surf_swell_dlday_goodsurf.pdf](slides/surf_swell_dlday_goodsurf.pdf)
