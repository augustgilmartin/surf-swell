# Forecasting good surf with deep learning

Sayid Achilov and August Gilmartin. Final project for CSCI 2470 (Deep Learning), Brown University, Fall 2026.

SpecDA corrects NOAA's GEFS-Wave ensemble swell forecasts using the last 24 hours of buoy data. A small CNN reads the forecast spectrum at each lead, a transformer links the 57 leads (0 to 168 h), and the network corrects a per-buoy EMOS forecast of six swell-band heights (8 to 25 s). It is trained with the Gaussian CRPS on 2012-2016 and 2018-2019 and tested once on 2017 at three NDBC buoys (51101 NW Hawaii, 46026 San Francisco, 46042 Monterey).

## Results (2017 test, 3 seeds)

Change in CRPS of band wave height for SpecDA (lower is better), pooled over buoys and bands:

| Compared with | 0-23 h | 24-71 h | 72-119 h | 120-168 h |
|---|---|---|---|---|
| Raw NOAA GEFS-Wave | -50.5% | -44.2% | -38.3% | -28.8% |
| EMOS (standard statistical correction) | -26.3% | -19.1% | -15.8% | -11.5% |
| Linear model on a subset of SpecDA's inputs | -4.9% | -6.9% | -6.1% | -3.6% |

The report covers the full results, ablations, negative results (buoy graph, physics loss) and interpretability (swell probe, sparse autoencoder). Every number comes from a file in `results/`.

## Layout

```
src/data/         GEFS-Wave extraction, buoy download, forecast/buoy alignment
src/baselines/    raw NOAA, climatology, persistence, bias correction, EMOS
src/eval/         CRPS and Brier scores
src/models/       specda.py (main model), specda_gen.py (time warp + noise injection),
                  specda_graph.py (buoy graph, physics loss), f7_generator.py (first model)
src/experiments/  feasibility tests, linear rival, surf probability, probe, autoencoder, figures
tests/            smoke tests on synthetic data
results/          saved metrics and logs for every experiment
figures/          figures used in the slides
slides/           final presentation (PDF)
```

## Running

```sh
pip install -r requirements.txt   # Python 3.13, CPU
pytest tests/                     # builds and trains each model on synthetic data, no download needed
```

The data (NOAA GEFS-Wave reforecast on AWS Open Data, NDBC buoy spectra) is not committed. [docs/REPRODUCE.md](docs/REPRODUCE.md) gives the command behind every result and figure.
