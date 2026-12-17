# Round 2: what new information beats EMOS, and SpecDA (7 Dec 2026)

*Validation only (train 2015, validate 2016, plus the reverse split). Test year 2017 untouched.*

## Research round

We surveyed tangential fields (weather/hydrology/energy post-processing; seismology, data assimilation, optimal transport, neural operators). Their shared diagnosis: EMOS is hard to beat because NOAA's error is mostly a fixed bias per band and lead, which 4 parameters capture. A network only wins if it gets **information EMOS does not have**. Candidates, each kill-tested as a linear covariate added to EMOS (`src/experiments/x1_killtests.py`, `results/x1` in the log):

| New input (added to EMOS, change in CRPS vs EMOS, 3 good buoys) | Day 0 | Days 1-3 | Days 3-5 | Days 5-7 | Verdict |
|---|---|---|---|---|---|
| Nonlinear own-band amplitude (control) | -5 to -10% | -5 to -11% | -4 to -8% | -3 to -5% | baseline for the rest |
| + **Buoy innovations** (how wrong NOAA was at this buoy in the last 24 h) | -19 to -23% | -6 to -12% | -5 to -8% | -3 to -5% | **pass** |
| + **Whole-spectrum context** (the other bands' forecast) | -9 to -17% | -9 to -18% | -8 to -15% | -4 to -10% | **pass, every lead** |
| + Swell travel distance from the forecast's dispersion ridge (FTAN idea) | -7 to -12% | -7 to -12% | -5 to -10% | -4 to -6% | adds 1-2% over control: dropped |
| + Season | mixed | mixed | mixed | mixed | dropped |

Ideas not tested yet (need new data): upstream ERA5 analysis error, microseisms, directional regimes.

## SpecDA

`src/models/specda.py`. NOAA's wave model assimilates no buoy data, and EMOS corrects each band alone. SpecDA is one small network (pooled over buoys, station embedding) that reads the full 25-bin ensemble mean and spread spectrum at every lead plus the buoy innovations, and outputs corrections to frozen per-station EMOS parameters (initialised at zero, so it starts as EMOS). Transformer over leads, d=32, 1 layer, 25 epochs, about 40 s on CPU.

Fair CRPS of band Hs (m), pooled over 51101, 46026, 46042, validation 2016:

| Lead | Raw NOAA | EMOS | F7 (round 1) | Linear EMOS-X rival | **SpecDA (3 seeds)** | SpecDA vs NOAA | SpecDA vs EMOS |
|---|---|---|---|---|---|---|---|
| 0-23 h | 0.131 | 0.094 | 0.089 | **0.073** | 0.075 | -43% | -21% |
| 24-71 h | 0.132 | 0.096 | 0.090 | 0.082 | **0.081** | -39% | -16% |
| 72-119 h | 0.134 | 0.104 | 0.103 | 0.092 | **0.090** | -33% | -13% |
| 120-168 h | 0.139 | 0.118 | 0.125 | 0.109 | **0.108** | -22% | -8% |

Seeds agree within 0.5 points. Ablations (seed 0): without innovations the day-0 gain falls from -21% to -15%; without the spectrum it falls at 1-7 days from -16/-13/-8% to -11/-9/-6%. Both inputs matter.

Reverse split (train 2016, validate 2015, same settings, no tuning): SpecDA -14/-10/-9/-4% vs EMOS; linear rival -20/-11/-9/-6%.

## Honest reading

- The gain over EMOS is large, at every lead, on both year splits, and comes from the two new inputs.
- With one training year, the network only ties a carefully built linear model with the same inputs (slightly ahead at 1-5 days on 2016, behind on 2015). The DL-specific edge needs more training data. Hyperparameters were picked on 2016, so the 2016 numbers are slightly optimistic; the reverse split is the cleaner check.
- Next: more buoy-years (2012-2019 NDBC download, on a laptop), then the 2017 test once; optionally put F7's noise generator on top of SpecDA for coherent spectra.

Reproduce:
```
python -m src.models.specda --aligned data/aligned/51101.npz data/aligned/46026.npz data/aligned/46042.npz \
  --train 2015 --val 2016 --seeds 0 1 2 --variants full --epochs 25 --dim 32 --layers 1 --lr 1e-3 --wd 0.1 --tag _main
python -m src.experiments.x2_linear_rival 2015 2016 data/aligned/51101.npz data/aligned/46026.npz data/aligned/46042.npz
```
