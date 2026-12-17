# Generative SpecDA and transfer to CDIP buoys

## What has run

We extracted all five NOAA GEFS-Wave members issued on March 1, 2015 at 03 UTC and aligned them with buoy observations at the three NDBC and four CDIP stations. All seven share the same 25 forecast frequencies and 57 leads. Of 2,394 possible observed band heights, 2,322 were finite. The missing 72 were at station 46042.

All three heads completed forward and backward passes on that day and generated 32 samples for each lead and band. The rank histograms accounted for every finite observation and the spread–skill ratios were finite. Both station-transfer configurations also completed a training and scoring pass. These were implementation checks on a single training issue, using the ensemble mean and floored ensemble spread as temporary anchors. Forecast-skill estimates require the multi-year runs below.

## Experiment A

Each head uses the original SpecDA spectral encoder, 24-hour innovation inputs, station and lead embeddings, seasonal features, and one 32-dimensional transformer layer. Station-specific EMOS fits supply the initial location and scale. All three heads initially sample the EMOS Gaussian.

| Head | Training objective | Sampling |
| --- | --- | --- |
| Noise injection | F7 almost-fair CRPS with eight draws and alpha 0.95 | A trajectory-level latent enters conditional layer normalization. Independent Gaussian noise supplies local residual spread. |
| Flow matching | Squared conditional velocity error on straight paths from Gaussian noise to standardized observed band heights | Eight Euler steps transform Gaussian draws into conditional forecasts. |
| Conditional VAE | Masked Gaussian negative log likelihood plus an issue-level latent KL term | Draw the latent from the prior, then sample the conditional Gaussian decoder. |

Training uses AdamW, 25 epochs, batches of 32 and seeds 0, 1 and 2. Validation uses 2016, with 2012–2015 and 2018–2019 for training. The final run adds 2016 to training and scores 2017. Both splits use the reference implementation's issue-date guard. As in the reference, the earliest January training issues can use buoy history from the preceding December.

Each run reports the team's fair ensemble CRPS in metres, EMOS Gaussian CRPS, the finite-ensemble-corrected spread–skill ratio, all 33 rank counts and the number of valid observations. Results are split by station and lead bucket, with an observation-weighted pooled result. Lower CRPS is better. A calibrated ensemble should have roughly uniform ranks and a spread–skill ratio near one.

From the repository root, place each station's aligned NPZ in `data/aligned/<station>.npz` and run:

```sh
python -m src.models.specda_gen_run --split validation
```

## Experiment B

The three-source experiment fits Gaussian SpecDA on 51101, 46026 and 46042. It scores each CDIP station (51201, 46214, 46219 and 46225) with its own EMOS fit from the training years. No CDIP labels update network weights. At inference each unseen station receives the arithmetic mean of the three trained station embeddings. This measures transfer of the neural correction with local EMOS calibration.

The seven-station experiment uses target-station data in training and learns all seven embeddings. Compare its pooled NDBC CRPS with the three-source run for the same seeds and issue dates to measure whether adding CDIP helps the original stations.

```sh
python -m src.models.specda_gen_transfer --split validation
```

Once validation choices are fixed, run the same two commands with `--split test`. Each writes per-seed JSON files under `results/specda_gen_heads/`.

## Data and reports

The NDBC files and four compact CDIP energy archives are produced by `src/data/buoy_download.py` (not committed because of their size). Each CDIP archive preserves the source time stamps, frequencies, energy density and NDBC station ID. The alignment command uses the NDBC station ID to select its NOAA forecast.

| NDBC station | CDIP file |
| --- | --- |
| 51201 | `cdip_106.npz` |
| 46214 | `cdip_029.npz` |
| 46219 | `cdip_067.npz` |
| 46225 | `cdip_100.npz` |

After all three seeds finish, these commands produce the per-lead comparison tables and the pooled rank-histogram figure. Use the same split as the corresponding training run.

```sh
python -m src.models.specda_gen_report --split validation --experiment heads
python -m src.models.specda_gen_report --split validation --experiment transfer
```
