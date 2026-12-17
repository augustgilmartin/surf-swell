# Reproducing the results

Every command runs from the repository root as `python -m ...`, so `src` imports resolve. All runs were on CPU. `NT=<n>` sets torch's thread count (default 4).

Settings, years and stations below come from the arguments saved inside the result JSONs and the run logs. Anything inferred rather than recorded is marked *(inferred)*.

## 0. Setup and smoke test

```sh
pip install -r requirements.txt
python -m pytest -q tests          # about 15 s on CPU, no data needed
```

`tests/test_smoke.py` builds every model on synthetic tensors and runs one forward pass, backward pass and optimizer step. It checks the CRPS code against closed forms. It also runs the data pipeline end to end on fake files: align, then `prep_station` and EMOS, then one epoch of SpecDA. It does not test forecast skill.

## 1. Data (needs internet access to NOAA, NDBC and CDIP)

The raw and processed data are not in the repository (`data/` is gitignored). Step 1 writes them to `data/buoy_2012_2019/` and `data/gefs_1d_2012_2019/merged/`; the CDIP spectra for the four transfer stations go to `data/buoy/*.npz`.

```sh
# 1a. NOAA GEFS-Wave reforecast spectra at the buoy stations, all 5 members, 2012-2019.
#     Uses HTTP range requests against the public S3 bucket and reads only the swell
#     frequencies and the first 168 h. Resumable.
python -m src.data.gefs_extract --start 2012-01-01 --end 2019-12-31 --members all --out data/gefs_ens --workers 16

# 1b. Collapse direction and keep one compact file per station
python -m src.data.gefs_to_1d --gefs data/gefs_ens --out data/gefs_1d

# 1c. Buoy spectra. NDBC by default; --source cdip for the CDIP archives
python -m src.data.buoy_download --years 2012-2019 --out data/buoy

# 1d. Pair forecasts with buoy observations in six swell bands (8-25 s), 57 leads (0-168 h every 3 h)
for s in 51101 46026 46042 51001 46006; do
  python -m src.data.align --gefs-1d data/gefs_1d/$s.npz --buoy data/buoy/ndbc_$s.npz --station $s --out data/aligned
done
```

*(inferred)* The exact `gefs_1d` file names and the `--members all` flag for the 8-year pull are not recorded. The F5 kill test used `--members c00` for 2012-2013. The aligned file format is documented at the top of `src/data/align.py`.

Main buoys: 51101 (Hawaii), 46026 (San Francisco) and 46042 (Monterey). 51001 and 46006 are gappy and are used only as extra graph nodes in step 6.

Below, `A3="data/aligned/51101.npz data/aligned/46026.npz data/aligned/46042.npz"`.
Year splits: `TR6=2012,2013,2014,2015,2018,2019` (validation 2016) and `TR7=2012,2013,2014,2015,2016,2018,2019` (test 2017).

## 2. Kill tests and baselines (train 2015, validate 2016)

```sh
python -m src.experiments.f5_revision_killtest --gefs data/gefs              # -> results/f5_killtest.md
python -m src.experiments.f7_killtest --aligned $A3 --train 2015 --val 2016  # -> results/f7_killtest.md
for s in 51101 46026 46042; do
  python -m src.baselines.run --aligned data/aligned/$s.npz --train 2015 --val 2016   # -> results/baselines/<s>_val.json
done
python -m src.experiments.x1_killtests data/aligned/51101.npz data/aligned/46026.npz data/aligned/46042.npz data/aligned/51001.npz \
  # -> results/x1_killtests.json (stdout saved as results/specda/x1_killtests.log)
```

The baselines are raw NOAA, climatology, persistence, bias correction and EMOS.

## 3. F7 generator (first deep model; train 2015, validate 2016, 1 seed, 40 epochs)

```sh
python -m src.models.train_f7 --aligned $A3 --train 2015 --val 2016 --epochs 40 --seed 0                 # results/f7/crps_bw0.5_s0.json
python -m src.models.train_f7 --aligned $A3 --train 2015 --val 2016 --epochs 40 --seed 0 --head gaussian # gaussian_bw0.5_s0.json
python -m src.models.train_f7 --aligned $A3 --train 2015 --val 2016 --epochs 40 --seed 0 --no-history    # crps_nohist_bw0.5_s0.json
```

## 4. SpecDA, one training year (round 2; validate 2016, 3 seeds)

```sh
python -m src.models.specda --aligned $A3 --train 2015 --val 2016 --seeds 0 1 2 --variants full \
  --epochs 25 --dim 32 --layers 1 --lr 1e-3 --wd 0.1 --tag _main               # results/specda/val_2016_main.json
python -m src.models.specda --aligned $A3 --train 2015 --val 2016 --seeds 0 --variants no_inn no_spec \
  --epochs 25 --dim 32 --layers 1 --lr 1e-3 --wd 0.1 --tag _abl                # val_2016_abl.json
python -m src.experiments.x2_linear_rival 2015 2016 $A3                         # results/specda/linear_rival_*.json
```

About 40-60 s per seed (`results/specda/runs_main.log`). *(inferred)* The reverse run (`_rev`, `val_2015_rev.json`) swaps the years: `--train 2016 --val 2015`.

## 5. SpecDA, 8 years of data (main result)

```sh
# 5a. Validation on 2016 (pick settings; nothing retuned from round 2)
python -m src.models.specda --aligned $A3 --train $TR6 --val 2016 --seeds 1 --variants full \
  --epochs 25 --dim 32 --layers 1 --lr 1e-3 --wd 0.1 --tag _s1 --out results/specda8   # also _s2 with --seeds 2
python -m src.models.specda --aligned $A3 --train $TR6 --val 2016 --seeds 0 --variants no_inn \
  --epochs 25 --dim 32 --layers 1 --lr 1e-3 --wd 0.1 --tag _noinn --out results/specda8
python -m src.models.specda --aligned $A3 --train $TR6 --val 2016 --seeds 0 --variants no_spec \
  --epochs 25 --dim 32 --layers 1 --lr 1e-3 --wd 0.1 --tag _nospec --out results/specda8
OUT=results/specda8 python -m src.experiments.x2_linear_rival $TR6 2016 $A3

# 5b. The 2017 test, run once, 3 seeds
for s in 0 1 2; do
  python -m src.models.specda --aligned $A3 --train $TR7 --val 2017 --seeds $s --variants full \
    --epochs 25 --dim 32 --layers 1 --lr 1e-3 --wd 0.1 --tag _s$s --out results/specda8_test
done
OUT=results/specda8_test python -m src.experiments.x2_linear_rival $TR7 2017 $A3
```

About 8 minutes per seed on CPU (`results/specda8_test/runs.log`). Each test run also writes `pred_full_s<seed>.npz` (predictions) and `model_full_s<seed>.pt` (weights). These are gitignored, and the figure scripts in step 9 need them.

Notes:
- The seed 0 validation run for 5a is not in the repository. Only `val_2016_s1.json` and `val_2016_s2.json` exist.
- `x2_linear_rival` writes to `$OUT` (default `results/specda/`). The original runs wrote to `results/specda/` and the files were moved into `results/specda8/` and `results/specda8_test/` by hand; the `OUT=` prefix above does the same thing directly.
- `specda.py`'s defaults are now the settings above (25 epochs, width 32, 1 layer, lr 1e-3, weight decay 0.1), so the explicit flags are optional. The settings are not stored inside the result JSONs; they were recorded in the original run notes.

## 6. Buoy graph network and dispersion physics loss (5 buoys as nodes, scored on 3)

```sh
A5="$A3 data/aligned/51001.npz data/aligned/46006.npz"
for split in "--val 2016 --train $TR6 --seeds 0" "--val 2017 --train $TR7 --seeds 0 1 2"; do
  python -m src.models.specda_graph --aligned $A5 $split --tag base5
  python -m src.models.specda_graph --aligned $A5 $split --graph --tag graph
  python -m src.models.specda_graph --aligned $A5 $split --phys 0.1 --tag phys
  python -m src.models.specda_graph --aligned $A5 $split --graph --phys 0.1 --tag graph_phys
done
python -m src.experiments.x3_upstream_check data/aligned/46026.npz data/aligned/46006.npz $TR7 2017   # one line per pair; results/specda_graph/upstream_check.log
```

The defaults recorded in the JSONs are 25 epochs, batch 16, d=32, 1 layer, lr 1e-3, wd 0.1 and `--phys-dist 4000`. Each run takes about 5 minutes per seed.

## 7. SpecDA-Gen: learned time warp + noise injection (2017 test, 1 seed, 15 epochs)

```sh
python -m src.models.specda_gen --aligned $A3 --train $TR7 --val 2017 --tag gen_shift
python -m src.models.specda_gen --aligned $A3 --train $TR7 --val 2017 --no-shift --tag gen_noshift
```

These write `results/specda_gen/<tag>.json` and `pred_<tag>.npz`. The `.npz` holds the samples and the learned shift and is gitignored.

August's generative heads (noise, flow matching, CVAE) and the CDIP station transfer are in `src/models/specda_gen_heads.py`, `specda_gen_run.py`, `specda_gen_transfer.py` and `specda_gen_report.py`. They expect `data/aligned/<station>.npz` for the 3 NDBC and 4 CDIP stations and write to `results/specda_gen_heads/`. Only single-issue implementation checks have been run, so there are no results files for them yet. To run them (add `--split test` once validation choices are fixed):

```sh
python -m src.models.specda_gen_run --split validation
python -m src.models.specda_gen_transfer --split validation
python -m src.models.specda_gen_report --split validation --experiment heads
python -m src.models.specda_gen_report --split validation --experiment transfer
```

## 8. Interpretation

```sh
# Chance of good groundswell (12-25 s height >= 1 m) from SpecDA seed 0 test predictions
python -m src.experiments.x4_surf_quality results/specda8_test/pred_full_s0.npz 1.0   # -> results/surf_quality_2017.json

# Synthetic-swell probe: train one SpecDA seed and keep the frozen EMOS parameters, then edit inputs
python -m src.experiments.swell_probe_train --aligned $A3 --out results/swell_probe   # -> specda_s0.pt, emos_s0.pkl
python -m src.experiments.swell_probe --prep <dir of per-station <id>.pkl> --aligned data/aligned \
  --ckpt results/swell_probe/specda_s0.pt --out results/swell_probe                      # -> results/swell_probe/probe.npz

# Sparse autoencoder on SpecDA's transformer tokens (2017)
python -m src.experiments.sae_specda --aligned $A3 --out results/sae      # defaults: --dim 32 --layers 1 --m 256 --k 8
python -m src.experiments.sae_arrival_lag --fig figures/sae_arrival_lag.png  # -> results/sae/arrival_lag.json
python -m src.experiments.sae_figures --res results/sae --figdir figures
```

*(inferred)* The SAE flags. The saved `results/sae/sae.pt` has a 32-d input and 256 features, and `summary.json` records m=256 and k=8, so the run used `--dim 32 --layers 1 --m 256 --k 8`; the script defaults now match. The SpecDA trained inside `sae_specda.py` (30 epochs, weight decay 1e-2, hard-coded) and the one in `swell_probe_train.py` (60 epochs by default) are separate instances, not the reported test models; their exact epochs for the saved runs are not recorded. **Gap:** `swell_probe.py` reads `--prep/<station>.pkl`, which holds each station's `prep_station` output. No script in the repository writes those pickles, and `swell_probe_train.py` writes only `emos_s0.pkl`. They were made in an unrecorded step.

## 9. Figures

The figure scripts read `results/` and write into `figures/`. Several take positional paths. Most have the `figures/` path written into each `savefig` call (only `make_probe_figures.py`, `sae_figures.py --figdir` and `sae_arrival_lag.py --fig` take an output location), so running one overwrites the committed PNG. To check a script without touching the committed figures, run it in a copy of the repository.

| Figure in `figures/` | Script | Inputs |
|---|---|---|
| `setup_buoys_years.png` | `src/experiments/make_setup_figure.py` (needs cartopy) | none |
| `noaa_bias_by_band.png`, `crps_by_lead.png`, `ablation_history.png`, `example_event_*.png`, `rank_histogram.png` | `src/experiments/make_figures.py [ALIGNED_DIR] [F7_PRED]` | `data/aligned/`, `results/baselines/`, `results/f7/` |
| `v2_crps_2017.png`, `v2_data_scaling.png`, `v2_physics_loss.png`, `v2_upstream_check.png`, `v2_surf_quality.png` | `src/experiments/make_figures_v2.py` | numbers typed into the script from the result files in `results/`; `v2_surf_quality` reads `results/surf_quality_2017.json` |
| `v3_example_events.png`, `v3_gain_heatmap.png`, `v3_per_buoy.png` | `src/experiments/make_figures_v3.py results/specda8_test/pred_full_s0.npz` | SpecDA test predictions (gitignored) |
| `v4_generator.png` | `src/experiments/make_gen_figure.py` | `results/specda_gen/pred_gen_shift.npz` (gitignored) |
| `probe_gefs_pulse.png`, `probe_buoy_early_arrival.png` | `src/experiments/make_probe_figures.py results/swell_probe/probe.npz figures` | `results/swell_probe/probe.npz` |
| `sae_groundswell_feature.png`, `sae_noaa_too_high_feature.png` | `src/experiments/sae_figures.py` | `results/sae/` |
| `sae_arrival_lag.png` | `src/experiments/sae_arrival_lag.py --fig figures/sae_arrival_lag.png` | `results/sae/sae_2017.npz` |

The Deep Learning Day deck (`slides/surf_swell_dlday_goodsurf.pdf`) used the figures below; the final corrected deck (`slides/build_slides_final.py`) uses the same set, with `_final` copies of `setup_buoys_years` and `v4_generator`:
- `setup_buoys_years`
- `noaa_bias_by_band`
- `v2_crps_2017`
- `v2_data_scaling`
- `v2_surf_quality`
- `v3_example_events`
- `v3_gain_heatmap`
- `v4_generator`
- `probe_gefs_pulse`
- `probe_buoy_early_arrival`
- `sae_groundswell_feature`

## What is and isn't in the repository

The repository includes the code, every scored result JSON and log listed above, the SAE weights and activations, the probe output, and the figures.

It does not include the raw or aligned data, the SpecDA and SpecDA-Gen prediction `.npz` files, or the model checkpoints. Rebuilding the `v3_*` and `v4_*` figures needs steps 1, 5b and 7 rerun first.

## Follow-up experiments (prepared, not yet run)

These experiments need the aligned data in `data/aligned/` (step 1), which was not available
when these were written. Everything is in one script, tested end to end on synthetic data
(`tests/test_final_experiments.py`):

```
bash scripts/run_final_experiments.sh        # writes results/final_extra/
```

- `specda`: SpecDA on the 2017 test, 3 seeds, keeping per-issue predictions.
- `linear`: the matched-input linear baseline (`python -m src.models.specda --arch linear`, model in
  `src/models/specda_linear.py`), same inputs, loop, loss and settings as SpecDA but linear, with no
  cross-lead mixing.
- `baselines`: raw NOAA, EMOS and the simple baselines on 2017, saved per buoy (raw NOAA's 2017 CRPS
  is currently typed into a figure script).
- `bootstrap`: moving-block bootstrap (7-day blocks, 2000 resamples) confidence intervals on the
  relative CRPS change of SpecDA against EMOS, NOAA and the linear baseline
  (`src/experiments/bootstrap_ci.py`).
- `warp`: SpecDA-Gen timing-versus-smoothing control (`--warp linear|none|whole|smooth`, 3 seeds each).
  If `smooth` matches `linear` and `whole` does not, the learned 1.5 h shift is smoothing.

Run a subset with `PARTS="specda linear bootstrap" bash scripts/run_final_experiments.sh`.
