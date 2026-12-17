# Reproducing the results

Run every command from the repository root. All runs were on CPU. `NT=<n>` sets torch's thread count (default 4). Settings come from the saved result files and logs; anything not recorded is marked *(inferred)*.

## 1. Data

```sh
# NOAA GEFS-Wave reforecast spectra at the buoys, 5 members, 2012-2019 (reads only what is needed from S3)
python -m src.data.gefs_extract --start 2012-01-01 --end 2019-12-31 --members all --out data/gefs_ens --workers 16
python -m src.data.gefs_to_1d --gefs data/gefs_ens --out data/gefs_1d
# NDBC buoy spectra
python -m src.data.buoy_download --years 2012-2019 --out data/buoy
# Pair forecasts with buoy observations: 6 swell bands (8-25 s), 57 leads (0-168 h)
for s in 51101 46026 46042 51001 46006; do
  python -m src.data.align --gefs-1d data/gefs_1d/$s.npz --buoy data/buoy/ndbc_$s.npz --station $s --out data/aligned
done
```

51001 and 46006 are gappy and used only as extra nodes in step 6. Below:

```sh
A3="data/aligned/51101.npz data/aligned/46026.npz data/aligned/46042.npz"
TR6=2012,2013,2014,2015,2018,2019        # validation on 2016
TR7=2012,2013,2014,2015,2016,2018,2019   # test on 2017
```

`specda.py`'s defaults are the reported settings (25 epochs, width 32, 1 layer, lr 1e-3, weight decay 0.1).

## 2. Feasibility tests and baselines (train 2015, validate 2016)

```sh
python -m src.experiments.f5_revision_killtest --gefs data/gefs   # control member only (--members c00), 2012-2013
for s in 51101 46026 46042; do python -m src.baselines.run --aligned data/aligned/$s.npz --train 2015 --val 2016; done
python -m src.experiments.x1_killtests $A3 data/aligned/51001.npz   # -> results/x1_killtests.json
```

## 3. F7, the first deep model (1 seed, 40 epochs)

```sh
python -m src.models.train_f7 --aligned $A3 --train 2015 --val 2016 --epochs 40   # add --head gaussian or --no-history for the ablations
```

## 4. SpecDA with one training year (validate 2016)

```sh
python -m src.models.specda --aligned $A3 --train 2015 --val 2016 --seeds 0 1 2 --variants full --tag _main
python -m src.models.specda --aligned $A3 --train 2015 --val 2016 --seeds 0 --variants no_inn no_spec --tag _abl
python -m src.experiments.x2_linear_rival 2015 2016 $A3
```

*(inferred)* The reverse run (`val_2015_rev.json`) swaps the years.

## 5. SpecDA with six training years (main result)

```sh
# Validation on 2016 (seeds 1 and 2 saved; seed 0 is missing)
python -m src.models.specda --aligned $A3 --train $TR6 --val 2016 --seeds 1 --variants full --tag _s1 --out results/specda8
python -m src.models.specda --aligned $A3 --train $TR6 --val 2016 --seeds 0 --variants no_inn --tag _noinn --out results/specda8
python -m src.models.specda --aligned $A3 --train $TR6 --val 2016 --seeds 0 --variants no_spec --tag _nospec --out results/specda8
OUT=results/specda8 python -m src.experiments.x2_linear_rival $TR6 2016 $A3

# The 2017 test, run once (about 8 minutes per seed)
for s in 0 1 2; do
  python -m src.models.specda --aligned $A3 --train $TR7 --val 2017 --seeds $s --variants full --tag _s$s --out results/specda8_test
done
OUT=results/specda8_test python -m src.experiments.x2_linear_rival $TR7 2017 $A3
```

Test runs also save predictions (`pred_full_s<seed>.npz`, not committed), which steps 8 and 9 use.

## 6. Buoy graph and physics loss (5 buoys as nodes, scored on 3)

```sh
A5="$A3 data/aligned/51001.npz data/aligned/46006.npz"
for split in "--val 2016 --train $TR6 --seeds 0" "--val 2017 --train $TR7 --seeds 0 1 2"; do
  python -m src.models.specda_graph --aligned $A5 $split --tag base5
  python -m src.models.specda_graph --aligned $A5 $split --graph --tag graph
  python -m src.models.specda_graph --aligned $A5 $split --phys 0.1 --tag phys
  python -m src.models.specda_graph --aligned $A5 $split --graph --phys 0.1 --tag graph_phys
done
python -m src.experiments.x3_upstream_check data/aligned/46026.npz data/aligned/46006.npz $TR7 2017
```

## 7. SpecDA-Gen (2017 test, 1 seed, 15 epochs)

```sh
python -m src.models.specda_gen --aligned $A3 --train $TR7 --val 2017 --tag gen_shift
python -m src.models.specda_gen --aligned $A3 --train $TR7 --val 2017 --no-shift --tag gen_noshift
```

## 8. Surf probability and interpretation

```sh
python -m src.experiments.x4_surf_quality results/specda8_test/pred_full_s0.npz 1.0   # chance of 12-25 s swell >= 1 m
python -m src.experiments.brier_decomposition
python -m src.experiments.swell_probe_train --aligned $A3 --out results/swell_probe
python -m src.experiments.swell_probe --ckpt results/swell_probe/specda_s0.pt --out results/swell_probe
python -m src.experiments.sae_specda --aligned $A3 --out results/sae
python -m src.experiments.sae_arrival_lag
```

The probe and autoencoder each train their own SpecDA (60 and 30 epochs); *(inferred)* the exact epochs of the saved runs are not recorded.

## 9. Figures

Each script writes into `figures/`, overwriting the committed PNG.

| Figure | Script |
|---|---|
| `setup_buoys_years` | `make_setup_figure.py` (needs cartopy) |
| `noaa_bias_by_band` | `make_figures.py` (needs `data/aligned/`) |
| `v2_crps_2017`, `v2_data_scaling`, `v2_surf_quality` | `make_figures_v2.py` (raw NOAA's 2017 scores are typed in) |
| `v3_example_events`, `v3_gain_heatmap` | `make_figures_v3.py results/specda8_test/pred_full_s0.npz` |
| `v4_generator` | `make_gen_figure.py` (needs step 7's predictions) |
| `probe_gefs_pulse`, `probe_buoy_early_arrival` | `make_probe_figures.py results/swell_probe/probe.npz figures` |
| `sae_groundswell_feature` | `sae_figures.py` |

All scripts are in `src/experiments/` and run as `python -m src.experiments.<name>`.
