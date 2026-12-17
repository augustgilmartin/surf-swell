"""Figures for the updated slides (7 Dec): 2017 test results, data scaling, physics loss, upstream check, surf quality."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEADS = ["0-1 d", "1-3 d", "3-5 d", "5-7 d"]
C = {"NOAA": "#d62728", "EMOS": "#7f7f7f", "Linear rival (subset of inputs)": "#9467bd", "SpecDA (ours)": "#1f77b4"}
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})

# 1. 2017 test by lead
# EMOS, linear rival and SpecDA (3-seed mean) come from the saved 2017 results; raw NOAA's 2017 CRPS
# was never saved to a results file, so its values stay typed in here.
_B = ["0-23h", "24-71h", "72-119h", "120-168h"]
_lin = json.load(open("results/specda8_test/linear_rival_train2012-2013-2014-2015-2016-2018-2019_val2017.json"))
_seeds = [json.load(open(f"results/specda8_test/val_2017_s{s}.json"))[f"full_s{s}"]["pooled"] for s in (0, 1, 2)]
vals = {"NOAA": [0.119, 0.119, 0.121, 0.131],
        "EMOS": [_lin["emos"][b] for b in _B],
        "Linear rival (subset of inputs)": [_lin["nl+fc_other+innov_same"][b] for b in _B],
        "SpecDA (ours)": [float(np.mean([s[b]["specda"] for s in _seeds])) for b in _B]}
fig, ax = plt.subplots(figsize=(8, 5))
for k, v in vals.items():
    ax.plot(LEADS, v, "o-", lw=3 if "ours" in k else 2, color=C[k], label=k)
ax.set_ylabel("Swell-height error, CRPS (m)\nlower is better"); ax.set_title("Held-out 2017, 3 buoys")
ax.set_ylim(0, 0.14); ax.legend(frameon=False); fig.tight_layout(); fig.savefig("figures/v2_crps_2017.png", dpi=200)

# 2. more data -> network beats linear
one = np.array([-20.8, -16.1, -13.1, -7.9]) - np.array([-22.1, -14.5, -11.4, -7.4])
six = np.array([-27.3, -22.1, -18.5, -12.1]) - np.array([-22.8, -16.0, -13.0, -9.2])
x = np.arange(4); fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - 0.2, one, 0.4, color="#c7c7c7", label="1 training year")
ax.bar(x + 0.2, six, 0.4, color="#1f77b4", label="6 training years")
ax.axhline(0, color="k", lw=1); ax.set_xticks(x, LEADS)
ax.set_ylabel("Network vs linear model, % CRPS\n(negative = network better)")
ax.set_title("The deep-learning edge appears with more data (2016 validation)")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig("figures/v2_data_scaling.png", dpi=200)

# 3. physics loss
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.5))
a1.bar(["SpecDA", "+ physics loss"], [0.0450, 0.0168], color=["#1f77b4", "#2ca02c"])
a1.set_title("Breaks dispersion physics\n(lower = more physical)"); a1.set_ylabel("Inconsistency along dispersion lines")
a2.plot(LEADS, [0.0590, 0.0663, 0.0746, 0.0925], "o-", lw=3, color="#1f77b4", label="SpecDA")
a2.plot(LEADS, [0.0594, 0.0670, 0.0751, 0.0928], "s--", lw=2, color="#2ca02c", label="+ physics loss")
a2.set_ylim(0, 0.11); a2.set_title("Accuracy unchanged (2017 test)"); a2.set_ylabel("CRPS (m)"); a2.legend(frameon=False)
fig.tight_layout(); fig.savefig("figures/v2_physics_loss.png", dpi=200)

# 4. upstream check
pairs = ["46006 → SF\n(46026)", "46006 → Monterey\n(46042)", "51001 → 51101\n(Hawaii)", "46042 → 46026\n(neighbours)", "51101 → 46026\n(not on path)"]
g01 = [0.028, 0.012, -0.007, 0.003, -0.016]; g13 = [0.029, 0.013, -0.007, -0.003, -0.051]
x = np.arange(len(pairs)); fig, ax = plt.subplots(figsize=(10, 4.8))
ax.bar(x - 0.2, g01, 0.4, label="0-1 day", color="#1f77b4"); ax.bar(x + 0.2, g13, 0.4, label="1-3 days", color="#aec7e8")
ax.axhline(0, color="k", lw=1); ax.set_xticks(x, pairs, fontsize=11)
ax.set_ylabel("Extra error explained (R²)"); ax.set_title("Does an upstream buoy help? Only 46006, a little")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig("figures/v2_upstream_check.png", dpi=200)

# 5. surf quality
try:
    r = json.load(open("results/surf_quality_2017.json"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8))
    for k, lab, c in [("noaa", "NOAA", C["NOAA"]), ("emos", "EMOS", C["EMOS"]), ("specda", "SpecDA (ours)", C["SpecDA (ours)"])]:
        rel = np.array(r[k]["reliability"])
        a1.plot(rel[:, 0], rel[:, 1], "o-", color=c, label=lab, lw=3 if k == "specda" else 2)
        a2.plot(LEADS, [r[k][b] for b in ["0-23h", "24-71h", "72-119h", "120-168h"]], "o-", color=c, label=lab, lw=3 if k == "specda" else 2)
    a1.plot([0, 1], [0, 1], "k:", lw=1); a1.set_xlabel("Forecast probability"); a1.set_ylabel("Observed frequency")
    a1.set_title(f"Reliability: P(groundswell ≥ {r['threshold_m']:g} m)"); a1.legend(frameon=False)
    a2.set_ylabel("Brier score (lower is better)"); a2.set_title("Good-groundswell forecast, 2017"); a2.set_ylim(0, None)
    fig.tight_layout(); fig.savefig("figures/v2_surf_quality.png", dpi=200)
except FileNotFoundError:
    print("no surf-quality results yet")
