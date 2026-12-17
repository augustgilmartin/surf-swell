"""Extra slide figures from real SpecDA output on the 2017 test (seed 0 predictions)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

z = np.load(sys.argv[1])
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
LONG = [2, 3, 4, 5]
BANDS = ["8-10 s", "10-12 s", "12-14 s", "14-17 s", "17-21 s", "21-25 s"]
NAMES = {"51101": "51101, NW Hawaii", "46026": "46026, San Francisco", "46042": "46042, Monterey"}
rng = np.random.default_rng(0)


def series(st, l0, l1, t0, days):
    m = z["sid"] == st
    iss = z["issue"][m]; sel = (iss >= np.datetime64(t0)) & (iss < np.datetime64(t0) + np.timedelta64(days, "D"))
    idx = np.where(m)[0][sel]
    T, O, N, Q = [], [], [], []
    for i in idx:
        for l in range(l0, l1):
            T.append(z["issue"][i] + np.timedelta64(3 * l, "h"))
            O.append(np.sqrt(np.nansum(z["obs"][i, l, LONG] ** 2)) if np.isfinite(z["obs"][i, l, LONG]).all() else np.nan)
            N.append(np.sqrt((z["fc"][i, :, l, LONG] ** 2).sum(-1)))
            s = z["mu"][i, l, LONG] + z["sd"][i, l, LONG] * rng.standard_normal((300, 4))
            Q.append(np.quantile(np.sqrt((np.clip(s, 0, None) ** 2).sum(-1)), [0.1, 0.5, 0.9]))
    return np.array(T), np.array(O), np.array(N), np.array(Q)


# 1. example events: day-2 forecasts (lead 24-45 h), stitched across daily issues
fig, axes = plt.subplots(2, 1, figsize=(12, 7.5))
for ax, (st, t0) in zip(axes, [(0, "2017-01-05"), (1, "2017-01-05")]):
    T, O, N, Q = series(st, 8, 16, t0, 50)
    ax.fill_between(T, Q[:, 0], Q[:, 2], color="#1f77b4", alpha=0.25, lw=0, label="SpecDA 80% range")
    ax.plot(T, Q[:, 1], color="#1f77b4", lw=2.2, label="SpecDA")
    ax.plot(T, N.mean(1), color="#d62728", lw=1.8, label="NOAA (mean of 5 runs)")
    ax.plot(T, O, color="k", lw=1.6, label="Buoy measured")
    ax.set_title(f"{NAMES[str(z['names'][st])]}: 2-day-ahead forecast of groundswell (12-25 s)", fontsize=14)
    ax.set_ylabel("Swell height (m)")
axes[0].legend(frameon=False, ncol=4, loc="upper left", fontsize=11)
fig.tight_layout(); fig.savefig("figures/v3_example_events.png", dpi=200)

# 2. where the gain comes from: % CRPS change vs EMOS by band x lead (pooled)
def crps_g(mu, sd, y):
    zz = (y - mu) / sd
    return sd * (zz * (2 * norm.cdf(zz) - 1) + 2 * norm.pdf(zz) - 1 / np.sqrt(np.pi))
c = crps_g(z["mu"], z["sd"], z["obs"]); ce = crps_g(z["mu_e"], z["sd_e"], z["obs"])
days = [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40), (40, 48), (48, 57)]
H = np.array([[100 * (np.nanmean(c[:, a:b, k]) / np.nanmean(ce[:, a:b, k]) - 1) for (a, b) in days] for k in range(6)])
fig, ax = plt.subplots(figsize=(10, 5))
im = ax.imshow(H, cmap="Blues_r", vmin=-40, vmax=0, aspect="auto")
for i in range(6):
    for j in range(len(days)):
        ax.text(j, i, f"{H[i, j]:.0f}%", ha="center", va="center", fontsize=11, color="white" if H[i, j] < -20 else "black")
ax.set_xticks(range(len(days)), [f"day {d}" for d in range(len(days))]); ax.set_yticks(range(6), BANDS)
ax.set_xlabel("Forecast lead"); ax.set_ylabel("Swell period band")
ax.set_title("SpecDA vs EMOS: error change by period and lead (2017)")
for s in ax.spines.values(): s.set_visible(False)
fig.colorbar(im, ax=ax, label="% CRPS vs EMOS (negative = better)")
fig.tight_layout(); fig.savefig("figures/v3_gain_heatmap.png", dpi=200)

# 3. per-buoy bars (days 0-7 pooled)
from src.eval.metrics import crps_ensemble
raw = crps_ensemble(np.moveaxis(z["fc"], 1, -1), z["obs"], fair=True)
fig, ax = plt.subplots(figsize=(9, 5)); x = np.arange(3)
for k, (arr, lab, col) in enumerate([(raw, "NOAA", "#d62728"), (ce, "EMOS", "#7f7f7f"), (c, "SpecDA (ours)", "#1f77b4")]):
    v = [np.nanmean(arr[z["sid"] == s]) for s in range(3)]
    ax.bar(x + (k - 1) * 0.27, v, 0.27, color=col, label=lab)
    for xi, vi in zip(x, v):
        ax.text(xi + (k - 1) * 0.27, vi + 0.002, f"{vi:.3f}", ha="center", fontsize=10)
ax.set_xticks(x, [NAMES[str(n)] for n in z["names"]]); ax.set_ylabel("CRPS, all leads (m)")
ax.set_title("Every buoy improves (2017 test)"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("figures/v3_per_buoy.png", dpi=200)
print(np.round(H, 1))
