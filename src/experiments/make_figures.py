"""NOAA bias by band (slides). Reads data/aligned/; writes figures/noaa_bias_by_band.png."""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.baselines.run import year_mask

ALIGNED = sys.argv[1] if len(sys.argv) > 1 else "data/aligned"
STATIONS = ["51101", "46026", "46042"]
C = dict(raw="#9aa0a6", obs="#111111")
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
os.makedirs("figures", exist_ok=True)

# NOAA bias by band at lead 0 (2015-2016)
fc_all, ob_all = [], []
for s in STATIONS:
    z = np.load(f"{ALIGNED}/{s}.npz")
    m = year_mask(z["issue"], [2015, 2016])
    fc_all.append(z["fc"][m][:, :, 0].mean(1)); ob_all.append(z["obs"][m][:, 0])
    bands = z["bands_s"]
fc_all, ob_all = np.concatenate(fc_all), np.concatenate(ob_all)
ok = np.isfinite(ob_all).all(1)
labels = [f"{int(a)}–{int(b)} s" for a, b in bands]
fig, ax = plt.subplots(figsize=(8, 4.5))
xb = np.arange(len(labels))
ax.bar(xb - 0.2, ob_all[ok].mean(0), 0.4, color=C["obs"], label="Buoy measured")
ax.bar(xb + 0.2, fc_all[ok].mean(0), 0.4, color=C["raw"], label="NOAA forecast (lead 0)")
ax.set_xticks(xb, labels); ax.set_xlabel("Swell period band"); ax.set_ylabel("Mean wave height in band (m)")
ax.legend(frameon=False); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig("figures/noaa_bias_by_band.png", dpi=200); plt.close(fig)

print("figure written")
