"""Two slide figures from results/swell_probe/probe.npz (see swell_probe.py)."""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

z = np.load(sys.argv[1]); out = sys.argv[2]
L = z["lead_h"]; periods = list(z["periods"])
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})

# Figure 1: GEFS pulse at +72 h, response in the pulse's own band
show = [11.0, 15.5, 19.0, 23.0]
fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for ax, T in zip(axs, show):
    i = periods.index(T); v = z[f"A_T{T}_t72"][:, :, i]
    ax.plot(L, v[0], color="#9c9c9c", lw=2, ls="--", label="Swell added to NOAA input")
    ax.plot(L, v[1], color="#f47230", lw=2, label="EMOS (per-band calibration)")
    ax.plot(L, v[2], color="#257de0", lw=2.4, label="SpecDA output")
    ax.set_title(f"{T:g} s swell", color=TXT, fontsize=12)
    ax.set_xlim(24, 120); ax.set_xticks([24, 48, 72, 96, 120]); ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_xlabel("Forecast lead (h)")
axs[0].set_ylabel("Change in band wave height (m)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=10, ncol=3, loc="upper right", bbox_to_anchor=(1, 1.0))
fig.suptitle("A clean swell pulse injected at +72 h: the model keeps NOAA's timing at every period",
             color=TXT, fontsize=13, x=0.01, y=1.06, ha="left")
fig.text(0.01, -0.02, "Preliminary · mean over 327 quiet 2017 forecasts at 3 buoys · 1 seed · 1.5 m pulse, 12 h wide. "
         "The peak never moves, so the network does not re-time swell by period (no group-speed shift).",
         color=TXT2, fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{out}/probe_gefs_pulse.png", dpi=200, bbox_inches="tight")

# Figure 2: fake early arrival in the buoy history, GEFS unchanged
fig, ax = plt.subplots(figsize=(8, 4.2))
cols = ["#9dc8f7", "#519ced", "#2370cd", "#0f4a96"]
ax.axvspan(-9, 0, color="#f2f2f2"); ax.text(-8.5, 0.27, "fake swell\nin buoy\n(last 9 h)", color=TXT2, fontsize=9, va="top")
for T, c in zip(show, cols):
    i = periods.index(T); r = z[f"B_T{T}_g0"][:, i]
    ax.plot(L, r, color=c, lw=2.2, label=f"{T:g} s swell")
    ef = L[np.argmax(r < r[0] / np.e)]
    ax.plot([ef], [r[ef // 3]], "o", ms=7, color=c, mec="white", mew=1.5)
ax.axhline(0, color=TXT2, lw=0.8)
ax.set_xlim(-10, 96); ax.legend(frameon=False, fontsize=10, loc="upper right"); ax.set_ylim(-0.01, 0.29); ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_xlabel("Forecast lead (h)"); ax.set_ylabel("SpecDA change in that band (m)")
ax.set_title("Buoy shows swell arriving, NOAA does not: the model trusts the buoy for ~1 day",
             color=TXT, fontsize=12, loc="left")
fig.text(0.01, -0.04, "Preliminary · same 327 quiet cases · dots mark the 1/e decay: about 15–18 h for 11–15.5 s, about 24 h for 19–23 s.\n"
         "Behaves like learned data assimilation (error persistence), not like propagation: no delayed bump in shorter bands.",
         color=TXT2, fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{out}/probe_buoy_early_arrival.png", dpi=200, bbox_inches="tight")
