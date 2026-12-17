"""Figures for the 8 Dec slides. Reads results/ and data/aligned/; writes figures/*.png."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.baselines.run import year_mask

ALIGNED = sys.argv[1] if len(sys.argv) > 1 else "data/aligned"
PRED = sys.argv[2] if len(sys.argv) > 2 else None
STATIONS = ["51101", "46026", "46042"]
C = dict(raw="#9aa0a6", emos="#4c78a8", gauss="#f2a541", f7="#d62728", f7nh="#e88f8f", obs="#111111")
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
os.makedirs("figures", exist_ok=True)
BUCK = ["0-23h", "24-71h", "72-119h", "120-168h"]
LBL = ["0–1 d", "1–3 d", "3–5 d", "5–7 d"]

# 1. CRPS by lead
emos = {b: np.mean([np.mean([r["score"] for r in json.load(open(f"results/baselines/{s}_val.json"))
                             if r["model"] == "emos" and r["lead"] == b]) for s in STATIONS]) for b in BUCK}
f7 = json.load(open("results/f7/crps_bw0.5_s0.json"))["val_crps"]
ga = json.load(open("results/f7/gaussian_bw0.5_s0.json"))["val_crps"]
nh = json.load(open("results/f7/crps_nohist_bw0.5_s0.json"))["val_crps"]
x = np.arange(4)
fig, ax = plt.subplots(figsize=(8, 4.5))
for key, lab, vals, col in [("raw", "Raw NOAA ensemble", [f7[b]["raw"] for b in BUCK], C["raw"]),
                            ("emos", "EMOS (statistical baseline)", [emos[b] for b in BUCK], C["emos"]),
                            ("gauss", "F7, Gaussian head", [ga[b]["f7"] for b in BUCK], C["gauss"]),
                            ("f7", "F7 generator (ours)", [f7[b]["f7"] for b in BUCK], C["f7"])]:
    ax.plot(x, vals, "o-", color=col, lw=2.5 if key == "f7" else 2, label=lab)
ax.set_xticks(x, LBL); ax.set_xlabel("Forecast lead time"); ax.set_ylabel("CRPS of swell height (m)\nlower is better")
ax.set_ylim(0.07, 0.165); ax.legend(frameon=False, fontsize=11, loc="upper left", ncol=2); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig("figures/crps_by_lead.png", dpi=200); plt.close(fig)

# 2. Ablation: history
fig, ax = plt.subplots(figsize=(8, 4.5))
w = 0.27
for i, (lab, vals, col) in enumerate([("EMOS", [emos[b] for b in BUCK], C["emos"]),
                                      ("F7 without buoy history", [nh[b]["f7"] for b in BUCK], C["f7nh"]),
                                      ("F7 with 24 h buoy history", [f7[b]["f7"] for b in BUCK], C["f7"])]):
    ax.bar(x + (i - 1) * w, vals, w, color=col, label=lab)
ax.set_xticks(x, LBL); ax.set_ylabel("CRPS (m), lower is better"); ax.set_ylim(0.07, 0.135)
ax.legend(frameon=False, fontsize=11, loc="upper left"); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig("figures/ablation_history.png", dpi=200); plt.close(fig)

# 3. NOAA bias by band at lead 0 (2015-2016)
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

# 4. Example swell event: F7 samples vs NOAA members vs buoy
if PRED:
    P = np.load(PRED)
    pred, obs, fc, lead_h = P["pred"], P["obs"], P["fc"], P["lead_h"]   # pred (N, L, B, k)
    issues = np.concatenate([np.load(f"{ALIGNED}/{s}.npz")["issue"][year_mask(np.load(f"{ALIGNED}/{s}.npz")["issue"], [2016])]
                             for s in STATIONS])
    stn = np.concatenate([[s] * year_mask(np.load(f"{ALIGNED}/{s}.npz")["issue"], [2016]).sum() for s in STATIONS])
    band = 3  # 14-17 s
    # pick the issue with the largest observed long-period swell rise where F7 beats raw the most
    ok = np.isfinite(obs[:, :, band]).all(1)
    gain = np.abs(fc[:, :, :, band].mean(1) - obs[:, :, band]).mean(1) - np.abs(np.median(pred[:, :, band], -1) - obs[:, :, band]).mean(1)
    score = np.where(ok, (obs[:, :, band].max(1) - obs[:, :, band].min(1)) * (gain > 0) + 0.5 * gain, -np.inf)
    picks = np.argsort(score)[::-1][:2]
    for j, i in enumerate(picks):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        t = lead_h / 24
        for mbr in range(fc.shape[1]):
            ax.plot(t, fc[i, mbr, :, band], color=C["raw"], lw=1.2, label="NOAA runs (5)" if mbr == 0 else None)
        lo, hi = np.percentile(pred[i, :, band], [10, 90], -1)
        ax.fill_between(t, lo, hi, color=C["f7"], alpha=0.2, label="F7 10–90% range")
        ax.plot(t, np.median(pred[i, :, band], -1), color=C["f7"], lw=2.5, label="F7 median")
        ax.plot(t, obs[i, :, band], color=C["obs"], lw=2.5, label="Buoy measured")
        ax.set_xlabel("Days after forecast issued"); ax.set_ylabel("14–17 s swell height (m)")
        ax.set_title(f"Buoy {stn[i]}, forecast issued {str(issues[i])[:10]}", fontsize=13)
        ax.legend(frameon=False, fontsize=11); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(f"figures/example_event_{j + 1}.png", dpi=200); plt.close(fig)
        print("example", j + 1, stn[i], str(issues[i])[:10])
    # rank histogram for calibration
    k = pred.shape[-1]
    o = obs[..., None]
    ranks = (pred < o).sum(-1)[np.isfinite(obs)]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(ranks, bins=np.arange(k + 2) - 0.5, color=C["f7"], density=True)
    ax.axhline(1 / (k + 1), color="k", ls="--", lw=1, label="perfectly calibrated")
    ax.set_xlabel("Rank of buoy value among F7 samples"); ax.set_ylabel("Frequency"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig("figures/rank_histogram.png", dpi=200); plt.close(fig)
print("figures written")
