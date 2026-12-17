"""Pick the clearest SAE features and plot each on a real 2017 swell event.

  python -m src.experiments.sae_figures --res results/sae --figdir figures
"""
from __future__ import annotations

import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PRETTY = dict(hs_obs="observed swell height", hs_noaa="NOAA swell height", period_noaa="NOAA swell period",
              period_obs="observed swell period", noaa_err="NOAA error (obs − NOAA, log)", abs_noaa_err="size of NOAA error",
              onset_long="long-period swell building (12 h rise)", mixed="mixed swell (two peaks)", lead_h="forecast lead time")


def load(res):
    z = np.load(os.path.join(res, "sae_2017.npz"), allow_pickle=True)
    pv = {k[3:]: z[k] for k in z.files if k.startswith("pv_")}
    return z, pv


def partial_corr(Z, pv, var, control="lead_h"):
    """corr(feature, var) after regressing out lead time and NOAA height (so 'big waves' alone doesn't win)."""
    v = pv[var].reshape(-1); g = np.isfinite(v)
    Xc = np.stack([np.ones(g.sum()), pv["lead_h"].reshape(-1)[g], np.log(pv["hs_noaa"].reshape(-1)[g] + .05)], 1)
    if var in ("hs_noaa", "lead_h"):
        Xc = Xc[:, :1] if var == "lead_h" else Xc[:, :2]
    r = lambda y: y - Xc @ np.linalg.lstsq(Xc, y, rcond=None)[0]
    zz = Z.reshape(-1, Z.shape[-1])[g].astype(np.float64)
    zr = zz - Xc @ np.linalg.lstsq(Xc, zz, rcond=None)[0]; vr = r(v[g])
    return (zr * vr[:, None]).sum(0) / (np.sqrt((zr ** 2).sum(0) * (vr ** 2).sum()) + 1e-9)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/sae"); ap.add_argument("--figdir", default="figures")
    a = ap.parse_args(argv)
    z, pv = load(a.res)
    Z = z["Z"].astype(np.float32)                              # (n, L, m)
    freq = z["freq"]
    vars_ = ["hs_noaa", "period_noaa", "noaa_err", "abs_noaa_err", "onset_long", "mixed", "lead_h"]
    P = {v: partial_corr(Z, pv, v) for v in vars_}
    ok = (freq > 0.002) & (freq < 0.5)
    table = {}
    used = set()
    for v in vars_:
        c = np.where(ok, P[v], 0)
        for i in np.argsort(-np.abs(c)):
            if i not in used:
                used.add(int(i)); table[v] = dict(feature=int(i), r=float(c[i]), freq=float(freq[i])); break
    print(json.dumps(table, indent=1))
    json.dump(table, open(os.path.join(a.res, "named_features.json"), "w"), indent=1)




# ---- event figures (named features found in the 2017 run; see results/sae/summary.json) ----
F_LONG, F_MID, F_NOAA_HIGH = 97, 36, 190
BLUE, ORANGE, GREY, RED = "#2f6db5", "#e08a1e", "#8a8a8a", "#c8423b"


def _style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=11)


def pick_dispersion_event(Z, sid, st):
    best, bi = -1, None
    for i in np.where(sid == st)[0]:
        a, b = Z[i, :, F_LONG], Z[i, :, F_MID]
        if a.max() > 3 and b.max() > 2 and a.argmax() + 4 < b.argmax():
            sc = min(a.max(), 2 * b.max())
            if sc > best: best, bi = sc, i
    return bi


def fig_groundswell(z, Z, out):
    sid, fc, obs = z["sid"], z["fc"], z["obs"]
    st = list(z["names"]).index("51101")
    i = pick_dispersion_event(Z, sid, st)
    if i is None:
        i = int(np.argmax(np.where(sid == st, Z[:, :, F_LONG].max(1), -1)))
    h = np.arange(57) * 3
    t0 = str(z["issue"][i])[:10]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1], hspace=0.15))
    a1.plot(h, np.sqrt(fc[i, :, 4] ** 2 + fc[i, :, 5] ** 2), color=BLUE, lw=2.5, label="17–25 s (long-period groundswell)")
    a1.plot(h, fc[i, :, 3], color=ORANGE, lw=2.5, label="14–17 s")
    a1.set_ylabel("NOAA swell height (m)", fontsize=12); a1.legend(frameon=False, fontsize=11, loc="upper left")
    a1.set_title(f"Hawaii buoy 51101, forecast issued {t0}", fontsize=13, loc="left")
    a2.plot(h, Z[i, :, F_LONG], color=BLUE, lw=2.5, label=f"feature {F_LONG}: \"groundswell\"")
    a2.plot(h, Z[i, :, F_MID], color=ORANGE, lw=2.5, label=f"feature {F_MID}: \"mid-period swell\"")
    a2.set_ylabel("SAE feature activation", fontsize=12); a2.set_xlabel("forecast hour", fontsize=12)
    a2.legend(frameon=False, fontsize=11, loc="upper right")
    for ax in (a1, a2): _style(ax)
    fig.text(0.99, -0.03, "Preliminary: 1 seed, 2017 test set", ha="right", fontsize=9, color=GREY)
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    return i


def fig_noaa_high(z, Z, out):
    sid, fc, obs = z["sid"], z["fc"], z["obs"]
    a = Z[:, :, F_NOAA_HIGH]
    gap = np.log(np.sqrt((fc ** 2).sum(-1)) + .05) - np.log(np.sqrt((np.nan_to_num(obs) ** 2).sum(-1)) + .05)
    gap[~np.isfinite(obs).all(-1)] = 0
    i = int(np.argmax((a * gap).sum(1)))
    h = np.arange(57) * 3
    hs_f = np.sqrt((fc[i] ** 2).sum(-1)); hs_o = np.sqrt((obs[i] ** 2).sum(-1))
    st = {"51101": "Hawaii 51101", "46026": "San Francisco 46026", "46042": "Monterey 46042"}[str(z["names"][sid[i]])]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1], hspace=0.15))
    a1.plot(h, hs_f, color=GREY, lw=2.5, label="NOAA forecast")
    a1.plot(h, hs_o, color="black", lw=2.5, label="what the buoy measured")
    a1.set_ylabel("swell height, 8–25 s (m)", fontsize=12); a1.legend(frameon=False, fontsize=11, loc="best")
    a1.set_title(f"{st}, forecast issued {str(z['issue'][i])[:10]}", fontsize=13, loc="left")
    a2.fill_between(h, a[i], color=RED, alpha=0.25, lw=0); a2.plot(h, a[i], color=RED, lw=2.5)
    a2.set_ylabel(f"feature {F_NOAA_HIGH}:\n\"NOAA too high\"", fontsize=12); a2.set_xlabel("forecast hour", fontsize=12)
    for ax in (a1, a2): _style(ax)
    fig.text(0.99, -0.03, "Preliminary: 1 seed, 2017 test set. The model never sees the future buoy data.", ha="right", fontsize=9, color=GREY)
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    return i


def figures(res, figdir):
    z, pv = load(res)
    Z = z["Z"].astype(np.float32)
    os.makedirs(figdir, exist_ok=True)
    i1 = fig_groundswell(z, Z, os.path.join(figdir, "sae_groundswell_feature.png"))
    i2 = fig_noaa_high(z, Z, os.path.join(figdir, "sae_noaa_too_high_feature.png"))
    print("events", z["issue"][i1], z["issue"][i2])


if __name__ == "__main__":
    main(); figures("results/sae", "figures")
