"""Arrival order of SAE features on 2017, from the saved activations (no retraining).

Stitches leads 0-21 h of consecutive daily issues into one 3-hourly series per buoy,
high-passes log band height and feature activation (minus a 7-day running mean), and finds
the lag of peak cross-correlation. Positive lag = the first series peaks earlier.

  python -m src.experiments.sae_arrival_lag --sae results/sae/sae_2017.npz \
      --out results/sae/arrival_lag.json
"""
from __future__ import annotations
import argparse, json
import numpy as np

BANDS = ["8-10", "10-12", "12-14", "14-17", "17-21", "21-25"]
FEATS = {"f255": 255, "f97": 97, "f36": 36}   # onset_long, period_noaa, hs_noaa (named_features.json)


def series(z, s):
    Z, obs, fc, iss, sid = z["Z"].astype(np.float32), z["obs"], z["fc"], z["issue"], z["sid"]
    rows = np.where(sid == s)[0]; rows = rows[np.argsort(iss[rows])]
    t0 = iss[rows[0]]; n = int((iss[rows[-1]] - t0) / np.timedelta64(3, "h")) + 8
    out = {k: np.full(n, np.nan) for k in list(FEATS) + [f"{p} {b}" for p in ("obs", "noaa") for b in BANDS]}
    for r in rows:
        k0 = int((iss[r] - t0) / np.timedelta64(3, "h"))
        for k, f in FEATS.items():
            out[k][k0:k0 + 8] = Z[r, :8, f]
        for j, b in enumerate(BANDS):
            out[f"obs {b}"][k0:k0 + 8] = obs[r, :8, j]; out[f"noaa {b}"][k0:k0 + 8] = fc[r, :8, j]
    return {k: (np.log(v + 0.05) if k[:3] in ("obs", "noa") else v) for k, v in out.items()}


def highpass(x, w=56):
    m = np.isfinite(x); xs = np.where(m, x, 0.0)
    c = np.convolve(xs, np.ones(w), "same"); n = np.convolve(m.astype(float), np.ones(w), "same")
    return np.where(m, x - c / np.maximum(n, 1), np.nan)


def xcorr(a, b, maxlag=16):
    cs = {}
    for L in range(-maxlag, maxlag + 1):
        x, y = (a[:len(a) - L], b[L:]) if L >= 0 else (a[-L:], b[:L])
        m = np.isfinite(x) & np.isfinite(y)
        cs[L] = float(np.corrcoef(x[m], y[m])[0, 1])
    return cs


def peak(cs):
    L = max(cs, key=cs.get); return L * 3, round(cs[L], 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sae", default="results/sae/sae_2017.npz")
    ap.add_argument("--out", default="results/sae/arrival_lag.json")
    a = ap.parse_args(argv)
    z = np.load(a.sae, allow_pickle=False)
    pairs = [("f97", "f36"), ("obs 21-25", "obs 14-17"), ("noaa 21-25", "noaa 14-17"),
             ("f97", "obs 21-25"), ("f36", "obs 14-17"), ("f255", "obs 17-21")]
    res, pool = {}, {}
    for s, name in enumerate(z["names"]):
        H = {k: highpass(v) for k, v in series(z, s).items()}
        res[str(name)] = {f"{p} vs {q}": peak(xcorr(H[p], H[q])) for p, q in pairs}
        for k, v in H.items():
            pool.setdefault(k, []).extend([v, np.full(80, np.nan)])
    P = {k: np.concatenate(v) for k, v in pool.items()}
    curves = {f"{p} vs {q}": xcorr(P[p], P[q]) for p, q in pairs[:3]}
    res["pooled"] = {k: peak(v) for k, v in curves.items()}
    json.dump({"peak_lag_h_and_r": res, "pooled_curves": {k: {str(L * 3): c for L, c in v.items()} for k, v in curves.items()}},
              open(a.out, "w"), indent=1)
    for n, r in res.items():
        print(n, {k: v for k, v in r.items()})


if __name__ == "__main__":
    main()
