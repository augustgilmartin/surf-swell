"""Baselines on an aligned station file (src/data/align.py): the numbers every model must beat.

  raw        GEFS-Wave ensemble as issued (fair CRPS)
  climatology  per band and calendar month, from training observations (Gaussian)
  persistence  last observed band Hs before issue, carried forward (deterministic: CRPS = MAE)
  biascorr   raw ensemble shifted by the mean training error per band and lead
  emos       per band and lead: N(a + b*ens_mean, c + d*ens_var), fitted by minimising CRPS (Gneiting 2005)

Splits are by issue year with a 16-day guard at each boundary (plan §4.2), e.g.
  python -m src.baselines.run --aligned data/aligned/51201.npz --train 2015 --val 2016 --test 2017
Only --train and --val are scored unless --use-test is passed (test is touched once, milestone M6).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from src.eval.metrics import crps_ensemble, crps_gaussian, mean_valid

GUARD = np.timedelta64(16, "D")


def year_mask(issue, years):
    yrs = issue.astype("datetime64[Y]").astype(int) + 1970
    m = np.isin(yrs, years)
    # guard: drop issues within 16 days before the end of the block (leads reach into the next block)
    for y in years:
        end = np.datetime64(f"{y + 1}-01-01")
        if (y + 1) not in years:
            m &= ~((yrs == y) & (issue > end - GUARD))
    return m


def fit_emos(mu, var, y, steps=400):
    ok = np.isfinite(y) & np.isfinite(mu)
    mu, var, y = (torch.tensor(a[ok], dtype=torch.float64) for a in (mu, var, y))
    p = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)  # a, b, log c, log d
    opt = torch.optim.LBFGS([p], max_iter=steps, line_search_fn="strong_wolfe")
    nd = torch.distributions.Normal(0.0, 1.0)

    def loss():
        opt.zero_grad()
        m = p[0] + p[1] * mu
        s = torch.sqrt(torch.exp(p[2]) + torch.exp(p[3]) * var + 1e-8)
        z = (y - m) / s
        crps = s * (z * (2 * nd.cdf(z) - 1) + 2 * torch.exp(nd.log_prob(z)) - 1 / np.sqrt(np.pi))
        l = crps.mean()
        l.backward()
        return l

    opt.step(loss)
    a, b, lc, ld = p.detach().numpy()
    return a, b, np.exp(lc), np.exp(ld)


def evaluate(z, tr, ev):
    fc, obs, hist, issue = z["fc"], z["obs"], z["hist"], z["issue"]   # fc (n, m, L, B)
    ens = np.moveaxis(fc, 1, -1)                                       # (n, L, B, m)
    n, L, B, m = ens.shape
    res = {}
    res["raw"] = crps_ensemble(ens[ev], obs[ev], fair=True)

    month = issue.astype("datetime64[M]").astype(int) % 12
    clim_mu, clim_sd = np.zeros((12, B)), np.zeros((12, B))
    for k in range(12):
        sel = obs[tr & (month == k)].reshape(-1, B)
        clim_mu[k], clim_sd[k] = np.nanmean(sel, 0), np.nanstd(sel, 0)
    res["climatology"] = crps_gaussian(clim_mu[month[ev]][:, None, :], clim_sd[month[ev]][:, None, :], obs[ev])

    last = hist[:, -1, :]                                              # last obs before issue
    res["persistence"] = np.abs(last[ev][:, None, :] - obs[ev])

    bias = np.nanmean(ens[tr].mean(-1) - obs[tr], 0)                   # (L, B)
    res["biascorr"] = crps_ensemble(ens[ev] - bias[None, :, :, None], obs[ev], fair=True)

    em = np.full(obs[ev].shape, np.nan)
    mu_all, var_all = ens.mean(-1), ens.var(-1, ddof=1) if m > 1 else np.zeros(ens.shape[:-1])
    for li in range(L):
        for b in range(B):
            a_, b_, c_, d_ = fit_emos(mu_all[tr, li, b], var_all[tr, li, b], obs[tr, li, b])
            mu = a_ + b_ * mu_all[ev, li, b]
            sd = np.sqrt(c_ + d_ * var_all[ev, li, b])
            em[:, li, b] = crps_gaussian(mu, sd, obs[ev, li, b])
    res["emos"] = em
    res["_mae_raw_mean"] = np.abs(ens[ev].mean(-1) - obs[ev])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aligned", required=True)
    ap.add_argument("--train", required=True, help="years, e.g. 2015 or 2015,2016")
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", default="")
    ap.add_argument("--use-test", action="store_true")
    ap.add_argument("--out", default="results/baselines")
    a = ap.parse_args(argv)
    z = dict(np.load(a.aligned))
    yrs = lambda s: [int(x) for x in s.split(",") if x]
    tr = year_mask(z["issue"], yrs(a.train))
    ev_years = yrs(a.test) if a.use_test else yrs(a.val)
    ev = year_mask(z["issue"], ev_years)
    res = evaluate(z, tr, ev)

    lead_h, bands = z["lead_h"], z["bands_s"]
    buckets = [(0, 24), (24, 72), (72, 120), (120, 169)]
    station = os.path.basename(a.aligned)[:-4]
    split = "test" if a.use_test else "val"
    rows = []
    for name, sc in res.items():
        for lo, hi in buckets:
            lm = (lead_h >= lo) & (lead_h < hi)
            for bi, (b0, b1) in enumerate(bands):
                rows.append(dict(station=station, split=split, model=name, lead=f"{lo}-{hi - 1}h",
                                 band=f"{int(b0)}-{int(b1)}s", score=mean_valid(sc[:, lm, bi])))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{station}_{split}.json")
    json.dump(rows, open(path, "w"), indent=1)

    # compact summary: CRPS averaged over bands, by lead bucket
    print(f"{station} {split}: train issues {tr.sum()}, eval issues {ev.sum()}  (CRPS in m; persistence = MAE)")
    print("model        " + "  ".join(f"{lo:>3}-{hi - 1:<3}h" for lo, hi in buckets))
    for name, sc in res.items():
        vals = [mean_valid(sc[:, (lead_h >= lo) & (lead_h < hi)]) for lo, hi in buckets]
        print(f"{name:<12} " + "  ".join(f"{v:9.4f}" for v in vals))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
