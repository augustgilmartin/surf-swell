"""F7 kill test: is there cross-band structure a generator could exploit?

(i)  EMOS + ECC (members' rank order imposed on EMOS quantiles) vs EMOS + random order,
     scored with the variogram score (p = 0.5) and the energy score across the 6 bands at each lead.
(ii) Multi-band EMOS (mean uses the own band and both neighbours' ensemble means) vs per-band
     EMOS, scored with CRPS on band Hs.
KILL F7 (fall back to the base) if both relative differences are under 1%.

  python -m src.experiments.f7_killtest --aligned data/aligned/51101.npz data/aligned/46026.npz \
      --train 2015 --val 2016 --out docs/results/f7-killtest.md
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from scipy.stats import norm

from src.baselines.run import year_mask
from src.eval.metrics import crps_gaussian


def fit_emos_X(X, var, y, steps=300):
    """N(X @ w, c + d*var) by CRPS. X (n, p) includes an intercept column."""
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    X_, v_, y_ = (torch.tensor(a[ok], dtype=torch.float64) for a in (X, var, y))
    w = torch.zeros(X.shape[1] + 2, dtype=torch.float64)
    w[1] = 1.0
    w.requires_grad_(True)
    opt = torch.optim.LBFGS([w], max_iter=steps, line_search_fn="strong_wolfe")
    nd = torch.distributions.Normal(0.0, 1.0)

    def loss():
        opt.zero_grad()
        m = X_ @ w[:-2]
        s = torch.sqrt(torch.exp(w[-2]) + torch.exp(w[-1]) * v_ + 1e-8)
        z = (y_ - m) / s
        l = (s * (z * (2 * nd.cdf(z) - 1) + 2 * torch.exp(nd.log_prob(z)) - 1 / np.sqrt(np.pi))).mean()
        l.backward()
        return l

    opt.step(loss)
    w = w.detach().numpy()
    return w[:-2], np.exp(w[-2]), np.exp(w[-1])


def energy_score(ens, obs):
    """ens (n, m, d), obs (n, d)."""
    m = ens.shape[1]
    t1 = np.linalg.norm(ens - obs[:, None], axis=-1).mean(1)
    t2 = np.linalg.norm(ens[:, :, None] - ens[:, None, :], axis=-1).sum((1, 2)) / (2 * m * (m - 1))
    return t1 - t2


def variogram_score(ens, obs, p=0.5):
    d_obs = np.abs(obs[:, :, None] - obs[:, None, :]) ** p
    d_ens = (np.abs(ens[:, :, :, None] - ens[:, :, None, :]) ** p).mean(1)
    return ((d_obs - d_ens) ** 2).sum((1, 2))


def run_station(z, tr, ev, rng):
    ens = np.moveaxis(z["fc"], 1, -1)            # (n, L, B, m)
    obs = z["obs"]
    n, L, B, m = ens.shape
    mu, var = ens.mean(-1), ens.var(-1, ddof=1)
    out = dict(crps_single=[], crps_multi=[], es_ecc=[], es_rand=[], vs_ecc=[], vs_rand=[])
    q_levels = (np.arange(1, m + 1) - 0.5) / m
    for li in range(0, L, 4):                    # every 12 h to keep it quick
        loc_s = np.zeros((ev.sum(), B)); sd_s = np.zeros((ev.sum(), B))
        for b in range(B):
            X1 = np.column_stack([np.ones(n), mu[:, li, b]])
            nb = [max(b - 1, 0), min(b + 1, B - 1)]
            X3 = np.column_stack([np.ones(n), mu[:, li, b], mu[:, li, nb[0]], mu[:, li, nb[1]]])
            w1, c1, d1 = fit_emos_X(X1[tr], var[tr, li, b], obs[tr, li, b])
            w3, c3, d3 = fit_emos_X(X3[tr], var[tr, li, b], obs[tr, li, b])
            m1, s1 = X1[ev] @ w1, np.sqrt(c1 + d1 * var[ev, li, b])
            m3, s3 = X3[ev] @ w3, np.sqrt(c3 + d3 * var[ev, li, b])
            out["crps_single"].append(crps_gaussian(m1, s1, obs[ev, li, b]))
            out["crps_multi"].append(crps_gaussian(m3, s3, obs[ev, li, b]))
            loc_s[:, b], sd_s[:, b] = m1, s1
        # m quantiles per band, then reorder by the raw members' ranks (ECC) or randomly
        qs = norm.ppf(q_levels)[None, :, None] * sd_s[:, None, :] + loc_s[:, None, :]      # (ne, m, B)
        raw = ens[ev, li]                                                                    # (ne, B, m)
        ranks = raw.argsort(-1).argsort(-1)                                                  # (ne, B, m)
        ecc = np.take_along_axis(qs, np.moveaxis(ranks, 1, 2), 1)
        rnd = np.take_along_axis(qs, np.argsort(rng.random(qs.shape), 1), 1)
        o = obs[ev, li]
        ok = np.isfinite(o).all(1)
        out["es_ecc"].append(energy_score(ecc[ok], o[ok])); out["es_rand"].append(energy_score(rnd[ok], o[ok]))
        out["vs_ecc"].append(variogram_score(ecc[ok], o[ok])); out["vs_rand"].append(variogram_score(rnd[ok], o[ok]))
    return {k: float(np.nanmean(np.concatenate(v))) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", nargs="+", required=True)
    ap.add_argument("--train", default="2015")
    ap.add_argument("--val", default="2016")
    ap.add_argument("--out", default="docs/results/f7-killtest.md")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    rows = []
    for p in a.aligned:
        z = dict(np.load(p))
        tr = year_mask(z["issue"], [int(a.train)]); ev = year_mask(z["issue"], [int(a.val)])
        r = run_station(z, tr, ev, rng)
        r["station"] = os.path.basename(p)[:-4]
        rows.append(r); print(r, flush=True)
    rel = lambda x, y: (y - x) / y * 100  # % improvement of x over y
    lines = ["# F7 kill test: cross-band structure", "",
             f"Train {a.train}, validate {a.val}; leads every 12 h from 0 to 168 h; 6 swell bands (8–25 s).", "",
             "| Station | VS: ECC vs random (% better) | ES: ECC vs random (% better) | CRPS: multi-band vs per-band EMOS (% better) |",
             "|---|---|---|---|"]
    gains_vs, gains_es, gains_mb = [], [], []
    for r in rows:
        gv, ge, gm = rel(r["vs_ecc"], r["vs_rand"]), rel(r["es_ecc"], r["es_rand"]), rel(r["crps_multi"], r["crps_single"])
        gains_vs.append(gv); gains_es.append(ge); gains_mb.append(gm)
        lines.append(f"| {r['station']} | {gv:+.1f} | {ge:+.1f} | {gm:+.1f} |")
    gv, gm = np.mean(gains_vs), np.mean(gains_mb)
    verdict = "KILL (fall back to the base)" if (gv < 1 and gm < 1) else "PASS (F7 stays the target)"
    lines += ["", f"**Mean: variogram {gv:+.1f}%, energy {np.mean(gains_es):+.1f}%, multi-band CRPS {gm:+.1f}%. "
                  f"Rule: kill if both the dependence gain and the multi-band gain are under 1%. Verdict: {verdict}.**"]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
