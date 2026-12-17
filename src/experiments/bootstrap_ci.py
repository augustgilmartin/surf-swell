"""Moving-block bootstrap confidence intervals for the 2017 test-year CRPS gains.

The 3 training seeds measure optimisation noise only. This script measures how much the test-year
gains depend on which days happened to be in 2017, by resampling whole issue days in blocks of
consecutive days (swell events last several days, so single days are not independent).

Inputs are the prediction files that `python -m src.models.specda ... --val 2017` writes for the
'full' variant (pred_full_s<seed>.npz: mu, sd, obs, sid, issue, mu_e, sd_e, fc). Each file already
holds the observations, the EMOS parameters and NOAA's raw ensemble, so no aligned data are needed.

  python -m src.experiments.bootstrap_ci \
      --model specda=results/final_extra/specda/pred_full_s0.npz,results/final_extra/specda/pred_full_s1.npz,... \
      --model linear=results/final_extra/linear/pred_full_s0.npz,... \
      --out results/final_extra/bootstrap_ci.json

Scores per cell (issue, lead, band): Gaussian CRPS for EMOS and every --model (averaged over the
files given for that model, i.e. over seeds), fair ensemble CRPS for raw NOAA. Every model is scored
on the same cells (those with an observation). For each lead bucket the pooled score is the mean
over all buoys' cells, as in the headline table; the relative change of A over B is
sum(CRPS_A) / sum(CRPS_B) - 1. The bootstrap resamples issue days (all buoys of a day together) with
a moving block of --block days, --reps times, and reports the 2.5% and 97.5% percentiles.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from src.eval.metrics import crps_ensemble, crps_gaussian

BUCKETS = [(0, 24), (24, 72), (72, 120), (120, 169)]
KEYS = ("issue", "sid")


def load_model(paths):
    """Mean per-cell Gaussian CRPS over several prediction files (seeds), plus the shared fields."""
    zs = [np.load(p, allow_pickle=False) for p in paths]
    for z in zs[1:]:
        for k in KEYS:
            assert np.array_equal(z[k], zs[0][k]), f"{k} differs between {paths[0]} and another file"
    obs = zs[0]["obs"]
    crps = np.mean([crps_gaussian(z["mu"], z["sd"], obs) for z in zs], 0)
    return crps, zs[0]


def per_day_sums(scores, valid, issue, lead_h):
    """Sum of CRPS per (issue day, bucket) for each model, and the number of valid cells."""
    day = issue.astype("datetime64[D]")
    days = np.unique(day)
    idx = np.searchsorted(days, day)
    S = {m: np.zeros((len(days), len(BUCKETS))) for m in scores}
    C = np.zeros((len(days), len(BUCKETS)))
    for j, (lo, hi) in enumerate(BUCKETS):
        lm = (lead_h >= lo) & (lead_h < hi)
        v = valid[:, lm]
        np.add.at(C[:, j], idx, v.sum((1, 2)))
        for m, s in scores.items():
            np.add.at(S[m][:, j], idx, np.where(v, s[:, lm], 0).sum((1, 2)))
    return days, S, C


def block_indices(n_days, block, rng):
    starts = rng.integers(0, max(n_days - block, 0) + 1, size=int(np.ceil(n_days / block)))
    return np.concatenate([np.arange(s, min(s + block, n_days)) for s in starts])[:n_days]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True,
                    help="name=file1,file2,...  (Gaussian prediction files; repeat for each model)")
    ap.add_argument("--compare", nargs="*", default=None,
                    help="pairs a:b, default: every model vs emos and noaa, and specda:linear if both given")
    ap.add_argument("--block", type=int, default=7)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    scores, ref = {}, None
    for spec in a.model:
        name, files = spec.split("=", 1)
        scores[name], z = load_model(files.split(","))
        if ref is None:
            ref = z
        else:
            for k in KEYS:
                assert np.array_equal(z[k], ref[k]), f"{name}: {k} differs from the first model's files"
    obs = ref["obs"]
    scores["emos"] = crps_gaussian(ref["mu_e"], ref["sd_e"], obs)
    scores["noaa"] = crps_ensemble(np.moveaxis(ref["fc"], 1, -1), obs, fair=True)
    valid = np.isfinite(obs)
    for s in scores.values():
        valid &= np.isfinite(s)
    lead_h = np.arange(0, 3 * obs.shape[1], 3)

    pairs = a.compare
    if pairs is None:
        models = [m for m in scores if m not in ("emos", "noaa")]
        pairs = [f"{m}:emos" for m in models] + [f"{m}:noaa" for m in models]
        if "specda" in scores and "linear" in scores:
            pairs.append("specda:linear")
    pairs = [p.split(":") for p in pairs]

    days, S, C = per_day_sums(scores, valid, ref["issue"], lead_h)
    rng = np.random.default_rng(a.seed)
    boot = {f"{x}_vs_{y}": np.zeros((a.reps, len(BUCKETS))) for x, y in pairs}
    for r in range(a.reps):
        ix = block_indices(len(days), a.block, rng)
        for x, y in pairs:
            boot[f"{x}_vs_{y}"][r] = S[x][ix].sum(0) / S[y][ix].sum(0) - 1

    names = [f"{lo}-{hi - 1}h" for lo, hi in BUCKETS]
    res = dict(n_issues=int(len(obs)), n_days=int(len(days)), block_days=a.block, reps=a.reps, seed=a.seed,
               files={spec.split("=", 1)[0]: spec.split("=", 1)[1].split(",") for spec in a.model},
               mean_crps={m: dict(zip(names, (S[m].sum(0) / C.sum(0)).round(6).tolist())) for m in scores},
               relative_change={})
    for x, y in pairs:
        k = f"{x}_vs_{y}"
        point = S[x].sum(0) / S[y].sum(0) - 1
        lo, hi = np.percentile(boot[k], [2.5, 97.5], axis=0)
        res["relative_change"][k] = {n: dict(point=round(float(p), 5), ci95=[round(float(l), 5), round(float(h), 5)])
                                     for n, p, l, h in zip(names, point, lo, hi)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res["relative_change"].items():
        print(k, "  ".join(f"{n}: {100 * d['point']:+.1f}% [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]"
                           for n, d in v.items()))


if __name__ == "__main__":
    main()
