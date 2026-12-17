"""Murphy decomposition of the good-groundswell Brier score: reliability - resolution + uncertainty.

Uses the binned reliability curves already saved by x4_surf_quality (forecast probability, observed
frequency, count per bin, pooled over all leads), so it needs no raw data. Because it works from bins,
the binned Brier score differs slightly from the exact per-lead scores in surf_quality_2017.json.

  python -m src.experiments.brier_decomposition results/surf_quality_2017.json
"""
import json
import sys

import numpy as np


def decompose(reliability_bins):
    r = np.asarray(reliability_bins, float)
    p, o, n = r[:, 0], r[:, 1], r[:, 2]
    total = n.sum()
    base = (o * n).sum() / total
    rel = (n * (p - o) ** 2).sum() / total
    res = (n * (o - base) ** 2).sum() / total
    unc = base * (1 - base)
    return dict(reliability=rel, resolution=res, uncertainty=unc, brier_binned=rel - res + unc,
                n=int(total), base_rate=base)


def main(argv=None):
    path = (argv or sys.argv[1:] or ["results/surf_quality_2017.json"])[0]
    d = json.load(open(path))
    out = {m: decompose(d[m]["reliability"]) for m in ("noaa", "emos", "specda")}
    for m, v in out.items():
        print(m, {k: round(x, 4) if isinstance(x, float) else x for k, x in v.items()})
    json.dump(out, open(path.replace(".json", "_brier_decomposition.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
