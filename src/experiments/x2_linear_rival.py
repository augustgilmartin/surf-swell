"""Strongest linear rival ("EMOS-X"): per station/band/lead Gaussian regression on a linear subset of
SpecDA's inputs: the band's own log-mean, its square and log-spread, the other five bands' log-means,
the spectral peak frequency, and the band's own latest and 24 h-mean buoy innovation. It does not see
the full 25-bin spectrum, other bands' innovations or the hour-by-hour history.
  [OUT=results/specda8_test] python -m src.experiments.x2_linear_rival TRAIN VAL A.npz B.npz ...
TRAIN and VAL are comma-separated years. Output goes to $OUT (default results/specda).
"""
import os, sys, json
import numpy as np
from src.baselines.run import year_mask
from src.experiments.x1_killtests import load, feats, fit_score

BUCKETS = {"0-23h": range(0, 8), "24-71h": range(8, 24), "72-119h": range(24, 40), "120-168h": range(40, 57)}
trY, vaY = [int(x) for x in sys.argv[1].split(",")], [int(x) for x in sys.argv[2].split(",")]
acc = {k: {b: [] for b in BUCKETS} for k in ["emos", "nl+fc_other+innov_same"]}
for path in sys.argv[3:]:
    d = load(path)
    tr, va = year_mask(d["issue"], trY), year_mask(d["issue"], vaY)
    for bk, ls in BUCKETS.items():
        for l in ls:
            for b in range(6):
                for k in acc:
                    acc[k][bk].append(fit_score(d["m"][:, l, b], d["s"][:, l, b], feats(d, l, b, k), d["obs"][:, l, b], tr, va))
out = {k: {b: float(np.nanmean(np.concatenate(v))) for b, v in r.items()} for k, r in acc.items()}
print(json.dumps(out))
json.dump(out, open(f"{os.environ.get('OUT', 'results/specda')}/linear_rival_train{sys.argv[1].replace(',','-')}_val{sys.argv[2]}.json", "w"), indent=1)
