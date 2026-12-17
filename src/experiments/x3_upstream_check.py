"""Graph kill test: does an upstream buoy's recent forecast error predict the downstream error?
Ridge regression of the downstream log error log(obs/ens-mean) at each (lead, band) on
base features (own-band innovations, all-band forecast state) with and without the upstream
buoy's innovations (6 bands, last + 24 h mean). Reports validation R^2 gain by lead bucket,
on issues where both buoys have data.
  python -m src.experiments.x3_upstream_check DOWN.npz UP.npz TRAIN VAL
"""
import sys
import numpy as np
from src.baselines.run import year_mask
from src.experiments.x1_killtests import load, EPS

down, up = load(sys.argv[1]), load(sys.argv[2])
tr = year_mask(down["issue"], [int(x) for x in sys.argv[3].split(",")])
va = year_mask(down["issue"], [int(x) for x in sys.argv[4].split(",")])
upX = np.concatenate([up["inn_last"], up["inn_mean"]], 1)
dnI = np.concatenate([down["inn_last"], down["inn_mean"]], 1)
have = np.isfinite(upX).all(1) & np.isfinite(dnI).all(1)
BK = {"0-23h": range(0, 8), "24-71h": range(8, 24), "72-119h": range(24, 40), "120-168h": range(40, 57)}


def r2(X, y, tr, va, lam=10.0):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xs = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.linalg.solve(Xs[tr].T @ Xs[tr] + lam * np.eye(Xs.shape[1]), Xs[tr].T @ y[tr])
    res = y[va] - Xs[va] @ w
    return 1 - (res ** 2).sum() / ((y[va] - y[va].mean()) ** 2).sum()


out = []
for bk, ls in BK.items():
    g = []
    for l in ls:
        for b in range(6):
            y = np.log(down["obs"][:, l, b] + EPS) - down["logm"][:, l, b]
            ok = np.isfinite(y) & have
            base = np.c_[dnI, down["logm"][:, l, :]]
            g.append((r2(base, y, tr & ok, va & ok), r2(np.c_[base, upX], y, tr & ok, va & ok)))
    g = np.array(g)
    out.append(f"{bk}: R2 {g[:,0].mean():.3f} -> {g[:,1].mean():.3f} ({g[:,1].mean()-g[:,0].mean():+.3f})")
print(sys.argv[1][-9:-4], "<-", sys.argv[2][-9:-4], f"train {int((tr&have).sum())} val {int((va&have).sum())} |", "; ".join(out))
