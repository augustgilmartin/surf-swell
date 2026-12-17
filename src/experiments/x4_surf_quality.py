"""Surf-quality probability: chance of 'good groundswell' (combined Hs of the 12-25 s bands >= THR m)
at each buoy and lead, from NOAA's 5 runs (fraction of members), EMOS and SpecDA (per-band Gaussians,
Monte Carlo, bands treated as independent). Brier score and reliability on the 2017 test.
  python -m src.experiments.x4_surf_quality PRED.npz [THR]
"""
import sys, json
import numpy as np

z = np.load(sys.argv[1]); thr = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
LONG = [2, 3, 4, 5]  # 12-14, 14-17, 17-21, 21-25 s
obs = np.sqrt((z["obs"][..., LONG] ** 2).sum(-1))               # (n, L)
ok = np.isfinite(obs)
y = (obs >= thr).astype(float)
p_noaa = (np.sqrt((z["fc"][..., LONG] ** 2).sum(-1)) >= thr).mean(1)  # fc (n, M, L, B)
rng = np.random.default_rng(0)


def mc(mu, sd, k=400):
    s = mu[..., LONG][None] + sd[..., LONG][None] * rng.standard_normal((k,) + mu[..., LONG].shape)
    return (np.sqrt((np.clip(s, 0, None) ** 2).sum(-1)) >= thr).mean(0)


p_emos, p_sda = mc(z["mu_e"], z["sd_e"]), mc(z["mu"], z["sd"])
lead_h = np.arange(0, 169, 3)
BK = [(0, 24), (24, 72), (72, 120), (120, 169)]
res = {"threshold_m": thr, "base_rate": float(y[ok].mean())}
for name, p in [("noaa", p_noaa), ("emos", p_emos), ("specda", p_sda)]:
    bs = (p - y) ** 2
    res[name] = {f"{a}-{b-1}h": float(bs[:, (lead_h >= a) & (lead_h < b)][ok[:, (lead_h >= a) & (lead_h < b)]].mean()) for a, b in BK}
    # reliability: 10 bins
    pb, yb = p[ok], y[ok]; bins = np.clip((pb * 10).astype(int), 0, 9)
    res[name]["reliability"] = [[float(pb[bins == i].mean()), float(yb[bins == i].mean()), int((bins == i).sum())] for i in range(10) if (bins == i).sum() > 20]
print(json.dumps({k: v for k, v in res.items()}, indent=0)[:1500])
json.dump(res, open("results/surf_quality_2017.json", "w"), indent=1)
