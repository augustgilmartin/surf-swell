"""Kill tests for the round-2 ideas: which new inputs carry information EMOS lacks?

Per station, band and lead, fit Gaussian regressions by CRPS on 2015 and score 2016:
  emos        mu = a + b*ens_mean,      sd = softplus(c + d*ens_sd)            (baseline)
  +innov_same + this band's recent buoy-vs-forecast error (log ratio, last 3h and 24h mean)
  +innov_all  + recent errors in all 6 bands (forerunner / cross-band idea)
  +fc_all     + log ens-mean of all 6 bands at this lead (cross-band forecast state)
  +dist       + swell travel distance from the forecast's dispersion ridge (FTAN/swell-age idea)
  +season     + sin/cos day of year
Covariates also enter log sd. Ridge penalty on new weights.
"""
import sys, json
import numpy as np, torch
from src.baselines.run import year_mask

torch.set_num_threads(4)
EPS = 0.05
G = 9.81


def crps_gauss_t(mu, sd, y):
    z = (y - mu) / sd
    n = torch.distributions.Normal(0, 1)
    return sd * (z * (2 * n.cdf(z) - 1) + 2 * torch.exp(n.log_prob(z)) - 1 / np.sqrt(np.pi))


def ridge_distance(fc_ef, freq):
    """Distance (km) implied by the forecast's peak-frequency drift df/dt = g/(4 pi D), per issue & lead."""
    e = fc_ef.mean(1)  # (n, L, f)
    sw = (freq >= 0.04) & (freq <= 0.125)
    fp = (e[..., sw] * freq[sw]).sum(-1) / (e[..., sw].sum(-1) + 1e-9)  # energy-weighted mean freq of swell part
    n, L = fp.shape
    t = np.arange(L) * 3 * 3600.0
    slope = np.zeros_like(fp)
    for l in range(L):
        a, b = max(0, l - 4), min(L, l + 5)
        tt = t[a:b] - t[a:b].mean()
        slope[:, l] = ((fp[:, a:b] - fp[:, a:b].mean(1, keepdims=True)) * tt).sum(1) / (tt ** 2).sum()
    D = G / (4 * np.pi * np.clip(slope, 1e-9, None)) / 1000
    logD = np.log10(np.clip(D, 300, 30000))
    return np.where(slope > 2e-9, logD, np.log10(30000)), fp


def load(path):
    z = np.load(path)
    fc, obs, hist, issue = z["fc"], z["obs"], z["hist"], z["issue"]
    n, M, L, B = fc.shape
    m = fc.mean(1); s = fc.std(1)
    # previous issue's forecast for the hist window (issue-24h..-3h = prev leads 0..21h)
    prev = np.full((n, 8, B), np.nan, np.float32)
    prev[1:] = fc[:-1, :, :8].mean(1)
    gap = np.r_[np.inf, (issue[1:] - issue[:-1]).astype("timedelta64[h]").astype(float)]
    prev[gap != 24] = np.nan
    ratio = np.log(hist + EPS) - np.log(prev + EPS)  # (n, 8, B)
    inn_last = ratio[:, -1]; inn_mean = np.nanmean(ratio, 1)
    logD, fp = ridge_distance(z["fc_ef"], z["freq"])
    doy = issue.astype("datetime64[D]").astype(int) % 365.25 / 365.25 * 2 * np.pi
    return dict(issue=issue, m=m, s=s, obs=obs, inn_last=inn_last, inn_mean=inn_mean,
                logm=np.log(m + EPS), logD=logD, fp=fp, sea=np.stack([np.sin(doy), np.cos(doy)], -1))


def feats(d, l, b, kind):
    n = len(d["issue"])
    X = []
    if "innov_same" in kind or "innov_all" in kind:
        X += [d["inn_last"][:, b], d["inn_mean"][:, b]]
    if "innov_all" in kind:
        X += [d["inn_last"][:, k] for k in range(6) if k != b] + [d["inn_mean"][:, k] for k in range(6) if k != b]
    if "nl" in kind:  # control: nonlinear own-band amplitude correction
        X += [d["logm"][:, l, b], d["logm"][:, l, b] ** 2, np.log(d["s"][:, l, b] + EPS)]
    if "fc_other" in kind:
        X += [d["logm"][:, l, k] for k in range(6) if k != b] + [d["fp"][:, l]]
    if "dist" in kind:
        X += [d["logD"][:, l], d["logD"][:, l] * d["logm"][:, l, b]]
    if "season" in kind:
        X += [d["sea"][:, 0], d["sea"][:, 1]]
    return np.stack(X, -1) if X else np.zeros((n, 0))


def fit_score(m, s, X, y, tr, va, lam=1e-2, steps=300):
    ok_tr = tr & np.isfinite(y) & np.isfinite(X).all(1)
    ok_va = va & np.isfinite(y)
    Xf = np.nan_to_num(X)
    mu_, sd_ = Xf[ok_tr].mean(0) if X.shape[1] else 0, Xf[ok_tr].std(0) + 1e-6 if X.shape[1] else 1
    Xn = (Xf - mu_) / sd_
    T = lambda a: torch.tensor(a, dtype=torch.float64)
    m_t, s_t, X_t, y_t = T(m), T(s), T(Xn), T(np.nan_to_num(y))
    k = X.shape[1]
    p = torch.zeros(4 + 2 * k, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        p[1] = 1.0; p[2] = 0.0; p[3] = 1.0
    opt = torch.optim.LBFGS([p], max_iter=steps, line_search_fn="strong_wolfe")
    idx = torch.tensor(np.where(ok_tr)[0])

    def pred(i):
        mu = p[0] + p[1] * m_t[i] + (X_t[i] @ p[4:4 + k] if k else 0)
        sd = torch.nn.functional.softplus(p[2] + p[3] * s_t[i] + (X_t[i] @ p[4 + k:] if k else 0)) + 1e-3
        return mu, sd

    def closure():
        opt.zero_grad()
        mu, sd = pred(idx)
        loss = crps_gauss_t(mu, sd, y_t[idx]).mean() + lam * (p[4:] ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        mu, sd = pred(torch.tensor(np.where(ok_va)[0]))
        return crps_gauss_t(mu, sd, y_t[torch.tensor(np.where(ok_va)[0])]).numpy()


KINDS = ["emos", "nl", "nl+season", "nl+dist", "nl+fc_other", "nl+innov_same", "nl+innov_all", "nl+fc_other+innov_same", "nl+fc_other+dist+innov_all+season"]
BUCKETS = {"0-23h": range(0, 8), "24-71h": range(8, 24), "72-119h": range(24, 40), "120-168h": range(40, 57)}

if __name__ == "__main__":
    out = {}
    for path in sys.argv[1:]:
        st = path.split("/")[-1][:5]
        d = load(path)
        tr, va = year_mask(d["issue"], [2015]), year_mask(d["issue"], [2016])
        res = {k: {bk: [] for bk in BUCKETS} for k in KINDS}
        for bk, ls in BUCKETS.items():
            for l in list(ls)[::2]:  # every 6 h to save time
                for b in range(6):
                    y = d["obs"][:, l, b]
                    for kind in KINDS:
                        X = feats(d, l, b, kind)
                        res[kind][bk].append(fit_score(d["m"][:, l, b], d["s"][:, l, b], X, y, tr, va))
        out[st] = {k: {bk: float(np.nanmean(np.concatenate(v))) for bk, v in r.items()} for k, r in res.items()}
        print(st, json.dumps(out[st]), flush=True)
    json.dump(out, open("results/x1_killtests.json", "w"), indent=1)
