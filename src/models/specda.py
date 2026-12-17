"""SpecDA: learned buoy data assimilation on top of EMOS, reading the whole swell spectrum.

NOAA's GEFS-Wave assimilates no wave observations, and per-band EMOS corrects each period band
alone. SpecDA gives one network, pooled across buoys, what both lack:
  * innovations: how wrong GEFS-Wave was at this buoy over the last 24 h, per band
    (log buoy / previous-issue forecast), plus how wrong it is right now (last obs vs lead 0);
  * spectral context: the full 25-bin ensemble-mean and spread log-spectrum at every lead,
    so the bias in one band can depend on which swell systems are in the water.
It outputs per (lead, band) corrections to frozen per-station EMOS parameters (mu, log sd),
initialised at zero, so it starts as EMOS and departs only where training data justify it.

  python -m src.models.specda --aligned A.npz B.npz ... --train 2015 --val 2016 --seeds 0 1 2

Defaults (25 epochs, width 32, 1 layer, lr 1e-3, weight decay 0.1) are the settings used for every
reported result. Each batch of 32 issues is drawn from a fresh shuffle, so an epoch covers the
training set once in expectation rather than exactly once.
"""
from __future__ import annotations

import argparse, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("NT", "4")))

from src.baselines.run import year_mask
from src.models.f7_generator import gaussian_crps

EPS_HS, EPS_EF = 0.05, 1e-4
BUCKETS = [(0, 24), (24, 72), (72, 120), (120, 169)]


def fit_emos_params(m, s, y, tr, steps=200):
    """Per (lead, band) EMOS mu=a+b*m, sd=softplus(c+d*s), CRPS-fitted on rows tr. Returns (mu, sd) for all rows."""
    n, L, B = m.shape
    mu_all, sd_all = np.zeros_like(m), np.zeros_like(m)
    for l in range(L):
        for b in range(B):
            ok = tr & np.isfinite(y[:, l, b])
            T = lambda a: torch.tensor(a, dtype=torch.float64)
            mt, st, yt = T(m[ok, l, b]), T(s[ok, l, b]), T(y[ok, l, b])
            p = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float64, requires_grad=True)
            opt = torch.optim.LBFGS([p], max_iter=steps, line_search_fn="strong_wolfe")
            def cl():
                opt.zero_grad()
                sd = F.softplus(p[2] + p[3] * st) + 1e-3
                loss = gaussian_crps(p[0] + p[1] * mt, torch.log(sd), yt).mean(); loss.backward(); return loss
            opt.step(cl)
            with torch.no_grad():
                mu_all[:, l, b] = (p[0] + p[1] * T(m[:, l, b])).numpy()
                sd_all[:, l, b] = (F.softplus(p[2] + p[3] * T(s[:, l, b])) + 1e-3).numpy()
    return mu_all, sd_all


def prep_station(path, sid, train_years):
    z = np.load(path)
    fc, obs, hist, issue = z["fc"], z["obs"], z["hist"], z["issue"]
    n = len(issue)
    m, s = fc.mean(1), fc.std(1)
    prev = np.full((n, 8, fc.shape[-1]), np.nan, np.float32)
    prev[1:] = fc[:-1, :, :8].mean(1)
    gap = np.r_[np.inf, (issue[1:] - issue[:-1]).astype("timedelta64[h]").astype(float)]
    prev[gap != 24] = np.nan
    innov = np.log(hist + EPS_HS) - np.log(prev + EPS_HS)                  # (n, 8, B) past-24h errors
    now = np.log(hist[:, -1] + EPS_HS) - np.log(m[:, 0] + EPS_HS)          # (n, B) latest obs vs lead 0
    inn = np.concatenate([innov, now[:, None]], 1)                          # (n, 9, B)
    tr = year_mask(issue, train_years)
    mu_e, sd_e = fit_emos_params(m, s, obs, tr)
    ef = z["fc_ef"]
    lm = np.log(ef.mean(1) + EPS_EF); ls = np.log(ef.std(1) + EPS_EF)
    doy = (issue.astype("datetime64[D]") - issue.astype("datetime64[Y]")).astype(int) / 365.25 * 2 * np.pi
    return dict(issue=issue, obs=obs, fc=fc, mu_e=mu_e, sd_e=sd_e, spec=np.stack([lm, ls], 2).astype(np.float32),
                inn=np.nan_to_num(inn).astype(np.float32), inn_mask=np.isfinite(inn).astype(np.float32),
                sid=np.full(n, sid), doy=doy.astype(np.float32))


class SpecDA(nn.Module):
    def __init__(self, n_freq, n_lead, n_band, n_inn, n_station, d=64, layers=2, use_inn=True, use_spec=True):
        super().__init__()
        self.use_inn, self.use_spec = use_inn, use_spec
        self.spec_enc = nn.Sequential(nn.Conv1d(2, 16, 5, padding=2), nn.GELU(), nn.Conv1d(16, 16, 5, padding=2), nn.GELU())
        self.spec_proj = nn.Linear(16 * n_freq + 2 * n_band, d)
        self.inn_proj = nn.Linear(2 * n_inn * n_band, d)
        self.st_emb = nn.Embedding(n_station, d)
        self.lead_emb = nn.Parameter(torch.randn(n_lead, d) * 0.02)
        self.doy = nn.Linear(2, d)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.mixer = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(d, 2 * n_band)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        # direct per (lead, band) path for this band's own innovations (last, 24 h mean): the
        # well-known linear "error persistence" correction, so the network only has to learn the rest
        self.skip = nn.Parameter(torch.zeros(n_lead, n_band, 2, 2))

    def forward(self, spec, emos_feat, inn, inn_mask, sid, doy):
        B, L, _, Fq = spec.shape
        x = self.lead_emb[None] + self.st_emb(sid)[:, None] + self.doy(torch.stack([doy.sin(), doy.cos()], -1))[:, None]
        if self.use_spec:
            h = self.spec_enc(spec.reshape(B * L, 2, Fq)).reshape(B, L, -1)
        else:
            h = torch.zeros(B, L, self.spec_proj.in_features - emos_feat.shape[-1])
        x = x + self.spec_proj(torch.cat([h, emos_feat], -1))
        if self.use_inn:
            x = x + self.inn_proj(torch.cat([inn.flatten(1), inn_mask.flatten(1)], -1))[:, None]
        out = self.out(self.mixer(x))                                        # (B, L, 2*n_band)
        if self.use_inn:
            last = inn[:, -1]; mean = (inn[:, :-1] * inn_mask[:, :-1]).sum(1) / inn_mask[:, :-1].sum(1).clamp(min=1)
            f = torch.stack([last, mean], -1)                                # (B, n_band, 2)
            sk = torch.einsum("bnk,lnko->blno", f, self.skip)                # (B, L, n_band, 2)
            out = out + torch.cat([sk[..., 0], sk[..., 1]], -1)
        return out


def batch_tensors(d, idx):
    T = lambda a: torch.tensor(a[idx])
    emos_feat = np.concatenate([np.log(np.maximum(d["mu_e"], 0) + EPS_HS), np.log(d["sd_e"])], -1)
    return dict(spec=T(d["spec"]), emos_feat=torch.tensor(emos_feat[idx], dtype=torch.float32), inn=T(d["inn"]),
                inn_mask=T(d["inn_mask"]), sid=torch.tensor(d["sid"][idx]), doy=T(d["doy"]),
                mu_e=torch.tensor(d["mu_e"][idx], dtype=torch.float32), sd_e=torch.tensor(d["sd_e"][idx], dtype=torch.float32),
                obs=torch.tensor(d["obs"][idx], dtype=torch.float32))


def predict(model, t):
    out = model(t["spec"], t["emos_feat"], t["inn"], t["inn_mask"], t["sid"], t["doy"])
    nb = t["obs"].shape[-1]
    mu = t["mu_e"] + out[..., :nb]
    log_sd = torch.log(t["sd_e"]) + out[..., nb:]
    return mu, log_sd


def run(d, tr, va, seed, epochs=60, use_inn=True, use_spec=True, wd=1e-2, lr=1e-3, dim=64, layers=2, arch="specda"):
    torch.manual_seed(seed); np.random.seed(seed)
    n, L, B = d["obs"].shape
    if arch == "linear":                                                  # matched-input linear baseline
        from src.models.specda_linear import SpecDALinear as Model
    else:
        Model = SpecDA
    model = Model(d["spec"].shape[-1], L, B, d["inn"].shape[1], int(d["sid"].max()) + 1, d=dim, layers=layers, use_inn=use_inn, use_spec=use_spec)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tri = np.where(tr)[0]
    for ep in range(epochs):
        model.train()
        for i in range(0, len(tri), 32):
            t = batch_tensors(d, tri[np.random.permutation(len(tri))[i:i + 32]])
            mu, lsd = predict(model, t)
            ok = torch.isfinite(t["obs"])
            loss = gaussian_crps(mu, lsd, torch.nan_to_num(t["obs"]))[ok].mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        t = batch_tensors(d, np.where(va)[0])
        mu, lsd = predict(model, t)
        c = gaussian_crps(mu, lsd, torch.nan_to_num(t["obs"])).numpy()
        ce = gaussian_crps(t["mu_e"], torch.log(t["sd_e"]), torch.nan_to_num(t["obs"])).numpy()
    ok = np.isfinite(d["obs"][va])
    c[~ok] = np.nan; ce[~ok] = np.nan
    run.model = model
    return c, ce, mu.numpy(), np.exp(lsd.numpy())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", nargs="+", required=True)
    ap.add_argument("--train", default="2015"); ap.add_argument("--val", default="2016")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--variants", nargs="+", default=["full", "no_inn", "no_spec"])
    ap.add_argument("--out", default="results/specda")
    ap.add_argument("--dim", type=int, default=32); ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--wd", type=float, default=0.1); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--arch", choices=["specda", "linear"], default="specda",
                    help="linear = matched-input linear baseline (src/models/specda_linear.py)")
    a = ap.parse_args(argv)
    yrs = lambda s: [int(x) for x in s.split(",")]
    parts = [prep_station(p, i, yrs(a.train)) for i, p in enumerate(a.aligned)]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    tr, va = year_mask(d["issue"], yrs(a.train)), year_mask(d["issue"], yrs(a.val))
    names = [os.path.basename(p)[:5] for p in a.aligned]
    lead_h = np.arange(0, 169, 3)
    res = {}
    os.makedirs(a.out, exist_ok=True)
    for v in a.variants:
        for s in a.seeds:
            t0 = time.time()
            c, ce, mu, sd = run(d, tr, va, s, a.epochs, use_inn=v != "no_inn", use_spec=v != "no_spec", wd=a.wd, lr=a.lr, dim=a.dim, layers=a.layers, arch=a.arch)
            sid_va = d["sid"][va]
            row = {}
            for st_i, st in enumerate(names + ["pooled"]):
                msk = (sid_va == st_i) if st != "pooled" else np.ones(len(sid_va), bool)
                row[st] = {f"{lo}-{hi-1}h": dict(emos=float(np.nanmean(ce[msk][:, (lead_h >= lo) & (lead_h < hi)])),
                                                 specda=float(np.nanmean(c[msk][:, (lead_h >= lo) & (lead_h < hi)])))
                           for lo, hi in BUCKETS}
            res[f"{v}_s{s}"] = row
            print(a.tag, v, s, f"{time.time()-t0:.0f}s", " ".join(f"{k}:{100*(x['specda']/x['emos']-1):+.1f}%" for k, x in row["pooled"].items()), flush=True)
            if v == "full":
                torch.save(run.model.state_dict(), os.path.join(a.out, f"model_{v}_s{s}.pt"))
                np.savez_compressed(os.path.join(a.out, f"pred_{v}_s{s}.npz"), mu=mu, sd=sd, obs=d["obs"][va], sid=sid_va,
                                    issue=d["issue"][va], mu_e=d["mu_e"][va], sd_e=d["sd_e"][va], fc=d["fc"][va], names=np.array(names))
    json.dump(res, open(os.path.join(a.out, f"val_{a.val}{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
