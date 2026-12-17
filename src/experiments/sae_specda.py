"""Sparse autoencoder on SpecDA's transformer activations (2017 test set).

1. Train SpecDA (full variant, 1 seed) on 2012-2016 + 2018-2019, keep the 2017 rows.
2. Record the transformer output (one 32-d token per issue x lead) on 2017.
3. Train a TopK SAE (256 features, 8x overcomplete, k=8) on those tokens.
4. Correlate every SAE feature with physical variables and save a table + the activations.

  python -m src.experiments.sae_specda --aligned /tmp/aligned/*.npz --out results/sae

Defaults match the saved run in results/sae (summary.json records m=256, k=8; sae.pt has 32-d input).
The SpecDA trained here is a separate instance from the reported 2017 test models.
"""
from __future__ import annotations

import argparse, json, os, time
import numpy as np
import torch, torch.nn as nn

from src.baselines.run import year_mask
from src.models.specda import prep_station, SpecDA, batch_tensors, predict, EPS_HS
from src.models.f7_generator import gaussian_crps

BAND_T = np.array([9, 11, 13, 15.5, 19, 23.0])  # band centre periods (s)


def train_specda(d, tr, seed=0, epochs=30, dim=64, layers=2):
    torch.manual_seed(seed); np.random.seed(seed)
    n, L, B = d["obs"].shape
    model = SpecDA(d["spec"].shape[-1], L, B, d["inn"].shape[1], int(d["sid"].max()) + 1, d=dim, layers=layers)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tri = np.where(tr)[0]
    for ep in range(epochs):
        model.train(); t0 = time.time(); tot = 0
        perm = tri[np.random.permutation(len(tri))]
        for i in range(0, len(perm), 64):
            t = batch_tensors(d, perm[i:i + 64])
            mu, lsd = predict(model, t)
            ok = torch.isfinite(t["obs"])
            loss = gaussian_crps(mu, lsd, torch.nan_to_num(t["obs"]))[ok].mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item()
        sched.step()
        print(f"specda ep{ep} loss {tot / (len(perm) / 64):.4f} {time.time() - t0:.0f}s", flush=True)
    return model.eval()


class TopKSAE(nn.Module):
    def __init__(self, d, m, k):
        super().__init__()
        self.k = k
        self.enc = nn.Linear(d, m)
        self.dec = nn.Linear(m, d, bias=False)
        self.b_dec = nn.Parameter(torch.zeros(d))
        with torch.no_grad():
            w = torch.randn(d, m); w /= w.norm(dim=0, keepdim=True)
            self.dec.weight.copy_(w); self.enc.weight.copy_(w.T); self.enc.bias.zero_()

    def encode(self, x):
        z = torch.relu(self.enc(x - self.b_dec))
        v, i = z.topk(self.k, -1)
        return torch.zeros_like(z).scatter_(-1, i, v)

    def forward(self, x):
        z = self.encode(x)
        return self.dec(z) + self.b_dec, z


def train_sae(X, m=512, k=16, steps=6000, bs=1024, seed=0):
    torch.manual_seed(seed)
    sae = TopKSAE(X.shape[1], m, k)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    Xt = torch.tensor(X)
    last_fire = torch.zeros(m)
    for s in range(steps):
        x = Xt[torch.randint(0, len(Xt), (bs,))]
        xh, z = sae(x)
        loss = ((xh - x) ** 2).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            sae.dec.weight /= sae.dec.weight.norm(dim=0, keepdim=True)
            last_fire += 1; last_fire[(z > 0).any(0)] = 0
        if s % 1000 == 0:
            print(f"sae step {s} mse {loss.item():.4f}", flush=True)
    with torch.no_grad():
        xh, z = sae(Xt)
        fve = 1 - ((xh - Xt) ** 2).sum() / ((Xt - Xt.mean(0)) ** 2).sum()
    return sae, z.numpy(), float(fve)


def physical_vars(d, va):
    obs, fc = d["obs"][va], d["fc"][va].mean(1)           # (n, L, B)
    hs_o = np.sqrt(np.nansum(obs ** 2, -1))                   # total swell Hs, obs
    hs_f = np.sqrt(np.nansum(fc ** 2, -1))
    w = fc ** 2
    tp_f = (w * BAND_T).sum(-1) / np.maximum(w.sum(-1), 1e-6)  # energy-weighted period, NOAA forecast
    wo = np.nan_to_num(obs) ** 2
    tp_o = (wo * BAND_T).sum(-1) / np.maximum(wo.sum(-1), 1e-6)
    err = np.log(hs_o + EPS_HS) - np.log(hs_f + EPS_HS)      # >0: NOAA too low
    long_f = np.sqrt((fc[..., 3:] ** 2).sum(-1))              # >=14 s energy in the forecast
    onset = np.full_like(long_f, np.nan)
    onset[:, 4:] = np.log(long_f[:, 4:] + EPS_HS) - np.log(long_f[:, :-4] + EPS_HS)   # 12 h rise
    # mixed swell: two separated band peaks each carrying >25% of the largest band
    rel = fc / np.maximum(fc.max(-1, keepdims=True), 1e-6)
    pk = (rel[..., 1:-1] > rel[..., :-2]) & (rel[..., 1:-1] >= rel[..., 2:]) & (rel[..., 1:-1] > 0.25)
    pk = np.concatenate([(rel[..., :1] > rel[..., 1:2]) & (rel[..., :1] > .25), pk, (rel[..., -1:] > rel[..., -2:-1]) & (rel[..., -1:] > .25)], -1)
    mixed = (pk.sum(-1) >= 2).astype(float)
    lead = np.broadcast_to(np.arange(obs.shape[1])[None] * 3.0, hs_o.shape)
    out = dict(hs_obs=hs_o, hs_noaa=hs_f, period_noaa=tp_f, period_obs=tp_o, noaa_err=err, abs_noaa_err=np.abs(err),
               onset_long=onset, mixed=mixed, lead_h=lead)
    for b, T in enumerate(BAND_T):
        out[f"hs_noaa_{int(T)}s"] = fc[..., b]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", nargs="+", required=True)
    ap.add_argument("--out", default="results/sae")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--ckpt", default=None, help="trained SpecDA weights (else train one)")
    ap.add_argument("--dim", type=int, default=32); ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--m", type=int, default=256); ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    train_years = [2012, 2013, 2014, 2015, 2016, 2018, 2019]
    parts = [prep_station(p, i, train_years) for i, p in enumerate(a.aligned)]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    tr, va = year_mask(d["issue"], train_years), year_mask(d["issue"], [2017])
    names = [os.path.basename(p)[:5] for p in a.aligned]
    ck = a.ckpt or os.path.join(a.out, "specda_s0.pt")
    if os.path.exists(ck):
        n, L, B = d["obs"].shape
        model = SpecDA(d["spec"].shape[-1], L, B, d["inn"].shape[1], len(names), d=a.dim, layers=a.layers)
        model.load_state_dict(torch.load(ck)); model.eval()
    else:
        model = train_specda(d, tr, epochs=a.epochs); torch.save(model.state_dict(), ck)
    acts = []
    h = model.mixer.register_forward_hook(lambda m, i, o: acts.append(o.detach()))
    with torch.no_grad():
        t = batch_tensors(d, np.where(va)[0]); mu, lsd = predict(model, t)
        c = gaussian_crps(mu, lsd, torch.nan_to_num(t["obs"])).numpy()
        ce = gaussian_crps(t["mu_e"], torch.log(t["sd_e"]), torch.nan_to_num(t["obs"])).numpy()
    h.remove()
    ok = np.isfinite(d["obs"][va])
    print(f"2017 CRPS specda {c[ok].mean():.4f} emos {ce[ok].mean():.4f} ({100 * (c[ok].mean() / ce[ok].mean() - 1):+.1f}%)")
    A = acts[0].numpy()                                        # (n, L, d)
    n, L, D = A.shape
    X = A.reshape(-1, D)
    mean, scale = X.mean(0), X.std()
    Xn = ((X - mean) / scale).astype(np.float32)
    sae, Z, fve = train_sae(Xn, a.m, a.k)
    alive = (Z > 0).any(0)
    print(f"SAE: {a.m} latents, k={a.k}, FVE {fve:.3f}, alive {alive.sum()}")
    pv = physical_vars(d, va)
    Zf = Z
    # correlation of each feature with each variable (Pearson on rows where variable finite)
    corr = {}
    for k, v in pv.items():
        vv = v.reshape(-1); good = np.isfinite(vv)
        zz = Zf[good]; x = vv[good]
        zc = zz - zz.mean(0); xc = x - x.mean()
        corr[k] = (zc * xc[:, None]).sum(0) / (np.sqrt((zc ** 2).sum(0) * (xc ** 2).sum()) + 1e-9)
    names_v = list(corr)
    C = np.stack([corr[k] for k in names_v], 1)               # (m, n_var)
    freq = (Z > 0).mean(0)
    np.savez_compressed(os.path.join(a.out, "sae_2017.npz"), Z=Z.reshape(n, L, -1).astype(np.float16), C=C, var_names=np.array(names_v),
                        freq=freq, issue=d["issue"][va], sid=d["sid"][va], names=np.array(names),
                        obs=d["obs"][va], fc=d["fc"][va].mean(1), mu=mu.numpy(), **{f"pv_{k}": v for k, v in pv.items()})
    torch.save(sae.state_dict(), os.path.join(a.out, "sae.pt"))
    summary = dict(fve=fve, alive=int(alive.sum()), m=a.m, k=a.k, crps_specda=float(c[ok].mean()), crps_emos=float(ce[ok].mean()), top={})
    for j, k in enumerate(names_v):
        order = np.argsort(-np.abs(C[:, j]))[:3]
        summary["top"][k] = [(int(i), float(C[i, j]), float(freq[i])) for i in order]
        print(k, summary["top"][k])
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
