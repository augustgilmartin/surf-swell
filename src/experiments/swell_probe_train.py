"""Train one SpecDA seed (train 2012-16,2018-19; test 2017) and SAVE the model, the frozen EMOS params
and each station's prepared inputs (data/prep/<id>.pkl), so the synthetic-swell probe (swell_probe.py)
can re-run it on edited inputs.

  python -m src.experiments.swell_probe_train --aligned data/aligned/*.npz --out results/swell_probe
"""
import argparse, os, pickle
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import src.models.specda as S
from src.baselines.run import year_mask
from src.models.f7_generator import gaussian_crps

EMOS = {}


def fit_emos_params_keep(m, s, y, tr, steps=200):
    """Same as S.fit_emos_params but also returns the (L, B, 4) parameters."""
    n, L, B = m.shape
    P = np.zeros((L, B, 4))
    mu_all, sd_all = np.zeros_like(m), np.zeros_like(m)
    T = lambda a: torch.tensor(a, dtype=torch.float64)
    for l in range(L):
        for b in range(B):
            ok = tr & np.isfinite(y[:, l, b])
            mt, st, yt = T(m[ok, l, b]), T(s[ok, l, b]), T(y[ok, l, b])
            p = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float64, requires_grad=True)
            opt = torch.optim.LBFGS([p], max_iter=steps, line_search_fn="strong_wolfe")
            def cl():
                opt.zero_grad()
                sd = F.softplus(p[2] + p[3] * st) + 1e-3
                loss = gaussian_crps(p[0] + p[1] * mt, torch.log(sd), yt).mean(); loss.backward(); return loss
            opt.step(cl)
            P[l, b] = p.detach().numpy()
            with torch.no_grad():
                mu_all[:, l, b] = (p[0] + p[1] * T(m[:, l, b])).numpy()
                sd_all[:, l, b] = (F.softplus(p[2] + p[3] * T(s[:, l, b])) + 1e-3).numpy()
    EMOS.setdefault("params", []).append(P)
    return mu_all, sd_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", nargs="+", required=True)
    ap.add_argument("--train", default="2012,2013,2014,2015,2016,2018,2019")
    ap.add_argument("--test", default="2017")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/swell_probe")
    ap.add_argument("--prep", default="data/prep")
    a = ap.parse_args()
    yrs = [int(x) for x in a.train.split(",")]
    S.fit_emos_params = fit_emos_params_keep
    parts = [S.prep_station(p, i, yrs) for i, p in enumerate(a.aligned)]
    os.makedirs(a.prep, exist_ok=True)
    for path, part in zip(a.aligned, parts):
        pickle.dump(part, open(os.path.join(a.prep, os.path.basename(path).replace(".npz", ".pkl")), "wb"))
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    tr = year_mask(d["issue"], yrs)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    n, L, B = d["obs"].shape
    model = S.SpecDA(d["spec"].shape[-1], L, B, d["inn"].shape[1], int(d["sid"].max()) + 1, d=32, layers=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    tri = np.where(tr)[0]
    for ep in range(a.epochs):
        model.train()
        perm = tri[np.random.permutation(len(tri))]
        for i in range(0, len(perm), 32):
            t = S.batch_tensors(d, perm[i:i + 32])
            mu, lsd = S.predict(model, t)
            ok = torch.isfinite(t["obs"])
            loss = gaussian_crps(mu, lsd, torch.nan_to_num(t["obs"]))[ok].mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        print("epoch", ep, float(loss), flush=True)
    os.makedirs(a.out, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(a.out, f"specda_s{a.seed}.pt"))
    pickle.dump(dict(emos=EMOS["params"], aligned=a.aligned, train=yrs), open(os.path.join(a.out, f"emos_s{a.seed}.pkl"), "wb"))


if __name__ == "__main__":
    main()
