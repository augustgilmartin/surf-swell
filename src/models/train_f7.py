"""Train and validate the F7 generator on aligned station files.

  python -m src.models.train_f7 --aligned data/aligned/51201.npz [more.npz] \
      --train 2015 --val 2016 --head crps --seed 0 --epochs 40

Writes results/f7/<run_id>.json with val CRPS (fair, m) by lead bucket next to the raw ensemble,
using the same lead buckets as src/baselines/run.py. Test data is never loaded here.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from src.baselines.run import year_mask
from src.eval.metrics import crps_ensemble, crps_gaussian, mean_valid
from src.models.f7_generator import F7Generator, afcrps, band_hs, gaussian_crps

EPS = 1e-4
BUCKETS = [(0, 24), (24, 72), (72, 120), (120, 169)]


def load(paths, years):
    parts = []
    for p in paths:
        z = np.load(p)
        m = year_mask(z["issue"], years)
        doy = (z["issue"].astype("datetime64[D]") - z["issue"].astype("datetime64[Y]")).astype(int)
        parts.append(dict(fc_ef=z["fc_ef"][m], obs_ef=z["obs_ef"][m], obs=z["obs"][m], hist=z["hist"][m],
                          fc=z["fc"][m], doy=doy[m] / 365.25 * 2 * np.pi))
        meta = dict(freq=z["freq"], bands=z["bands_s"], lead_h=z["lead_h"])
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return d, meta


def tensors(d):
    hist_mask = np.isfinite(d["hist"]).astype(np.float32)
    return dict(
        log_fc=torch.tensor(np.log(np.maximum(d["fc_ef"], 0) + EPS), dtype=torch.float32),
        hist=torch.tensor(np.nan_to_num(d["hist"]), dtype=torch.float32),
        hist_mask=torch.tensor(hist_mask),
        doy=torch.tensor(d["doy"], dtype=torch.float32),
        obs=torch.tensor(d["obs"], dtype=torch.float32),             # (N, L, B), NaN allowed
        obs_sqrt=torch.tensor(np.sqrt(np.maximum(d["obs_ef"], 0)), dtype=torch.float32),
    )


def loss_fn(model, b, freq, bands, head, bin_weight, k):
    obs = b["obs"]
    ok = torch.isfinite(obs)
    if head == "gaussian":
        out = model(b["log_fc"], b["hist"], b["hist_mask"], b["doy"])
        nb = obs.shape[-1]
        base = band_hs(torch.exp(b["log_fc"]).mean(1), freq, bands)
        mu, log_sd = base + out[..., :nb], out[..., nb:] - 1.0
        c = gaussian_crps(mu, log_sd, torch.nan_to_num(obs))
        return c[ok].mean()
    log_s = model(b["log_fc"], b["hist"], b["hist_mask"], b["doy"], k=k)         # (B, k, L, Fq)
    ef = torch.exp(log_s)
    hs = band_hs(ef, freq, bands)                                                   # (B, k, L, nb)
    c = afcrps(hs, torch.nan_to_num(obs))
    loss = c[ok].mean()
    if bin_weight > 0:
        tgt = b["obs_sqrt"]
        okb = torch.isfinite(tgt)
        cb = afcrps(torch.sqrt(ef), torch.nan_to_num(tgt))
        loss = loss + bin_weight * cb[okb].mean()
    return loss


@torch.no_grad()
def predict_hs(model, t, freq, bands, head, k=16, bs=64):
    outs = []
    for i in range(0, len(t["obs"]), bs):
        b = {key: v[i:i + bs] for key, v in t.items()}
        if head == "gaussian":
            out = model(b["log_fc"], b["hist"], b["hist_mask"], b["doy"])
            nb = b["obs"].shape[-1]
            base = band_hs(torch.exp(b["log_fc"]).mean(1), freq, bands)
            outs.append(torch.stack([base + out[..., :nb], out[..., nb:] - 1.0], -1))
        else:
            ef = torch.exp(model(b["log_fc"], b["hist"], b["hist_mask"], b["doy"], k=k))
            outs.append(band_hs(ef, freq, bands).movedim(1, -1))                    # (B, L, nb, k)
    return torch.cat(outs).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aligned", nargs="+", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--head", choices=["crps", "gaussian"], default="crps")
    ap.add_argument("--no-time-mixer", action="store_true")
    ap.add_argument("--no-history", action="store_true")
    ap.add_argument("--bin-weight", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/f7")
    ap.add_argument("--save-pred", action="store_true", help="save val predictions (band Hs samples) and weights")
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    yrs = lambda s: [int(x) for x in s.split(",")]

    dtr, meta = load(a.aligned, yrs(a.train))
    dva, _ = load(a.aligned, yrs(a.val))
    ttr, tva = tensors(dtr), tensors(dva)
    if a.no_history:
        for t in (ttr, tva):
            t["hist"].zero_(); t["hist_mask"].zero_()
    freq = torch.tensor(meta["freq"], dtype=torch.float32)
    bands = [tuple(b) for b in meta["bands"]]
    _, M, L, Fq = ttr["log_fc"].shape
    model = F7Generator(Fq, L, len(bands), ttr["hist"].shape[1], head=a.head, time_mixer=not a.no_time_mixer)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    n, bs, t0 = len(ttr["obs"]), 32, time.time()
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            b = {key: v[idx] for key, v in ttr.items()}
            loss = loss_fn(model, b, freq, bands, a.head, a.bin_weight, a.k)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item() * len(idx)
        sched.step()
        if ep % 10 == 0 or ep == a.epochs - 1:
            print(f"epoch {ep:3d} train loss {tot / n:.4f} ({time.time() - t0:.0f}s)", flush=True)

    model.eval()
    pred = predict_hs(model, tva, freq, bands, a.head)
    obs = dva["obs"]
    raw = crps_ensemble(np.moveaxis(dva["fc"], 1, -1), obs, fair=True)
    if a.head == "gaussian":
        mod = crps_gaussian(pred[..., 0], np.exp(pred[..., 1]), obs)
    else:
        mod = crps_ensemble(pred, obs, fair=True)
    lead_h = meta["lead_h"]
    summary = {}
    for lo, hi in BUCKETS:
        lm = (lead_h >= lo) & (lead_h < hi)
        summary[f"{lo}-{hi - 1}h"] = dict(raw=mean_valid(raw[:, lm]), f7=mean_valid(mod[:, lm]))
    if a.save_pred:
        os.makedirs(os.path.join(a.out, "pred"), exist_ok=True)
        np.savez_compressed(os.path.join(a.out, "pred", f"{a.head}_s{a.seed}.npz"), pred=pred.astype(np.float32),
                            obs=obs, fc=dva["fc"], lead_h=lead_h, bands=meta["bands"])
        torch.save(model.state_dict(), os.path.join(a.out, "pred", f"{a.head}_s{a.seed}.pt"))
    run_id = f"{a.head}{'_notime' if a.no_time_mixer else ''}{'_nohist' if a.no_history else ''}_bw{a.bin_weight}_s{a.seed}"
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(run_id=run_id, args=vars(a), val_crps=summary,
                   params=sum(p.numel() for p in model.parameters())), open(os.path.join(a.out, run_id + ".json"), "w"),
              indent=1)
    print(run_id, json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
