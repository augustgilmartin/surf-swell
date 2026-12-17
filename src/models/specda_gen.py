"""SpecDA-Gen: a generative model of the whole swell spectrum with a learned time alignment.

Same encoder as SpecDA (spectrum CNN + buoy innovations + transformer over leads). Two DL parts:
  * Time-alignment module: predicts a shift tau (in 3 h steps, |tau| <= 2) for each issue and band and
    warps the EMOS baseline along lead time by differentiable linear interpolation, so the network can
    move swell arrivals earlier or later instead of only scaling them.
  * Noise-injection generator (FGN / AIFS-CRPS style): a noise vector z enters through conditional layer
    norm; every z gives one coherent sample of all 6 bands x 57 leads. Trained with almost-fair CRPS.
  python -m src.models.specda_gen --aligned A.npz ... --train ... --val 2017 [--no-shift]

Timing-vs-smoothing controls (--warp): 'none' (no shift, same as --no-shift), 'whole' (the shift is
rounded to whole 3 h lead steps, so it can move arrivals but cannot blend neighbouring leads) and
'smooth' (no shift, only a learned symmetric 3-tap smoothing along lead). If 'smooth' matches 'linear'
and 'whole' does not, the learned 1.5 h shift is smoothing rather than a timing correction.
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np
import torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get("NT", "4")))
from src.baselines.run import year_mask
from src.models.specda import SpecDA, prep_station, batch_tensors
from src.models.f7_generator import CondLayerNorm, afcrps
from src.eval.metrics import crps_ensemble

BUCKETS = [(0, 24), (24, 72), (72, 120), (120, 169)]


class SpecDAGen(nn.Module):
    def __init__(self, n_freq, n_lead, n_band, n_inn, n_station, d=32, d_noise=16, shift=True, warp=None):
        super().__init__()
        self.enc = SpecDA(n_freq, n_lead, n_band, n_inn, n_station, d=d, layers=1)
        # warp: 'linear' (default, the reported model), 'none' (= shift=False), 'whole' (shift rounded to
        # whole 3 h lead steps, straight-through gradient), 'smooth' (no shift; learned symmetric 3-tap
        # smoothing of the EMOS mean along lead). The last two separate timing from smoothing.
        self.warp = warp or ('linear' if shift else 'none')
        assert self.warp in ('linear', 'none', 'whole', 'smooth'), self.warp
        self.shift, self.d_noise, self.nb = self.warp in ('linear', 'whole'), d_noise, n_band
        self.tau = nn.Linear(d, n_band); nn.init.zeros_(self.tau.weight); nn.init.zeros_(self.tau.bias)
        self.cln1, self.cln2 = CondLayerNorm(d, d_noise), CondLayerNorm(d, d_noise)
        for c in (self.cln1, self.cln2):
            nn.init.normal_(c.to_gb.weight, std=0.1)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.out = nn.Linear(d, n_band); nn.init.zeros_(self.out.bias); nn.init.normal_(self.out.weight, std=0.01)

    def hidden(self, t):
        e = self.enc
        B, L, _, Fq = t["spec"].shape
        x = e.lead_emb[None] + e.st_emb(t["sid"])[:, None] + e.doy(torch.stack([t["doy"].sin(), t["doy"].cos()], -1))[:, None]
        h = e.spec_enc(t["spec"].reshape(B * L, 2, Fq)).reshape(B, L, -1)
        x = x + e.spec_proj(torch.cat([h, t["emos_feat"]], -1))
        x = x + e.inn_proj(torch.cat([t["inn"].flatten(1), t["inn_mask"].flatten(1)], -1))[:, None]
        return e.mixer(x)

    def forward(self, t, k=8):
        h = self.hidden(t)                                       # (B, L, d)
        B, L, d = h.shape
        base = t["mu_e"]                                         # (B, L, nb)
        tau = 2 * torch.tanh(self.tau(h.mean(1))) if self.shift else torch.zeros(B, self.nb)
        if self.warp == 'whole':                                 # whole lead steps, straight-through
            tau = tau + (torch.round(tau) - tau).detach()
        if self.warp == 'smooth':                                # symmetric 3-tap, weight a in (0, 1/3)
            a = torch.sigmoid(self.tau(h.mean(1)) - 3) / 3           # (B, nb), starts near 0 (no smoothing)
            prev = torch.cat([base[:, :1], base[:, :-1]], 1); nxt = torch.cat([base[:, 1:], base[:, -1:]], 1)
            base = (1 - 2 * a[:, None]) * base + a[:, None] * (prev + nxt)
            tau = a                                              # logged in place of the shift
        if self.shift:                                           # warp EMOS mean along lead: value at l comes from l - tau
            pos = (torch.arange(L)[None, :, None] - tau[:, None, :]).clamp(0, L - 1)
            lo = pos.floor().long(); hi = (lo + 1).clamp(max=L - 1); w = pos - lo
            base = torch.gather(base, 1, lo) * (1 - w) + torch.gather(base, 1, hi) * w
        # deterministic part (EMOS-anchored, with the SpecDA skip path)
        det = self.enc.out(h)[..., :self.nb]
        inn, im = t["inn"], t["inn_mask"]
        last = inn[:, -1]; mean = (inn[:, :-1] * im[:, :-1]).sum(1) / im[:, :-1].sum(1).clamp(min=1)
        det = det + torch.einsum("bnk,lnko->blno", torch.stack([last, mean], -1), self.enc.skip)[..., 0]
        z = torch.randn(B * k, self.d_noise)
        hr = h.repeat_interleave(k, 0)
        y = hr + self.mlp(self.cln2(self.cln1(hr, z), z))
        noise = self.out(y).reshape(B, k, L, self.nb) * t["sd_e"][:, None] * 3
        return (base + det)[:, None] + noise, tau              # samples (B, k, L, nb)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", nargs="+", required=True)
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--no-shift", action="store_true", help="same as --warp none"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warp", choices=["linear", "none", "whole", "smooth"], default="linear",
                    help="linear = reported model; none, whole and smooth are the timing-vs-smoothing controls")
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--tag", required=True); ap.add_argument("--out", default="results/specda_gen")
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    yrs = lambda s: [int(x) for x in s.split(",")]
    parts = [prep_station(p, i, yrs(a.train)) for i, p in enumerate(a.aligned)]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    tr, va = year_mask(d["issue"], yrs(a.train)), year_mask(d["issue"], yrs(a.val))
    n, L, B = d["obs"].shape
    model = SpecDAGen(d["spec"].shape[-1], L, B, d["inn"].shape[1], len(parts), warp="none" if a.no_shift else a.warp)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    tri = np.where(tr)[0]; t0 = time.time()
    for ep in range(a.epochs):
        model.train(); perm = tri[np.random.permutation(len(tri))]
        for i in range(0, len(perm), 32):
            t = batch_tensors(d, perm[i:i + 32])
            s, _ = model(t, k=a.k)
            ok = torch.isfinite(t["obs"])
            loss = afcrps(s, torch.nan_to_num(t["obs"]))[ok].mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        print(a.tag, "epoch", ep, f"{time.time()-t0:.0f}s", flush=True)
    model.eval()
    with torch.no_grad():
        t = batch_tensors(d, np.where(va)[0]); s, tau = model(t, k=32)
    s = s.numpy(); obs = d["obs"][va]
    c = crps_ensemble(np.moveaxis(s, 1, -1), obs, fair=True)
    lead_h = np.arange(0, 169, 3)
    row = {f"{lo}-{hi-1}h": float(np.nanmean(c[:, (lead_h >= lo) & (lead_h < hi)])) for lo, hi in BUCKETS}
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, f"pred_{a.tag}.npz"), samples=s[:, :, :, :].astype(np.float16), tau=tau.numpy(),
                        obs=obs, sid=d["sid"][va], issue=d["issue"][va], fc=d["fc"][va])
    json.dump(dict(args=vars(a), crps=row), open(os.path.join(a.out, f"{a.tag}.json"), "w"), indent=1)
    print(a.tag, json.dumps(row), "tau mean/sd per band", np.round(tau.numpy().mean(0), 2), np.round(tau.numpy().std(0), 2), flush=True)


if __name__ == "__main__":
    main()
