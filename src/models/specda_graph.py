"""SpecDA + buoy graph + dispersion physics loss.

Each training example is one issue date with all stations as graph nodes. Per station the
model is SpecDA (src/models/specda.py): EMOS-anchored corrections from the full forecast
spectrum and the buoy's recent errors. Two additions, each switchable for ablations:

  --graph   attention across buoys: every station sends its recent-error summary to the
            others (learned pairwise bias per station pair and head; missing buoys masked),
            so a swell already mis-forecast upstream (e.g. 46006 -> 46026/46042,
            51001 -> 51101) can correct the downstream forecast.
  --phys L  dispersion-consistency loss: one storm's energy error should show up as the same
            relative error along its dispersion line, where long periods arrive first
            (delay between bands = D * 4 pi (f_short - f_long) / g, D = --phys-dist km).
            Penalises differences of relative corrections along those lines, weight L.

Scored only on the stations given by --score (default the 3 complete buoys).

  python -m src.models.specda_graph --aligned A.npz ... --train 2012,... --val 2016 --graph --phys 0.1
"""
from __future__ import annotations

import argparse, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("NT", "4")))
from src.baselines.run import year_mask
from src.models.f7_generator import gaussian_crps
from src.models.specda import prep_station, fit_emos_params, EPS_HS

BUCKETS = [(0, 24), (24, 72), (72, 120), (120, 169)]
G = 9.81


def dispersion_steps(bands, dist_km, step_h=3):
    fc = np.array([1 / np.mean(b) for b in bands])  # band centre frequency
    dt = dist_km * 1e3 * 4 * np.pi * (fc[:-1] - fc[1:]) / G / 3600  # hours, band b arrives after b+1
    return np.maximum(1, np.round(dt / step_h)).astype(int)


class SpecDAGraph(nn.Module):
    def __init__(self, n_freq, n_lead, n_band, n_inn, n_station, d=32, layers=1, graph=True, heads=4):
        super().__init__()
        self.graph, self.heads = graph, heads
        self.spec_enc = nn.Sequential(nn.Conv1d(2, 16, 5, padding=2), nn.GELU(), nn.Conv1d(16, 16, 5, padding=2), nn.GELU())
        self.spec_proj = nn.Linear(16 * n_freq + 2 * n_band, d)
        self.inn_proj = nn.Linear(2 * n_inn * n_band, d)
        self.st_emb = nn.Embedding(n_station, d)
        self.lead_emb = nn.Parameter(torch.randn(n_lead, d) * 0.02)
        self.doy = nn.Linear(2, d)
        if graph:
            self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
            self.pair_bias = nn.Parameter(torch.zeros(heads, n_station, n_station))
            self.msg_out = nn.Linear(d, d)
            nn.init.zeros_(self.msg_out.weight); nn.init.zeros_(self.msg_out.bias)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.mixer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, 2 * n_band)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.skip = nn.Parameter(torch.zeros(n_lead, n_band, 2, 2))

    def forward(self, spec, emos_feat, inn, inn_mask, doy):
        # spec (B,S,L,2,F) emos_feat (B,S,L,2nb) inn,inn_mask (B,S,n_inn,nb) doy (B,)
        B, S, L, _, Fq = spec.shape
        sid = torch.arange(S)
        h = self.spec_enc(spec.reshape(B * S * L, 2, Fq)).reshape(B, S, L, -1)
        x = self.spec_proj(torch.cat([h, emos_feat], -1)) + self.lead_emb + self.st_emb(sid)[None, :, None]
        x = x + self.doy(torch.stack([doy.sin(), doy.cos()], -1))[:, None, None]
        node = self.inn_proj(torch.cat([inn.flatten(2), inn_mask.flatten(2)], -1)) + self.st_emb(sid)[None]  # (B,S,d)
        x = x + node[:, :, None]
        if self.graph:
            dh = node.shape[-1] // self.heads
            q = self.q(node).reshape(B, S, self.heads, dh).transpose(1, 2)
            k = self.k(node).reshape(B, S, self.heads, dh).transpose(1, 2)
            v = self.v(node).reshape(B, S, self.heads, dh).transpose(1, 2)
            logits = q @ k.transpose(-1, -2) / dh ** 0.5 + self.pair_bias[None]      # (B,h,S,S)
            avail = inn_mask.flatten(2).sum(-1) > 0                                  # (B,S)
            logits = logits.masked_fill(~avail[:, None, None, :], -1e9)
            msg = (logits.softmax(-1) @ v).transpose(1, 2).reshape(B, S, -1)
            x = x + self.msg_out(msg)[:, :, None]
        out = self.out(self.mixer(x.reshape(B * S, L, -1))).reshape(B, S, L, -1)
        last = inn[:, :, -1]
        mean = (inn[:, :, :-1] * inn_mask[:, :, :-1]).sum(2) / inn_mask[:, :, :-1].sum(2).clamp(min=1)
        sk = torch.einsum("bsnk,lnko->bslno", torch.stack([last, mean], -1), self.skip)
        return out + torch.cat([sk[..., 0], sk[..., 1]], -1)


def phys_penalty(dmu, mu_e, steps):
    """dmu, mu_e (B,S,L,nb). Relative correction should persist along dispersion lines."""
    r = dmu / (mu_e.abs() + 0.1)
    pen = []
    for b, k in enumerate(steps):           # band b (shorter period) lags band b+1 by k steps
        pen.append(((r[:, :, k:, b] - r[:, :, :-k, b + 1]) ** 2).mean())
    return torch.stack(pen).mean()


def stack_stations(paths, train_years):
    parts = [prep_station(p, i, train_years) for i, p in enumerate(paths)]
    for p in parts[1:]:
        assert (p["issue"] == parts[0]["issue"]).all()
    for p in parts:  # stations with too little training data for EMOS: fall back to the raw ensemble
        bad = ~np.isfinite(p["mu_e"]) | ~np.isfinite(p["sd_e"])
        m, s = p["fc"].mean(1), p["fc"].std(1)
        p["mu_e"] = np.where(bad, m, p["mu_e"]); p["sd_e"] = np.where(bad, s + 0.05, p["sd_e"])
    st = lambda k: np.stack([p[k] for p in parts], 1)
    emos_feat = np.concatenate([np.log(np.maximum(st("mu_e"), 0) + EPS_HS), np.log(st("sd_e"))], -1)
    return dict(issue=parts[0]["issue"], doy=parts[0]["doy"], spec=st("spec"), emos_feat=emos_feat.astype(np.float32),
                inn=st("inn"), inn_mask=st("inn_mask"), mu_e=st("mu_e").astype(np.float32), sd_e=st("sd_e").astype(np.float32),
                obs=st("obs").astype(np.float32), fc=st("fc"))


def tens(d, idx):
    return {k: torch.tensor(d[k][idx]) for k in ["spec", "emos_feat", "inn", "inn_mask", "doy", "mu_e", "sd_e", "obs"]}


def run(d, tr, va, seed, a, steps):
    torch.manual_seed(seed); np.random.seed(seed)
    n, S, L, B = d["obs"].shape
    model = SpecDAGraph(d["spec"].shape[-1], L, B, d["inn"].shape[2], S, d=a.dim, layers=a.layers, graph=a.graph)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    tri = np.where(tr)[0]
    for ep in range(a.epochs):
        model.train()
        perm = tri[np.random.permutation(len(tri))]
        for i in range(0, len(perm), a.bs):
            t = tens(d, perm[i:i + a.bs])
            out = model(t["spec"], t["emos_feat"], t["inn"], t["inn_mask"], t["doy"])
            dmu, dls = out[..., :B], out[..., B:]
            ok = torch.isfinite(t["obs"])
            loss = gaussian_crps(t["mu_e"] + dmu, torch.log(t["sd_e"]) + dls, torch.nan_to_num(t["obs"]))[ok].mean()
            if a.phys > 0:
                loss = loss + a.phys * phys_penalty(dmu, t["mu_e"], steps)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        t = tens(d, np.where(va)[0])
        out = model(t["spec"], t["emos_feat"], t["inn"], t["inn_mask"], t["doy"])
        mu, lsd = t["mu_e"] + out[..., :B], torch.log(t["sd_e"]) + out[..., B:]
        c = gaussian_crps(mu, lsd, torch.nan_to_num(t["obs"])).numpy()
        ce = gaussian_crps(t["mu_e"], torch.log(t["sd_e"]), torch.nan_to_num(t["obs"])).numpy()
        pen = float(phys_penalty(out[..., :B], t["mu_e"], steps))
    bad = ~np.isfinite(d["obs"][va]); c[bad] = np.nan; ce[bad] = np.nan
    return c, ce, pen, model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", nargs="+", required=True)
    ap.add_argument("--score", default="51101,46026,46042")
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--phys", type=float, default=0.0); ap.add_argument("--phys-dist", type=float, default=4000)
    ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--dim", type=int, default=32); ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--tag", required=True); ap.add_argument("--out", default="results/specda_graph")
    a = ap.parse_args(argv)
    yrs = lambda s: [int(x) for x in s.split(",")]
    d = stack_stations(a.aligned, yrs(a.train))
    tr, va = year_mask(d["issue"], yrs(a.train)), year_mask(d["issue"], yrs(a.val))
    names = [os.path.basename(p)[:5] for p in a.aligned]
    keep = [names.index(s) for s in a.score.split(",")]
    z = np.load(a.aligned[0]); bands = [tuple(b) for b in z["bands_s"]]
    steps = dispersion_steps(bands, a.phys_dist)
    lead_h = np.arange(0, 169, 3)
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for s in a.seeds:
        t0 = time.time()
        c, ce, pen, _ = run(d, tr, va, s, a, steps)
        c, ce = c[:, keep], ce[:, keep]
        row = {f"{lo}-{hi-1}h": dict(emos=float(np.nanmean(ce[:, :, (lead_h >= lo) & (lead_h < hi)])),
                                     model=float(np.nanmean(c[:, :, (lead_h >= lo) & (lead_h < hi)]))) for lo, hi in BUCKETS}
        row["phys_penalty_val"] = pen
        res[f"s{s}"] = row
        print(a.tag, s, f"{time.time()-t0:.0f}s", " ".join(f"{k}:{v['model']:.4f}({100*(v['model']/v['emos']-1):+.1f}%)" for k, v in row.items() if k != "phys_penalty_val"), f"pen={pen:.4f}", flush=True)
    json.dump(dict(args=vars(a), steps=steps.tolist(), res=res), open(os.path.join(a.out, f"{a.tag}_val{a.val}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
