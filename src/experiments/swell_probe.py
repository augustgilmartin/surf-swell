"""Synthetic-swell probe of a trained SpecDA model: does the network treat swell like physics?

Probe A (GEFS pulse): take quiet 2017 issues, add a clean Gaussian swell pulse (period T, peak Hs H,
  centred at lead t0, 12 h wide) to every ensemble member of NOAA's input spectrum, recompute every
  input that depends on it (band Hs -> frozen EMOS mu/sd, spectral features), and measure how the
  forecast mean changes per band and lead: raw GEFS, EMOS alone, and SpecDA.
Probe B (buoy history): leave GEFS alone, and make the buoy history show swell already arriving
  (a ramp over the last 9 h in one band), i.e. NOAA is late. Measure SpecDA's response vs lead and band.

  python -m src.experiments.swell_probe --prep /tmp/prep --ckpt model_full_s0.pt --out results/swell_probe
"""
import argparse, json, os, pickle
import numpy as np, torch
import src.models.specda as S
from src.data.align import band_hs_1d, BANDS_S

STATIONS = ["51101", "46026", "46042"]
LEAD_H = np.arange(0, 169, 3)
PERIODS = [9.0, 11.0, 13.0, 15.5, 19.0, 23.0]     # one per model band (8-10 ... 21-25 s)


def recover_emos(d, m, s):
    """Frozen EMOS is mu=a+b*m, sd=softplus(c+d*s)+1e-3 per (lead, band); recover a..d by exact regression."""
    L, B = m.shape[1:]
    P = np.zeros((L, B, 4))
    y = np.log(np.expm1(np.maximum(d["sd_e"] - 1e-3, 1e-9)))
    for l in range(L):
        for b in range(B):
            P[l, b, 1], P[l, b, 0] = np.polyfit(m[:, l, b], d["mu_e"][:, l, b], 1)
            P[l, b, 3], P[l, b, 2] = np.polyfit(s[:, l, b], y[:, l, b], 1)
    return P


def emos(P, m, s):
    mu = P[..., 0] + P[..., 1] * m
    sd = np.log1p(np.exp(P[..., 2] + P[..., 3] * s)) + 1e-3
    return mu, sd


def pulse_ef(freq, T, H, t0, width_h=12.0, rel_bw=0.07):
    """(n_lead, n_freq) energy density (m^2/Hz) of a swell pulse with peak Hs H at lead t0."""
    f0 = 1 / T; sf = rel_bw * f0
    shape = np.exp(-0.5 * ((freq - f0) / sf) ** 2)
    df = np.gradient(freq)
    shape = shape / (shape * df).sum()                       # integrates to 1 on the model grid
    g = np.exp(-0.5 * ((LEAD_H - t0) / width_h) ** 2)
    return (H ** 2 / 16) * g[:, None] ** 2 * shape[None, :]  # Hs(t) = H*g(t)


def build(d, z, rows, fc_ef, hist, P):
    """Recompute every model input that depends on fc_ef / hist for the chosen rows."""
    fc = band_hs_1d(fc_ef, z["freq"]).astype(np.float32)
    m, s = fc.mean(1), fc.std(1)
    mu_e, sd_e = emos(P, m, s)
    lm = np.log(fc_ef.mean(1) + S.EPS_EF); ls = np.log(fc_ef.std(1) + S.EPS_EF)
    inn = d["inn"][rows].copy()
    h0 = z["hist"][rows]
    ok = np.isfinite(h0)
    dl = np.where(ok, np.log(hist + S.EPS_HS) - np.log(np.nan_to_num(h0) + S.EPS_HS), 0)
    inn[:, :8] += np.where(d["inn_mask"][rows][:, :8] > 0, dl, 0)
    inn[:, 8] = np.where(ok[:, -1], np.log(hist[:, -1] + S.EPS_HS) - np.log(m[:, 0] + S.EPS_HS), inn[:, 8])
    sub = dict(spec=np.stack([lm, ls], 2).astype(np.float32), mu_e=mu_e.astype(np.float32), sd_e=sd_e.astype(np.float32),
               inn=inn.astype(np.float32), inn_mask=d["inn_mask"][rows], sid=d["sid"][rows], doy=d["doy"][rows],
               obs=d["obs"][rows])
    return sub, m


def run_model(model, sub):
    t = S.batch_tensors(sub, np.arange(len(sub["sid"])))
    with torch.no_grad():
        mu, lsd = S.predict(model, t)
    return mu.numpy(), sub["mu_e"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="/tmp/prep"); ap.add_argument("--aligned", default="/tmp/al")
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", default="results/swell_probe")
    ap.add_argument("--H", type=float, default=1.5); ap.add_argument("--quiet_frac", type=float, default=0.3)
    a = ap.parse_args()
    model = S.SpecDA(25, 57, 6, 9, 3, d=32, layers=1)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu")); model.eval()
    res = {"A": {}, "B": {}}
    accA, accB = {}, {}
    for st in STATIONS:
        d = pickle.load(open(f"{a.prep}/{st}.pkl", "rb"))
        z = np.load(f"{a.aligned}/{st}.npz")
        z = dict(freq=z["freq"], fc_ef=z["fc_ef"], hist=z["hist"], fc=z["fc"])
        fc0 = z["fc"]; m_all, s_all = fc0.mean(1), fc0.std(1)
        P = recover_emos(d, m_all, s_all)
        yr = d["issue"].astype("datetime64[Y]").astype(int) + 1970
        # quiet: low long-period (>=12 s) GEFS energy over the whole week and in the buoy history
        lp = m_all[:, :, 2:].max((1, 2)) + np.nan_to_num(z["hist"][:, :, 2:], nan=9).max((1, 2))
        cand = np.where((yr == 2017) & np.isfinite(z["hist"]).all((1, 2)))[0]
        rows = cand[lp[cand] <= np.quantile(lp[cand], a.quiet_frac)]
        print(st, "quiet 2017 issues:", len(rows), flush=True)
        ef0 = z["fc_ef"][rows].astype(np.float64); h0 = z["hist"][rows].astype(np.float64)
        base, m0 = build(d, z, rows, ef0, h0, P)
        mu0, mue0 = run_model(model, base)
        # Probe A: GEFS pulse
        for T in PERIODS:
            for t0 in [24, 72, 120]:
                ef = ef0 + pulse_ef(z["freq"], T, a.H, t0)[None, None]
                sub, m = build(d, z, rows, ef, h0, P)
                mu, mue = run_model(model, sub)
                key = (T, t0)
                accA.setdefault(key, []).append(np.stack([(m - m0), (mue - mue0), (mu - mu0)], 0))  # (3, n, L, B)
        # Probe B: buoy history shows swell arriving now (ramp over last 9 h), GEFS unchanged / or GEFS pulse at 24 h
        for T in PERIODS:
            b = [i for i, (lo, hi) in enumerate(BANDS_S) if lo <= T < hi][0]
            for gefs_pulse in [False, True]:
                ef = ef0 + (pulse_ef(z["freq"], T, a.H, 24)[None, None] if gefs_pulse else 0)
                ref, _ = build(d, z, rows, ef, h0, P)
                mur, _ = run_model(model, ref)
                h = h0.copy()
                ramp = np.array([0, 0, 0, 0, 0, 1 / 3, 2 / 3, 1.0]) * a.H * 0.6      # hist is issue-24h..issue-3h
                h[:, :, b] = np.sqrt(h[:, :, b] ** 2 + ramp ** 2)
                sub, _ = build(d, z, rows, ef, h, P)
                mu, _ = run_model(model, sub)
                accB.setdefault((T, gefs_pulse), []).append(mu - mur)
    os.makedirs(a.out, exist_ok=True)
    out = {}
    for (T, t0), v in accA.items():
        v = np.concatenate(v, 1).mean(1)          # (3, L, B)
        out[f"A_T{T}_t{t0}"] = v
    for (T, g), v in accB.items():
        out[f"B_T{T}_g{int(g)}"] = np.concatenate(v, 0).mean(0)   # (L, B)
    np.savez(os.path.join(a.out, "probe.npz"), lead_h=LEAD_H, periods=PERIODS, bands=np.array(BANDS_S), **out)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
