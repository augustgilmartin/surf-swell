"""Pair GEFS-Wave ensemble forecasts with buoy observations in swell bands.

Inputs
  --gefs   dir of <YYYYMMDD>_<member>.npz from src/data/gefs_extract.py
  --buoy   .npz from src/data/buoy_download.py (ndbc_<id>.npz or cdip_<stn>.npz)
  --station  GEFS station id matching the buoy (e.g. 51201)

Output  data/aligned/<station>.npz
  issue    datetime64[s] (n_issue,)       forecast issue times (03Z)
  lead_h   int (n_lead,)                  0..168 step 3
  bands_s  float (n_band, 2)              band period limits in seconds
  fc       float32 (n_issue, n_member, n_lead, n_band)   forecast band Hs (m)
  obs      float32 (n_issue, n_lead, n_band)             observed band Hs (m), NaN if missing
  hist     float32 (n_issue, n_hist, n_band)             observed band Hs at issue-24h..issue-3h, 3-hourly
  fc_ef    float32 (n_issue, n_member, n_lead, n_freq)   forecast 1D spectrum on the common grid
  obs_ef   float32 (n_issue, n_lead, n_freq)             observed 1D spectrum on the common grid
  freq     float32 (n_freq,)                             common grid (GEFS bins inside the buoy's range)

Edge cases handled (plan Part 4): different frequency grids (buoy spectra are
interpolated onto the GEFS bins, band Hs computed on the common range only);
units (both reduced to m^2/Hz before integrating); time (buoy records averaged
over +/-90 min around each 3-hourly valid time, all UTC); missing data (NaN,
dropped by the evaluator); observations strictly before the issue time only in `hist`.
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np

BANDS_S = [(8, 10), (10, 12), (12, 14), (14, 17), (17, 21), (21, 25)]


def band_hs_1d(ef, freq, bands=BANDS_S):
    df = np.gradient(freq)
    out = []
    for lo, hi in bands:
        m = (freq >= 1 / hi) & (freq < 1 / lo)
        m0 = (ef[..., m] * df[m]).sum(-1)  # NaN if any bin in the band is missing
        out.append(4 * np.sqrt(np.maximum(m0, 0)))
    return np.stack(out, -1)


def load_gefs(gefs_dir, station):
    files = sorted(glob.glob(os.path.join(gefs_dir, "*.npz")))
    by_issue = {}
    freq = lead_h = None
    for f in files:
        day, member = os.path.basename(f)[:-4].split("_")
        z = np.load(f)
        st = list(z["stations"])
        if station not in st:
            continue
        e = z["efth"][st.index(station)]                 # (lead, f, d) m^2/Hz/rad
        dth = np.deg2rad(abs(float(z["dir"][1] - z["dir"][0])))
        ef = e.sum(-1) * dth                              # (lead, f) m^2/Hz
        by_issue.setdefault(np.datetime64(str(z["issue_time"])[:19], "s"), {})[member] = ef
        freq, lead_h = z["freq"], z["lead_h"]
    members = sorted({m for d in by_issue.values() for m in d})
    issues = sorted(k for k, v in by_issue.items() if len(v) == len(members))
    fc_ef = np.stack([np.stack([by_issue[i][m] for m in members]) for i in issues]).astype(np.float32)
    return np.array(issues), members, lead_h, freq, fc_ef


def load_buoy(path):
    z = np.load(path)
    return z["time"].astype("datetime64[s]"), z["freq"].astype(np.float32), z["ef"].astype(np.float32)


def obs_at(times_q, b_time, b_ef_on_grid, half_window_s=90 * 60):
    """Average buoy spectra within +/- half_window of each query time. Returns (len(times_q), f)."""
    out = np.full((len(times_q), b_ef_on_grid.shape[1]), np.nan, np.float32)
    lo = np.searchsorted(b_time, times_q - np.timedelta64(half_window_s, "s"))
    hi = np.searchsorted(b_time, times_q + np.timedelta64(half_window_s, "s"), side="right")
    for k, (a, b) in enumerate(zip(lo, hi)):
        if b > a:
            seg = b_ef_on_grid[a:b]
            if np.isfinite(seg).any():
                out[k] = np.nanmean(seg, 0)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gefs", help="dir of raw extracted .npz (gefs_extract.py)")
    p.add_argument("--gefs-1d", help="per-station compact file from gefs_to_1d.py (alternative to --gefs)")
    p.add_argument("--buoy", required=True)
    p.add_argument("--station", required=True)
    p.add_argument("--out", default="data/aligned")
    a = p.parse_args(argv)

    if a.gefs_1d:
        g = np.load(a.gefs_1d)
        issues, members, lead_h, g_freq, fc_ef = g["issue"], list(g["members"]), g["lead_h"], g["freq"], g["fc_ef"]
    else:
        issues, members, lead_h, g_freq, fc_ef = load_gefs(a.gefs, a.station)
    b_time, b_freq, b_ef = load_buoy(a.buoy)
    keep = (g_freq >= np.nanmin(b_freq)) & (g_freq <= np.nanmax(b_freq))
    freq = g_freq[keep]
    fc_ef = fc_ef[..., keep]
    # interpolate each buoy record onto the GEFS bins (energy density, so pointwise interpolation is valid)
    b_on = np.stack([np.interp(freq, b_freq, r, left=np.nan, right=np.nan) for r in b_ef]).astype(np.float32)

    valid = issues[:, None] + (lead_h[None, :].astype("int64") * 3600).astype("timedelta64[s]")
    obs_ef = obs_at(valid.ravel(), b_time, b_on).reshape(len(issues), len(lead_h), -1)
    # history windows end 90 min before issue at the latest, so no observation after issue time leaks in
    hist_t = issues[:, None] - (np.arange(24, 2, -3)[None, :] * 3600).astype("timedelta64[s]")
    hist_ef = obs_at(hist_t.ravel(), b_time, b_on).reshape(len(issues), hist_t.shape[1], -1)

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.station}.npz")
    np.savez_compressed(
        path, issue=issues, lead_h=lead_h, bands_s=np.array(BANDS_S, float), members=np.array(members),
        freq=freq, fc_ef=fc_ef, obs_ef=obs_ef,
        fc=band_hs_1d(fc_ef, freq).astype(np.float32), obs=band_hs_1d(obs_ef, freq).astype(np.float32),
        hist=band_hs_1d(hist_ef, freq).astype(np.float32),
    )
    cover = np.isfinite(obs_ef).all(-1).mean()
    print(f"{a.station}: {len(issues)} issues x {len(members)} members x {len(lead_h)} leads; "
          f"{len(freq)} common bins; obs coverage {cover:.0%} -> {path}")


if __name__ == "__main__":
    main()
