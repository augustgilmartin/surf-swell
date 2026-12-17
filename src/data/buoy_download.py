"""Download buoy wave spectra (NDBC historical text files, optionally CDIP) and save tidy .npz.

Run this on a machine that can reach ndbc.noaa.gov / thredds.cdip.ucsd.edu. One command:

  pip install numpy requests xarray netCDF4
  python -m src.data.buoy_download --years 2012-2019 --out data/buoy

Default source is NDBC, which also redistributes the CDIP-operated buoys
(e.g. 51201 = CDIP 106, 46214 = CDIP 029). For each buoy-year it fetches five
files: swden (energy density), swdir (alpha1), swdir2 (alpha2), swr1 (r1),
swr2 (r2), and writes data/buoy/ndbc_<id>.npz with
  time   datetime64[s] (n,)        UTC record time
  freq   float32 (f,)              Hz, from the file header (bins change over the years; we keep
                                   the most common grid and drop records on other grids, logging counts)
  ef     float32 (n, f)            m^2/Hz
  alpha1, alpha2 float32 (n, f)    degrees (mean / principal direction, coming-from, true north)
  r1, r2 float32 (n, f)            dimensionless
Missing values (999, 99.0 etc.) become NaN. a1 = r1*cos(alpha1), b1 = r1*sin(alpha1),
a2 = r2*cos(2*alpha2), b2 = r2*sin(2*alpha2) (angles in radians, nautical) are derived later.

With --source cdip, it instead reads the CDIP THREDDS "historic" file over OPeNDAP
(energy density and a1,b1,a2,b2 directly, with CDIP QC flags), writing cdip_<stn>.npz.

"""
from __future__ import annotations

import argparse
import gzip
import io
import os
import sys
from collections import Counter

import numpy as np

NDBC_BUOYS = ["51201", "46214", "46219", "46225", "46042", "46026", "46006", "51001", "51101"]
CDIP_STATIONS = {"51201": "106", "46214": "029", "46219": "067", "46225": "100"}
NDBC_KINDS = {"swden": "w", "swdir": "d", "swdir2": "i", "swr1": "j", "swr2": "k"}
NDBC_URL = "https://www.ndbc.noaa.gov/data/historical/{kind}/{buoy}{letter}{year}.txt.gz"
CDIP_URL = "https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/archive/{stn}p1/{stn}p1_historic.nc"


def fetch(url: str, path: str) -> bytes | None:
    import requests

    if os.path.exists(path):
        return open(path, "rb").read()
    r = requests.get(url, timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(r.content)
    return r.content


def parse_ndbc(raw: bytes):
    """Parse one NDBC spectral text file -> (times, freqs, values)."""
    try:
        text = gzip.decompress(raw).decode()
    except OSError:
        text = raw.decode()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    header = lines[0].lstrip("#").split()
    # time columns: YY/YYYY MM DD hh [mm]
    n_time = 5 if len(header) > 4 and header[4] == "mm" else 4
    freqs = np.array([float(t) for t in header[n_time:]], dtype=np.float32)
    times, vals = [], []
    for ln in lines[1:]:
        if ln.startswith("#"):
            continue
        tok = ln.split()
        if len(tok) != n_time + len(freqs):
            continue
        y = int(tok[0]); y = y + 1900 if y < 100 else y
        mm = int(tok[4]) if n_time == 5 else 0
        times.append(np.datetime64(f"{y:04d}-{int(tok[1]):02d}-{int(tok[2]):02d}T{int(tok[3]):02d}:{mm:02d}"))
        vals.append([float(t) for t in tok[n_time:]])
    v = np.array(vals, dtype=np.float32)
    v[(v >= 99.0) & np.isin(np.round(v), [99, 999, 9999])] = np.nan
    return np.array(times, dtype="datetime64[s]"), freqs, v


def ndbc_buoy(buoy: str, years: list[int], out: str) -> None:
    per_kind = {}
    for kind, letter in NDBC_KINDS.items():
        T, F, V = [], [], []
        for y in years:
            url = NDBC_URL.format(kind=kind, buoy=buoy, letter=letter, year=y)
            raw = fetch(url, os.path.join(out, "raw", "ndbc", kind, f"{buoy}{letter}{y}.txt.gz"))
            if raw is None:
                print(f"  {buoy} {kind} {y}: not on NDBC", flush=True)
                continue
            t, f, v = parse_ndbc(raw)
            T.append(t); F.append(tuple(np.round(f, 4))); V.append(v)
        per_kind[kind] = (T, F, V)

    T, F, _ = per_kind["swden"]
    if not T:
        print(f"{buoy}: no spectra found", flush=True)
        return
    grid = Counter(F).most_common(1)[0][0]
    keep = [i for i, f in enumerate(F) if f == grid]
    print(f"{buoy}: freq grid {len(grid)} bins kept for {len(keep)}/{len(F)} buoy-years", flush=True)
    time = np.concatenate([T[i] for i in keep])
    order = np.argsort(time)
    time = time[order]
    arrays = {"time": time, "freq": np.array(grid, dtype=np.float32)}
    names = {"swden": "ef", "swdir": "alpha1", "swdir2": "alpha2", "swr1": "r1", "swr2": "r2"}
    for kind, name in names.items():
        Tk, Fk, Vk = per_kind[kind]
        out_arr = np.full((len(time), len(grid)), np.nan, dtype=np.float32)
        for t, f, v in zip(Tk, Fk, Vk):
            if f != grid:
                continue
            pos = np.searchsorted(time, t)
            ok = (pos < len(time)) & (time[np.minimum(pos, len(time) - 1)] == t)
            out_arr[pos[ok]] = v[ok]
        arrays[name] = out_arr
    path = os.path.join(out, f"ndbc_{buoy}.npz")
    np.savez_compressed(path, **arrays)
    print(f"{buoy}: {len(time)} records {time[0]} .. {time[-1]} -> {path}", flush=True)


def cdip_station(buoy: str, stn: str, years: list[int], out: str) -> None:
    import xarray as xr

    url = CDIP_URL.format(stn=stn)
    ds = xr.open_dataset(url)
    t0, t1 = f"{min(years)}-01-01", f"{max(years)}-12-31T23:59"
    sub = ds[["waveEnergyDensity", "waveA1Value", "waveB1Value", "waveA2Value", "waveB2Value",
              "waveFlagPrimary"]].sel(waveTime=slice(t0, t1)).load()
    good = sub.waveFlagPrimary.values == 1
    path = os.path.join(out, f"cdip_{stn}.npz")
    np.savez_compressed(
        path,
        time=sub.waveTime.values[good].astype("datetime64[s]"),
        freq=ds.waveFrequency.values.astype(np.float32),
        ef=sub.waveEnergyDensity.values[good].astype(np.float32),
        a1=sub.waveA1Value.values[good].astype(np.float32),
        b1=sub.waveB1Value.values[good].astype(np.float32),
        a2=sub.waveA2Value.values[good].astype(np.float32),
        b2=sub.waveB2Value.values[good].astype(np.float32),
        ndbc_id=buoy,
    )
    print(f"CDIP {stn} ({buoy}): {good.sum()} good records -> {path}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--years", default="2012-2019", help="e.g. 2012-2019")
    p.add_argument("--buoys", default=",".join(NDBC_BUOYS))
    p.add_argument("--source", choices=["ndbc", "cdip"], default="ndbc")
    p.add_argument("--out", default="data/buoy")
    a = p.parse_args(argv)
    y0, y1 = (int(x) for x in a.years.split("-"))
    years = list(range(y0, y1 + 1))
    os.makedirs(a.out, exist_ok=True)
    for b in a.buoys.split(","):
        try:
            if a.source == "ndbc":
                ndbc_buoy(b, years, a.out)
            elif b in CDIP_STATIONS:
                cdip_station(b, CDIP_STATIONS[b], years, a.out)
        except Exception as e:
            print(f"{b}: FAILED {e!r}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
