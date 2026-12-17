"""Extract swell-band GEFS-Wave reforecast spectra at buoy stations.

The NOAA Wave Ensemble Reforecast (s3://noaa-nws-gefswaves-reforecast-pds) stores
one ~515 MB `spec.nc` per member and day, with efth(time=128, station=658,
frequency=50, direction=36), HDF5-chunked as (1, 329, 25, 18). Never download
whole files: this script reads only the first frequency chunk (0.035-0.178 Hz,
periods >= 5.6 s) and the first `--max-lead-h` hours, for the requested
stations, over HTTP range requests. Stations in the same 329-station half cost
nothing extra.

Output: one compressed .npz per (issue date, member) in --out, holding
  efth     float32 (station, lead, freq, dir)   m^2/Hz/rad as stored by WW3
  lead_h   int     (lead,)
  freq     float32 (freq,)   Hz
  dir      float32 (dir,)    degrees, WW3 convention (see docs/data/cards)
  stations str     (station,)
  wnd, wnddir, dpt float32 (station, lead)
Resumable: existing outputs are skipped.

Example (control member, two years, default stations):
  python -m src.data.gefs_extract --start 2012-01-01 --end 2013-12-31 \
      --members c00 --out data/gefs --workers 16
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

BUCKET = "https://noaa-nws-gefswaves-reforecast-pds.s3.amazonaws.com"
MEMBERS = ["c00", "p01", "p02", "p03", "p04"]
N_SWELL_FREQ = 25  # first HDF5 frequency chunk: 0.035-0.1775 Hz

# Swell-exposed CDIP/NDBC buoys in GEFS-Wave station half 0 (indices < 329).
DEFAULT_STATIONS = [
    # Hawaii
    "51201", "51202", "51208", "51211", "51212", "51000", "51001", "51101", "51002", "51003", "51004",
    # California / Oregon offshore and nearshore
    "46002", "46005", "46006", "46059", "46089", "46011", "46012", "46013", "46014", "46022",
    "46026", "46027", "46025", "46028", "46042", "46047", "46050", "46069", "46086", "46214",
    "46215", "46219", "46225", "46229", "46232", "46236", "46237", "46239", "46029",
]


def spec_url(day: dt.date, member: str) -> str:
    ymd = day.strftime("%Y%m%d")
    return f"{BUCKET}/GEFSv12/reforecast/{day.year}/{ymd}/station/gefs.wave.{ymd}.{member}.spec.nc"


def extract_one(day: dt.date, member: str, stations: list[str], max_lead_h: int, out_dir: str,
                retries: int = 4) -> tuple[str, str]:
    import fsspec
    import xarray as xr

    out = os.path.join(out_dir, f"{day:%Y%m%d}_{member}.npz")
    if os.path.exists(out):
        return out, "skip"
    url = spec_url(day, member)
    for attempt in range(retries):
        try:
            with fsspec.open(url, block_size=2**20).open() as fh:
                ds = xr.open_dataset(fh, engine="h5netcdf")
                names = np.array([b"".join(r).decode().strip() for r in ds.station_name.values])
                idx = [int(np.where(names == s)[0][0]) for s in stations if s in names]
                found = names[idx]
                n_lead = max_lead_h // 3 + 1
                sub = ds.isel(station=idx, time=slice(0, n_lead))
                efth = sub.efth.isel(frequency=slice(0, N_SWELL_FREQ)).values  # (lead, st, f, d)
                times = sub.time.values
                lead_h = ((times - times[0]) / np.timedelta64(1, "h")).astype(int)
                np.savez_compressed(
                    out + ".tmp.npz",
                    efth=np.ascontiguousarray(efth.transpose(1, 0, 2, 3)).astype(np.float32),
                    lead_h=lead_h,
                    issue_time=str(times[0]),
                    freq=ds.frequency.values[:N_SWELL_FREQ].astype(np.float32),
                    dir=ds.direction.values.astype(np.float32),
                    stations=found,
                    wnd=sub.wnd.values.T.astype(np.float32),
                    wnddir=sub.wnddir.values.T.astype(np.float32),
                    dpt=sub.dpt.values.T.astype(np.float32),
                )
                ds.close()
            os.replace(out + ".tmp.npz", out)
            return out, "ok"
        except FileNotFoundError:
            return out, "missing"
        except Exception as e:  # network hiccups: back off and retry
            if attempt == retries - 1:
                return out, f"error: {e!r}"
            time.sleep(2 ** attempt)
    return out, "error"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", required=True, help="first issue date, YYYY-MM-DD (2000-01-01 or later)")
    p.add_argument("--end", required=True, help="last issue date, YYYY-MM-DD (2019-12-31 or earlier)")
    p.add_argument("--members", default="c00", help="comma list from c00,p01..p04, or 'all'")
    p.add_argument("--stations", default=",".join(DEFAULT_STATIONS), help="comma list of station ids")
    p.add_argument("--max-lead-h", type=int, default=168)
    p.add_argument("--out", default="data/gefs")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args(argv)

    members = MEMBERS if a.members == "all" else a.members.split(",")
    stations = a.stations.split(",")
    d0, d1 = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    days = [d0 + dt.timedelta(n) for n in range((d1 - d0).days + 1)]
    os.makedirs(a.out, exist_ok=True)
    jobs = [(d, m) for d in days for m in members]
    print(f"{len(jobs)} files to extract ({len(stations)} stations, leads <= {a.max_lead_h} h)", flush=True)

    t0, counts = time.time(), {}
    with ProcessPoolExecutor(a.workers) as ex:  # h5py holds a global lock, so threads serialise
        futs = [ex.submit(extract_one, d, m, stations, a.max_lead_h, a.out) for d, m in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            path, status = f.result()
            key = status.split(":")[0]
            counts[key] = counts.get(key, 0) + 1
            if key == "error":
                print(f"{os.path.basename(path)} {status}", file=sys.stderr, flush=True)
            if i % 50 == 0 or i == len(jobs):
                rate = i / (time.time() - t0)
                print(f"{i}/{len(jobs)} {counts} {rate:.2f} files/s, eta {(len(jobs) - i) / rate / 60:.0f} min",
                      flush=True)


if __name__ == "__main__":
    main()
