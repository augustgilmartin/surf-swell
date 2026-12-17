"""Collapse extracted GEFS-Wave files to compact per-station 1D ensemble spectra.

  python -m src.data.gefs_to_1d --gefs data/gefs_ens --out data/gefs_1d

Writes <out>/<station>.npz with issue (n,), members (5,), lead_h (57,), freq (25,),
fc_ef (n, members, leads, freq) in m^2/Hz. About 30 MB per station for 3 years, so it
can be shared instead of the ~1 GB/station-year raw extraction. src/data/align.py accepts
either form via --gefs-1d.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from src.data.align import load_gefs
from src.data.gefs_extract import DEFAULT_STATIONS


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gefs", required=True)
    ap.add_argument("--out", default="data/gefs_1d")
    ap.add_argument("--stations", default=None, help="comma list; default: every station found")
    a = ap.parse_args(argv)
    first = sorted(os.listdir(a.gefs))[0]
    found = list(np.load(os.path.join(a.gefs, first))["stations"])
    stations = a.stations.split(",") if a.stations else found
    os.makedirs(a.out, exist_ok=True)
    for st in stations:
        issues, members, lead_h, freq, fc_ef = load_gefs(a.gefs, st)
        path = os.path.join(a.out, f"{st}.npz")
        np.savez_compressed(path, issue=issues, members=np.array(members), lead_h=lead_h, freq=freq, fc_ef=fc_ef)
        print(f"{st}: {len(issues)} issues x {len(members)} members -> {path}", flush=True)


if __name__ == "__main__":
    main()
