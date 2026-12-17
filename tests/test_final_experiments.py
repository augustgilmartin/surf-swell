"""Smoke tests for the follow-up experiments (matched linear baseline, bootstrap CIs, warp controls).

Synthetic data only; they check that the code runs and the outputs are well formed, not skill.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from src.models.specda_gen import SpecDAGen
from src.models.specda_linear import SpecDALinear
from src.experiments.bootstrap_ci import block_indices
from tests.test_smoke import FQ, L, N, NB, NI, ROOT, S, batch, fake_inputs, step


def test_specda_linear_starts_at_emos_and_trains():
    m = SpecDALinear(FQ, L, NB, NI, S)
    t = batch()
    out = m(t["spec"], t["emos_feat"], t["inn"], t["inn_mask"], t["sid"], t["doy"])
    assert out.shape == (N, L, 2 * NB)
    assert torch.allclose(out, torch.zeros_like(out))          # zero-initialised output = EMOS
    loss = (out[..., :NB] + t["mu_e"] - t["obs"]).abs().mean() + out[..., NB:].pow(2).mean()
    step(m, loss)


def test_specda_linear_is_linear_in_inputs():
    torch.manual_seed(1)
    m = SpecDALinear(FQ, L, NB, NI, S)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.1)
    t1, t2 = batch(), batch()
    t2["sid"], t2["doy"], t2["inn_mask"] = t1["sid"], t1["doy"], t1["inn_mask"]
    f = lambda t, a: m(a * t["spec"], a * t["emos_feat"], a * t["inn"], t["inn_mask"], t["sid"], t["doy"])
    zero = {k: torch.zeros_like(v) if k in ("spec", "emos_feat", "inn") else v for k, v in t1.items()}
    base = f(zero, 1.0)
    lin = lambda t: f(t, 1.0) - base
    mix = {k: (t1[k] + t2[k]) if k in ("spec", "emos_feat", "inn") else t1[k] for k in t1}
    assert torch.allclose(lin(mix), lin(t1) + lin(t2), atol=1e-4)


@pytest.mark.parametrize("warp", ["linear", "none", "whole", "smooth"])
def test_specda_gen_warp_controls(warp):
    m = SpecDAGen(FQ, L, NB, NI, S, warp=warp)
    s, tau = m(batch(), k=3)
    assert s.shape == (N, 3, L, NB) and torch.isfinite(s).all()
    if warp == "whole":
        assert torch.allclose(tau, tau.round())
    if warp == "smooth":
        assert (tau > 0).all() and (tau < 1 / 3).all()
    step(m, s.mean())


def test_specda_gen_default_unchanged():
    torch.manual_seed(0); a = SpecDAGen(FQ, L, NB, NI, S)
    torch.manual_seed(0); b = SpecDAGen(FQ, L, NB, NI, S, warp="linear")
    assert a.warp == b.warp == "linear" and a.shift and b.shift
    assert SpecDAGen(FQ, L, NB, NI, S, shift=False).warp == "none"


def test_block_indices_cover_all_days():
    ix = block_indices(30, 7, np.random.default_rng(0))
    assert len(ix) == 30 and ix.min() >= 0 and ix.max() < 30


def test_run_final_experiments_end_to_end(tmp_path):
    """The whole runner on one fake buoy, train 2015 / test 2016, 1 seed, 1 epoch, few reps."""
    g, b = fake_inputs(str(tmp_path))
    env = dict(os.environ, NT="2")
    aligned = str(tmp_path / "aligned")
    subprocess.run([sys.executable, "-m", "src.data.align", "--gefs-1d", g, "--buoy", b, "--station", "51101",
                    "--out", aligned], cwd=ROOT, env=env, check=True, capture_output=True, text=True)
    out = str(tmp_path / "final_extra")
    env.update(A3=os.path.join(aligned, "51101.npz"), TR7="2015", TEST="2016", VALB="2016", SEEDS="0 1",
               EPOCHS="1", GEN_EPOCHS="1", REPS="50", OUT=out)
    r = subprocess.run(["bash", "scripts/run_final_experiments.sh"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    ci = json.load(open(os.path.join(out, "bootstrap_ci.json")))
    for k in ("specda_vs_emos", "linear_vs_emos", "specda_vs_noaa", "specda_vs_linear"):
        for v in ci["relative_change"][k].values():
            assert np.isfinite(v["point"]) and v["ci95"][0] <= v["ci95"][1]
    assert set(json.load(open(os.path.join(out, "warp_summary.json")))) == {"linear", "none", "whole", "smooth"}
    assert os.path.exists(os.path.join(out, "baselines", "51101_test.json"))
