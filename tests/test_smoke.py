"""Smoke tests on synthetic data (CPU, no downloads). Run from the repo root: python -m pytest -q tests

They check that every model builds, runs forward and backward, takes one optimizer step and
gives finite outputs of the right shape, that the CRPS code matches closed forms, and that the
data pipeline (align -> prep_station -> SpecDA training) runs end to end on fake files.
They say nothing about forecast skill.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from src.eval.metrics import crps_ensemble, crps_gaussian
from src.models.f7_generator import F7Generator, afcrps, gaussian_crps
from src.models.specda import SpecDA
from src.models.specda_gen import SpecDAGen
from src.models.specda_gen_heads import GenerativeSpecDA
from src.models.specda_graph import SpecDAGraph, phys_penalty, dispersion_steps
from src.experiments.sae_specda import TopKSAE

torch.manual_seed(0)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Shapes used by the real aligned data: 57 leads (0..168 h every 3 h), 6 swell bands,
# 9 innovation rows (8 past 3-hourly + 1 "now"), 5 GEFS members, ~25 frequency bins.
N, L, NB, NI, FQ, M, S = 4, 57, 6, 9, 25, 5, 3


def batch():
    """A dict shaped like src.models.specda.batch_tensors output."""
    sd_e = torch.rand(N, L, NB) * 0.3 + 0.1
    mu_e = torch.rand(N, L, NB) + 0.2
    return dict(spec=torch.randn(N, L, 2, FQ), emos_feat=torch.cat([mu_e.log(), sd_e.log()], -1),
                inn=torch.randn(N, NI, NB) * 0.2, inn_mask=torch.ones(N, NI, NB), sid=torch.randint(0, S, (N,)),
                doy=torch.rand(N) * 6.28, mu_e=mu_e, sd_e=sd_e, obs=mu_e + 0.1 * torch.randn(N, L, NB))


def step(model, loss):
    assert torch.isfinite(loss), loss
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt.zero_grad(); loss.backward(); opt.step()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


# ---------- scores ----------

def test_crps_gaussian_closed_form():
    # CRPS of N(0, 1) at y = 0 is 2*phi(0) - 1/sqrt(pi) = (sqrt(2) - 1) / sqrt(pi)
    ref = (np.sqrt(2) - 1) / np.sqrt(np.pi)
    assert np.isclose(crps_gaussian(0.0, 1.0, 0.0), ref)
    t = gaussian_crps(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0))
    assert np.isclose(t.item(), ref, atol=1e-6)
    # scale equivariance: CRPS(N(mu, s^2), y) = s * CRPS(N(0,1), (y-mu)/s)
    assert np.isclose(crps_gaussian(2.0, 3.0, 5.0), 3 * crps_gaussian(0.0, 1.0, 1.0))


def test_crps_ensemble_matches_gaussian_for_large_ensemble():
    rng = np.random.default_rng(0)
    ens = rng.normal(0.5, 2.0, size=(200, 400))  # 200 independent 400-member ensembles
    c = crps_ensemble(ens, np.ones(200), fair=True).mean()
    assert abs(c - crps_gaussian(0.5, 2.0, 1.0)) < 0.02


def test_crps_ensemble_single_member_is_abs_error():
    assert np.isclose(crps_ensemble(np.array([[3.0]]), np.array([1.0]), fair=False)[0], 2.0)


def test_afcrps_fair_limit_matches_numpy():
    s = torch.randn(3, 8)
    y = torch.randn(3)
    ref = crps_ensemble(s.numpy(), y.numpy(), fair=True)
    assert np.allclose(afcrps(s, y, alpha=1.0, sample_dim=1).numpy(), ref, atol=1e-5)


# ---------- models ----------

def test_specda_forward_backward():
    b = batch()
    for use_inn, use_spec in [(True, True), (False, True), (True, False)]:
        m = SpecDA(FQ, L, NB, NI, S, d=32, layers=1, use_inn=use_inn, use_spec=use_spec)
        out = m(b["spec"], b["emos_feat"], b["inn"], b["inn_mask"], b["sid"], b["doy"])
        assert out.shape == (N, L, 2 * NB)
        mu, lsd = b["mu_e"] + out[..., :NB], b["sd_e"].log() + out[..., NB:]
        step(m, gaussian_crps(mu, lsd, b["obs"]).mean())


@pytest.mark.parametrize("shift", [True, False])
def test_specda_gen_forward_backward(shift):
    b = batch()
    m = SpecDAGen(FQ, L, NB, NI, S, shift=shift)
    samples, tau = m(b, k=4)
    assert samples.shape == (N, 4, L, NB) and tau.shape == (N, NB)
    assert tau.abs().max() <= 2 + 1e-6
    step(m, afcrps(samples, b["obs"]).mean())


@pytest.mark.parametrize("head", ["noise", "flow", "cvae"])
def test_generative_heads(head):
    b = batch()
    m = GenerativeSpecDA(FQ, L, NB, NI, S, head)
    step(m, m.loss(b))
    with torch.no_grad():
        s = m.draw(b, m.encode(b), 5)
    assert s.shape == (N, 5, L, NB) and torch.isfinite(s).all()


@pytest.mark.parametrize("head", ["crps", "gaussian"])
def test_f7_generator(head):
    log_fc = torch.randn(N, M, L, FQ)
    hist, mask = torch.randn(N, 8, NB), torch.ones(N, 8, NB)
    m = F7Generator(FQ, L, NB, 8, d=32, d_noise=8, n_layers=1, head=head)
    out = m(log_fc, hist, mask, torch.rand(N), k=4)
    if head == "crps":
        assert out.shape == (N, 4, L, FQ)
        loss = afcrps(out, torch.randn(N, L, FQ)).mean()
    else:
        assert out.shape == (N, L, 2 * NB)
        loss = gaussian_crps(out[..., :NB], out[..., NB:], torch.randn(N, L, NB)).mean()
    step(m, loss)


@pytest.mark.parametrize("graph", [True, False])
def test_specda_graph_and_physics_loss(graph):
    b = batch()
    rep = lambda x: x[:, None].expand(N, S, *x.shape[1:]).contiguous()
    m = SpecDAGraph(FQ, L, NB, NI, S, d=32, graph=graph)
    out = m(rep(b["spec"]), rep(b["emos_feat"]), rep(b["inn"]), rep(b["inn_mask"]), b["doy"])
    assert out.shape == (N, S, L, 2 * NB)
    bands = [(8, 10), (10, 12), (12, 14), (14, 17), (17, 21), (21, 25)]
    steps = dispersion_steps(bands, 1500)
    assert len(steps) == NB - 1 and (steps >= 1).all()
    mu_e = rep(b["mu_e"])
    loss = gaussian_crps(mu_e + out[..., :NB], rep(b["sd_e"]).log() + out[..., NB:], rep(b["obs"])).mean()
    step(m, loss + 0.1 * phys_penalty(out[..., :NB], mu_e, steps))


def test_topk_sae():
    x = torch.randn(64, 32)
    sae = TopKSAE(32, 256, 8)
    xh, z = sae(x)
    assert xh.shape == x.shape and ((z > 0).sum(-1) <= 8).all()
    step(sae, ((xh - x) ** 2).sum(-1).mean())


# ---------- pipeline end to end on fake files ----------

def fake_inputs(tmp, days=730):
    """A fake gefs_to_1d output and a fake buoy file for one station, 2015-2016."""
    rng = np.random.default_rng(0)
    freq = np.linspace(0.035, 0.13, FQ).astype(np.float32)
    lead_h = np.arange(0, 169, 3)
    issue = np.datetime64("2015-01-01T03:00:00", "s") + np.arange(days) * np.timedelta64(1, "D")
    t = np.arange(days)[:, None, None, None] + lead_h[None, None, :, None] / 24
    peak = 0.06 + 0.01 * np.sin(t / 5)
    fc_ef = (0.5 + 0.3 * np.sin(t / 7)) * np.exp(-((freq - peak) / 0.01) ** 2)
    fc_ef = (fc_ef * np.exp(0.1 * rng.standard_normal((days, M, len(lead_h), FQ)))).astype(np.float32)
    g = os.path.join(tmp, "gefs1d_51101.npz")
    np.savez(g, issue=issue, members=np.array([f"p{i:02d}" for i in range(M)]), lead_h=lead_h, freq=freq, fc_ef=fc_ef)
    bt = issue[0] - np.timedelta64(2, "D") + np.arange((days + 10) * 48) * np.timedelta64(30, "m")
    tb = ((bt - issue[0]).astype("timedelta64[s]").astype(float) / 86400)[:, None]
    ef = ((0.5 + 0.3 * np.sin(tb / 7)) * np.exp(-((freq - 0.06 - 0.01 * np.sin(tb / 5)) / 0.01) ** 2)).astype(np.float32)
    ef[rng.random(len(bt)) < 0.05] = np.nan
    b = os.path.join(tmp, "ndbc_51101.npz")
    np.savez(b, time=bt, freq=freq, ef=ef)
    return g, b


def test_pipeline_align_then_specda(tmp_path):
    g, b = fake_inputs(str(tmp_path))
    env = dict(os.environ, NT="2")
    out = str(tmp_path / "aligned")
    run = lambda *args: subprocess.run([sys.executable, "-m", *args], cwd=ROOT, env=env, check=True,
                                       capture_output=True, text=True)
    run("src.data.align", "--gefs-1d", g, "--buoy", b, "--station", "51101", "--out", out)
    z = np.load(os.path.join(out, "51101.npz"))
    assert z["fc"].shape[1:] == (M, 57, NB) and z["obs"].shape[1:] == (57, NB) and z["hist"].shape[1:] == (8, NB)
    res = str(tmp_path / "specda")
    run("src.models.specda", "--aligned", os.path.join(out, "51101.npz"), "--train", "2015", "--val", "2016",
        "--epochs", "1", "--variants", "full", "--dim", "16", "--layers", "1", "--out", res)
    r = json.load(open(os.path.join(res, "val_2016.json")))
    for bucket in r["full_s0"]["pooled"].values():
        assert np.isfinite(bucket["specda"]) and np.isfinite(bucket["emos"])
