"""F7: calibrated generator of corrected swell spectra (docs/decisions/0001-research-direction.md).

Input per forecast issue (from src/data/align.py):
  fc_ef  (members, leads, freq)  GEFS-Wave 1D spectra of the 5 members
  hist   (n_hist, bands)         buoy band Hs over the 24 h before issue (NaN -> 0 + mask)
  lead, day-of-year

Model
  1. Member encoder (DeepSets): a shared 1D conv over frequency for each member's log-spectrum
     at each lead, pooled with mean and std over members, so the model sees spread, not member ids.
  2. Lead mixer: a small Transformer over the lead axis (57 steps of 3 h), so energy can be moved
     in time (the "time-shift" capacity), plus a history token from recent buoy observations.
  3. Generator head: noise z ~ N(0, I) enters through conditional layer norm (FGN-style,
     Alet et al. 2025); each z gives one coherent sample of the corrected log-spectrum for all
     leads and frequencies, as a residual on the ensemble-mean log-spectrum.
  Output: K samples of the 1D spectrum (leads, freq), band Hs derived exactly (4 sqrt(m0)).

Loss: almost-fair CRPS (alpha = 0.95, Lang et al. 2024) on band Hs, plus the same on per-bin
sqrt-energy (weight `bin_weight`). Heads for ablations: `head="crps"` (above), `"gaussian"`
(predicts mean and log-sd of band Hs, Gaussian CRPS; no coherent samples), `"cvae"` is a TODO.
`time_mixer=False` replaces the Transformer with a per-lead MLP (no time-shift capacity).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CondLayerNorm(nn.Module):
    def __init__(self, d, d_noise):
        super().__init__()
        self.ln = nn.LayerNorm(d, elementwise_affine=False)
        self.to_gb = nn.Linear(d_noise, 2 * d)
        nn.init.zeros_(self.to_gb.weight); nn.init.zeros_(self.to_gb.bias)

    def forward(self, x, z):  # x (B, L, d), z (B, d_noise)
        g, b = self.to_gb(z).unsqueeze(1).chunk(2, -1)
        return self.ln(x) * (1 + g) + b


class F7Generator(nn.Module):
    def __init__(self, n_freq, n_lead, n_band, n_hist, d=96, d_noise=32, n_layers=3, head="crps",
                 time_mixer=True):
        super().__init__()
        self.head, self.d_noise, self.time_mixer = head, d_noise, time_mixer
        self.member_conv = nn.Sequential(
            nn.Conv1d(1, 32, 5, padding=2), nn.GELU(), nn.Conv1d(32, 32, 5, padding=2), nn.GELU())
        self.member_proj = nn.Linear(2 * 32 * n_freq, d)
        self.lead_emb = nn.Parameter(torch.randn(n_lead, d) * 0.02)
        self.ctx = nn.Linear(n_hist * n_band * 2 + 2, d)  # history values + mask, day-of-year sin/cos
        if time_mixer:
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.mixer = nn.TransformerEncoder(layer, n_layers)
        else:
            self.mixer = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.cln1, self.cln2 = CondLayerNorm(d, d_noise), CondLayerNorm(d, d_noise)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        out_dim = n_freq if head == "crps" else 2 * n_band
        self.out = nn.Linear(d, out_dim)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def encode(self, log_fc, hist, hist_mask, doy):
        # log_fc (B, M, L, Fq)
        B, M, L, Fq = log_fc.shape
        h = self.member_conv(log_fc.reshape(B * M * L, 1, Fq)).reshape(B, M, L, -1)
        pooled = torch.cat([h.mean(1), h.std(1, unbiased=False)], -1)       # (B, L, 2*32*Fq)
        x = self.member_proj(pooled) + self.lead_emb
        ctx = self.ctx(torch.cat([hist.flatten(1), hist_mask.flatten(1),
                                  torch.sin(doy)[:, None], torch.cos(doy)[:, None]], -1))
        x = x + ctx[:, None, :]
        return self.mixer(x)

    def forward(self, log_fc, hist, hist_mask, doy, k=8):
        """Returns (B, k, L, Fq) log-energy samples for head='crps', or (B, L, 2*n_band) for 'gaussian'."""
        x = self.encode(log_fc, hist, hist_mask, doy)
        if self.head == "gaussian":
            return self.out(x + self.mlp(x))
        B, L, d = x.shape
        z = torch.randn(B * k, self.d_noise, device=x.device)
        xr = x.repeat_interleave(k, 0)
        y = self.cln1(xr, z)
        y = xr + self.mlp(self.cln2(y, z))
        resid = self.out(y).reshape(B, k, L, -1)
        base = log_fc.mean(1, keepdim=True)                                    # ensemble-mean log-spectrum
        return base + resid


def band_hs(ef, freq, bands_s):
    """ef (..., Fq) m^2/Hz -> band Hs (..., n_band)."""
    df = torch.gradient(freq)[0]
    out = []
    for lo, hi in bands_s:
        m = (freq >= 1 / hi) & (freq < 1 / lo)
        out.append(4 * torch.sqrt(torch.clamp((ef[..., m] * df[m]).sum(-1), min=1e-10)))
    return torch.stack(out, -1)


def afcrps(samples, obs, alpha=0.95, sample_dim=1):
    """Almost-fair CRPS (Lang et al. 2024). samples (..., k, ...) along sample_dim; obs without it.
    alpha=1 is fully fair (degenerate for training); alpha=0.95 as in AIFS-CRPS."""
    s = samples.movedim(sample_dim, -1)
    k = s.shape[-1]
    t1 = (s - obs[..., None]).abs().mean(-1)
    t2 = (s[..., :, None] - s[..., None, :]).abs().sum((-1, -2)) / (2 * k * (k - 1))
    eps = (1 - alpha) / k
    return t1 - (1 - eps) * t2


def gaussian_crps(mu, log_sd, obs):
    sd = torch.exp(log_sd).clamp(min=1e-4)
    z = (obs - mu) / sd
    nd = torch.distributions.Normal(0.0, 1.0)
    return sd * (z * (2 * nd.cdf(z) - 1) + 2 * torch.exp(nd.log_prob(z)) - 1 / math.sqrt(math.pi))
