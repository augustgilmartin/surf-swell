"""Proper scores for ensemble and Gaussian forecasts. Every function ignores NaN observations.

Conventions: ensemble arrays have the member axis at position -1 (..., m); obs has shape (...).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def crps_ensemble(ens, obs, fair=True):
    """CRPS of an ensemble. fair=True gives the unbiased ('fair') estimator, which does not
    reward small ensembles for being small (Ferro 2014). Use fair=True whenever ensembles of
    different sizes are compared (plan §4.3)."""
    ens = np.asarray(ens, float)
    m = ens.shape[-1]
    t1 = np.abs(ens - obs[..., None]).mean(-1)
    t2 = np.abs(ens[..., :, None] - ens[..., None, :]).sum((-1, -2))
    t2 = t2 / (2 * m * (m - 1)) if (fair and m > 1) else t2 / (2 * m * m)
    return t1 - t2


def crps_gaussian(mu, sigma, obs):
    sigma = np.maximum(sigma, 1e-6)
    z = (obs - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def mean_valid(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def spread_skill(ens, obs):
    """Ratio of mean ensemble spread to RMSE of the ensemble mean (1 = well dispersed),
    with the finite-ensemble correction sqrt((m+1)/m)."""
    m = ens.shape[-1]
    ok = np.isfinite(obs)
    rmse = np.sqrt(np.mean((ens.mean(-1)[ok] - obs[ok]) ** 2))
    spread = np.sqrt(np.mean(ens.var(-1, ddof=1)[ok])) * np.sqrt((m + 1) / m)
    return float(spread / rmse)
